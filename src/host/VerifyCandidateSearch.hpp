#pragma once

#include "gpu/DeviceIds.hpp"
#include "gpu/GpuSolverFilter.hpp"
#include "host/Cancel.hpp"
#include "host/PlotFileWriterParallel.hpp"

#include <algorithm>
#include <exception>
#include <future>
#include <memory>
#include <stdexcept>
#include <system_error>
#include <utility>

namespace pos2gpu {

namespace verification_detail {

// Keep the full-size solver busy with several threads per proof. For
// smaller plots it costs less to run independent single-threaded solves.
// A k28 solve used about 240 MiB in isolation. Leave room for thread
// stacks, allocator retention, the reader and other work on the host.
inline unsigned cpu_proof_concurrency(unsigned threads, int k, uint64_t available)
{
    if (threads < 4) return 1;
    auto const target = k >= 26 ? std::max(2u, threads / 4) : threads;
    return unsigned(std::clamp<uint64_t>(available >> 30, 1, target));
}

inline bool resource_shortage(std::system_error const& error)
{
    return error.code() == std::errc::resource_unavailable_try_again ||
           error.code() == std::errc::not_enough_memory;
}

// The CPU solver can run out of threads or RAM even when a GPU handles
// candidate search. Retry with one CPU lane, keeping the device policy.
template<class Verify>
auto with_solver_retry(unsigned& lanes, Verify const& verify)
{
    try {
        return verify(lanes);
    } catch (std::system_error const& error) {
        if (lanes == 1 || !resource_shortage(error)) throw;
    } catch (std::bad_alloc const&) {
        if (lanes == 1) throw;
    }
    lanes = 1;
    return verify(lanes);
}

// Join the other checks before retrying. Only the successful attempt
// contributes to the reported number of candidate searches.
template<class Verify>
size_t cpu_checks(size_t count, unsigned& lanes, Verify const& verify)
{
    return with_solver_retry(lanes, [&](unsigned threads) {
        if (threads == 1) {
            size_t searches = 0;
            for (size_t i = 0; i < count; ++i) searches += verify(i, 1);
            return searches;
        }
        auto run = [&](size_t i) {
            return verify(i, unsigned(threads / count + (i < threads % count)));
        };
        std::vector<std::future<size_t>> pending;
        for (size_t i = 1; i < count; ++i)
            pending.push_back(std::async(std::launch::async, run, i));
        size_t searches = run(0);
        for (auto& task : pending) searches += task.get();
        return searches;
    });
}

} // namespace verification_detail

// One session per selected GPU is reused across members and challenges in a file.
class VerifyCandidateSearch {
public:
    VerifyCandidateSearch(VerifyDevices const& devices, VerifyResult& result)
        : allow_cpu_(devices.allow_cpu), result_(result)
    {
        for (int id : devices.gpu_ids) {
            if (id < 0) throw std::invalid_argument("Full proof search needs a listed GPU ordinal");
            try {
                workers_.push_back({id, std::make_unique<GpuSolverFilter>(id)});
            } catch (PlotInterrupted const&) {
                throw;
            } catch (std::exception const& e) {
                device_failed(id, e);
            }
        }
        if (workers_.empty() && !allow_cpu_)
            throw VerifyDeviceError("No GPU is available for full proof search. Check the devices report or use --devices cpu.");
    }

    bool uses_gpu() const { return !workers_.empty(); }

    template<class Verify>
    void check(size_t count, unsigned& lanes, Verify const& verify)
    {
        if (!uses_gpu()) {
            result_.cpu_candidate_searches += verification_detail::cpu_checks(count, lanes,
                [&](size_t i, unsigned threads) {
                    VerifyResult local;
                    VerifyCandidateSearch search({}, local);
                    verify(i, threads, search);
                    return local.cpu_candidate_searches;
                });
            return;
        }
        // Keep the session on the calling thread. A GPU can drop out
        // during a solve. Retain its warning and retire it permanently,
        // but don't credit searches from an unfinished attempt.
        auto const cpu = result_.cpu_candidate_searches;
        auto const gpu = result_.proof_gpu_devices.size();
        verification_detail::with_solver_retry(lanes, [&](unsigned threads) {
            try {
                for (size_t i = 0; i < count; ++i) verify(i, threads, *this);
            } catch (...) {
                result_.cpu_candidate_searches = cpu;
                result_.proof_gpu_devices.resize(gpu);
                throw;
            }
        });
    }

    // Returning false asks the reference solver to perform this entire search.
    bool filter(std::span<uint8_t const, 32> id, unsigned k, unsigned shift,
        std::span<uint32_t const> mask, std::vector<uint32_t>& xs, std::vector<uint32_t>& hashes)
    {
        while (!workers_.empty()) {
            check_plot_cancelled();
            struct Part {
                std::vector<uint32_t> xs, hashes;
                std::exception_ptr error;
            };
            std::vector<Part> parts(workers_.size());
            auto search = [&](size_t i) {
                uint64_t const count = uint64_t{1} << k;
                try {
                    workers_[i].filter->filter(id, k, shift, mask, count * i / parts.size(),
                        count * (i + 1) / parts.size(), parts[i].xs, parts[i].hashes);
                } catch (...) {
                    parts[i].error = std::current_exception();
                }
            };
            std::vector<std::future<void>> searches;
            for (size_t i = 1; i < parts.size(); ++i) {
                try {
                    searches.push_back(std::async(std::launch::async, search, i));
                } catch (std::system_error const& e) {
                    if (e.code() != std::errc::resource_unavailable_try_again) throw;
                    search(i);
                }
            }
            search(0);
            for (auto& pending : searches) pending.get();
            check_plot_cancelled();
            for (size_t i = parts.size(); i-- > 0;) {
                if (!parts[i].error) continue;
                try {
                    std::rethrow_exception(parts[i].error);
                } catch (PlotInterrupted const&) {
                    throw;
                } catch (std::exception const& e) {
                    device_failed(workers_[i].id, e);
                    workers_.erase(workers_.begin() + i);
                }
            }
            // A failed shard leaves a hole. Repartition the entire search before
            // exposing any candidates to the solver.
            if (parts.size() != workers_.size()) continue;

            xs = std::move(parts.front().xs);
            hashes = std::move(parts.front().hashes);
            for (size_t i = 1; i < parts.size(); ++i) {
                xs.insert(xs.end(), parts[i].xs.begin(), parts[i].xs.end());
                hashes.insert(hashes.end(), parts[i].hashes.begin(), parts[i].hashes.end());
            }
            auto& used = result_.proof_gpu_devices;
            for (auto const& worker : workers_)
                if (std::find(used.begin(), used.end(), worker.id) == used.end()) used.push_back(worker.id);
            return true;
        }
        ++result_.cpu_candidate_searches;
        return false;
    }

private:
    void device_failed(int id, std::exception const& e)
    {
        auto message = "Full proof search on " + device_label(id) + " failed: " + e.what();
        if (!allow_cpu_)
            throw VerifyDeviceError(message + ". Select another GPU from the devices report or use --devices cpu.");
        result_.device_warnings.push_back(message + ". Continuing with the remaining available devices.");
    }
    struct Worker {
        int id;
        std::unique_ptr<GpuSolverFilter> filter;
    };
    std::vector<Worker> workers_;
    bool allow_cpu_;
    VerifyResult& result_;
};

} // namespace pos2gpu
