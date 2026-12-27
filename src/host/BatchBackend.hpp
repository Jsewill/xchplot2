// Interface between the shared batch scheduler and the selected plotting backend.
#pragma once
#include "host/BatchPendingPlots.hpp"
#include "gpu/DeviceIds.hpp"

#include <atomic>
#include <chrono>
#include <future>
#include <stdexcept>
#include <thread>
#include <utility>

namespace pos2gpu {

struct GpuHostReservations;
struct BatchGpuSelection;
struct BatchProgress;
struct GpuDrainTrial;
namespace cpu { struct BatchTeam; }
namespace replay { struct Plan; }

class BatchAdmissionError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

class BatchGpuUnavailable : public BatchAdmissionError {
public:
    using BatchAdmissionError::BatchAdmissionError;
};

// A name that arrived after the initial resume scan needs its own barrier.
bool skip_batch_output(BatchEntry const& entry, size_t index, BatchOptions const& opts, BatchResult& result,
    BatchProgress& live, std::chrono::steady_clock::time_point start, std::string const& prefix,
    int slot = 0, char const* worker_prefix = nullptr);

uint64_t gpu_worker_budget(BatchOptions const& opts, uint64_t cpu_bytes = 0);
std::vector<int> admit_batch_devices(BatchOptions const& opts, int k, int strength,
    std::string* gate_note, std::vector<std::string>* rejected,
    GpuHostReservations& gpus, cpu::BatchTeam& cpus, size_t jobs,
    BatchGpuSelection& selection, bool probe_single_gpu = false);

// A lone GPU normally keeps the caller's queue warm. After a loss, changing
// the device ID leaves the old queue's thread-local error log in place.
// Give its replacement the same isolation as a member of a full team.
template<class Run>
BatchResult run_single_batch_worker(int device, BatchResult const& prior, Run run)
{
    if (is_cpu_device(device) || prior.lost_gpu_devices.empty()) return run();
    std::packaged_task<BatchResult()> task(std::move(run));
    auto result = task.get_future();
    std::thread worker(std::move(task));
    worker.join();
    return result.get();
}

// One worker in a queue of equal-shaped plots. Keep its cursor, reporting
// and clock across GPU layout changes, including a switch to replay.
struct BatchSlice {
    PendingPlots entries;
    BatchOptions const& opts;
    int device_id, worker_id;
    BatchProgress& live;
    std::atomic<size_t>* shared_idx;
    std::chrono::steady_clock::time_point t_start;

    std::string const log_prefix, progress_prefix;

    BatchSlice(PendingPlots rows, BatchOptions const& options, int device, int slot, BatchProgress& progress,
               std::atomic<size_t>* cursor, std::chrono::steady_clock::time_point epoch);
    void stop_claiming() const;
    bool skip_existing(size_t i, BatchResult& result) const;
    BatchResult run(std::exception_ptr& refusal);
    BatchResult run_synchronous(replay::Plan replaying, GpuDrainTrial& trial);
    BatchResult run_once(GpuDrainTrial& trial);
};

bool batch_device_lost(std::exception const& error);
BatchResult run_batch_sharded(PendingPlots entries, BatchOptions const& opts, std::vector<int> const& device_ids,
    std::chrono::steady_clock::time_point t_start, size_t total, BatchResult const& prior, size_t& claimed);

} // namespace pos2gpu
