// A hired worker offers one verified member to a live controller. The buyer
// terminal owns the order, payment and temporary file throughout the handoff.
#pragma once
#include "host/GroupCodec.hpp"
#include "host/GroupFarmMetadata.hpp"
#include "pos/ProofParams.hpp"
#include <array>
#include <chrono>
#include <memory>
#include <thread>

namespace group_grow::market
{
// Raw proof files and plot groups divide the same ordered ranges at different
// boundaries. Convert one raw tile at a time, reusing the ordinary encoder.
// Flush short windows so storage waits never hold the codec permit.
class Contributions
{
    static constexpr unsigned bits = PlotGroupFile::PROOFS_PER_CHUNK_BITS;
    static constexpr size_t chunks = 1ull << (PlotFile::CHUNK_SPAN_RANGE_BITS - bits);
    static constexpr size_t window = 128;
    static_assert(chunks % window == 0);
    uint8_t k_;
    uint64_t next_ = 0;
    std::shared_ptr<CodecScheduler> cpu_;
    ChunkCodec codec_;
public:
    static constexpr uint64_t workspace = 512 * 1024;
    Contributions(uint8_t k, std::shared_ptr<CodecScheduler> cpu)
        : k_(k), cpu_(std::move(cpu)), codec_(k, workspace, cpu_) {}

    template<class Write>
    void append(std::span<uint64_t const> fragments, Write const& write)
    {
        for (size_t part = 0; part < chunks; part += window)
        {
            std::array<size_t, window> sizes;
            codec_.clear_output();
            {
                CodecScheduler::Lease compute(cpu_.get());
                for (size_t i = 0; i < window; ++i)
                {
                    auto const ordinal = next_ + i;
                    auto const limit = (ordinal + 1) << (k_ + bits);
                    auto const end = std::lower_bound(fragments.begin(), fragments.end(), limit);
                    auto const n = size_t(end - fragments.begin());
                    auto const region = fragments.first(n);
                    sizes[i] = codec_.append_encode(ordinal, {}, 0, {&region, 1});
                    fragments = fragments.subspan(n);
                }
            }
            auto bytes = codec_.output();
            std::array<std::span<uint8_t const>, window> packets;
            for (size_t i = 0; i < window; ++i)
            {
                group_tools::require(sizes[i] <= bytes.size(), "Invalid hired worker chunk size");
                packets[i] = bytes.first(sizes[i]);
                bytes = bytes.subspan(sizes[i]);
            }
            group_tools::require(bytes.empty(), "Unexpected trailing contribution data");
            write(next_, packets);
            next_ += window;
        }
        group_tools::require(fragments.empty(), "Incomplete hired worker range");
    }
    bool complete() const { return next_ == PlotGroupFile::getChunkCountForK(k_); }
};

struct Controller;
struct Request;
extern "C" Controller* xchplot2_market_open(char const*);
extern "C" void xchplot2_market_close(Controller*);
extern "C" bool xchplot2_market_waiting(Controller const*, uint8_t const*, uint8_t, uint8_t, uint8_t, uint16_t, uint16_t);
extern "C" Request* xchplot2_market_claim(Controller const*, uint8_t const*, uint8_t, uint8_t, uint8_t, uint16_t, uint8_t*);
extern "C" int32_t xchplot2_market_poll(Request*, char*, size_t, uint64_t*);
extern "C" bool xchplot2_market_release(Request*, bool);

struct Cancel
{
    void operator()(Request* request) const { xchplot2_market_release(request, false); }
};
struct Claim
{
    std::unique_ptr<Request, Cancel> request;
    std::array<uint8_t, 6> order{};
    std::chrono::steady_clock::time_point started;
    std::shared_ptr<uint64_t const> activity;
    explicit operator bool() const { return bool(request); }
    void reset() { activity.reset(); request.reset(); }
    bool accept() { activity.reset(); return xchplot2_market_release(request.release(), true); }
};

class Workers
{
    std::unique_ptr<Controller, decltype(&xchplot2_market_close)> live_{nullptr, xchplot2_market_close};
public:
    void open(std::string const& job)
    {
#ifdef _WIN32
        auto const pid = ::GetCurrentProcessId();
#else
        auto const pid = ::getpid();
#endif
        try
        {
            auto const root = farm_metadata_detail::account_state_directory(
                std::filesystem::path("market") / ("fill-" + job + "-" + std::to_string(pid)), true);
            live_.reset(xchplot2_market_open(file_io::path_text(root).c_str()));
        }
        catch (std::runtime_error const&)
        {
            // A read-only account can still run an ordinary fill. The buyer
            // checks this registration before offering to take a deposit.
        }
    }
    bool active() const { return bool(live_); }
    bool waiting(PlotGroupParams const& params, uint16_t first, uint16_t count) const
    {
        return live_ && xchplot2_market_waiting(live_.get(), params.get_plot_group_id().span().data(),
            uint8_t(params.get_k()), uint8_t(params.get_strength()), uint8_t(params.get_meta_group()), first, count);
    }
    Claim claim(PlotGroupParams const& params, uint16_t index) const
    {
        if (!live_) return {};
        Claim result;
        result.request.reset(xchplot2_market_claim(live_.get(), params.get_plot_group_id().span().data(),
            uint8_t(params.get_k()), uint8_t(params.get_strength()), uint8_t(params.get_meta_group()), index,
            result.order.data()));
        if (result) result.started = std::chrono::steady_clock::now();
        return result;
    }
};

// No compute, writer or disk permit is held while the buyer checks proofs.
template<class Check>
std::filesystem::path receive(Claim const& claim, std::chrono::steady_clock::time_point deadline, Check check)
{
    std::array<char, 32768> path;
    uint64_t bytes = 0;
    for (;;)
    {
        check();
        if (std::chrono::steady_clock::now() >= deadline)
            throw std::runtime_error("Hired worker timed out");
        auto const state = xchplot2_market_poll(claim.request.get(), path.data(), path.size(), &bytes);
        if (state < 0) throw std::runtime_error("Hired worker disconnected");
        if (state > 0)
        {
            auto file = file_io::native_path(path.data());
            if (std::filesystem::file_size(file) != bytes) throw std::runtime_error("Hired member changed size");
            return file;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
}
}
