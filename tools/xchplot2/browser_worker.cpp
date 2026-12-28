// One foreground browser, one short-lived worker identity. All control
// channels and the packed delivery to the plotting host use native compute.
#include "browser_worker.hpp"
#include "host/BrowserFragments.hpp"
#include "host/ComputeIdentity.hpp"
#include "host/ComputeWorker.hpp"
#include "host/CpuPlotMemory.hpp"

#include <chrono>
#include <iostream>
#include <thread>

namespace {
using namespace group_grow;
using Clock = std::chrono::steady_clock;
using namespace std::chrono_literals;

void receive(BrowserCallbacks const& app, uint8_t k, uint8_t strength,
    std::array<uint8_t, 32> const& id, WorkerCancellation const& cancel, WorkerFragmentSink const& sink)
{
    using namespace pos2gpu::browser;
    if (!app.begin(app.context, k, strength, id.data()))
        throw pool::TransientTransport("The browser is no longer lending.");
    struct Task {
        BrowserCallbacks const& app;
        bool complete = false;
        ~Task() { app.finish(app.context, complete); }
    } task{app};
    Decoder decoder;
    auto frame = std::make_unique_for_overwrite<uint32_t[]>(frame_words);
    while (!decoder.complete()) {
        cancel.check();
        auto const size = app.read(app.context, reinterpret_cast<uint8_t*>(frame.get()), frame_words * sizeof(uint32_t));
        if (!size) continue;
        if (size == SIZE_MAX) throw pool::TransientTransport("The browser stopped sending this member.");
        if (size % sizeof(uint32_t) || size > frame_words * sizeof(uint32_t))
            throw std::invalid_argument("Invalid browser frame length.");
        auto const rows = decoder.read({frame.get(), size / sizeof(uint32_t)},
            pos2gpu::cpu::member_bound(k), uint64_t{1} << (2 * k));
        sink(decoder.total(), rows);
    }
    task.complete = true;
}

void lend(BrowserCallbacks const& app, char const* directory, char const* address, char const* expected, bool full_size)
{
    pool::ComputeDefaults defaults;
    defaults.discovery = false;
    defaults.join_policy = pool::PairingPolicy::Approve;
    defaults.broker = address;
    auto broker = pool::parse_endpoint(address);
    auto channel = pool::Channel::connect_pairing(broker, expected, Clock::now() + 5s);
    pool::Enrollment enrollment{broker, "Browser", "worker", Clock::now() + 5min};
    enrollment.cancelled = [&] { return !app.active(app.context); };
    enrollment.pending = [&](auto const& request, auto const& code, bool, uint64_t) {
        app.pending(app.context, request.pool_id.c_str(), request.reference.c_str(),
            request.policy == pool::PairingPolicy::Code ? code.c_str() : "");
    };
    auto member = enrollment.join(std::move(channel), std::filesystem::path(reinterpret_cast<char8_t const*>(directory)), defaults);
    if (!app.active(app.context)) return;
    broker.server_name = member.server_name;
    auto local = pool::local_address(broker, Clock::now() + 3s);
    if (local.empty()) throw std::runtime_error("No route to the broker. Check the computer's LAN connection.");
    WorkerConfig config;
    config.broker = broker;
    config.listen = {local, 0, member.server_name};
    config.server_name = member.server_name;
    config.tls = member.tls;
    config.tls.timeout_ms = 5000;
    config.host_label = "browser-" + member.node_id.substr(0, 8);
    config.max_batch_members = config.max_brokers = config.broker_refresh_parallelism = 1;
    config.max_task_bytes = 4ULL << 20;
    config.capacity = {1, 1, 512ULL << 20, 0};
    // Keep the real CPU generation grant in broker accounting, even though
    // the receiver only needs the compact member, decoder and codec windows.
    if (full_size) config.capacity.host_bytes = worker_cpu_plan(config, 28, 2).minimum_bytes;
    else config.max_k = 22;
    config.fragment_producer = [&](auto k, auto strength, auto const& id, auto const& cancel, auto const& sink) {
        receive(app, k, strength, id, cancel, sink);
    };
    auto const small_task = minimum_cpu_task_bytes(18, 2, config.max_task_bytes);
    auto const full_task = minimum_cpu_task_bytes(28, 2, config.max_task_bytes);
    WorkerService worker(std::move(config));
    // Bind the tab to this registration before the broker can offer it work.
    app.progress(app.context, worker.status().instance.c_str(), false, 0, 0, "");
    worker.start();
    auto contact = Clock::now();
    while (app.active(app.context)) {
        auto const status = worker.status();
        if (status.healthy_brokers) contact = Clock::now();
        else if (Clock::now() - contact > 30s) {
            app.error(app.context, "Lost the broker. A fill closes its broker when it finishes. If the job is still running, check its current address and reconnect.");
            return;
        }
        auto const p = status.progress.value_or(WorkerProgress{});
        char const* waiting = "";
        if (status.hold == WorkerHold::Operator)
            waiting = "The pool operator paused this worker. Ask them to resume it.";
        else if (status.hold == WorkerHold::Farming)
            waiting = "Farming has priority on the computer. Lending will resume automatically.";
        else if (status.capacity.host_bytes < small_task)
            waiting = "The computer needs more free RAM. Leave this tab open to resume automatically.";
        else if (status.hold == WorkerHold::Resources)
            waiting = "Waiting for a CPU thread on the computer. Lending will resume automatically.";
        else if (status.admission != pool::WorkerAdmission::Accepting)
            waiting = "The computer is busy. Leave this tab open to resume automatically.";
        else if (full_size && status.capacity.host_bytes < full_task)
            waiting = "The computer needs more free RAM for k28. Smaller jobs may still fit.";
        app.progress(app.context, status.instance.c_str(), status.healthy_brokers != 0,
            p.sent_cpu_members, p.incomplete_members, waiting);
        std::this_thread::sleep_for(500ms);
    }
}
} // namespace

void run_browser_worker(BrowserCallbacks const& app, char const* directory, char const* broker,
    char const* expected_pool, bool full_size)
try {
    lend(app, directory, broker, expected_pool, full_size);
} catch (group_grow::pool::PairingDeclined const&) {
    app.error(app.context, "The pool owner declined this request. Check the pool ID together before you try again.");
} catch (std::exception const& e) {
    // Leave native diagnostics on the computer. The phone needs an
    // actionable message, without any paths or broker-supplied details.
    if (app.active(app.context)) {
        std::cerr << "[phone] Browser worker stopped. " << e.what() << '\n';
        app.error(app.context, "The browser worker disconnected. Check that the broker is reachable and accepts pairing. See the computer’s terminal for details.");
    }
} catch (...) {
    app.error(app.context, "The browser worker stopped unexpectedly. Start lending again to reconnect.");
}
