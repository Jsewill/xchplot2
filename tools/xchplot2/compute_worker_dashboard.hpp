#pragma once
#include "compute_output.hpp"
#include "host/ComputeIdentity.hpp"
#include "host/ComputeWorker.hpp"
#include "host/GroupDashboard.hpp"

namespace pos2gpu
{
struct WorkerDashboard
{
    using Frame = group_grow::DashboardFrame;
    explicit WorkerDashboard(group_grow::DashboardAppearanceOptions const& appearance, bool observer = false,
        group_grow::DashboardStart start = group_grow::DashboardStart::open) :
        terminal(false, group_grow::DashboardTerminal::PoolPicker::Dashboard, group_grow::resolve_dashboard_appearance(appearance), start),
        observing(observer) {}
    group_grow::DashboardTerminal terminal;
    bool observing;
    std::deque<Frame::Row> activity;
    std::string registration, route, gpu_recovery;
    std::chrono::steady_clock::time_point started = std::chrono::steady_clock::now();

    static std::string count(uint64_t value, char const* unit)
    {
        return std::to_string(value) + " " + unit + (value == 1 ? "" : "s");
    }
    static std::string work(uint64_t members, uint64_t chunks)
    {
        if (!chunks) return count(members, "member");
        if (!members) return count(chunks, "codec chunk");
        return count(members, "member") + ", " + count(chunks, "codec chunk");
    }
    void event(std::string label, std::string detail)
    {
        if (activity.size() == 32) activity.pop_back();
        auto const elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
        activity.push_front({std::move(label), std::move(detail) + "   " + group_grow::dashboard_number(elapsed, 0) +
            (observing ? " s since opening observer" : " s since start")});
    }
    void deliveries(group_grow::WorkerProgress const& previous, group_grow::WorkerProgress const& current)
    {
        auto const accepted = current.accepted_members - previous.accepted_members, chunks = current.accepted_chunks - previous.accepted_chunks;
        if (accepted || chunks) event("Accepted " + work(accepted, chunks), "Authenticated plotting work");
        auto const cpu = current.sent_cpu_members - previous.sent_cpu_members, gpu = current.sent_gpu_members - previous.sent_gpu_members;
        auto const sent_chunks = current.sent_chunks - previous.sent_chunks;
        if (cpu || gpu || sent_chunks)
        {
            auto detail = group_grow::dashboard_bytes(current.sent_bytes - previous.sent_bytes) + " payload";
            if (cpu) detail += "   CPU " + count(cpu, "member");
            if (gpu) detail += "   GPU " + count(gpu, "member");
            event("Sent " + work(cpu + gpu, sent_chunks), std::move(detail));
        }
        auto const incomplete = current.incomplete_members - previous.incomplete_members;
        auto const incomplete_chunks = current.incomplete_chunks - previous.incomplete_chunks;
        if (incomplete || incomplete_chunks)
        {
            bool const withdrawn = current.failed_tasks == previous.failed_tasks;
            event((withdrawn ? "Withdrawn " : "Incomplete ") + work(incomplete, incomplete_chunks),
                withdrawn ? "The plotting host withdrew this work" : "Accepted work ended before the full result was sent");
        }
    }
    void unavailable(std::string state, std::string message, std::string detail)
    {
        Frame frame; frame.role = Frame::Role::worker; frame.title = "Worker"; frame.state = std::move(state); frame.summary = route;
        frame.add(Frame::overview, message, detail); frame.add(Frame::stages, std::move(message), std::move(detail));
        terminal.observe(std::move(frame));
    }
    void draw(group_grow::pool::PoolIdentity const* member, group_grow::WorkerStatus const& status, bool lost,
              std::optional<group_grow::WorkerProgress> const& previous)
    {
        auto const brokers = count(status.healthy_brokers, "broker");
        std::string const connection = status.healthy_brokers ? "Registered" : status.registration_conflict ? "Registration conflict" :
            lost ? "Reconnecting" : "Waiting for broker";
        auto const connection_event = connection + "   " + brokers;
        if (registration != connection_event)
        {
            event(connection, status.registration_conflict && !status.healthy_brokers ? pos2gpu::compute_registration_conflict_help :
                status.healthy_brokers ? "Authenticated with " + brokers : lost ? "Broker connection closed" : "Awaiting authenticated registration");
            registration = connection_event;
        }
        auto const current = status.progress.value_or(group_grow::WorkerProgress{});
        if (status.progress && previous) deliveries(*previous, current);
        if (gpu_recovery != status.gpu_recovery)
        {
            gpu_recovery = status.gpu_recovery;
            if (gpu_recovery.empty()) event("GPU available", "GPU generation recovered");
            else event("GPU recovering", gpu_recovery);
        }
        if (!terminal.active()) return;
        Frame frame;
        frame.role = Frame::Role::worker;
        auto const& host = status.hardware.host;
        frame.title = host.empty() ? "Worker" : "Worker  " + host;
        frame.summary = member ? "Pool " + member->pool_id.substr(0, 12) : "Direct TLS";
        if (observing) frame.summary += "   Totals since worker start";
        auto const active_members = current.active_members(), active_chunks = current.active_chunks();
        bool const working = active_members || active_chunks || status.accepted_tasks;
        frame.state = working ? "Working" : !status.healthy_brokers ? connection :
            status.admission == group_grow::pool::WorkerAdmission::Accepting ? "Ready for work" :
            status.admission == group_grow::pool::WorkerAdmission::Draining ? "Draining" :
            status.admission == group_grow::pool::WorkerAdmission::Drained ? "Drained" : "Paused";
        frame.metrics[0] = {"In flight", active_members || active_chunks ? work(active_members, active_chunks) :
            status.accepted_tasks ? count(status.accepted_tasks, "task") : "None"};
        frame.metrics[1] = {"Results sent", status.progress ? work(current.sent_cpu_members + current.sent_gpu_members, current.sent_chunks) : "Unreported"};
        frame.metrics[2] = {"Payload sent", status.progress ? group_grow::dashboard_bytes(current.sent_bytes) : "Unreported"};
        auto& pool_panel = frame.panels[0];
        pool_panel.heading = "Connection";
        pool_panel.rows[0] = {connection, brokers};
        pool_panel.rows[1] = {"Pool", member ? member->pool_id.substr(0, 12) : "Direct TLS"};
        pool_panel.rows[2] = {observing ? "Worker endpoint" : "Route", route};
        std::string admission = group_grow::pool::admission_name(status.admission);
        std::string next;
        switch (status.hold)
        {
        case group_grow::WorkerHold::Farming:
            admission = "Waiting for local farm";
            next = "Farming has priority. The worker checks again automatically.";
            break;
        case group_grow::WorkerHold::Idle:
            admission = "Waiting for idle hardware";
            next = "This worker accepts new tasks when the machine is idle.";
            break;
        case group_grow::WorkerHold::Resources:
            admission = "Waiting for resources";
            next = "The worker checks available resources again automatically.";
            break;
        case group_grow::WorkerHold::Operator:
            admission += " by operator";
            next = "To accept work again, run xchplot2 compute resume on the worker.";
            break;
        case group_grow::WorkerHold::Leaving: admission = "Leaving pool"; break;
        case group_grow::WorkerHold::Unknown: break;
        }
        pool_panel.rows[3] = {"New work", admission};
        if (!status.healthy_brokers)
            frame.add(Frame::overview, connection, status.registration_conflict ? pos2gpu::compute_registration_conflict_help :
                "Check that the broker is running and reachable from this worker.", Frame::Section::waiting);
        else if (!next.empty())
        {
            if (!working && status.admission == group_grow::pool::WorkerAdmission::Paused &&
                status.hold != group_grow::WorkerHold::Operator) frame.state = admission;
            frame.add(Frame::overview, "New work on hold", std::move(next), Frame::Section::waiting);
        }
        else if (!working && status.admission == group_grow::pool::WorkerAdmission::Accepting)
            frame.add(Frame::overview, "Between tasks", "The broker can assign compatible tasks. No action needed here.");
        auto& resources = frame.panels[1];
        resources.heading = "Worker resources";
        resources.rows[0] = {"Slots in use", std::to_string(status.active.slots) + " / " + std::to_string(status.capacity.slots)};
        resources.rows[1] = {"CPU offer", count(status.capacity.cpu_threads, "thread")};
        resources.rows[2] = {"Host RAM offer", group_grow::dashboard_bytes(status.capacity.host_bytes)};
        resources.rows[3] = {"GPU offer", status.capacity.gpu_bytes ? group_grow::dashboard_bytes(status.capacity.gpu_bytes) + " VRAM" : "None"};
        auto const& gpu = status.local_gpu.empty() ? status.hardware.gpu_identity : status.local_gpu;
        if (!gpu.empty()) resources.rows[3].detail = gpu + "   " + resources.rows[3].detail;
        frame.add(Frame::stages, "In flight", frame.metrics[0].detail);
        frame.add(Frame::stages, observing ? "Worker accepted" : "Accepted this session",
            status.progress ? work(current.accepted_members, current.accepted_chunks) : "Unreported");
        frame.add(Frame::stages, "Results sent", frame.metrics[1].detail);
        frame.add(Frame::stages, observing ? "Worker payload" : "Session payload", frame.metrics[2].detail);
        frame.activity_start = frame.rows[Frame::stages].size();
        for (auto const& row : activity)
        {
            frame.add(Frame::overview, row.value, row.detail);
            frame.add(Frame::stages, row.value, row.detail);
        }
        if (observing) terminal.observe(std::move(frame));
        else terminal.draw(frame);
    }
};
} // namespace pos2gpu
