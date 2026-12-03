#pragma once
#include "host/ComputePool.hpp"
#include "host/GroupDashboard.hpp"
#include <deque>
#include <set>

namespace pos2gpu
{
struct BrokerSnapshot
{
    group_grow::pool::Endpoint endpoint;
    std::string epoch;
    group_grow::pool::BrokerStatusPage summary;
    std::vector<group_grow::pool::BrokerWorkerStatus> workers;
    std::vector<group_grow::pool::BrokerOwnerStatus> owners;
    std::vector<group_grow::pool::BrokerJobStatus> jobs;
    bool truncated = false, workers_complete = false, jobs_complete = false;
};

inline std::optional<group_grow::pool::BrokerPerformance> broker_capacity(BrokerSnapshot const& sample)
{
    namespace pool = group_grow::pool;
    if (sample.summary.performance) return sample.summary.performance;
    // An older broker can report a complete roster in one atomic status page.
    if (!sample.workers_complete || sample.workers.size() > pool::max_status_page_size) return {};
    pool::BrokerPerformance listed;
    for (auto const& worker : sample.workers)
    {
        auto const offered = worker.capacity.slots;
        auto const reserved = std::min(worker.reserved.slots, offered);
        listed.offered_slots += offered; listed.reserved_slots += reserved;
        if (worker.admission == pool::WorkerAdmission::Accepting)
        { listed.ready += reserved < offered; listed.open_slots += offered - reserved; }
        else ++listed.held;
    }
    return listed;
}

struct BrokerDashboard
{
    using Frame = group_grow::DashboardFrame;
    using Performance = group_grow::pool::BrokerPerformance;
    std::deque<Performance> recent;
    std::string epoch;

    void draw(group_grow::DashboardTerminal& terminal, Frame frame, BrokerSnapshot const& sample)
    {
        namespace pool = group_grow::pool;
        auto const& status = sample.summary;
        auto const& reports = status.performance;
        if (epoch != sample.epoch) recent.clear();
        epoch = sample.epoch;
        auto const capacity = broker_capacity(sample);
        frame.state = status.running || status.granted ? "Serving work" : status.queued ? "Work queued" : status.cancelled ? "Cancelling work" :
            !status.workers ? "No workers registered" : capacity && capacity->held == status.workers ? "No workers accepting work" : "Idle";
        std::string pace = reports ? "Measuring" : "Unreported";
        std::string interval;
        if (reports)
        {
            if (!recent.empty() && (reports->uptime_ms < recent.back().uptime_ms || reports->members < recent.back().members))
                recent.clear();
            if (recent.empty() || reports->uptime_ms > recent.back().uptime_ms) recent.push_back(*reports);
            while (recent.size() > 1 && recent.back().uptime_ms - recent.front().uptime_ms > 60000) recent.pop_front();
            if (recent.size() > 1)
            {
                auto const seconds = double(recent.back().uptime_ms - recent.front().uptime_ms) / 1000;
                auto const members = recent.back().members - recent.front().members;
                if (!members) pace = "No recent deliveries";
                else
                {
                    double const per_member = seconds / double(members);
                    pace = per_member < 0.01 ? "<0.01 s/member" : group_grow::dashboard_number(per_member, 2) + " s/member";
                }
                interval = "Last " + group_grow::dashboard_number(seconds, 0) + " s observed";
            }
        }
        frame.metrics[0] = {"Generation pace", pace};
        frame.metrics[1] = {"Registered workers", std::to_string(status.workers)};
        frame.metrics[2] = {"Slots reserved", capacity ? std::to_string(capacity->reserved_slots) + " / " +
            std::to_string(capacity->offered_slots) : "Partial roster"};
        frame.panels[0].heading = "Work queue";
        auto& queue = frame.panels[0].rows;
        queue[0] = {"Running", std::to_string(status.running)};
        queue[1] = {"Assigned", std::to_string(status.granted)};
        queue[2] = {"Queued", std::to_string(status.queued)};
        std::string admission;
        if (capacity)
        {
            auto add = [&](uint64_t number, std::string_view state) {
                if (!number) return;
                if (!admission.empty()) admission += " / ";
                admission += std::to_string(number) + " " + std::string(state);
            };
            add(capacity->ready, "ready"); add(status.workers - capacity->ready - capacity->held, "booked");
            add(capacity->held, "held");
        }
        queue[3] = {"Worker admission", !capacity ? "Unreported" : admission.empty() ? "No workers" : admission};
        frame.panels[1].heading = "Validated deliveries";
        auto& deliveries = frame.panels[1].rows;
        deliveries[0] = {"Generation members", reports ? std::to_string(reports->members) : "Unreported"};
        deliveries[1] = {"Codec chunks", reports ? std::to_string(reports->chunks) : "Unreported"};
        deliveries[2] = {"Result payload", reports ? group_grow::dashboard_bytes(reports->output_bytes) : "Unreported"};
        deliveries[3] = {"Totals since", reports ? "Broker start" : "Unreported"};
        frame.add(Frame::overview, "Generation pace", !reports ? "This broker does not report owner-validated deliveries." :
            interval.empty() ? "Waiting for a second broker reading." : interval + ". Pace uses generation members validated by their owners.");
        if (capacity) frame.add(Frame::overview, "Open slots", std::to_string(capacity->open_slots) +
            " unreserved slots on accepting workers. Task requirements still apply.");
        frame.add(Frame::overview, "Broker", pool::endpoint_text(sample.endpoint) + "   " + status.host);
        std::set<std::string> listed;
        for (auto const& worker : sample.workers)
        {
            if (!listed.insert(worker.identity).second) continue;
            auto const address = pool::endpoint_text(worker.endpoint);
            std::string detail = worker.admission == pool::WorkerAdmission::Accepting ?
                (worker.reserved.slots < worker.capacity.slots ? "Ready" : "Slots occupied") : pool::admission_name(worker.admission);
            detail += "   " + std::to_string(worker.reserved.slots) + "/" + std::to_string(worker.capacity.slots) +
                " slots reserved   " + address + "   " + worker.identity.substr(0, 12);
            if (!worker.gpu_recovery.empty()) detail += "   GPU recovering: " + worker.gpu_recovery;
            frame.add(Frame::workers, worker.hardware.host.empty() ? address : worker.hardware.host, std::move(detail));
        }
        if (!sample.workers_complete) frame.add(Frame::workers, "Partial worker list", "The roster changed or exceeded --limit. Increase --limit to inspect more rows.");
        else if (!status.workers) frame.add(Frame::workers, "No workers registered", "Run xchplot2 compute join --tui on the machine you want to lend.");
        std::set<uint64_t> tasks;
        for (auto const& job : sample.jobs)
        {
            if (job.state == pool::JobState::Finished || job.state == pool::JobState::Expired || !tasks.insert(job.id).second) continue;
            std::string label = "Task " + std::to_string(job.id) + "   " + pool::job_state_name(job.state);
            std::string detail;
            if (job.waiting != pool::WaitReason::None)
            {
                std::string reason = pool::wait_reason_name(job.waiting);
                std::replace(reason.begin(), reason.end(), '_', ' ');
                detail = "Waiting: " + reason + "   ";
            }
            if (!job.worker_identity.empty()) detail += "Worker " + job.worker_identity.substr(0, 12) + "   ";
            detail += job.kind == pool::Kind::Pack ? "Codec" : "Generate k" + std::to_string(job.k) + "   " +
                std::to_string(job.work_units) + (job.work_units == 1 ? " member" : " members");
            detail += "   Owner " + job.owner_id;
            frame.add(Frame::stages, std::move(label), std::move(detail));
        }
        if (!sample.jobs_complete) frame.add(Frame::stages, "Partial task list", "The task table changed or exceeded --limit. The queue totals cover the whole broker.");
        else if (tasks.empty() && (status.queued || status.granted || status.running || status.cancelled))
            frame.add(Frame::stages, "Task list changed", "The tasks listed in the queue summary have since left the active table.");
        else if (tasks.empty()) frame.add(Frame::stages, "No active tasks", "This broker has no listed pending or executing tasks.");
        terminal.observe(std::move(frame));
    }
};
} // namespace pos2gpu
