// A rolling allowance belongs to one saved fill on this controller.
// Keep it out of the replicated farming revisions and off the scratch disks.
#pragma once
#include "host/GroupFarmState.hpp"
#include "host/GroupFarmMetadata.hpp"
#include "host/GroupScratchBudget.hpp"
#include <optional>

namespace group_grow
{
namespace scratch_history
{
using Budget = ScratchWriteBudget;
using group_tools::require;
namespace fs = std::filesystem;

struct Record
{
    std::optional<uint64_t> limit;
    Budget::History history;
};

inline Record read(fs::path const& path, std::string const& key)
{
    if (!farm_metadata_detail::present(path, file_io::FileUse::ordinary)) return {};
    auto const record = farm_metadata_detail::read_location_record(path, 128 * 1024);
    require(record.size() >= 65 && record[64] == '\n' && record.substr(0, 64) == stream_state::digest(record.substr(65)) &&
        record.find('\0') == record.npos, "daily scratch usage record is damaged");
    std::istringstream rows(record.substr(65));
    rows.imbue(std::locale::classic());
    Record result;
    std::string header, amount;
    std::getline(rows, header);
    if (header == "xchplot2-scratch-2 " + key)
    {
        std::getline(rows, amount);
        result.limit = group_tools::number(amount.c_str());
    }
    else require(header == "xchplot2-scratch-1 " + key, "daily scratch usage record is damaged or belongs to another job");
    while (!(rows >> std::ws).eof())
    {
        std::string minute, bytes;
        require(result.history.size() < 1441 && (rows >> minute >> bytes), "invalid daily scratch usage record");
        auto const at = group_tools::number(minute.c_str());
        require(at <= uint64_t(INT64_MAX), "invalid daily scratch write timestamp");
        result.history.emplace_back(Budget::Minute(std::chrono::minutes(at)), group_tools::number(bytes.c_str()));
    }
    return result;
}

struct Writer
{
    farm::inventory_detail::RootHandle directory;
    stream_state::WorkLock lock;
    explicit Writer(fs::path const& path) : directory(path), lock(path) {}
    void save(std::string const& header, Budget::History const& history, Budget::Minute minute, uint64_t advance) const
    {
        std::ostringstream out;
        out.imbue(std::locale::classic());
        out << header;
        for (auto [at, bytes] : history)
        {
            if (at == minute) { bytes += advance; advance = 0; }
            out << at.time_since_epoch().count() << ' ' << bytes << '\n';
        }
        if (advance) out << minute.time_since_epoch().count() << ' ' << advance << '\n';
        require(out.good(), "cannot encode daily scratch usage");
        auto const body = out.str();
        farm_metadata_detail::same_directory(directory);
        stream_state::atomic_save(directory.path / "daily", stream_state::digest(body) + '\n' + body);
    }
};

inline void attach(std::shared_ptr<Budget>& budget, std::string const& job, bool preview)
{
    if (budget && (!budget->daily() || budget->bound(job))) return;
    try
    {
        require(!job.empty(), "missing saved job identity");
        auto const key = stream_state::digest(job);
        auto const relative = fs::path("scratch-writes") / key;
        if (!budget)
        {
            // An unrestricted job has no private scratch state to create or lock.
            auto const base = farm_metadata_detail::account_state_base();
            if (base.empty() || !farm_metadata_detail::present(base / relative / "daily", file_io::FileUse::ordinary)) return;
        }
        auto const path = farm_metadata_detail::account_state_directory(relative, budget && !preview);
        if (path.empty()) return;
        auto writer = preview ? nullptr : std::make_shared<Writer>(path);
        auto const saved = read(path / "daily", key);
        if (!budget)
        {
            require(saved.limit.has_value(), "the earlier record has no daily limit. Supply --scratch-write-limit SIZE/day once");
            budget = std::make_shared<Budget>(*saved.limit, true);
        }
        Budget::Checkpoint checkpoint;
        if (writer)
        {
            auto const header = "xchplot2-scratch-2 " + key + '\n' + std::to_string(budget->limit) + '\n';
            checkpoint = [writer, header](auto const& history, auto minute, auto advance) {
                writer->save(header, history, minute, advance);
            };
        }
        budget->bind(job, saved.history, checkpoint);
        // Only publish the new policy after validating every charge, even
        // when no credit is currently available to make the first write.
        if (checkpoint && saved.limit != budget->limit) checkpoint(saved.history, {}, 0);
    }
    catch (std::exception const& e)
    {
        throw ScratchWriteLimit("Cannot open daily scratch history for this job. " + std::string(e.what()) +
            ". Check the original plotting account and saved state, or use --scratch-write-limit 0 to avoid external writes.");
    }
}
} // namespace scratch_history
} // namespace group_grow
