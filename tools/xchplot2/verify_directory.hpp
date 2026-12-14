#pragma once

#include "plot_directory.hpp"
#include "host/Json.hpp"
#include "host/PlotFileWriterParallel.hpp"
#include "host/PlotNames.hpp"
#include "pos2_keygen.h"
#include <algorithm>
#include <array>
#include <filesystem>
#include <functional>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <map>
#include <optional>
#include <sstream>
#include <string_view>
#include <thread>
#include <vector>

namespace pos2gpu::verification {
namespace io = group_grow::file_io;
namespace fs = std::filesystem;
using Id = std::array<uint8_t, 32>;

using plot_directory::inspect;
using plot_directory::identity;

// Only an explicit incremental scan consults these hints. They never count
// as fresh proof validation, a farm health check or permission to retire a plot.
inline std::string stamp(io::Stat const& stat, size_t trials, bool full)
{
    auto const m = io::modified_time(stat), c = io::changed_time(stat);
    std::ostringstream key;
    key << "v2-" << identity(stat) << std::hex << '-' << stat.st_size << '-' << m.tv_sec << '-' << m.tv_nsec
        << '-' << c.tv_sec << '-' << c.tv_nsec << '-' << trials << (full ? "-full" : "-sample");
    return key.str();
}

struct Membership
{
    Id family{};
    uint16_t first = 0, count = 1;
};

using Location = std::pair<uint16_t, fs::path>;
using Inventory = std::map<std::pair<std::string, uint16_t>, Location>;

// Compare member ranges, never names. A larger group can replace a prefix
// and individual files, and a collection of raw members can cover a group.
struct Gap { unsigned first, count; };
inline std::vector<Gap> missing_ranges(Inventory const& seen, std::string const& family, uint16_t first, uint16_t count)
{
    std::vector<Gap> gaps;
    auto const end = unsigned(first) + count;
    unsigned cursor = first;
    // The prefix may span several duplicate raw members. The immediately
    // preceding raw member alone cannot tell us how far that prefix goes.
    auto const prefix = seen.find({family, 0});
    if (prefix != seen.end()) cursor = std::max(cursor, unsigned(prefix->second.first));
    if (cursor >= end) return gaps;
    auto next = seen.lower_bound({family, uint16_t(cursor)});
    while (cursor < end && next != seen.end() && next->first.first == family && next->first.second < end)
    {
        auto const start = unsigned(next->first.second);
        if (start > cursor) gaps.push_back({cursor, start - cursor});
        cursor = std::max(cursor, start + next->second.first);
        ++next;
    }
    if (cursor < end) gaps.push_back({cursor, end - cursor});
    return gaps;
}

// A checksum binds the saved range to this specific file stamp and check
// level. A damaged, shortened or misplaced record is simply a cache miss.
using Record = std::array<uint8_t, 68>;
inline Id checksum(std::string_view token, uint8_t const* data, size_t length)
{
    pos2_sha256_segment parts[] = {
        {reinterpret_cast<uint8_t const*>(token.data()), token.size()}, {data, length}
    };
    Id digest{};
    if (pos2_sha256_segments(parts, 2, digest.data()) != POS2_OK)
        throw std::runtime_error("Cannot calculate verification record checksum");
    return digest;
}

struct SavedCheck
{
    io::Stat file{};
    Record bytes{};
    bool read = false;
};

inline bool previous(fs::path const& path, Membership& range, SavedCheck& saved)
{
    auto& current = saved.file;
    auto& record = saved.bytes;
    if (io::inspect_link(path, &current) || !io::is_regular(current.st_mode) || current.st_nlink != 1 ||
        current.st_size < 36 || current.st_size > record.size())
        return false;
    int fd = io::open_file(path, io::read_only | io::no_follow | io::close_on_exec);
    if (fd < 0) return false;
    io::Stat opened{};
    bool const ok = !io::inspect_fd(fd, &opened) && io::same_file(opened, current) &&
        io::read_at(fd, record.data(), size_t(current.st_size), 0) == io::Count(current.st_size);
    saved.read = !io::close_file(fd) && ok;
    if (!saved.read || current.st_size != record.size()) return false;
    auto const digest = checksum(io::path_text(path.filename()), record.data(), 36);
    if (!std::equal(digest.begin(), digest.end(), record.begin() + 36)) return false;
    std::copy_n(record.begin(), 32, range.family.begin());
    range.first = uint16_t(record[32] | record[33] << 8);
    range.count = uint16_t(record[34] | record[35] << 8);
    return range.count && (!range.first || range.count == 1);
}

// Both kinds of cache file are published whole. Only the farm history
// needs a durable flush. Losing an individual hint only costs another check.
template<class Bytes>
void publish_check(fs::path const& path, Bytes const& bytes, io::Stat const* original, bool history)
{
    auto temporary = io::path_text(path) + ".partial.XXXXXX";
    int const fd = io::temp_file(temporary.data());
    if (fd < 0) throw fs::filesystem_error("create verification record", path, {errno, std::generic_category()});
    try
    {
        auto const written = io::write_at(fd, bytes.data(), bytes.size(), 0);
        if (history) io::sync_and_close(fd, path, "verification history");
        else if (io::close_file(fd)) throw fs::filesystem_error("close verification record", path, {errno, std::generic_category()});
        io::Stat current{};
        if (written != io::Count(bytes.size()) || (original && (io::inspect_link(path, &current) ||
            current.st_nlink != 1 || !io::same_file(current, *original) || current.st_size != original->st_size ||
            !io::same_time(io::changed_time(current), io::changed_time(*original)) ||
            !io::same_time(io::modified_time(current), io::modified_time(*original)))))
            throw std::runtime_error("could not safely update verification record");
        if (io::publish_temporary_file(io::native_path(temporary), path, original != nullptr))
        {
            if (history || original || errno != EEXIST)
                throw fs::filesystem_error("publish verification record", path, {errno, std::generic_category()});
            (void)io::unlink_file(temporary);
        }
    }
    catch (...) { (void)io::unlink_file(temporary); throw; }
}

inline void remember(fs::path const& path, Membership const& range, SavedCheck const& saved)
{
    Record record{};
    std::copy(range.family.begin(), range.family.end(), record.begin());
    record[32] = uint8_t(range.first); record[33] = uint8_t(range.first >> 8);
    record[34] = uint8_t(range.count); record[35] = uint8_t(range.count >> 8);
    auto const digest = checksum(io::path_text(path.filename()), record.data(), 36);
    std::copy(digest.begin(), digest.end(), record.begin() + 36);
    // Only refresh a damaged record if fresh proof checks reproduce either
    // its entire identity and range or its stamp-bound checksum.
    if (saved.read && !std::equal(record.begin(), record.begin() + 36, saved.bytes.begin()) &&
        (saved.file.st_size != record.size() || !std::equal(digest.begin(), digest.end(), saved.bytes.begin() + 36)))
        return;
    publish_check(path, record, saved.read ? &saved.file : nullptr, false);
}

// The last complete scan is independent of the sampling policy. Its paths
// are clues for the operator only. Never open a path read from this record.
inline std::string fingerprint(std::string_view scope, std::string_view text)
{
    return plot_id_hex(checksum(scope, reinterpret_cast<uint8_t const*>(text.data()), text.size()));
}

template<class Missing>
std::string_view compare_inventory(fs::path const& root, fs::path const& cache, Inventory seen, bool update, Missing missing)
{
    auto const name = "members-v1-" + fingerprint("root", io::path_text(fs::canonical(root)));
    auto const path = cache / name;
    constexpr size_t max_bytes = 256 * 1024 * 1024;
    std::string previous_digest;
    io::Stat original{};
    bool const exists = !io::inspect_link(path, &original);
    if (!exists && errno != ENOENT)
        throw fs::filesystem_error("inspect verification history", path, {errno, std::generic_category()});
    if (exists)
    {
        // A private cache is still untrusted. Bound the input before allocating.
        if (!io::is_regular(original.st_mode) || original.st_nlink != 1 ||
            original.st_size <= 65 || original.st_size > max_bytes)
            throw std::runtime_error("invalid verification history file");
        std::string text(size_t(original.st_size), '\0');
        int const fd = io::open_file(path, io::read_only | io::no_follow | io::close_on_exec);
        if (fd < 0) throw fs::filesystem_error("read verification history", path, {errno, std::generic_category()});
        io::Stat opened{};
        bool const read = !io::inspect_fd(fd, &opened) && io::same_file(opened, original) &&
            io::read_at(fd, text.data(), text.size(), 0) == io::Count(text.size());
        previous_digest = text.substr(0, 64);
        if (io::close_file(fd) || !read || text[64] != '\n' ||
            fingerprint(name, std::string_view(text).substr(65)) != previous_digest)
            throw std::runtime_error("verification history is incomplete or changed");
        std::istringstream input(std::move(text));
        input.imbue(std::locale::classic());
        input.seekg(65);
        std::string last_family;
        unsigned last_end = 0;
        while (!cancel_requested() && input.peek() != std::char_traits<char>::eof())
        {
            std::string family, previous_path;
            uint16_t first = 0, count = 0;
            if (!(input >> family >> first >> count >> std::quoted(previous_path)) || input.get() != '\n' ||
                family.size() != 64 || !count || (first && count != 1) || previous_path.empty() ||
                family < last_family || (family == last_family && first < last_end))
                throw std::runtime_error("invalid member range in verification history");
            last_family = family;
            last_end = unsigned(first) + count;
            auto const gaps = missing_ranges(seen, family, first, count);
            if (!gaps.empty())
            {
                auto prior = io::native_path(previous_path);
                missing(prior, family, gaps);
                if (!update) continue;
                // Preserve the whole unresolved range and its last known
                // path. A smaller prefix or individual raw members must
                // not erase that loss. Other drives can still add members.
                // Saved ranges are sorted and disjoint, so this range
                // cannot supply coverage for a later row.
                auto it = seen.lower_bound({family, first});
                while (it != seen.end() && it->first.first == family && it->first.second < last_end)
                    it = seen.erase(it);
                seen.emplace_hint(it, std::pair{family, first}, Location{count, std::move(prior)});
            }
        }
    }
    if (cancel_requested()) return "skipped";
    if (!update) return exists ? "compared" : "skipped";
    if (seen.empty()) return "empty";
    std::ostringstream records;
    records.imbue(std::locale::classic());
    for (auto const& [key, value] : seen)
    {
        if (cancel_requested()) return "skipped";
        records << key.first << ' ' << key.second << ' ' << value.first << ' ' << std::quoted(io::path_text(value.second)) << '\n';
        if (!records || records.tellp() > std::streamoff(max_bytes - 65)) throw std::runtime_error("verification history is too large");
    }
    auto const body = std::move(records).str();
    auto const digest = fingerprint(name, body);
    if (previous_digest == digest) return "compared";
    auto const text = digest + '\n' + body;
    publish_check(path, text, exists ? &original : nullptr, true);
    return exists ? "compared" : "recorded";
}

using IdleProbe = std::function<std::optional<bool>()>;

inline bool await_idle(IdleProbe const& probe, bool quiet)
{
    unsigned unknown = 0;
    bool announced = false;
    while (!cancel_requested())
    {
        auto const reading = probe();
        if (reading.value_or(false)) return true;
        if (reading) unknown = 0;
        else if (++unknown >= 5) return false;
        if (!quiet && !announced)
        {
            std::cerr << "[verify] Waiting for five seconds of idle hardware. Ctrl-C stops the scan.\n";
            announced = true;
        }
        for (int i = 0; i < 10 && !cancel_requested(); ++i)
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    return false;
}

inline int directory(fs::path const& root, fs::path const& cache, size_t trials, bool full,
                     VerifyDevices const& devices, bool quiet, bool verbose, bool json, IdleProbe const& idle = {})
{
    auto const initial_root = inspect(root);
    if (!io::is_directory(initial_root.st_mode))
        throw std::invalid_argument("verify --recursive needs a directory, not a file or link");
    if (!cache.empty() && !io::is_directory(inspect(cache).st_mode))
        throw std::invalid_argument("--incremental needs an existing private directory");
    size_t verified = 0, cached = 0, failed = 0, duplicates = 0, inconclusive = 0, rows = 0;
    Inventory seen;
    bool cache_writable = true, stopped_early = false;
    auto report = [&](fs::path const& path, char const* status, std::string const& detail = {},
                      std::string const& family = {}, std::vector<Gap> const& gaps = {}) {
        if (json) {
            if (rows++) std::cout << ',';
            std::cout << "{\"path\":"; write_json_text(std::cout, io::path_text(path));
            std::cout << ",\"status\":\"" << status << "\",\"detail\":";
            write_json_text(std::cout, detail);
            if (!gaps.empty()) {
                std::cout << ",\"member_zero_id\":"; write_json_text(std::cout, family);
                std::cout << (std::string_view(status) == "unconfirmed" ? ",\"unconfirmed_ranges\":[" : ",\"missing_ranges\":[");
                for (size_t i = 0; i < gaps.size(); ++i) {
                    if (i) std::cout << ',';
                    std::cout << "{\"first\":" << gaps[i].first << ",\"count\":" << gaps[i].count << '}';
                }
                std::cout << ']';
            }
            std::cout << '}';
        } else if (!quiet || !detail.empty()) {
            std::cerr << "[verify] " << status << " "; write_json_text(std::cerr, io::path_text(path));
            if (!detail.empty()) { std::cerr << " "; write_json_text(std::cerr, detail); }
            std::cerr << '\n';
        }
    };
    auto check = [&](fs::path const& path, io::Stat const& before) {
        auto const token = stamp(before, trials, full);
        bool const reusable = !cache.empty() && before.st_ino && io::changed_time(before).tv_sec;
        Membership range;
        SavedCheck saved;
        bool const hit = reusable && previous(cache / token, range, saved);
        if (!hit) {
            if (idle && !await_idle(idle, quiet)) {
                stopped_early = true;
                if (!cancel_requested()) {
                    ++inconclusive;
                    report(path, "idle-unavailable", "Cannot measure activity. Scan stopped before this file. "
                        "Retry with --devices cpu or run --no-idle-only when the machine is free.");
                }
                return false;
            }
            if (idle && stamp(inspect(path), trials, full) != token)
                throw std::runtime_error("Plot changed while waiting for idle hardware. Retry after publication.");
            if (verbose) std::cerr << "[verify] checking " << path << '\n';
            auto const result = verify_plot_file(io::path_text(path), trials, full, devices);
            for (auto const& warning : result.device_warnings) std::cerr << "[verify] WARNING: " << warning << '\n';
            if (cancel_requested()) return false;
            if (result.trials != trials || !result.proofs_found || (full && !result.full_proofs_validated)) {
                ++inconclusive; report(path, "inconclusive", "Retry with more trials.");
                return true;
            }
            range = {result.member_zero_id, result.first_member, result.member_count};
        }
        if (stamp(inspect(path), trials, full) != token)
            throw std::runtime_error("Plot changed while checking it. Retry after publication.");
        if (hit) ++cached;
        else {
            ++verified;
            if (reusable && cache_writable) {
                try { remember(cache / token, range, saved); }
                catch (std::exception const& error) {
                    std::cerr << "[verify] " << error.what() << ". Continuing without saving results.\n";
                    cache_writable = false;
                }
            }
        }
        // A family has at most one prefix plus isolated raw members.
        // Check both ways, independent of discovery order and basenames.
        auto const key = std::pair{plot_id_hex(range.family), range.first};
        auto overlap = seen.lower_bound(key);
        if (overlap == seen.end() || overlap->first.first != key.first ||
            overlap->first.second >= unsigned(range.first) + range.count) {
            overlap = seen.find({key.first, 0});
            if (overlap != seen.end() && overlap->second.first <= range.first) overlap = seen.end();
        }
        if (overlap != seen.end()) {
            ++duplicates; report(path, "duplicate", io::path_text(overlap->second.second));
        } else report(path, hit ? "cached" : "verified");
        auto [it, added] = seen.try_emplace(key, range.count, path);
        if (!added && it->second.first < range.count) it->second = {range.count, path};
        return true;
    };

    if (json) std::cout << "{\"results\":[";
    plot_directory::walk({root}, false, check, [&](fs::path const& path, char const* reason) {
        ++failed; report(path, "failed", reason);
    });
    size_t missing = 0;
    uint64_t missing_members = 0, unconfirmed_members = 0;
    std::string_view inventory = cache.empty() ? "disabled" : "skipped";
    if (!cache.empty() && !stopped_early && !cancel_requested())
    {
        try
        {
            if (!io::same_file(initial_root, inspect(root)))
                throw std::runtime_error("scan root changed during verification");
            // Duplicates still identify the members present. A failed or
            // inconclusive check might hide any member, even after a rename.
            bool const partial = failed || inconclusive;
            auto difference = [&](auto const& path, auto const& family, std::vector<Gap> const& gaps) {
                auto& total = partial ? unconfirmed_members : missing_members;
                std::string indices;
                for (auto const& gap : gaps) {
                    total += gap.count;
                    if (!indices.empty()) indices += ", ";
                    indices += std::to_string(gap.first);
                    if (gap.count > 1) indices += "-" + std::to_string(gap.first + gap.count - 1);
                }
                bool const single = gaps.size() == 1 && gaps.front().count == 1;
                if (partial) {
                    auto const label = single ? "Unconfirmed member " : "Unconfirmed members ";
                    report(path, "unconfirmed", label + indices + " of " + family +
                        ". Check the reported files and rescan before rebuilding.", family, gaps);
                } else {
                    ++missing;
                    auto const label = single ? "Missing member " : "Missing members ";
                    report(path, "missing", label + indices + " of " + family +
                        ". Check the mount and run status --inspect on the saved job before rebuilding.", family, gaps);
                }
            };
            inventory = compare_inventory(root, cache, std::move(seen), !partial && !duplicates, difference);
            if (partial && inventory == "compared") inventory = "partial";
        }
        catch (std::exception const& error)
        {
            inventory = "unavailable";
            report(cache, "history-unavailable", std::string(error.what()) +
                ". Check the private cache directory or use a new one to start a new inventory.");
        }
    }
    bool const stopped = cancel_requested();
    bool const history_error = inventory == "unavailable";
    if (json)
        std::cout << "],\"verified\":" << verified << ",\"cached\":" << cached << ",\"failed\":" << failed
                  << ",\"inconclusive\":" << inconclusive << ",\"duplicates\":" << duplicates
                  << ",\"inventory_status\":\"" << inventory << '"'
                  << ",\"missing\":" << missing << ",\"missing_members\":" << missing_members
                  << ",\"unconfirmed_members\":" << unconfirmed_members
                  << ",\"history_error\":" << (history_error ? "true" : "false")
                  << ",\"interrupted\":" << (stopped ? "true" : "false") << "}\n";
    else {
        std::cerr << "[verify] " << verified << " verified, " << cached << " cached, " << failed << " failed, "
                  << inconclusive << " inconclusive, " << duplicates << " duplicates";
        if (inventory == "compared")
            std::cerr << ", " << missing_members << (missing_members == 1 ? " missing member" : " missing members");
        if (inventory == "partial")
            std::cerr << ", " << unconfirmed_members << (unconfirmed_members == 1 ? " unconfirmed member" : " unconfirmed members");
        std::cerr << (stopped ? " (interrupted)" : "") << '\n';
        if (inventory == "recorded" && !quiet)
            std::cerr << "[verify] First inventory saved. Repeat this scan to detect missing members.\n";
        else if (inventory == "partial")
            std::cerr << "[verify] Some files could not be verified. Resolve the reported issues and scan again. The saved inventory is unchanged.\n";
        else if (inventory == "skipped" && !stopped)
            std::cerr << "[verify] Inventory comparison skipped. Resolve the reported issues and rerun to check for missing members.\n";
    }
    if (!verified && !cached && !failed && !inconclusive && !stopped)
        std::cerr << "[verify] No .gplot files found. Check the directory and mounted drives.\n";
    if (stopped) return 4;
    if (failed || duplicates || missing) return 2;
    return inconclusive || history_error || !(verified || cached) ? 4 : 0;
}
}
