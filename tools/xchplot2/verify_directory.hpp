#pragma once

#include "plot_directory.hpp"
#include "gpu/DeviceIds.hpp"
#include "host/Json.hpp"
#include "host/PlotFileWriterParallel.hpp"
#include "host/PlotNames.hpp"
#include "pos2_keygen.h"
#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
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
#include <utility>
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
    key << "v3-" << identity(stat) << std::hex << '-' << stat.st_size << '-' << m.tv_sec << '-' << m.tv_nsec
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
    // A new prefix can cover individual members in the saved inventory.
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

// A failed hint is a cache miss. A failed history read must preserve the
// last complete inventory and explain why it couldn't be compared.
inline int read_record(int fd, void* data, size_t size)
{
    size_t offset = 0;
    while (offset < size) {
        auto const count = io::read_at(fd, static_cast<char*>(data) + offset, size - offset, offset);
        if (count < 0 && errno == EINTR) continue;
        if (count <= 0) return count ? errno : EIO;
        offset += size_t(count);
    }
    return 0;
}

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
        !read_record(fd, record.data(), size_t(current.st_size));
    saved.read = !io::close_file(fd) && ok;
    if (!saved.read || current.st_size != record.size()) return false;
    auto const digest = checksum(io::path_text(path.filename()), record.data(), 36);
    if (!std::equal(digest.begin(), digest.end(), record.begin() + 36)) return false;
    std::copy_n(record.begin(), 32, range.family.begin());
    range.first = uint16_t(record[32] | record[33] << 8);
    range.count = uint16_t(record[34] | record[35] << 8);
    return range.count && (!range.first || range.count == 1);
}

// Older grouped checks could succeed with chains from just one member.
// A legacy single-member result already met the current coverage rule.
inline bool previous_sample(fs::path const& cache, std::string const& token, Membership& range, SavedCheck& saved)
{
    if (previous(cache / token, range, saved)) return true;
    if (saved.read) return false;
    SavedCheck legacy;
    return previous(cache / ("v2-" + token.substr(3)), range, legacy) && range.count == 1;
}

inline bool same_record(io::Stat const& current, io::Stat const& original)
{
    return current.st_nlink == 1 && io::same_file(current, original) && current.st_size == original.st_size &&
        io::same_time(io::changed_time(current), io::changed_time(original)) &&
        io::same_time(io::modified_time(current), io::modified_time(original));
}

// Both kinds of cache file are published whole. Only the farm history
// needs a durable flush. Losing an individual hint only costs another check.
template<class Bytes>
void publish_check(fs::path const& path, Bytes const& bytes, io::Stat const* original, bool history)
{
    auto temporary = io::path_text(path) + ".partial.XXXXXX";
    int fd = io::temp_file(temporary.data());
    if (fd < 0) throw fs::filesystem_error("create verification record", path, {errno, std::generic_category()});
    try
    {
        size_t offset = 0;
        while (offset < bytes.size()) {
            auto const count = io::write_at(fd, bytes.data() + offset, bytes.size() - offset, offset);
            if (count < 0 && errno == EINTR) continue;
            if (count <= 0) throw fs::filesystem_error("write verification record", path,
                {count ? errno : EIO, std::generic_category()});
            offset += size_t(count);
        }
        if (history) io::sync_and_close(std::exchange(fd, -1), path, "verification history");
        else if (io::close_file(std::exchange(fd, -1)))
            throw fs::filesystem_error("close verification record", path, {errno, std::generic_category()});
        io::Stat current{};
        if (original && (io::inspect_link(path, &current) || !same_record(current, *original)))
            throw std::runtime_error("The verification record changed during the scan. Repeat with one verifier");
        if (history) check_plot_cancelled();
        if (io::publish_temporary_file(io::native_path(temporary), path, original != nullptr))
        {
            if (history || original || errno != EEXIST)
                throw fs::filesystem_error("publish verification record", path, {errno, std::generic_category()});
            (void)io::unlink_file(temporary);
        }
    }
    catch (...) {
        if (fd >= 0) io::close_file(fd);
        (void)io::unlink_file(temporary);
        throw;
    }
    if (history)
        io::sync_directory(path.parent_path(), "verification history directory", io::no_follow, nullptr, io::FileUse::ordinary);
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

inline constexpr size_t max_history_bytes = 256 * 1024 * 1024;

// A directory can be visible but not searchable. Check the actual history
// entry before starting any work. Read its contents only after the scan.
inline std::optional<io::Stat> read_history(fs::path const& path, std::string* text = nullptr)
{
    io::Stat original{};
    if (io::inspect_link(path, &original)) {
        if (errno == ENOENT) return {};
        throw fs::filesystem_error("inspect verification history", path, {errno, std::generic_category()});
    }
    // A private cache is still untrusted. Bound the input before allocating.
    if (!io::is_regular(original.st_mode) || original.st_nlink != 1 ||
        original.st_size <= 65 || original.st_size > max_history_bytes)
        throw std::runtime_error("invalid verification history file");
    if (text) text->resize(size_t(original.st_size));
    int flags = io::read_only | io::no_follow | io::close_on_exec;
#ifndef _WIN32
    flags |= O_NONBLOCK;
#endif
    int const fd = io::open_file(path, flags);
    if (fd < 0) throw fs::filesystem_error("read verification history", path, {errno, std::generic_category()});
    io::Stat opened{};
    bool const same = !io::inspect_fd(fd, &opened) && same_record(opened, original);
    int const error = same && text ? read_record(fd, text->data(), text->size()) : 0;
    bool const changed = !same || (text && (io::inspect_fd(fd, &opened) || !same_record(opened, original)));
    int const close_error = io::close_file(fd) ? errno : 0;
    if (error || close_error) throw fs::filesystem_error("read verification history", path,
        {error ? error : close_error, std::generic_category()});
    if (changed) throw std::runtime_error("verification history is incomplete or changed");
    return original;
}

template<class Missing>
std::string_view compare_inventory(fs::path const& path, std::optional<io::Stat> const& before,
                                   Inventory const& seen, bool update, Missing missing)
{
    auto const name = io::path_text(path.filename());
    std::string previous_digest, text;
    auto const original = read_history(path, &text);
    if (before.has_value() != original.has_value() || (before && !same_record(*original, *before)))
        throw std::runtime_error("The saved inventory changed during verification. Repeat the scan with one verifier");
    // Merge retained gaps into the sorted scan as we write. A missing group
    // can have thousands of gaps, all referring to the same previous path.
    std::ostringstream records;
    records.imbue(std::locale::classic());
    records << std::string(64, ' ') << '\n';
    auto append = [&](std::string const& family, unsigned first, unsigned count, std::string const& location) {
        // The v1 format stores a prefix or one individual member per line.
        unsigned const step = first ? 1 : count;
        for (unsigned offset = 0; offset < count && !cancel_requested(); offset += step) {
            records << family << ' ' << first + offset << ' ' << step << ' ' << std::quoted(location) << '\n';
            if (!records || records.tellp() > std::streamoff(max_history_bytes))
                throw std::runtime_error("verification history is too large");
        }
    };
    auto next = seen.begin();
    auto append_until = [&](Inventory::const_iterator end) {
        while (next != end && !cancel_requested()) {
            auto const& [key, value] = *next++;
            append(key.first, key.second, value.first, io::path_text(value.second));
        }
    };
    if (original)
    {
        previous_digest = text.substr(0, 64);
        if (text[64] != '\n' || fingerprint(name, std::string_view(text).substr(65)) != previous_digest)
            throw std::runtime_error("verification history is incomplete or changed");
        std::istringstream input(std::move(text));
        input.imbue(std::locale::classic());
        input.seekg(65);
        std::string last_family;
        unsigned last_end = 0;
        auto match = seen.begin();
        bool unchanged = true;
        while (!cancel_requested() && input.peek() != std::char_traits<char>::eof())
        {
            std::string family, previous_path;
            uint16_t first = 0, count = 0;
            if (!(input >> family >> first >> count >> std::quoted(previous_path)) || input.get() != '\n' ||
                family.size() != 64 || !count || (first && count != 1) || previous_path.empty() ||
                previous_path.find('\0') != std::string::npos ||
                family < last_family || (family == last_family && first < last_end))
                throw std::runtime_error("invalid member range in verification history");
            last_family = family;
            last_end = unsigned(first) + count;
            // The usual case is an unchanged farm. Compare the two sorted
            // inventories in order without rebuilding the entire record.
            if (unchanged && match != seen.end() && match->first.first == family && match->first.second == first &&
                match->second.first == count && io::path_text(match->second.second) == previous_path) {
                ++match;
                continue;
            }
            unchanged = false;
            auto const gaps = missing_ranges(seen, family, first, count);
            if (!gaps.empty())
            {
                auto prior = io::native_path(previous_path);
                missing(prior, family, gaps);
                if (!update) continue;
                // Keep the old path only for missing members. A replacement
                // prefix or raw member may now live on a different drive.
                auto it = seen.lower_bound({family, first});
                auto end = it;
                while (end != seen.end() && end->first.first == family && end->first.second < last_end &&
                       end->second.second == prior) ++end;
                if (end == seen.end() || end->first.first != family || end->first.second >= last_end) {
                    // The current observations and unresolved members still
                    // name a single location. Preserve its compact record.
                    append_until(it);
                    append(family, first, count, previous_path);
                    next = end;
                } else {
                    for (auto const& gap : gaps) {
                        append_until(seen.lower_bound({family, uint16_t(gap.first)}));
                        append(family, gap.first, gap.count, previous_path);
                    }
                }
            }
        }
        if (unchanged && match == seen.end() && !cancel_requested()) return "compared";
    }
    if (cancel_requested()) return "skipped";
    if (!update) return original ? "compared" : "skipped";
    if (!original && seen.empty()) return "empty";
    append_until(seen.end());
    if (cancel_requested()) return "skipped";
    auto body = std::move(records).str();
    auto const digest = fingerprint(name, std::string_view(body).substr(65));
    if (cancel_requested()) return "skipped";
    if (previous_digest == digest) return "compared";
    std::copy(digest.begin(), digest.end(), body.begin());
    publish_check(path, body, original ? &*original : nullptr, true);
    return original ? "compared" : "recorded";
}

using IdleProbe = std::function<std::optional<bool>()>;

inline std::string incomplete_sample(VerifyResult const& result)
{
    if (!result.proofs_found)
        return "INCONCLUSIVE (no quality chains in this sample). Increase --trials and retry.";
    return "INCONCLUSIVE (sample covered " + std::to_string(result.members_sampled) + " of " +
        std::to_string(result.member_count) + " members). Increase --trials and retry.";
}

// Use the same live feedback and device diagnostics for a file and a farm.
// Keep short interactive checks silent and redirected logs infrequent.
struct SampleOutput
{
    bool verbose, progress, terminal;

    VerifyResult check(std::string const& path, size_t trials, bool full, VerifyDevices const& devices) const
    {
        using Clock = std::chrono::steady_clock;
        auto const start = Clock::now();
        auto next = terminal ? start + std::chrono::seconds(1) : start;
        bool shown = false;
        auto announce = [&] {
            std::cerr << "[verify] "; write_json_text(std::cerr, path);
            std::cerr << ": running " << trials << (trials == 1 ? " random challenge\n" : " random challenges\n");
        };
        if (verbose) announce();
        VerifyProgress update;
        if (progress) update = [&](size_t completed, size_t sampled, size_t members) {
            auto const now = Clock::now();
            if (now < next && !(shown && completed == trials)) return;
            if (!verbose && !shown) announce();
            if (terminal && shown) std::cerr << '\r';
            shown = true;
            auto const elapsed = std::chrono::duration_cast<std::chrono::seconds>(now - start).count();
            std::cerr << "[verify] " << completed << '/' << trials << (trials == 1 ? " trial   " : " trials   ")
                      << sampled << '/' << members << (members == 1 ? " member sampled   " : " members sampled   ")
                      << elapsed << " s";
            if (!terminal) std::cerr << '\n';
            next = now + std::chrono::seconds(terminal ? 1 : 15);
        };
        VerifyResult result;
        try { result = verify_plot_file(path, trials, full, devices, update); }
        catch (...) { if (shown && terminal) std::cerr << '\n'; throw; }
        if (shown && terminal) std::cerr << '\n';
        for (auto const& warning : result.device_warnings) std::cerr << "[verify] WARNING: " << warning << '\n';
        if (verbose && (!result.proof_gpu_devices.empty() || result.cpu_candidate_searches)) {
            std::cerr << "[verify] full proof candidate search:";
            for (size_t i = 0; i < result.proof_gpu_devices.size(); ++i)
                std::cerr << (i ? ", " : " ") << device_label(result.proof_gpu_devices[i]);
            if (result.cpu_candidate_searches) std::cerr << (result.proof_gpu_devices.empty() ? " " : ", ") << "cpu";
            std::cerr << '\n';
        }
        return result;
    }
};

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

// A trailing separator or "/." makes a native no-follow lookup dereference
// the last link. Leave ".." and the volume root to the filesystem.
inline fs::path directory_argument(fs::path path)
{
    while (path.has_relative_path() && (path.filename().empty() || path.filename() == ".")) {
        auto parent = storage_parent_path(path);
        if (parent.empty() || parent == path) break;
        path = std::move(parent);
    }
    return path;
}

template<class Prepare>
int directory(fs::path const& requested_root, fs::path const& requested_cache, size_t trials, bool full,
              bool quiet, SampleOutput output, bool json, Prepare prepare)
{
    auto const root = directory_argument(requested_root);
    auto const cache = directory_argument(requested_cache);
    fs::path canonical_root, history;
    io::Stat initial_root{}, initial_cache{};
    std::optional<io::Stat> initial_history;
    VerifyDevices devices;
    IdleProbe idle;
    size_t verified = 0, cached = 0, failed = 0, duplicates = 0, inconclusive = 0, rows = 0;
    Inventory seen;
    std::string_view inventory = cache.empty() ? "disabled" : "skipped";
    bool cache_writable = true, stopped_early = false, device_error = false;
    struct Coverage { size_t sampled, members; std::optional<size_t> completed = {}; };
    auto report = [&](fs::path const& path, char const* status, std::string const& detail = {},
                      Coverage coverage = {}, std::string const& family = {}, std::vector<Gap> const& gaps = {}) {
        if (json) {
            if (rows++) std::cout << ',';
            std::cout << "{\"path\":"; write_json_text(std::cout, io::path_text(path));
            std::cout << ",\"status\":\"" << status << "\",\"detail\":";
            write_json_text(std::cout, detail);
            if (coverage.members)
                std::cout << ",\"members_sampled\":" << coverage.sampled << ",\"member_count\":" << coverage.members;
            if (coverage.completed)
                std::cout << ",\"trials\":" << *coverage.completed << ",\"requested_trials\":" << trials;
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
            else if (coverage.members > 1) std::cerr << " (" << coverage.members << " members)";
            std::cerr << '\n';
        }
    };
    auto device_unavailable = [&](fs::path const& path, VerifyDeviceError const& error) {
        stopped_early = device_error = true;
        report(path, "device-unavailable", std::string("Scan stopped. ") + error.what());
    };
    auto cache_unavailable = [&](std::string const& reason) {
        inventory = "unavailable";
        stopped_early = true;
        report(cache, "history-unavailable", reason +
            ". Check the --incremental directory or use --no-incremental for a fresh scan.");
    };
    // Report startup errors in the same scan as failures during the walk.
    // A missing cache at startup must not silently start a fresh farm scan.
    if (json) std::cout << "{\"results\":[";
    try {
        initial_root = inspect(root);
        if (!io::is_directory(initial_root.st_mode))
            throw std::invalid_argument("verify --recursive needs a directory. Use the actual plot directory instead of a file or link.");
        auto const resolved = io::resolved_path(root);
        if (group_grow::farm_metadata_detail::private_work_namespace(resolved))
            throw std::invalid_argument("This is a private xchplot2 workspace. Run verify --recursive on the public plot directory.");
        if (!cache.empty() && io::inspect_link(cache, &initial_cache, io::FileUse::ordinary)) {
            cache_unavailable("Cannot access the verification cache. " + std::generic_category().message(errno));
        } else if (!cache.empty() && !io::is_directory(initial_cache.st_mode)) {
            ++failed;
            stopped_early = true;
            report(cache, "failed", "--incremental needs an existing private directory. Give its actual path instead of a link.");
        }
        if (!stopped_early && !prepare(devices, idle)) {
            ++inconclusive;
            stopped_early = true;
            report(root, "idle-unavailable", "Activity measurements are unavailable in this build. Run --no-idle-only when the machine is free.");
        }
        if (!stopped_early && !cache.empty()) {
            // Keep the inventory key for existing roots. MinGW's canonical
            // cannot look up long paths that require a verbatim prefix.
#ifdef _WIN32
            if (windows_namespace_path(private_storage_path(root))) canonical_root = resolved;
            else
#endif
                canonical_root = fs::canonical(root);
            try {
                history = cache / ("members-v1-" + fingerprint("root", io::path_text(canonical_root)));
                initial_history = read_history(history);
            } catch (std::exception const& error) { cache_unavailable(error.what()); }
        }
    } catch (VerifyDeviceError const& error) {
        device_unavailable(root, error);
    } catch (std::exception const& error) {
        ++failed;
        stopped_early = true;
        report(root, "failed", error.what());
    }
    // A cache can disappear while a long scan is reading a drive. Finish
    // checking files, but never combine records from two inventories.
    auto cache_present = [&](io::Stat* observed = nullptr) {
        if (cache.empty() || inventory == "unavailable") return false;
        io::Stat current{};
        if (!io::inspect_link(cache, &current, io::FileUse::ordinary) && io::is_directory(current.st_mode) &&
            io::same_file(initial_cache, current)) {
            if (observed) *observed = current;
            return true;
        }
        inventory = "unavailable";
        report(cache, "history-unavailable", "The verification cache moved or is unavailable. "
            "Continuing without it. Reconnect the original directory and repeat the scan.");
        return false;
    };
    auto check = [&](fs::path const& path, io::Stat const& before) {
        auto const token = stamp(before, trials, full);
        bool const reusable = !cache.empty() && before.st_ino && io::changed_time(before).tv_sec;
        Membership range;
        SavedCheck saved;
        bool const hit = reusable && cache_present() && previous_sample(cache, token, range, saved);
        if (!hit) {
            if (idle && !await_idle(idle, quiet)) {
                stopped_early = true;
                if (cancel_requested()) report(path, "interrupted", "Stopped while waiting for idle hardware.", {0, 0, 0});
                else {
                    ++inconclusive;
                    report(path, "idle-unavailable", devices.gpu_ids.empty()
                        ? "Cannot measure CPU activity. Scan stopped before this file. Run --no-idle-only when the machine is free."
                        : "Cannot measure activity. Scan stopped before this file. Retry with --devices cpu or run --no-idle-only when the machine is free.");
                }
                return false;
            }
            if (idle && stamp(inspect(path), trials, full) != token)
                throw std::runtime_error("Plot changed while waiting for idle hardware. Retry after publication.");
            VerifyResult result;
            try { result = output.check(io::path_text(path), trials, full, devices); }
            catch (VerifyUnsupportedFormat const& error) {
                ++inconclusive;
                report(path, "unsupported-format", error.what());
                return true;
            }
            catch (VerifyResourcesUnavailable const& error) {
                ++inconclusive;
                stopped_early = true;
                report(path, "resource-unavailable", std::string("Scan stopped. ") + error.what());
                return false;
            }
            catch (VerifyDeviceError const& error) {
                device_unavailable(path, error);
                return false;
            }
            if (cancel_requested()) {
                report(path, "interrupted", "Stopped after " + std::to_string(result.trials) + " of " +
                    std::to_string(trials) + " trials. Repeat the scan to finish checking this file.",
                    {result.members_sampled, result.member_count, result.trials});
                return false;
            }
            if (result.trials != trials || !result.covers_group(full)) {
                ++inconclusive;
                report(path, "inconclusive", incomplete_sample(result), {result.members_sampled, result.member_count});
                return true;
            }
            range = {result.member_zero_id, result.first_member, result.member_count};
        }
        if (stamp(inspect(path), trials, full) != token)
            throw std::runtime_error("Plot changed while checking it. Retry after publication.");
        if (hit) ++cached;
        else {
            ++verified;
            io::Stat before_write{};
            if (reusable && cache_writable && cache_present(&before_write)) {
                try { remember(cache / token, range, saved); }
                catch (std::exception const& error) {
                    report(cache, "cache-write-failed", std::string(error.what()) +
                        ". Continuing without saving new checks. Check permissions and free space before the next scan.");
                    cache_writable = false;
                }
                // The cache may itself be in the tree. Account for our own
                // writes only while its entries were unchanged beforehand.
                if (io::same_time(io::modified_time(initial_cache), io::modified_time(before_write)))
                    cache_present(&initial_cache);
            }
        }
        // Keep disjoint ranges. A newly found group can cover several
        // separate raw files. Report each path before merging the ranges.
        auto const key = std::pair{plot_id_hex(range.family), range.first};
        auto overlap = seen.lower_bound(key);
        if (range.first && (overlap == seen.end() || overlap->first != key)) {
            auto const prefix = seen.find({key.first, 0});
            if (prefix != seen.end() && prefix->second.first > range.first) overlap = prefix;
        }
        bool duplicate = false;
        while (overlap != seen.end() && overlap->first.first == key.first &&
               overlap->first.second < unsigned(range.first) + range.count) {
            ++duplicates; report(path, "duplicate", io::path_text(overlap->second.second), {range.count, range.count});
            if (overlap->second.first >= range.count) return true;
            duplicate = true;
            overlap = seen.erase(overlap);
        }
        if (!duplicate) report(path, hit ? "cached" : "verified", {}, {range.count, range.count});
        seen.emplace_hint(overlap, key, Location{range.count, path});
        return true;
    };

    if (!stopped_early) {
        auto const changed = plot_directory::walk({root}, false, check, [&](fs::path const& path, char const* reason) {
            if (path == root) stopped_early = true;
            ++failed; report(path, "failed", reason);
        }, cache.empty() ? nullptr : &initial_cache);
        if (!changed.empty() && !failed && !stopped_early) {
            ++inconclusive;
            report(changed, "inconclusive", "Directory contents changed during verification. "
                "Repeat the scan after files finish moving or publishing.");
        }
    }
    size_t missing = 0;
    uint64_t missing_members = 0, unconfirmed_members = 0;
    if (!stopped_early && !cancel_requested()) {
        io::Stat current{};
        if (io::inspect_link(root, &current, io::FileUse::ordinary) || !io::is_directory(current.st_mode) ||
            !io::same_file(initial_root, current)) {
            ++failed;
            stopped_early = true;
            report(root, "failed", "The plot directory changed during verification. Check the mount and repeat the scan.");
        }
    }
    if (!stopped_early && !cancel_requested() && cache_present())
    {
        try
        {
            // Duplicates still identify the members present. A failed or
            // inconclusive check might hide any member, even after a rename.
            bool const partial = failed || inconclusive;
            bool const update = !partial && !duplicates;
            // The next scan may run from another working directory. Rebase
            // only fresh observations, before merging unresolved older rows.
            if (update && root != canonical_root) {
                for (auto& [key, location] : seen) {
                    if (cancel_requested()) break;
                    location.second = canonical_root / location.second.lexically_relative(root);
                }
            }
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
                        ". Check the reported files and rescan before rebuilding.", {}, family, gaps);
                } else {
                    ++missing;
                    auto const label = single ? "Missing member " : "Missing members ";
                    report(path, "missing", label + indices + " of " + family +
                        ". Check the mount and run status --inspect on the saved job before rebuilding.", {}, family, gaps);
                }
            };
            inventory = compare_inventory(history, initial_history, seen, update, difference);
            if (partial && inventory == "compared") inventory = "partial";
        }
        catch (PlotInterrupted const&) { inventory = "skipped"; }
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
                  << ",\"device_error\":" << (device_error ? "true" : "false")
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
    if (!verified && !cached && !failed && !inconclusive && !stopped && !stopped_early)
        std::cerr << "[verify] No .gplot files found. Check the directory and mounted drives.\n";
    if (stopped) return 4;
    if (failed || duplicates || missing || device_error) return 2;
    return inconclusive || history_error || !(verified || cached) ? 4 : 0;
}
}
