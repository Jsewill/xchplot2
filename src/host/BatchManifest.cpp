#include "host/PlotParameters.hpp"
#include "host/BatchPlotter.hpp"
#include "host/Cancel.hpp"
#include "host/PlotFileWriterParallel.hpp"
#include "host/PlotOutputTemp.hpp"
#include "host/GroupFarmMetadata.hpp"
#include "host/GroupPublication.hpp"
#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <set>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <utility>

#ifdef _WIN32
#include "host/WindowsFile.hpp"
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <unistd.h>
#endif

namespace pos2gpu {

void validate_batch_output_name(std::string const& name)
{
    if (name.empty() || name == "." || name == ".." ||
        name.find_first_of("/\\") != std::string::npos || group_grow::file_io::native_path(name).has_root_path())
        throw std::invalid_argument("output name must be a filename within the output directory");
#ifdef _WIN32
    if (name.find_first_of("<>:\"|?*") != std::string::npos || name.back() == '.' || name.back() == ' ')
        throw std::invalid_argument("output name contains characters unsupported by Windows");
#endif
}

void validate_batch_entry(BatchEntry const& e)
{
    validate_plot_parameters(e.k, e.strength);
    if (e.plot_index < 0 || e.plot_index > 65535)
        throw std::invalid_argument("plot index must be in [0, 65535]");
    if (!e.raw && e.plot_index != 0)
        throw std::invalid_argument("single-plot groups must start at plot index 0; use raw-v2 members for group assembly");
    if (e.testnet)
        throw std::invalid_argument("PoS2 1.0 removes testnet-specific plots; omit --testnet");
    if (e.group_members < 1 || e.group_members > 65535 ||
        (!e.grouped && e.group_members != 1) || (e.raw && e.grouped))
        throw std::invalid_argument("group membership must be in [1, 65535] and requires grouped output");
    if (e.collection < 0 || e.collection > 255)
        throw std::invalid_argument("collection number must be in [0, 255]");
    if (e.plot_id != plot_id_for_group(e.group_id, uint16_t(e.plot_index), uint8_t(e.collection)))
        throw std::invalid_argument("plot ID does not match group/index/collection");
    if (e.memo.size() > 255) throw std::invalid_argument("memo exceeds 255 bytes");
    if (e.out_dir.empty()) throw std::invalid_argument("output directory is empty");
    if (group_grow::farming_metadata_namespace(group_grow::file_io::native_path(e.out_dir)))
        throw std::invalid_argument("output directory is in the reserved .xchplot2 recovery namespace");
    validate_batch_output_name(e.out_name);
}

namespace {

constexpr char plot_job_header[] = "# xchplot2 PoS2 1.0 job manifest; contains private plot keys";
constexpr std::string_view seed_owner_header = "# xchplot2 seed-owner-hex";

namespace fs = std::filesystem;
namespace io = group_grow::file_io;

fs::path resolved_batch_path(fs::path const& path)
{
#ifdef _WIN32
    // Compare drive and UNC names consistently across the verbatim boundary.
    return windows_dos_path(io::resolved_path(path).make_preferred());
#else
    return io::resolved_path(path);
#endif
}

int compare_output_paths(std::filesystem::path const& a, std::filesystem::path const& b)
{
#ifdef _WIN32
    return ::CompareStringOrdinal(a.c_str(), -1, b.c_str(), -1, TRUE) - CSTR_EQUAL;
#else
    return a.compare(b);
#endif
}

void check_batch_paths(std::vector<BatchEntry> const& entries, fs::path const& manifest = {})
{
    auto less = [](auto const& a, auto const& b) { return compare_output_paths(a, b) < 0; };
    std::set<fs::path, decltype(less)> occupied, directories;
    std::vector<fs::path> retired_prefixes;
    auto add_parents = [&](fs::path path) {
        while (!path.empty() && directories.insert(path).second) path = path.parent_path();
    };
    auto reserve = [&](fs::path const& path) {
        std::error_code ec;
        if (!manifest.empty() && (!compare_output_paths(path, manifest) ||
            fs::equivalent(private_storage_path(path), private_storage_path(manifest), ec)))
            throw std::invalid_argument("plot output and job manifest share a path: " + io::path_text(path));
        if (!occupied.insert(path).second)
            throw std::invalid_argument("duplicate batch output or working path: " + io::path_text(path));
    };
    for (auto const& entry : entries) {
        check_plot_cancelled();
        auto const directory = resolved_batch_path(io::native_path(entry.out_dir));
        auto const named = (directory / io::native_path(entry.out_name)).make_preferred();
        auto const output = resolved_batch_path(named);
        add_parents(directory);
        reserve(named);
        if (compare_output_paths(named, output)) reserve(output);
        // Ordinary writers also check this sibling before replacing a plot.
        reserve(io::native_path(group_grow::publication::partial(named)));
        if (entry.grouped) {
            reserve(directory / io::native_path(entry.out_name + ".external"));
            retired_prefixes.push_back(directory / io::native_path(entry.out_name + ".external.retired-"));
        }
    }
    if (!manifest.empty()) { occupied.insert(manifest); add_parents(manifest.parent_path()); }
    for (auto const& directory : directories)
        if (!occupied.insert(directory).second)
            throw std::invalid_argument("batch output or working path is also a required directory: " + io::path_text(directory));
    // External recovery enumerates every sibling beginning with this prefix.
    for (auto const& prefix : retired_prefixes) {
        auto const at = occupied.lower_bound(prefix);
        if (at != occupied.end() && !compare_output_paths(at->native().substr(0, prefix.native().size()), prefix))
            throw std::invalid_argument("batch output overlaps a retired group checkpoint: " + io::path_text(*at));
    }
}

bool parse_hex(std::string_view s, std::vector<uint8_t>& out)
{
    if (s.size() % 2) return false;
    auto val = [](char c) -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        return -1;
    };
    out.clear();
    out.reserve(s.size() / 2);
    for (size_t i = 0; i < s.size(); i += 2) {
        int hi = val(s[i]), lo = val(s[i + 1]);
        if (hi < 0 || lo < 0) return false;
        out.push_back(uint8_t((hi << 4) | lo));
    }
    return true;
}

bool parse_hex_array32(std::string const& s, std::array<uint8_t, 32>& out)
{
    std::vector<uint8_t> tmp;
    if (!parse_hex(s, tmp) || tmp.size() != 32) return false;
    std::copy(tmp.begin(), tmp.end(), out.begin());
    return true;
}

} // namespace

void check_unique_batch_outputs(std::vector<BatchEntry> const& entries)
{
    check_batch_paths(entries);
}

std::vector<BatchEntry> parse_manifest(std::string const& path, bool* saved_plot_job, std::string* seed_owner)
{
    if (saved_plot_job) *saved_plot_job = false;
    if (seed_owner) seed_owner->clear();
    auto const name = io::native_path(path);
    std::ifstream in(private_storage_path(name));
    if (!in) throw std::runtime_error("cannot open manifest: " + path);
    auto const manifest = resolved_batch_path(name);

    std::vector<BatchEntry> out;
    std::string line;
    std::string owner;
    size_t line_no = 0;
    while (std::getline(in, line)) {
        check_plot_cancelled();
        ++line_no;
        auto const first = line.find_first_not_of(" \t\r\n");
        if (first == std::string::npos) continue;
        if (line[first] == '#') {
            auto const comment = std::string_view(line).substr(first, line.find_last_not_of(" \t\r") - first + 1);
            if (saved_plot_job && out.empty() && comment == plot_job_header) *saved_plot_job = true;
            if (comment.starts_with(seed_owner_header) &&
                (comment.size() == seed_owner_header.size() || comment[seed_owner_header.size()] == ' ')) {
                auto encoded = comment.substr(seed_owner_header.size());
                if (!encoded.empty()) encoded.remove_prefix(1);
                std::vector<uint8_t> bytes;
                if (!out.empty() || !owner.empty() || encoded.size() > 256 || !parse_hex(encoded, bytes) || bytes.empty())
                    throw std::invalid_argument("invalid seed owner in job manifest: " + path);
                owner.assign(bytes.begin(), bytes.end());
            }
            continue;
        }
        std::istringstream is(line);
        BatchEntry e;
        std::string format_s, group_id_s, memo_s;
        if (!(is >> e.k >> e.strength >> e.plot_index >> e.collection
                 >> format_s >> group_id_s >> std::quoted(memo_s)
                 >> std::quoted(e.out_dir) >> std::quoted(e.out_name))) {
            throw std::runtime_error("manifest line " + std::to_string(line_no) +
                                     ": expected 9 whitespace-separated fields "
                                     "(k strength plot_index collection format "
                                     "group_id_hex memo_hex out_dir out_name)");
        }
        if (format_s != "gplot-v2" && format_s != "raw-v2" && format_s != "gplot-v2-grouped")
            throw std::invalid_argument("manifest line " + std::to_string(line_no) +
                ": expected gplot-v2, raw-v2 or gplot-v2-grouped; legacy PoS2 manifests cannot be resumed");
        e.raw = format_s == "raw-v2";
        e.grouped = format_s == "gplot-v2-grouped";
        if (e.grouped && !(is >> e.group_members))
            throw std::invalid_argument("manifest line " + std::to_string(line_no) + ": grouped output requires a member count");
        is >> std::ws;
        if (is.peek() != std::char_traits<char>::eof() && is.peek() != '#')
            throw std::invalid_argument("manifest line " + std::to_string(line_no) + ": trailing fields");
        if (!parse_hex_array32(group_id_s, e.group_id)) {
            throw std::runtime_error("manifest line " + std::to_string(line_no) +
                                     ": group_id must be 64 hex chars");
        }
        if (!parse_hex(memo_s, e.memo) || e.memo.size() > 255) {
            throw std::runtime_error("manifest line " + std::to_string(line_no) +
                                     ": memo invalid hex or > 255 bytes");
        }
        e.plot_id = plot_id_for_group(e.group_id, uint16_t(e.plot_index), uint8_t(e.collection));
        try { validate_batch_entry(e); }
        catch (std::exception const& ex) {
            throw std::invalid_argument("manifest line " + std::to_string(line_no) + ": " + ex.what());
        }
        out.push_back(std::move(e));
    }
    if (in.bad() || !in.eof()) throw std::runtime_error("cannot read manifest: " + path);
    if (out.empty()) throw std::invalid_argument("manifest contains no plot entries: " + path);
    check_batch_paths(out, manifest);
    if (seed_owner) *seed_owner = std::move(owner);
    return out;
}

void write_manifest(std::string const& path, std::vector<BatchEntry> const& entries, std::string const& seed_owner)
{
    if (entries.empty()) throw std::invalid_argument("cannot save an empty plot job");
    if (seed_owner.size() > 128) throw std::invalid_argument("invalid seed owner in job manifest");
    auto const name = io::native_path(path);
    auto const directory_lock = group_grow::lock_unmanaged_group_output(name);
    auto hex = [](std::span<uint8_t const> bytes) {
        std::string text;
        for (auto b : bytes) {
            text += "0123456789abcdef"[b >> 4];
            text += "0123456789abcdef"[b & 15];
        }
        return text;
    };
    std::ostringstream data;
    auto const manifest = resolved_batch_path(name);
    data << plot_job_header << '\n';
    if (!seed_owner.empty())
        data << seed_owner_header << ' ' << hex({reinterpret_cast<uint8_t const*>(seed_owner.data()), seed_owner.size()}) << '\n';
    for (auto const& e : entries) {
        check_plot_cancelled();
        validate_batch_entry(e);
        if (e.out_dir.find_first_of("\r\n") != std::string::npos ||
            e.out_name.find_first_of("\r\n") != std::string::npos)
            throw std::invalid_argument("manifest paths cannot contain line breaks");
        data << e.k << ' ' << e.strength << ' ' << e.plot_index << ' ' << e.collection
             << ' ' << (e.raw ? "raw-v2" : e.grouped ? "gplot-v2-grouped" : "gplot-v2") << ' ' << hex(e.group_id)
             << ' ' << std::quoted(hex(e.memo))
             << ' ' << std::quoted(e.out_dir) << ' ' << std::quoted(e.out_name);
        if (e.grouped) data << ' ' << e.group_members;
        data << '\n';
    }
    check_batch_paths(entries, manifest);
    auto const storage = private_storage_path(name);
    bool existing = fs::is_regular_file(storage);
    if (!existing) {
        PlotOutputTemp temporary(name);
        auto const text = data.str();
        if (std::fwrite(text.data(), 1, text.size(), temporary.file) != text.size())
            throw std::runtime_error("cannot write manifest: " + path);
        temporary.sync_and_close();
        check_plot_cancelled();
        std::error_code ec;
#ifdef _WIN32
        try { move_private_path(io::native_path(temporary.path), name, false); temporary.renamed = true; }
        catch (fs::filesystem_error const& error) { ec = error.code(); }
#elif defined(__linux__) || defined(__APPLE__)
        if (io::rename_file(temporary.path, path, false)) ec = {errno, std::generic_category()};
        else temporary.renamed = true;
#else
        fs::create_hard_link(io::native_path(temporary.path), name, ec);
#endif
        if (ec && ec != std::errc::file_exists) throw fs::filesystem_error("publish job manifest", name, ec);
        existing = bool(ec);
    }
    if (existing) {
        bool saved_job = false;
        std::string saved_owner;
        if (!fs::is_regular_file(storage) || parse_manifest(path, &saved_job, &saved_owner) != entries ||
            !saved_job || saved_owner != seed_owner)
            throw std::runtime_error("existing manifest does not match this plot job: " + path +
                "; use --resume or choose another --manifest path");
    }
#ifndef _WIN32
    // An earlier publication may have left a visible manifest after its
    // directory sync failed. Confirm the name even when reusing that job.
    auto const dir = name.has_parent_path() ? name.parent_path() : fs::path(".");
    auto sync_directory = [](fs::path const& directory) {
        int const fd = ::open(directory.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
        if (fd < 0) throw fs::filesystem_error("open job manifest directory", directory, {errno, std::generic_category()});
        group_grow::farm::inventory_detail::Handle parent(fd);
        if (::fsync(fd)) throw fs::filesystem_error("sync job manifest directory", directory, {errno, std::generic_category()});
        if (::close(std::exchange(parent.fd, -1)))
            throw fs::filesystem_error("close job manifest directory", directory, {errno, std::generic_category()});
    };
    sync_directory(dir);
    if (existing && fs::is_symlink(name) && !fs::equivalent(dir, manifest.parent_path()))
        sync_directory(manifest.parent_path());
#endif
}

} // namespace pos2gpu
