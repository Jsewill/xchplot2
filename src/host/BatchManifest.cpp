#include "host/PlotParameters.hpp"
#include "host/BatchPlotter.hpp"
#include "host/Cancel.hpp"
#include "host/PlotFileWriterParallel.hpp"
#include "host/GroupFarmMetadata.hpp"
#include <algorithm>
#include <cctype>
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
#include <fcntl.h>
#include <io.h>
#include <sys/stat.h>
#else
#include <fcntl.h>
#include <unistd.h>
#endif

namespace pos2gpu {

void validate_batch_output_name(std::string const& name)
{
    if (name.empty() || name == "." || name == ".." ||
        name.find_first_of("/\\") != std::string::npos || std::filesystem::path(name).has_root_path())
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
constexpr std::string_view seed_owner_prefix = "# xchplot2 seed-owner-hex ";

std::filesystem::path canonical_output(BatchEntry const& entry)
{
    using group_grow::file_io::native_path;
    return group_grow::file_io::resolved_path(native_path(entry.out_dir) / native_path(entry.out_name)).make_preferred();
}

int compare_output_paths(std::filesystem::path const& a, std::filesystem::path const& b)
{
#ifdef _WIN32
    return ::CompareStringOrdinal(a.c_str(), -1, b.c_str(), -1, TRUE) - CSTR_EQUAL;
#else
    return a.compare(b);
#endif
}

void check_manifest_output(std::filesystem::path const& manifest, BatchEntry const& entry)
{
    auto const output = canonical_output(entry);
    std::error_code ec;
    if (compare_output_paths(output, manifest) == 0 || std::filesystem::equivalent(output, manifest, ec))
        throw std::invalid_argument("plot output and job manifest share a path: " + output.string() +
            "; choose separate filenames for the manifest and plot");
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
    auto less = [](auto const& a, auto const& b) { return compare_output_paths(a, b) < 0; };
    std::set<std::filesystem::path, decltype(less)> outputs;
    for (auto const& entry : entries) {
        check_plot_cancelled();
        auto output = canonical_output(entry);
        if (!outputs.insert(output).second)
            throw std::invalid_argument("duplicate batch output: " + output.string());
    }
}

std::vector<BatchEntry> parse_manifest(std::string const& path, bool* saved_plot_job, std::string* seed_owner)
{
    if (saved_plot_job) *saved_plot_job = false;
    if (seed_owner) seed_owner->clear();
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot open manifest: " + path);
    auto const manifest = group_grow::file_io::resolved_path(group_grow::file_io::native_path(path));

    std::vector<BatchEntry> out;
    std::string line;
    size_t line_no = 0;
    while (std::getline(in, line)) {
        check_plot_cancelled();
        ++line_no;
        auto const first = line.find_first_not_of(" \t\r\n");
        if (first == std::string::npos) continue;
        if (line[first] == '#') {
            auto const comment = std::string_view(line).substr(first, line.find_last_not_of(" \t\r") - first + 1);
            if (saved_plot_job && out.empty() && comment == plot_job_header) *saved_plot_job = true;
            if (seed_owner && out.empty() && comment.starts_with(seed_owner_prefix)) {
                auto const encoded = comment.substr(seed_owner_prefix.size());
                std::vector<uint8_t> owner;
                if (!seed_owner->empty() || encoded.size() > 256 || !parse_hex(encoded, owner) || owner.empty())
                    throw std::invalid_argument("invalid seed owner in job manifest: " + path);
                seed_owner->assign(owner.begin(), owner.end());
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
        try { validate_batch_entry(e); check_manifest_output(manifest, e); }
        catch (std::exception const& ex) {
            throw std::invalid_argument("manifest line " + std::to_string(line_no) + ": " + ex.what());
        }
        out.push_back(std::move(e));
    }
    if (in.bad() || !in.eof()) throw std::runtime_error("cannot read manifest: " + path);
    if (out.empty()) throw std::invalid_argument("manifest contains no plot entries: " + path);
    check_unique_batch_outputs(out);
    return out;
}

void write_manifest(std::string const& path, std::vector<BatchEntry> const& entries, std::string const& seed_owner)
{
    if (entries.empty()) throw std::invalid_argument("cannot save an empty plot job");
    if (seed_owner.size() > 128) throw std::invalid_argument("invalid seed owner in job manifest");
    check_unique_batch_outputs(entries);
    auto const directory_lock = group_grow::lock_unmanaged_group_output(group_grow::file_io::native_path(path));
    auto hex = [](std::span<uint8_t const> bytes) {
        std::string text;
        for (auto b : bytes) {
            text += "0123456789abcdef"[b >> 4];
            text += "0123456789abcdef"[b & 15];
        }
        return text;
    };
    std::ostringstream data;
    auto const manifest = group_grow::file_io::resolved_path(group_grow::file_io::native_path(path));
    data << plot_job_header << '\n';
    if (!seed_owner.empty())
        data << seed_owner_prefix << hex({reinterpret_cast<uint8_t const*>(seed_owner.data()), seed_owner.size()}) << '\n';
    for (auto const& e : entries) {
        check_plot_cancelled();
        validate_batch_entry(e);
        check_manifest_output(manifest, e);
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
    if (std::filesystem::is_regular_file(manifest) && parse_manifest(path) == entries) return;
    auto const text = data.str();
    // Follow the plot writer's exclusive temporary-file + durability barrier.
    // Publication must not replace a concurrently saved job.
    std::string partial = path + ".partial.XXXXXX";
#ifdef _WIN32
    int const fd = create_private_temp(partial);
#else
    int const fd = ::mkstemp(partial.data());
#endif
    if (fd < 0) throw std::runtime_error("cannot create manifest: " + path);
    struct Cleanup {
        std::string const& path;
        std::FILE* file;
        ~Cleanup() {
            if (file) std::fclose(file);
            std::error_code ec;
            std::filesystem::remove(path, ec);
        }
    } cleanup{partial, nullptr};
#ifdef _WIN32
    cleanup.file = ::_fdopen(fd, "wb");
    if (!cleanup.file) ::_close(fd);
#else
    cleanup.file = ::fdopen(fd, "wb");
    if (!cleanup.file) ::close(fd);
#endif
    if (!cleanup.file || std::fwrite(text.data(), 1, text.size(), cleanup.file) != text.size()
        || std::fflush(cleanup.file) != 0)
        throw std::runtime_error("cannot write manifest: " + path);
#ifdef _WIN32
    if (::_commit(fd) != 0)
#else
    if (::fsync(fd) != 0)
#endif
        throw std::runtime_error("cannot sync manifest: " + path);
    if (std::fclose(std::exchange(cleanup.file, nullptr)) != 0)
        throw std::runtime_error("cannot close manifest: " + path);
    check_plot_cancelled();
    std::error_code ec;
#ifdef _WIN32
    if (!::MoveFileExW(std::filesystem::path(partial).c_str(),
                       std::filesystem::path(path).c_str(), MOVEFILE_WRITE_THROUGH))
        ec = std::error_code(static_cast<int>(::GetLastError()), std::system_category());
#elif defined(__linux__)
    if (::renameat2(AT_FDCWD, partial.c_str(), AT_FDCWD, path.c_str(), RENAME_NOREPLACE) != 0)
        ec = std::error_code(errno, std::generic_category());
#else
    std::filesystem::create_hard_link(partial, path, ec);
#endif
    if (ec && (ec != std::errc::file_exists || parse_manifest(path) != entries)) {
        throw std::runtime_error("cannot publish manifest " + path + ": " + ec.message()
                                 + "; use --resume or choose another --manifest path");
    }
#ifndef _WIN32
    auto dir = std::filesystem::path(path).parent_path();
    if (dir.empty()) dir = ".";
    int const parent = ::open(dir.c_str(), O_RDONLY | O_DIRECTORY);
    if (parent >= 0) { ::fsync(parent); ::close(parent); }
#endif
}

} // namespace pos2gpu
