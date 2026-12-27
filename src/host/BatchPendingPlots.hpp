// Pending batch rows and their output space estimate are shared by both GPU backends.
#pragma once
#include "host/BatchPlotter.hpp"
#include "host/Cancel.hpp"
#include "host/GroupDashboard.hpp"
#include "host/GroupFile.hpp"
#include "host/WindowsFile.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <map>
#include <span>
#include <string>

namespace pos2gpu {

inline std::string output_filename(BatchEntry const& entry)
{
    namespace io = group_grow::file_io;
    return io::path_text(io::native_path(entry.out_dir) / io::native_path(entry.out_name));
}

// Workers claim positions in the pending queue. Log and callback identities
// always refer to the original manifest, including on a partial resume.
struct PendingPlots {
    std::span<BatchEntry const> manifest;
    std::span<size_t const> indices;
    BatchEntry const& operator[](size_t i) const { return manifest[indices[i]]; }
    size_t size() const { return indices.size(); }
};

// Allow roughly 2k bits per fragment before compression. Actual file size
// varies, so this is advisory and does not block a partially resumed batch.
inline void preflight_disk_space(PendingPlots entries, BatchOptions const& opts)
{
    struct Estimate { size_t count = 0; uint64_t bytes = 0, largest = 0; };
    std::map<std::string, Estimate> per_dir;
    for (auto index : entries.indices) {
        if (cancel_requested()) return;
        auto const& entry = entries.manifest[index];
        if (!supported_plot_k(entry.k)) continue; // Validated by the plotter.
        uint64_t const est = (uint64_t(1) << entry.k) * (2 * entry.k) / 8;
        auto& slot = per_dir[entry.out_dir.empty() ? std::string(".") : entry.out_dir];
        ++slot.count;
        slot.bytes += std::min(est, UINT64_MAX - slot.bytes);
        slot.largest = std::max(slot.largest, est);
    }

    for (auto const& [dir, tally] : per_dir) {
        if (cancel_requested()) return;
        std::error_code ec;
        auto const directory = private_storage_path(group_grow::file_io::native_path(dir), true);
        std::filesystem::create_directories(directory, ec);
        auto const info = std::filesystem::space(directory, ec);
        if (ec || info.available == std::uintmax_t(-1)) {
            if (opts.verbose) {
                std::fprintf(stderr, "[batch] preflight: cannot check free space on %s (%s)\n",
                             dir.c_str(), ec ? ec.message().c_str() : "unavailable");
            }
            continue;
        }

        // Bench can remove each output as it finishes. Reserve for the
        // simultaneous writers, up to the sum of all pending plot sizes.
        auto const count = opts.temporary_output_writers ? std::min(tally.count, opts.temporary_output_writers) : tally.count;
        auto const bytes = tally.largest <= tally.bytes / count ? tally.largest * count : tally.bytes;
        bool const limited = info.available < bytes;
        if (!limited && !opts.verbose) continue;
        std::fprintf(stderr, "[batch] %s: %s has %s free. Estimated space for %zu plot%s before compression: %s.%s\n",
                     limited ? "WARNING" : "preflight", dir.c_str(), group_grow::dashboard_bytes(info.available).c_str(),
                     count, count == 1 ? "" : "s", group_grow::dashboard_bytes(bytes).c_str(),
                     limited ? " The batch will continue. Free space or reduce the plot count if needed." : "");
    }
}

} // namespace pos2gpu
