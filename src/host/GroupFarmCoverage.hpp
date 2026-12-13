// Match the reviewed inventory to live destination scans. Coverage is valid
// only during this pass. Retirement still pins and checks individual sources.
#pragma once
#include "host/GroupFarmInventory.hpp"
#include <map>
#include <set>
#include <span>

namespace group_grow::farm
{
namespace fs = std::filesystem;
using ReplotMetadataFile = std::pair<fs::path, stream_state::Stamp>;
// Keep numeric positions, since recording a typed input can grow either inventory
// vector. The index lives only for the destination pass, never across reviews.
struct ReplotDestinationCoverage
{
    struct RootLess
    {
        bool operator()(std::string const& a, std::string const& b) const
        {
#ifdef _WIN32
            // Root containment follows farming_mount_within. File identity
            // lookups retain the exact spelling used by the live scan.
            auto const left = file_io::native_path(a), right = file_io::native_path(b);
            return ::CompareStringOrdinal(left.c_str(), -1, right.c_str(), -1, TRUE) == CSTR_LESS_THAN;
#else
            return a < b;
#endif
        }
    };
    InventoryLimits limits;
    FarmInventory const& inventory;
    std::span<ReplotMetadataFile const> metadata;
    std::multimap<std::string, size_t, RootLess> roots;
    std::map<std::string, size_t> supplied, catalog;
    uint64_t retained = 0, catalog_bytes = 0;
    bool local = false, repeated = false;
    static std::string key(fs::path const& path)
    {
        auto text = file_io::path_text(path.lexically_normal());
#ifdef _WIN32
        std::replace(text.begin(), text.end(), '\\', '/');
#endif
        return text;
    }
    static std::string prefix(fs::path const& path)
    {
        auto text = key(path);
        if (!text.ends_with('/')) text.push_back('/');
        return text;
    }
    static uint64_t charge(std::string const& text) { return grow_add(text.capacity(), 256); }
    void add_root(size_t index)
    {
        auto path = prefix(file_io::native_path(inventory.roots.at(index).path));
        retained = grow_add(retained, charge(path));
        inventory_detail::require(grow_add(retained, catalog_bytes) < limits.memory_bytes / 2, "destination coverage index exceeds its bounded memory grant");
        roots.emplace(std::move(path), index);
    }
    size_t owner(fs::path path) const
    {
        for (;;)
        {
            auto parent = pos2gpu::storage_parent_path(path);
            if (parent == path) return SIZE_MAX;
            auto const at = roots.find(prefix(parent));
            if (at != roots.end()) return at->second;
            path = std::move(parent);
        }
    }
    bool add_plot(size_t index, std::string_view directory = {})
    {
        auto const& plot = inventory.plots.at(index);
        auto path = key(file_io::native_path(inventory.roots.at(plot.root).path) / file_io::native_path(plot.relative_path));
        if (!path.starts_with(directory)) return true;
        auto const bytes = grow_add(catalog_bytes, charge(path));
        if (grow_add(retained, bytes) >= limits.memory_bytes / 2) return false;
        auto const [at, inserted] = catalog.emplace(std::move(path), index);
        if (inserted) catalog_bytes = bytes;
        else { at->second = SIZE_MAX; repeated = true; }
        return true;
    }
    ReplotDestinationCoverage(InventoryLimits const& grant, FarmInventory const& value,
        std::span<ReplotMetadataFile const> files) : limits(grant), inventory(value), metadata(files)
    {
        for (size_t i = 0; i < inventory.roots.size(); ++i) add_root(i);
        for (size_t i = 0; i < metadata.size(); ++i)
        {
            auto path = key(file_io::normalized_absolute(metadata[i].first));
            retained = grow_add(retained, charge(path));
            inventory_detail::require(retained < limits.memory_bytes / 2, "destination coverage index exceeds its bounded memory grant");
            supplied.emplace(std::move(path), i);
        }
        for (size_t i = 0; i < inventory.plots.size(); ++i)
            if (!add_plot(i))
            {
                // A long common root can be much larger than its relative
                // inventory rows. Preserve the per-destination grant in that case.
                catalog.clear(); catalog_bytes = 0; repeated = false; local = true; break;
            }
    }
    void check_metadata() const
    {
        for (auto const& file : metadata)
            inventory_detail::require(stream_state::stamp(file.first) == file.second, "supplied migration metadata changed during destination coverage");
    }
    void check(fs::path const& destination, FarmInventory* record_metadata = nullptr);
};
inline void ReplotDestinationCoverage::check(fs::path const& destination, FarmInventory* record_metadata)
{
    auto const root_path = file_io::normalized_absolute(destination);
    auto const directory = prefix(root_path);
    if (local)
    {
        catalog.clear(); catalog_bytes = 0; repeated = false;
        for (size_t i = 0; i < inventory.plots.size(); ++i)
            inventory_detail::require(add_plot(i, directory), "destination coverage index exceeds its bounded memory grant");
    }
    if (repeated)
        for (auto at = catalog.lower_bound(directory); at != catalog.end() && at->first.starts_with(directory); ++at)
            inventory_detail::require(at->second != SIZE_MAX, "destination inventory repeats a path; capture a fresh inventory of the selected roots");
    std::set<size_t> checked_roots;
    for (auto at = roots.lower_bound(directory); at != roots.end(); ++at)
    {
        auto const& root = inventory.roots.at(at->second); auto const path = file_io::native_path(root.path);
        if (!group_grow::farming_mount_within(path, root_path)) break;
        inventory_detail::RootHandle pin(path); pin.matches(root); checked_roots.insert(at->second);
    }
    // Cover the entire destination filesystem, including its reviewed subdirectories.
    // The scan delegates mounted child filesystems to their own reviewed roots.
    std::array<fs::path, 1> const selected{root_path}; auto observed = scan_farm_inventory(selected, limits, inventory.roots);
    inventory_detail::require(grow_add(grow_add(retained, catalog_bytes), farm_inventory_memory(observed)) < limits.memory_bytes,
        "destination coverage scan exceeds its bounded memory grant");
    for (auto plot : observed.plots)
    {
        auto const path = root_path / file_io::native_path(plot.relative_path);
        auto const name = key(path);
        auto const input = supplied.find(name);
        auto const at = catalog.find(name);
        if (input == supplied.end() && at != catalog.end())
        {
            auto const& saved = inventory.plots.at(at->second);
            if (checked_roots.insert(saved.root).second)
            { auto const& original = inventory.roots.at(saved.root); inventory_detail::RootHandle pin(file_io::native_path(original.path)); pin.matches(original); }
            inventory_detail::require(plot.identity.stamp.inode && matches_inventory_identity(saved.identity, plot.identity),
                "destination entry changed since inventory; inventory this destination first");
            continue;
        }
        inventory_detail::require(input != supplied.end() && plot.identity.stamp == metadata[input->second].second,
            "destination contains unreviewed data at " + file_io::path_text(path) + ". Inventory this destination first");
        if (record_metadata)
        {
            plot.status = "non-plot";
            plot.reason = "explicit typed inventory/profile input retained by the reviewed migration";
            inventory_detail::require(!plot.header_validated, "typed migration metadata unexpectedly contains a plot header");
            if (at != catalog.end())
            {
                auto const& saved = record_metadata->plots.at(at->second); plot.root = saved.root; plot.relative_path = saved.relative_path;
            }
            else
            {
                plot.root = owner(path);
                if (plot.root == SIZE_MAX)
                {
                    inventory_detail::require(record_metadata->roots.size() < limits.max_roots, "too many destination metadata roots");
                    plot.root = record_metadata->roots.size();
                    record_metadata->roots.push_back(observed.roots.front()); add_root(plot.root);
                }
                auto const owner = file_io::native_path(record_metadata->roots.at(plot.root).path);
                inventory_detail::require(group_grow::farming_mount_within(path, owner), "destination metadata is outside its inventory root");
                plot.relative_path.clear();
                for (auto part = std::next(path.begin(), std::distance(owner.begin(), owner.end())); part != path.end(); ++part)
                {
                    if (!plot.relative_path.empty()) plot.relative_path.push_back('/');
                    plot.relative_path += file_io::path_text(*part);
                }
            }
            auto const& root = record_metadata->roots.at(plot.root);
            inventory_detail::RootHandle pin(file_io::native_path(root.path)); pin.matches(root);
            inventory_detail::require(root.device == plot.identity.stamp.device,
                "destination metadata native device changed; refresh this destination inventory before reviewing new metadata");
            // Fresh observations cannot retrospectively give a legacy root
            // generation authority over either its old files or new metadata.
            if (!file_io::has_durable_identity(root.durable)) plot.identity.durable = {};
            auto const replaced_memory = at == catalog.end() ? 0 : inventory_detail::plot_memory(record_metadata->plots.at(at->second));
            inventory_detail::require((at != catalog.end() || record_metadata->plots.size() < limits.max_files) &&
                grow_add(farm_inventory_memory(*record_metadata) - replaced_memory, inventory_detail::plot_memory(plot)) < limits.memory_bytes,
                "typed metadata observations exceed the inventory memory grant");
            if (at != catalog.end()) record_metadata->plots.at(at->second) = std::move(plot);
            else
            {
                record_metadata->plots.push_back(std::move(plot));
                inventory_detail::require(add_plot(record_metadata->plots.size() - 1), "destination coverage index exceeds its bounded memory grant");
            }
            if (record_metadata->version < 3)
                record_metadata->version = std::any_of(record_metadata->roots.begin(), record_metadata->roots.end(), [](auto const& value)
                    { return file_io::has_durable_identity(value.durable); }) ? 2 : 1;
        }
    }
}
} // namespace group_grow::farm
