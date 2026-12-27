// Look up ordinary public groups by their embedded identity within one saved
// destination. A matching header locates the file for the caller's complete
// construction, receipt or manifest audit. It grants no permission to write.
#pragma once
#include "host/GroupEngine.hpp"
#include "host/GroupFarmInventory.hpp"
#include <bitset>
#include <charconv>
#include <cstddef>
#include <cstring>
#include <map>
#include <tuple>

namespace group_grow
{
class GroupOutputIndex
{
    using Root = farm::inventory_detail::RootHandle;
    using Source = farm::inventory_detail::SourceHandle;
    using Path = std::filesystem::path;
    using Key = std::pair<std::array<uint8_t, 32>, uint8_t>;
public:
    struct Observation
    {
        Path path;
        stream_state::Stamp stamp;
        file_io::DurableIdentity native;
        uint64_t links = 0;
        uint16_t members = 0;
        file_io::Stat file{}; // Ordinary ReFS readers retain the full native file ID.
        bool move_pending = false;
        bool needs_external_checkpoint = false;
    };
private:
    enum class Entry { published, staged, legacy_partial, external, reserved, unrecognized };
    struct Candidate
    {
        Observation observed;
        uint8_t k = 0, strength = 0;
        std::vector<uint8_t> memo;
        bool complete_memo = false;
        Entry location = Entry::published;
        std::optional<uint64_t> internal_ordinal;
    };
    std::multimap<Key, Candidate> candidates_, pending_;
    std::bitset<256> collections_;
    uint64_t memory_ = 0;
    bool moves_ = false, root_auxiliary_ = false, nested_auxiliary_ = false;
    Path unreadable_;
    static bool read(int fd, std::span<uint8_t> data, size_t offset)
    {
        while (!data.empty())
        {
            auto const size = file_io::read_at(fd, data.data(), data.size(), offset);
            if (size < 0 && errno == EINTR) continue;
            if (size < 0) throw std::system_error(errno, std::generic_category(), "cannot read public plot header");
            if (!size) return false;
            data = data.subspan(size_t(size)); offset += size_t(size);
        }
        return true;
    }
    // A damaged signature can hide an otherwise identifiable publication.
    // The remaining fields can exclude an assignment, never confirm it.
    static bool possible_group(Header const& header, uint64_t bytes, Entry location)
    {
        return header.magic == PlotGroupFile::MAGIC ||
            (location == Entry::published && header.version == PlotGroupFile::FORMAT_VERSION &&
                pos2gpu::supported_plot_parameters(header.k, header.strength) && header.group_size &&
                header.chunk_index_offset >= sizeof(Header) + header.memo_length && header.chunk_index_offset < bytes);
    }
    // Raw assembly inputs share the group fields through meta_group. Their
    // member index can look like a group size. Check both ends of the raw
    // index on the held file before ruling out a damaged group signature.
    static bool raw_member(int fd, Header const& header, uint64_t bytes)
    {
        if (std::memcmp(&header.magic, PlotFile::MAGIC, sizeof(header.magic)) ||
            header.version != PlotFile::FORMAT_VERSION) return false;
        constexpr auto memo = offsetof(Header, chunk_index_offset);
        auto const index = memo + 1 + reinterpret_cast<uint8_t const*>(&header)[memo];
        std::array<uint64_t, 2> prefix{};
        if (!read(fd, {reinterpret_cast<uint8_t*>(prefix.data()), sizeof(prefix)}, index)) return false;
        auto const [count, first] = prefix;
        if (!count || count > (uint64_t{1} << (header.k - PlotFile::CHUNK_SPAN_RANGE_BITS)) ||
            first != index + sizeof(uint64_t) * (count + 1) || first > bytes ||
            bytes - first < count * sizeof(uint64_t)) return false;
        uint64_t last = 0, length = 0;
        return read(fd, {reinterpret_cast<uint8_t*>(&last), sizeof(last)}, first - sizeof(last)) &&
            last >= first && last <= bytes - sizeof(length) &&
            read(fd, {reinterpret_cast<uint8_t*>(&length), sizeof(length)}, last) &&
            length == bytes - last - sizeof(length);
    }
#ifdef _WIN32
    using GroupFields = std::tuple<std::array<uint8_t, 32>, uint8_t, uint8_t, uint8_t>;
    std::map<GroupFields, Path> unpinned_groups_;
    static GroupFields group_fields(Header const& h) { return {h.group_id.data(), h.meta_group, h.k, h.strength}; }
    // A log or another active plot can share reads while declining the inventory
    // pin. Read the fixed identity fields twice, allowing unrelated payload writes.
    // A shared handle can exclude an assignment but cannot establish a match.
    static bool shared_header(Path const& path, file_io::Stat const& named, Entry location, std::optional<GroupFields>& group)
    {
        auto const use = file_io::FileUse::ordinary;
        int const fd = file_io::open_file(path, file_io::read_only | file_io::no_follow | file_io::close_on_exec, 0600, use);
        if (fd < 0) return false;
        farm::inventory_detail::Handle file(fd);
        file_io::Stat opened{}, current{};
        Header first{}, last{};
        auto const observed = [&](Header& h) { return file_io::read_at(fd, &h, sizeof(h), 0) == file_io::Count(sizeof(h)); };
        if (!observed(first) || file_io::inspect_fd(fd, &opened, use) || !file_io::same_file(opened, named)) return false;
        bool const possible = possible_group(first, opened.st_size, location);
        try
        {
            if (possible && (first.magic == PlotGroupFile::MAGIC || !raw_member(fd, first, opened.st_size)))
                group = group_fields(first);
        }
        catch (std::system_error const&) { return false; }
        if (!observed(last) || first.magic != last.magic ||
            file_io::inspect_link(path, &current, use) || !file_io::same_file(opened, current) ||
            possible != possible_group(last, current.st_size, location)) return false;
        if (first.magic == PlotGroupFile::MAGIC) return group_fields(first) == group_fields(last);
        return !possible || (opened.st_size == current.st_size && !std::memcmp(&first, &last, sizeof(first)));
    }
#endif
public:
    // Fast path for a saved locator. The owning writer still checks its entire
    // index and publication barriers before crediting the file.
    static std::optional<Identity> named_identity(Path const& path)
    {
        auto const use = file_io::FileUse::ordinary;
        file_io::Stat named{};
        if (file_io::inspect_link(path, &named, use) || !file_io::is_regular(named.st_mode)) return {};
        int flags = file_io::read_only | file_io::close_on_exec | file_io::no_follow;
#ifndef _WIN32
        flags |= O_NONBLOCK;
#endif
        int const fd = file_io::open_file(path, flags, 0600, use);
        if (fd < 0) return {};
        farm::inventory_detail::Handle file(fd);
        auto const held = farm::inventory_detail::stat(file, use);
        if (!file_io::same_file(held, named)) return {};
        Identity result;
        auto& h = result.header;
        if (!read(file.fd, {reinterpret_cast<uint8_t*>(&h), sizeof(h)}, 0) || h.magic != PlotGroupFile::MAGIC)
            return {};
        result.memo.resize(h.memo_length);
        if (!read(file.fd, result.memo, sizeof(h))) return {};
        return result;
    }
    static bool matches_named(Path const& path, Identity const& expected)
    {
        auto const value = named_identity(path);
        auto const& h = expected.header;
        return value && value->header.group_id == h.group_id && value->header.k == h.k &&
            value->header.strength == h.strength && value->header.meta_group == h.meta_group && value->memo == expected.memo;
    }
    static std::string ambiguous_partial(Path const& target)
    {
        auto const name = file_io::path_text(target);
        return "Cannot distinguish the sealed group at " + name + ".partial from an older private checkpoint. "
            "If you renamed a finished plot, move it to an unused .gplot name and retry. "
            "If its writer was interrupted, resume the original writer at " + name;
    }
    explicit GroupOutputIndex(Path const& directory, uint64_t memory_limit,
        std::function<bool()> const& cancelled = {}, std::span<Path const> other_roots = {},
        file_io::FileUse use = file_io::FileUse::group, bool include_work = false)
        : root_auxiliary_(!include_work), nested_auxiliary_(!include_work)
    {
        Root root(directory, use);
        auto const root_info = farm::inventory_detail::stat(root.handle, use);
#ifdef __linux__
        auto const mount = farming_mount_id(root.handle.fd);
#endif
        // A negative hint saves two filesystem calls per other destination
        // for each ordinary subdirectory. Confirm every hit with a fresh
        // check, including exact spellings and previously unavailable roots.
        std::unique_ptr<file_io::Stat[]> root_info_cache;
        auto cache_roots = [&] {
#ifdef __linux__
            // FUSE may assign a new inode after forgetting a lookup.
            struct statfs filesystem{};
            if (::fstatfs(root.handle.fd, &filesystem) || uint32_t(filesystem.f_type) == file_io::fuse_magic) return;
#endif
            try { root_info_cache = std::make_unique<file_io::Stat[]>(other_roots.size()); }
            catch (std::bad_alloc const&) { return; }
            for (size_t i = 0; i < other_roots.size(); ++i)
            {
                if (cancelled && cancelled()) throw ConstructionInterrupted{};
                if (file_io::inspect_link(other_roots[i], &root_info_cache[i])) root_info_cache[i] = {};
            }
        };
        bool probed = false;
        auto selected = [&](Path const& path, file_io::Stat const& named, uint64_t room) {
            if (!probed && !other_roots.empty() && other_roots.size() <= room / sizeof(file_io::Stat))
            {
                probed = true;
                cache_roots();
            }
            for (size_t i = 0; i < other_roots.size(); ++i)
            {
                if (other_roots[i] == path) return true;
                if (root_info_cache && root_info_cache[i].st_mode && !file_io::same_file(root_info_cache[i], named)) continue;
                if (publication::same_entry(other_roots[i], path)) return true;
            }
            return false;
        };
        auto remaining = [&](size_t depth) {
            return memory_limit - std::min(memory_limit, memory_ + (depth + 1) * 4096);
        };
        auto charge = [&](uint64_t bytes, size_t depth) {
            require(bytes <= remaining(depth), "public plot identity index exceeds --max-host-ram");
            memory_ += bytes;
            if (root_info_cache && other_roots.size() > remaining(depth) / sizeof(file_io::Stat)) root_info_cache.reset();
        };
        auto observe = [&](Root const& parent, Path const& name, file_io::Stat const& before,
            Path const& logical, Entry location, size_t depth)
        {
            auto const path = parent.path / name;
            auto named = before;
            std::optional<Source> pin;
            try { pin.emplace(parent, file_io::path_text(name), false, false, use); }
            catch (std::runtime_error const&)
            {
#ifdef _WIN32
                std::optional<GroupFields> group;
                if (shared_header(path, named, location, group))
                {
                    if (group && !unpinned_groups_.contains(*group))
                    {
                        charge(sizeof(decltype(unpinned_groups_)::value_type) + 256 +
                            2 * path.native().size() * sizeof(Path::value_type), depth);
                        unpinned_groups_.emplace(*group, path);
                    }
                    return;
                }
#endif
                if (unreadable_.empty()) unreadable_ = path;
                return;
            }
            auto const& source = *pin;
#ifdef __linux__
            if (mount && farming_mount_id(source.handle.fd) != mount) return;
#endif
            auto const held = farm::inventory_detail::stat(source.handle, use);
            auto const stamp = stream_state::stamp(held);
            // The Windows ordinary name probe keeps both ReFS ID halves;
            // grouped recovery may encode those same halves in its saved stamp.
            require(file_io::same_file(held, named), "public plot entry changed before its header was read");
            Header header{};
            std::vector<uint8_t> memo;
            bool complete_memo = false;
            try
            {
                if (!read(source.handle.fd, {reinterpret_cast<uint8_t*>(&header), sizeof(header)}, 0) ||
                    !possible_group(header, stamp.bytes, location)) return;
                if (header.magic != PlotGroupFile::MAGIC)
                {
                    if (raw_member(source.handle.fd, header, stamp.bytes)) return;
                    location = Entry::unrecognized;
                }
                // An interrupted installation can leave its zero-member bootstrap
                // under a random temporary name. It contains no completed work.
                if (location == Entry::reserved && !header.group_size && bootstrap_version(header.version) &&
                    header.chunk_index_offset == sizeof(Header) + header.memo_length &&
                    held.st_size == file_io::Offset(header.chunk_index_offset)) return;
                memo.resize(header.memo_length);
                complete_memo = read(source.handle.fd, memo, sizeof(header));
            }
            catch (std::system_error const&)
            {
                if (unreadable_.empty()) unreadable_ = path;
                return;
            }
            Observation observed{logical, stamp, {}, uint64_t(held.st_nlink), header.group_size, named};
#ifdef __linux__
            if ((include_work || location == Entry::legacy_partial) && location != Entry::external && location != Entry::reserved &&
                publication::linked_move::marked(path)) observed.move_pending = moves_ = true;
#endif
            // Older writers used an adjacent NAME.partial even for a public
            // target without a plot suffix. At the publication boundary its
            // bytes are identical to a finished group renamed by the user.
            std::optional<uint64_t> internal;
            if (location == Entry::legacy_partial)
            {
                auto const target_name = writer_filename(logical);
                if (include_work && parent.path == root.path && target_name.starts_with("grow-group-"))
                    if (auto const original = farming_publication_name(target_name);
                        original && original->job.empty() && !original->member.empty() &&
                        pos2gpu::supported_plot_parameters(header.k, header.strength))
                    {
                        PlotGroupParams const parameters(header.group_id, header.k, header.strength, header.meta_group);
                        if (original->member == group_tools::hex(parameters.get_plot_params_for_index(0).get_plot_id().span()))
                            internal = original->ordinal;
                    }
                if (internal || observed.move_pending || header.version != PlotGroupFile::FORMAT_VERSION || !header.group_size)
                    location = Entry::staged;
                else if (include_work && parent.path == root.path && publication::plot_suffix(logical))
                {
                    // An interrupted external writer can leave a sealed
                    // payload without an ordinal binding. Only its own
                    // checkpoint can prove this is private work. Defer
                    // inspection until the saved identity matches.
                    observed.needs_external_checkpoint = true;
                    location = Entry::staged;
                }
                else observed.path = path;
            }
            if (location == Entry::staged && !include_work) return;
            (void)file_io::capture_durable_identity(source.handle.fd, &observed.native);
            require(stream_state::stamp(farm::inventory_detail::stat(source.handle, use)) == stamp &&
                !file_io::inspect_link(path, &named, use) && file_io::same_file(held, named) && stream_state::stamp(named) == stamp,
                "public plot changed while its header was read");
            charge(sizeof(Candidate) + sizeof(Key) + 256 + memo.capacity() +
                2 * observed.path.native().size() * sizeof(Path::value_type), depth);
            (location == Entry::staged ? pending_ : candidates_).emplace(Key{header.group_id.data(), header.meta_group},
                Candidate{std::move(observed), header.k, header.strength, std::move(memo), complete_memo, location, internal});
            collections_.set(header.meta_group);
        };
        auto external_work = [&](Root const& directory, std::string const& filename)
        {
            auto const suffix = filename.rfind(publication::retired_suffix);
            if (!filename.ends_with(".external") && (suffix == filename.npos ||
                !replot_digest(std::string_view(filename).substr(suffix + publication::retired_suffix.size())))) return false;
#ifdef __linux__
            if (::fgetxattr(directory.handle.fd, "user.xchplot2.external-retired", nullptr, 0) > 0) return true;
#endif
            // A directory with an ordinary .external name can contain public
            // plots. Recognize the actual bounded external-checkpoint prefix.
            return pos2gpu::any_private_entry(directory.path, [&](Path const& name) {
                if (cancelled && cancelled()) throw ConstructionInterrupted{};
                auto const label = writer_filename(name);
                if (label != "checkpoint" && !(label.starts_with("checkpoint.partial.") && label.size() == 25)) return false;
                auto const path = directory.path / name;
                file_io::Stat entry{};
                if (file_io::inspect_link(path, &entry, use))
                {
                    if (errno == ENOENT) return false;
                    if (unreadable_.empty()) unreadable_ = path;
                    return true;
                }
                if (!file_io::is_regular(entry.st_mode)) return false;
                try
                {
                    Source source(directory, file_io::path_text(name), false, false, use);
                    constexpr std::string_view tag = "xchplot2-external-";
                    std::array<uint8_t, 65 + sizeof(uint64_t) + tag.size()> prefix{};
                    if (!read(source.handle.fd, prefix, 0)) return false;
                    std::string_view record(reinterpret_cast<char const*>(prefix.data()), prefix.size());
                    return record[64] == '\n' && replot_digest(record.substr(0, 64)) && record.ends_with(tag);
                }
                catch (std::runtime_error const&)
                {
                    if (unreadable_.empty()) unreadable_ = path;
                    return true;
                }
            });
        };
        auto scan = [&](auto&& self, Root const& parent, size_t depth, bool external) -> void
        {
            require(depth <= 256 && (depth + 1) * 4096 <= memory_limit - std::min(memory_, memory_limit),
                "public plot directory depth exceeds its inspection budget");
            if (root_info_cache && other_roots.size() > remaining(depth) / sizeof(file_io::Stat)) root_info_cache.reset();
            auto visit = [&](Path const& name)
            {
                if (cancelled && cancelled()) throw ConstructionInterrupted{};
                auto const path = parent.path / name;
                file_io::Stat named{};
#ifdef _WIN32
                auto const result = file_io::inspect_link(path, &named, file_io::FileUse::ordinary);
#else
                auto const result = ::fstatat(parent.handle.fd, name.c_str(), &named, AT_SYMLINK_NOFOLLOW);
#endif
                auto& possible_auxiliary = depth ? nested_auxiliary_ : root_auxiliary_;
                if (result || named.st_dev != root_info.st_dev) possible_auxiliary = true;
                if (result && errno == ENOENT) return;
                if (result) { if (unreadable_.empty()) unreadable_ = path; return; }
                if (named.st_dev != root_info.st_dev) return;
                auto const filename = writer_filename(name);
                // Match all names that output_auxiliary might open, including
                // malformed or empty holders. This is only a negative filter.
                auto const kind = farm_metadata_detail::group_work_kind(path, true);
                if (kind == farm_metadata_detail::GroupWork::index || filename.ends_with(".external") ||
                    filename.find(publication::retired_suffix) != filename.npos) possible_auxiliary = true;
                if (file_io::is_directory(named.st_mode))
                {
                    if (include_work && !external && kind == farm_metadata_detail::GroupWork::index)
                    {
                        publication::for_each_entry(parent.path, [](Path const&) { return true; },
                            [&](Path const& logical, Path const& physical)
                            {
                                if (logical == physical || logical.extension() != ".partial" ||
                                    !publication::same_entry(physical.parent_path().parent_path(), path)) return;
                                auto const target = logical.parent_path() / logical.stem();
                                require(file_io::native_path(publication::partial(target)) == physical,
                                    "private group locator changed during discovery");
                                file_io::Stat part{};
                                require(!file_io::inspect_link(physical, &part) && file_io::is_regular(part.st_mode),
                                    "cannot inspect a private group partial");
                                if (part.st_size < file_io::Offset(sizeof(Header))) return;
                                Root work(physical.parent_path());
                                observe(work, physical.filename(), part, target, Entry::staged, depth);
                            });
                    }
                    if (kind != farm_metadata_detail::GroupWork::none ||
                        farming_metadata_namespace(path, true) || selected(path, named, remaining(depth))) return;
                    std::optional<Root> child;
                    try { child.emplace(path, use); }
                    catch (std::runtime_error const&)
                    {
                        if (unreadable_.empty()) unreadable_ = path;
                        return;
                    }
                    require(file_io::same_file(named, farm::inventory_detail::stat(child->handle, use)),
                        "public plot directory changed during discovery");
#ifdef __linux__
                    if (mount && farming_mount_id(child->handle.fd) != mount) return;
#endif
                    // An unrelated or copied checkpoint can share a directory
                    // with a completed group. If its identity matches, do not
                    // call the group missing or publish it from a private holder.
                    try { self(self, *child, depth + 1, external || external_work(*child, filename)); }
                    catch (std::filesystem::filesystem_error const&) {
                        if (unreadable_.empty()) unreadable_ = path;
                    }
                    return;
                }
                if (!file_io::is_regular(named.st_mode)) return;
                if (named.st_size < file_io::Offset(sizeof(Header))) return;
                // These are private publication locators. A completed payload
                // in one of them can still be awaiting its exclusive rename.
                auto const temporary = [&](std::string_view prefix) {
                    if (!filename.starts_with(prefix)) return false;
                    auto const tail = std::string_view(filename).substr(prefix.size());
                    if (tail.size() == 6 &&
                        tail.find_first_not_of("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz") == tail.npos) return true;
                    // Windows uses the decimal value of a random uint64_t in this slot.
                    if (tail.empty() || (tail.size() > 1 && tail.front() == '0')) return false;
                    uint64_t nonce = 0;
                    auto const [end, error] = std::from_chars(tail.data(), tail.data() + tail.size(), nonce);
                    return error == std::errc{} && end == tail.data() + tail.size();
                };
                bool const stage = filename.starts_with(".xchplot2-stage-") && filename.ends_with(".building");
                if (stage && farm::inventory_detail::legacy_inventory_entry(path)) return;
                if (external) { observe(parent, name, named, path, Entry::external, depth); return; }
                if (stage || farming_control_filename(filename) || temporary(".partial.") || temporary("plot.partial."))
                {
                    observe(parent, name, named, path, Entry::reserved, depth);
                    return;
                }
                if (filename.ends_with(".partial"))
                {
                    auto const target = path.parent_path() / path.stem();
                    observe(parent, name, named, target, Entry::legacy_partial, depth);
                    return;
                }
                observe(parent, name, named, path, Entry::published, depth);
            };
#ifdef _WIN32
            try { pos2gpu::for_each_private_entry(parent.path, visit); }
            catch (std::filesystem::filesystem_error const&) { if (unreadable_.empty()) unreadable_ = parent.path; }
#else
            auto const fd = ::dup(parent.handle.fd);
            DIR* entries = fd < 0 ? nullptr : ::fdopendir(fd);
            if (!entries) {
                if (fd >= 0) ::close(fd);
                if (unreadable_.empty()) unreadable_ = parent.path;
                return;
            }
            struct Close { DIR* entries; ~Close() { ::closedir(entries); } } close{entries};
            for (;;)
            {
                errno = 0; auto const* entry = ::readdir(entries);
                if (!entry) { if (errno && unreadable_.empty()) unreadable_ = parent.path; break; }
                std::string_view name(entry->d_name);
                if (name != "." && name != "..") visit(file_io::native_path(name));
            }
#endif
        };
        scan(scan, root, 0, false);
    }
    uint64_t memory_bytes() const { return memory_; }
    Path const& unreadable() const {
#ifdef _WIN32
        if (unreadable_.empty() && !unpinned_groups_.empty()) return unpinned_groups_.begin()->second;
#endif
        return unreadable_;
    }
    size_t size() const { return candidates_.size(); }
    size_t pending_size() const { return pending_.size(); }
    // A negative filter for find() and find_pending(). Unreadable entries
    // still require their regular inventory checks before admitting work.
    std::bitset<256> const& indexed_collections() const { return collections_; }
    bool may_have_auxiliary(Path const& relative) const
    {
        // Ordinary sealed outputs only look for scratch beside the file.
        return (relative.has_parent_path() ? nested_auxiliary_ : root_auxiliary_) ||
            moves_ || !pending_.empty() || !unreadable().empty();
    }
    bool contains_collection(std::array<uint8_t, 32> const& group, uint8_t collection) const
    {
#ifdef _WIN32
        // A collection is occupied regardless of the writer's k or strength.
        auto const active = unpinned_groups_.lower_bound({group, collection, 0, 0});
        if (active != unpinned_groups_.end() && std::get<0>(active->first) == group && std::get<1>(active->first) == collection)
            return true;
#endif
        Key const key{group, collection};
        return candidates_.contains(key) || pending_.contains(key);
    }
    bool has_moves() const { return moves_; }
    std::optional<Observation> find(Identity const& expected) const { return match(candidates_, expected); }
    std::optional<Observation> find_manifest_output(Identity const& expected) const
    {
        auto found = find(expected);
        // A renamed plot may be hidden while its new owner grows it. Its
        // checkpoint prevents regeneration but cannot satisfy the manifest.
        if (!found)
            if (auto work = match(pending_, expected))
                throw std::runtime_error("Group construction is pending at " + file_io::path_text(work->path) +
                    ". Resume the original grow or batch job there before retrying this manifest");
        Path const* blocked = !found && !unreadable_.empty() ? &unreadable_ : nullptr;
#ifdef _WIN32
        if (auto const active = unpinned_groups_.find(group_fields(expected.header)); active != unpinned_groups_.end())
            blocked = &active->second;
#endif
        if (blocked) throw std::runtime_error("cannot locate the saved plot while " + file_io::path_text(*blocked) +
            " cannot be inspected; close any writer using it or restore read access and retry");
        return found;
    }
    // Private bytes can identify the original construction target for its
    // writer. They cannot establish visibility or satisfy a publication.
    std::optional<Observation> find_pending(Identity const& expected, uint64_t ordinal) const { return match(pending_, expected, false, ordinal); }
    std::optional<Observation> move_entry(Identity const& expected, bool work, uint64_t ordinal) const
    { return match(work ? pending_ : candidates_, expected, true, ordinal); }
private:
    std::optional<Observation> match(std::multimap<Key, Candidate> const& entries, Identity const& expected, bool moves = false,
        std::optional<uint64_t> ordinal = {}) const
    {
        auto const& h = expected.header;
        Key const key{h.group_id.data(), h.meta_group};
        auto const [first, end] = entries.equal_range(key);
        std::optional<Observation> found;
        Path const* reserved = nullptr;
        for (auto entry = first; entry != end; ++entry)
        {
            auto const& candidate = entry->second;
            auto const& plot = candidate.observed;
            if (h.k != candidate.k || h.strength != candidate.strength) continue;
            if (candidate.location == Entry::reserved)
            {
                if (!candidate.complete_memo || candidate.memo == expected.memo) reserved = &plot.path;
                continue;
            }
            require(candidate.complete_memo, "truncated group memo at a possible saved plot location " +
                file_io::path_text(plot.path) + ". Preserve this file and restore the original from backup");
            if (expected.memo != candidate.memo) continue;
            require(candidate.location != Entry::unrecognized, "A file with the expected group identity has an unrecognized header at " +
                file_io::path_text(plot.path) + ". Preserve it outside the destination, then restore a verified backup or resume the saved job.");
            require(!candidate.internal_ordinal || candidate.internal_ordinal == ordinal,
                "The sealed partial at " + file_io::path_text(plot.path) + ".partial has a different ordinal from its saved assignment. "
                "If you renamed a finished group, move it to an unused .gplot name and retry. Otherwise resume its original writer");
            require(candidate.location != Entry::external, "Found the saved group inside an external checkpoint directory at " +
                file_io::path_text(plot.path) + ". If you moved a finished plot there, return it to a public path in its saved "
                "destination and retry. Leave the checkpoint with its original writer");
            if (candidate.location == Entry::legacy_partial)
                throw std::runtime_error(ambiguous_partial(plot.path.parent_path() / plot.path.stem()));
            require(moves || !plot.move_pending, "an interrupted group move at " + file_io::path_text(plot.path) +
                " needs its original writer. Resume the saved job to finish publishing it");
            require(plot.links == 1 || (moves && plot.move_pending && plot.links == 2),
                "the expected group has multiple links at " + file_io::path_text(plot.path) +
                ". Preserve the files and leave one public name for this assignment before resuming");
            if (found) throw std::runtime_error("multiple public groups match the same saved identity at " +
                file_io::path_text(found->path) + " and " + file_io::path_text(plot.path) +
                ". Preserve both copies and keep only the intended original in the selected destinations before resuming");
            found = plot;
        }
        if (!found && reserved && !moves)
        {
            // A random temporary name has no binding to a writer. It cannot
            // replace a proven public file or obstruct its real private stage.
            auto const [start, stop] = pending_.equal_range(key);
            bool const owned = std::any_of(start, stop, [&](auto const& item) {
                auto const& work = item.second;
                return work.complete_memo && work.memo == expected.memo && work.k == h.k && work.strength == h.strength;
            });
            require(owned, "Found the saved group under a reserved working name at " + file_io::path_text(*reserved) +
                ". If you renamed a finished plot, move it to an unused .gplot name in this destination and retry. "
                "Let any active writer finish. If this is an abandoned working file, preserve it outside the destination and resume its original job");
        }
        return found;
    }
};
} // namespace group_grow
