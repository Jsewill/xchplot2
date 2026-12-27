#include "host/GroupScratch.hpp"
#include "host/GroupFarmFilterSchedule.hpp"
#include "host/GroupPolicy.hpp"
#include <iostream>
#include <random>

using namespace group_grow;
namespace fs = std::filesystem;
constexpr uint64_t unit = 4096;

template<class Operation> void rejected(Operation operation, std::string const& message)
{
    bool failed = false;
    try { operation(); } catch (std::exception const&) { failed = true; }
    require(failed, message);
}
ScratchRoot root(fs::path const& path, std::string filesystem, std::vector<std::string> drives,
                 bool nonrotating = false, uint64_t available = 100 * unit)
{
    auto value = ScratchRoot::inspect(path);
    value.device = {std::move(filesystem), std::move(drives), nonrotating};
    value.backing.clear(); // These fixtures supply synthetic filesystem identities.
    value.available_bytes = available; value.alignment = unit; value.file_limit = 1024 * unit;
    return value;
}
uint64_t quota(ExternalConfig const& config)
{
    uint64_t bytes = 0; for (auto const& grant : config.scratch) bytes = grow_add(bytes, grant.capacity_bytes); return bytes;
}
void shared_capacity(fs::path const& directory)
{
    auto a = root(directory / "a", "shared", {"one"});
    auto b = root(directory / "b", "shared", {"one"});
    auto alias = a; alias.directory = (directory / "alias-a").string();
    ScratchPool pool({a, b, alias}, 10 * unit, 60 * unit);
    require(pool.try_reserve_output(0, a, 20 * unit) && pool.try_reserve_output(1, b, unit), "shared output reservation failed");
    rejected([&] { (void)pool.grant(0, unit, unit, unit, 2); }, "fresh grant preceded saved ownership admission");
    pool.seal_recovery();
    auto first = pool.grant(0, 80 * unit, unit, unit, 2);
    require(first && first->scratch.size() == 1 && quota(*first) == 60 * unit,
        "aliases or sibling directories multiplied filesystem space or the scratch cap");
    auto const memory = pool.memory_bytes();
    require(!pool.grant(1, 20 * unit, 10 * unit, unit, 2) && pool.memory_bytes() == memory,
        "failed grant retained a partial capacity lease");
    require(pool.available_for_output(0, a) == 29 * unit && !pool.try_reserve_output(0, a, 30 * unit),
        "scratch and final-output obligations used independent free-space ledgers");
    require(pool.try_reserve_output(0, a, 29 * unit), "joint output/scratch admission omitted available bytes");
    pool.release_scratch_after_cleanup(0);
    auto second = pool.grant(1, 60 * unit, 60 * unit, unit, 2);
    require(second && quota(*second) == 60 * unit, "durably cleaned fresh scratch was not available to the next owner");
    pool.cancel(1); pool.cancel(0);

    ScratchPool preserved({a}, 10 * unit, 60 * unit);
    preserved.preserve(a, 20 * unit);
    require(preserved.try_reserve_output(0, a, 20 * unit), "preserved-file output reservation failed");
    preserved.seal_recovery();
    auto capped = preserved.grant(0, 60 * unit, unit, unit, 2);
    require(capped && quota(*capped) == 40 * unit && preserved.available_for_output(0, a) == 50 * unit,
        "retired occupancy was ignored by the scratch cap or credited as reclaimable space");
    preserved.cancel(0);
}
void backing_capacity(fs::path const& directory)
{
    std::string const volume = "btrfs:00112233-4455-6677-8899-aabbccddeeff";
    std::string const identity = "9123683e:00112233445566778899aabbccddeeff:101:100";
    auto const subvolume = volume + ":subvol:257";
    require(capacity_detail::same_saved_volume(volume, identity, subvolume) &&
        capacity_detail::same_saved_volume(subvolume, identity, volume) &&
        !capacity_detail::same_saved_volume(volume, identity, volume + ":subvol:256") &&
        !capacity_detail::same_saved_volume(volume, "9123683e:00112233445566778899aabbccddeef0:101:100", subvolume),
        "changing Btrfs quota accounting lost a native directory or accepted a different subvolume");
    std::map<std::string, uint64_t> free{{"small", 20}, {"large", 100}, {"other", 75}};
    std::map<std::string, std::vector<BackingCapacity>> limits{
        {"small", {{"pool", 80}}}, {"large", {{"pool", 80}}}};
    share_backing_capacity(free, limits);
    require(free.at("small") == 20 && free.at("large") == 60 && free.at("other") == 75,
        "a small dataset quota stranded shared space or reduced an independent destination");
    free = {{"small", 100}, {"large", 100}};
    limits = {{"small", {{"pool", 60, true, 10, 1, 2}}}, {"large", {{"pool", 60, true, 5, 1, 1}}}};
    share_backing_capacity(free, limits);
    require(free.at("small") == 25 && free.at("large") == 35, "two thin volumes spent the same mirror or stripe capacity");
    require(thin_allocation_room(limits.at("small")) == 40 &&
        !thin_allocation_room(std::array<BackingCapacity, 1>{{{"thin", {}, true}}}), "thin credit assumed discard or lost committed space");
    free = {{"first", 100}, {"second", 100}};
    limits = {{"first", {{"volume", {}}, {"quota", 12}}}, {"second", {{"volume", {}}}}};
    share_backing_capacity(free, limits);
    require(free.at("first") == 12 && free.at("second") == 88, "a nested quota stranded space on a sibling volume");
    free = {{"a", 90}, {"b", 90}, {"c", 90}};
    limits = {{"a", {{"volume", {}}, {"subgroup", 30}}}, {"b", {{"volume", {}}, {"subgroup", 30}}},
        {"c", {{"volume", {}}}}};
    share_backing_capacity(free, limits);
    require(free.at("a") == 15 && free.at("b") == 15 && free.at("c") == 60,
        "a shared parent quota stranded space outside its group");
    BackingCapacity guaranteed{"pool", 30};
    guaranteed.reservations = {{"parent", 60}};
    limits = {{"a", {guaranteed}}, {"b", {guaranteed}}, {"c", {{"pool", 30}}}};
    limits.at("a").front().reservations.push_back({"ref:a", 12});
    free = {{"a", 100}, {"b", 90}, {"c", 30}};
    share_backing_capacity(free, limits);
    require(free.at("a") == 52 && free.at("b") == 40 && free.at("c") == 10,
        "a reserved subtree or a private refreservation was credited to the wrong destination");
    for (auto& [fs, backing] : limits) backing.front().available.reset();
    free = {{"a", 72}, {"b", 60}, {"c", 0}};
    share_backing_capacity(free, limits);
    require(free.at("a") == 42 && free.at("b") == 30 && free.at("c") == 0,
        "unreported pool space counted a shared guarantee a second time");
#ifdef __linux__
    StorageDevice zfs; zfs.pool_id = "zfs:1234";
    storage_detail::ZfsDatasetSpaces datasets;
    datasets["tank"] = {0, 100, 400, 0, 0, 0};
    datasets["tank/farm"] = {100, 4, 12, 16, 0, 0};
    datasets["tank/farm/a"] = datasets["tank/farm/b"] = {64, 0, 64, 0, 0, 0};
    datasets["tank/c"] = {0, 0, 400, 0, 0, 0};
    auto dataset = [&](char const* name) { zfs.zfs_dataset = name; return zfs_dataset_backing(zfs, datasets); };
    limits = {{"b", dataset("tank/farm/b")}, {"c", dataset("tank/c")}, {"a", dataset("tank/farm/a")}};
    free = {{"a", 64}, {"b", 64}, {"c", 400}};
    share_backing_capacity(free, limits);
    require(free.at("a") == 48 && free.at("b") == 48 && free.at("c") == 304,
        "a ZFS parent quota was ignored or its private refquota was applied to children");
    datasets["tank"] = {0, 120, 16, 16, 0, 0};
    datasets["tank/farm"] = {100, 40, 16, 0, 80, 0};
    datasets["tank/farm/a"] = {64, 16, 48, 0, 32, 8};
    auto const prepaid = dataset("tank/farm/a");
    require(prepaid.size() == 3 && !prepaid[0].available && prepaid[0].unreserved(72) == 8 &&
        prepaid[1].available == 60 && prepaid[1].unreserved(72) == 48 &&
        prepaid[2].available == 48 && prepaid[2].unreserved(72) == 64,
        "ZFS reservations were debited at the wrong ancestor or the root refquota limited the whole pool");
    datasets["tank/farm"].reset();
    auto const hidden = dataset("tank/farm/b");
    require(hidden.size() == 3 && !hidden[1].available && hidden[1].pool == "zfs-dataset:tank/farm",
        "an inaccessible ZFS parent lost its shared capacity limit");
    auto const hidden_parent = dataset("tank/farm");
    require(hidden_parent.size() == 2 && hidden_parent[1].pool == hidden[1].pool,
        "files directly in an inaccessible parent dataset escaped the children's shared limit");
    auto const group = directory / "quota";
    fs::create_directory(group);
    for (auto const& [name, value] : std::map<std::string, int>{{"limit_flags", 3}, {"max_referenced", 900},
        {"referenced", 700}, {"max_exclusive", 750}, {"exclusive", 500}, {"rsv_data", 30},
        {"rsv_meta_pertrans", 10}, {"rsv_meta_prealloc", 5}}) std::ofstream(group / name) << value;
    require(capacity_detail::qgroup_room(group) == 155, "Btrfs quota omitted a reservation or used the larger limit");
    std::ofstream(group / "referenced") << 905;
    require(capacity_detail::qgroup_room(group) == 0, "exhausted Btrfs quota underflowed");
    std::ofstream(group / "limit_flags") << 0;
    require(!capacity_detail::qgroup_room(group), "unlimited Btrfs quota suppressed usable space");
#endif
    require(capacity_detail::thin_available("7 2/10 4/10 - rw discard_passdown queue_if_no_space -", "8:1 8:2 128 0") == 6 * 65536 &&
        capacity_detail::thin_available("7 10/10 4/10 - rw", "8:1 8:2 128 0") == 0 &&
        capacity_detail::thin_available("7 2/10 4/10 - rw discard queue needs_check", "8:1 8:2 128 0") == 0 &&
        !capacity_detail::thin_available("invalid", ""), "thin-pool status accepted exhausted metadata, invalid units or an unhealthy pool");

    auto a = root(directory / "a", "volume-a", {"drive-a"});
    auto b = root(directory / "b", "volume-b", {"drive-b"});
    a.backing = b.backing = {{"shared allocation", 90 * unit, true}};
    ScratchPool pool({a, b}, 0);
    require(pool.try_reserve_output(0, a, 65 * unit) && !pool.try_reserve_output(1, b, 26 * unit) &&
        pool.try_reserve_output(1, b, 25 * unit), "scratch and output reservations exceeded shared physical capacity");
    require(pool.try_reserve_output_up_to(1, b, unit, 80 * unit) == 25 * unit,
        "bounded output overbooked a different filesystem sharing the same backing");
    pool.seal_recovery();
    pool.cancel(1); pool.cancel(0);
    require(pool.available_for_output(2, b) == 90 * unit, "released storage failed to return to the shared pool");
    a.device.rotating = b.device.rotating = true;
    for (size_t width : {1, 2})
    {
        ScratchPool shared({a, b}, 0);
        require(shared.try_reserve_output(0, a, 20 * unit), "shared-pool output reservation failed");
        shared.seal_recovery();
        auto request = [&](uint64_t minimum, bool preview, size_t probes = 0)
        { return shared.grant(0, 80 * unit, minimum, unit, 2, false, 0, 0, width, 1, {}, preview, probes); };
        require(!request(80 * unit, true) && !request(80 * unit, false) && !request(80 * unit, true, 2),
            "a single scratch request spent the same backing space twice");
        auto preview = request(70 * unit, true);
        require(preview && quota(*preview) == 70 * unit && shared.available_for_output(1, b) == 70 * unit,
            "a rejected or previewed shared-pool grant retained capacity");
        auto grant = request(70 * unit, false);
        require(grant && quota(*grant) == 70 * unit && grant->striped == (width > 1) &&
            !shared.available_for_output(1, b) && shared.available_for_output(1, b, true) == 70 * unit,
            "partial scratch admission lost the backing limit or the queued writer's cleanup credit");
        ScratchPool recovered({a, b}, 0);
        require(recovered.try_reserve_output(0, a, 20 * unit), "shared-pool recovery output reservation failed");
        recovered.restore(0, *grant, std::vector<uint64_t>(grant->scratch.size()));
        recovered.seal_recovery();
        require(!recovered.available_for_output(1, b, true), "a queued writer borrowed a restored shared-pool grant");
        shared.release_scratch_after_cleanup(0);
        require(shared.available_for_output(1, b) == 70 * unit, "scratch cleanup stranded shared backing");
    }
    auto c = root(directory / "c", "volume-c", {"drive-c"}, false, 80 * unit);
    c.device.rotating = true;
    {
        // The output adds a second limit on A's pool. Adding a different
        // filesystem can reallocate the ledger, but must not change the
        // other pool's available space or spend the same reservation twice.
        auto left = a, right = b, independent = c;
        left.backing.push_back({"child", 75 * unit});
        right.backing = {{"child", 75 * unit}, {"other", 60 * unit}};
        independent.backing = {{"unrelated", 45 * unit}};
        ScratchPool growing({left}, 0);
        require(growing.try_reserve_output(0, left, 30 * unit), "initial quota reservation failed");
        growing.seal_recovery();
        require(growing.try_reserve_output_up_to(1, right, unit, 80 * unit) == 45 * unit &&
            growing.try_reserve_output_up_to(2, independent, unit, 80 * unit) == 45 * unit &&
            !growing.available_for_output(3, left), "nested backing limits changed during discovery");
        growing.cancel(0);
        require(growing.available_for_output(3, left) == 30 * unit && growing.available_for_output(3, right) == 15 * unit &&
            !growing.available_for_output(3, independent), "backing reservations leaked between independent volumes");
    }
    ScratchPool striped({a, b, c}, 0);
    require(striped.try_reserve_output(0, root(directory / "d", "target", {"target"}), unit),
        "independent output reservation failed");
    striped.seal_recovery();
    auto balanced = striped.grant(0, 150 * unit, 150 * unit, unit, 2, false, 0, 0, 3);
    require(balanced && balanced->striped && quota(*balanced) == 150 * unit && !striped.available_for_output(1, a) &&
        striped.available_for_output(1, c) == 20 * unit, "a constrained stripe failed to use independent spare capacity");
    guaranteed.available = 5 * unit; guaranteed.reservations = {{"parent", 70 * unit}};
    a.backing = b.backing = {guaranteed};
    ScratchPool reserved({a}, 0);
    require(reserved.try_reserve_output(0, a, 60 * unit), "one child could not draw on its entire subtree reservation");
    require(reserved.available_for_output(1, b) == 15 * unit && !reserved.try_reserve_output(1, b, 16 * unit) &&
        reserved.try_reserve_output(1, b, 15 * unit), "a newly added sibling spent an outstanding scratch or output grant twice");
    reserved.seal_recovery(); reserved.cancel(0);
    require(reserved.available_for_output(1, b) == 75 * unit, "unused reserved space did not return to the active child");
    ScratchPool subtree({a, b}, 0);
    require(subtree.try_reserve_output(0, a, 10 * unit), "subtree output reservation failed");
    subtree.seal_recovery();
    auto grant = subtree.grant(0, 100 * unit, unit, unit, 2, false, 0, 0, 2);
    require(grant && quota(*grant) == 65 * unit, "a stripe reused the same parent dataset reservation");
}

void whole_file_placement(fs::path const& directory)
{
    FilePlacement p; p.pool = FilePlacement::Pool::mergerfs; p.identified = true;
    p.branches = {{"a", 10, 30, 20, 100}, {"b", 20, 40, 35, 55}};
    p.policy = FilePlacement::Policy::most;
    require(p.file_room() == 40 && p.file_room({{20, 30}}) == 55 &&
        p.file_room({{10, 16}}) == 46 && p.file_room({{99, 100}}) == 40,
        "planning combined backing branches, exceeded a format limit or credited the wrong disk");
    std::optional<uint64_t> disk;
    require(p.file_room({}, {}, {{20, 20}}, &disk) == 30 && disk == 10, "previous outputs failed to affect the branch choice");
    require(p.file_room({}, {}, {}, &disk, 0, {{20, 20}}) == 20 && disk == 20,
        "an outstanding write incorrectly changed which drive the share would choose");
    require(p.file_room({{20, 30}}, {}, {}, &disk, 10) == 55 && disk == 20,
        "space for companion files was deducted from the filesystem file-size limit");
    p.policy = FilePlacement::Policy::first;
    require(p.file_room() == 30 && p.file_room({}, 20) == 40, "first-found policy moved an already placed plot");
    p.policy = FilePlacement::Policy::least;
    require(p.file_room({{20, 100}}) == 30 && !p.accepts_file(directory / "absent", 41, {{10, 10}}, true),
        "an uncertain policy authorized deletion using another branch's space");
    p.identified = false;
    require(!p.accepts_file(directory / "absent", 41, {}, true) && p.accepts_file(directory / "absent", 41, {}, false),
        "hidden placement approved early deletion or prevented ordinary construction");
#ifdef __linux__
    std::istringstream shares("[other]\nuseCache=\"no\"\n[\"plots\"]\nuseCache=\"only\"\ncachePool=\"nvme\"\n");
    auto const share = placement_detail::unraid_share(shares, "plots");
    require(share.accepts("nvme", false) && !share.accepts("cache", false) && !share.accepts("disk1", true),
        "Unraid selected an unrelated pool or included the array in a pool-only share");
    std::istringstream secondary("[plots]\nuseCache=\"no\"\ncachePool2=\"nvme\"\n");
    auto const only_pool = placement_detail::unraid_share(secondary, "plots");
    require(only_pool.accepts("nvme", false, true) && !only_pool.accepts("cache", false, true) &&
        !only_pool.accepts("disk1", true, true), "Unraid lost the only configured pool on an array-free server");
    std::istringstream array("[plots]\nuseCache=\"no\"\ninclude=\"disk1,disk3\"\nexclude=\"disk3\"\n");
    auto const disks = placement_detail::unraid_share(array, "plots");
    require(disks.accepts("disk1", true) && !disks.accepts("disk2", true) && !disks.accepts("disk3", true),
        "Unraid ignored the native share allocation restrictions");
    std::istringstream mounts("42 1 0:24 / /mnt/tank rw shared:2 - zfs main/plots rw\n43 1 0:25 / /mnt/a\\040b rw - fuse.mergerfs mergerfs rw\n");
    auto const mount = farming_mount_info(mounts, 43);
    require(mount && mount->point == "/mnt/a b" && mount->type == "fuse.mergerfs", "pooled mount identity or escaped path lost");
#endif
}
void output_adjustment(fs::path const& directory)
{
    auto a = root(directory / "a", "shared", {"one"});
    ScratchPool pool({a}, 0);
    require(pool.try_reserve_output(0, a, 80 * unit), "fresh destination reservation failed"); pool.seal_recovery();
    require(!pool.grant(0, 40 * unit, 40 * unit, unit, 2), "shared scratch overcommitted a destination peak");
    require(pool.try_reserve_output(0, a, 60 * unit), "fresh output could not make room for useful scratch");
    auto grant = pool.grant(0, 40 * unit, 40 * unit, unit, 2);
    require(grant && quota(*grant) == 40 * unit, "joint fresh output and scratch capacity was not admitted");
    auto sibling = root(directory / "b", "shared", {"one"}, false, 20 * unit);
    (void)pool.available_for_output(1, sibling); pool.release_scratch_after_cleanup(0);
    require(pool.available_for_output(1, sibling) == 40 * unit,
        "later directory discovery charged the job's own growth a second time");
}
void bounded_output(fs::path const& directory)
{
    auto a = root(directory / "a", "shared", {"one"});
    auto b = root(directory / "b", "shared", {"one"});
    ScratchPool pool({a, b}, 10 * unit);
    require(pool.try_reserve_output(0, a, 15 * unit, 5 * unit) &&
        pool.try_reserve_output(1, b, 20 * unit, 0, true), "could not reserve existing output");
    ExternalConfig scratch{{{b.directory, 10 * unit}}, unit, 2};
    std::array<uint64_t, 1> occupied{4 * unit};
    pool.restore(1, scratch, occupied);
    auto const earlier = pool.available_for_output(0, a);
    a.available_bytes -= unit;
    require(earlier == 69 * unit && !pool.try_reserve_output(0, a, earlier),
        "exact reservation ignored a newer free-space observation");
    require(pool.try_reserve_output_up_to(0, a, 15 * unit, earlier) == earlier - unit,
        "bounded output lost physical credit, headroom, sibling space, or saved scratch");
    a.available_bytes -= 2 * unit;
    require(!pool.try_reserve_output_up_to(0, a, earlier - unit, earlier) &&
        pool.try_reserve_output_up_to(0, a, 15 * unit, earlier) == earlier - 3 * unit,
        "bounded output did not absorb a decline below its previous flexible grant");
    require(!pool.try_reserve_output_up_to(0, a, 15 * unit, 14 * unit) &&
        !pool.try_reserve_output_up_to(1, b, 0, 19 * unit) &&
        !pool.try_reserve_output_up_to(0, a, 0, 5 * unit - 1) &&
        pool.try_reserve_output_up_to(1, b, 20 * unit, UINT64_MAX) == 20 * unit,
        "a failed bounded grant reduced a saved peak, lost allocated blocks, or changed another lease");
    pool.seal_recovery();
    ScratchPool empty({a}, a.available_bytes);
    require(empty.try_reserve_output_up_to(0, a, 0, UINT64_MAX) == 0 &&
        !empty.try_reserve_output_up_to(0, a, 1, UINT64_MAX), "zero room did not honor the requested minimum");
}
void saved_capacity(fs::path const& directory)
{
    auto scratch = root(directory / "a", "scratch", {"scratch-drive"}, false, 10 * unit);
    auto target = root(directory / "c", "target", {"target-drive"});
    ScratchPool pool({scratch}, 0, 100 * unit);
    require(pool.try_reserve_output(0, target, 20 * unit, 5 * unit, true), "saved output physical credit was rejected");
    ExternalConfig saved{{{scratch.directory, 80 * unit}}, unit, 2};
    std::array<uint64_t, 1> occupied{75 * unit}; pool.restore(0, saved, occupied);
    require(pool.try_reserve_output(1, target, unit), "second output reservation failed"); pool.seal_recovery();
    require(!pool.try_reserve_output(0, target, 19 * unit, 5 * unit), "saved output reservation was silently reduced");
    require(!pool.grant(1, 6 * unit, 6 * unit, unit, 2), "saved scratch's remaining physical obligation was not retained");
    require(pool.available_for_output(2, scratch, true) == pool.available_for_output(2, scratch),
        "a future output counted preserved scratch as reclaimable capacity");
    rejected([&] { pool.cancel(0); }, "saved ownership could be cancelled before durable cleanup");
    pool.release_scratch_after_cleanup(0);
    auto next = pool.grant(1, 80 * unit, 80 * unit, unit, 2);
    require(next && quota(*next) == 80 * unit, "cleaned saved physical allocation was not returned to the ledger");
    pool.release_after_cleanup(0, 10 * unit);
    require(pool.available_for_output(1, target) == 95 * unit, "completed output net growth was not retained");
    pool.cancel(1);

    ScratchPool cap({scratch}, 0, 64 * unit);
    require(cap.try_reserve_output(0, target, 20 * unit, 5 * unit, true), "saved cap fixture output failed");
    cap.restore(0, saved, occupied);
    rejected([&] { cap.seal_recovery(); }, "saved grants exceeded the aggregate user scratch cap");

    ScratchPool no_credit({scratch}, 0);
    require(no_credit.try_reserve_output(0, target, unit), "no-credit fixture output failed");
    std::array<uint64_t, 1> sparse{unit}; no_credit.restore(0, saved, sparse);
    rejected([&] { no_credit.seal_recovery(); }, "logical scratch occupancy was credited as physical allocation");

    // Physical allocation can outlast the writer's trim and exceed the
    // logical grant. Charge net growth against the original free snapshot.
    ScratchPool rounded({target}, 10 * unit);
    require(rounded.try_reserve_output(0, target, 20 * unit, 5 * unit, true) &&
        rounded.try_reserve_output(1, target, 70 * unit), "shared destinations were not admitted");
    rounded.seal_recovery();
    rounded.release_after_cleanup(0, 32 * unit);
    require(!rounded.try_reserve_output(2, target, unit) &&
        rounded.available_for_output(1, target) == 70 * unit,
        "extra retained allocation was discarded or erased the sibling's grant");
    rounded.release_after_cleanup(1, 10 * unit);
    require(rounded.available_for_output(2, target) == 53 * unit,
        "released sibling or restored allocation credit was counted twice");
}
void saved_only_roots(fs::path const& directory)
{
    auto saved_root = root(directory / "a", "saved-ssd", {"ssd"}, true);
    auto enabled = root(directory / "b", "enabled-hdd", {"hdd"});
    auto target = root(directory / "c", "target", {"target"});
    ScratchPool pool({saved_root, enabled}, 0);
    require(pool.try_reserve_output(0, target, unit, 0, true) &&
        pool.try_reserve_output(1, target, unit) && pool.try_reserve_output(2, target, unit),
        "saved-only root output reservation failed");
    ExternalConfig saved{{{saved_root.directory, 20 * unit}}, unit, 2};
    std::array<uint64_t, 1> occupied{unit}; pool.restore(0, saved, occupied);
    std::array<fs::path, 1> allowed{enabled.directory}; pool.restrict_grants(allowed); pool.seal_recovery();
    require(pool.offers_scratch(enabled.device.filesystem) && !pool.offers_scratch(saved_root.device.filesystem) &&
        !pool.offers_scratch(target.device.filesystem), "queued outputs lent space outside the fresh scratch policy");
    require(pool.try_io(0).has_value(), "restricting fresh grants blocked saved scratch recovery");
    auto next = pool.grant(1, 20 * unit, unit, unit, 2, true);
    require(next && next->scratch.size() == 1 && next->scratch[0].directory == enabled.directory,
        "new job selected a faster saved-only root outside the enabled policy");
    pool.release_scratch_after_cleanup(0);
    require(!pool.grant(2, 90 * unit, 90 * unit, unit, 2, true),
        "released saved-only root became eligible when enabled storage could not fit");
    rejected([&] { pool.restrict_grants(allowed); }, "fresh root policy changed after sealing admission");
    pool.cancel(2); pool.cancel(1); pool.release_after_cleanup(0, 0);

    ScratchPool aliases({saved_root}, 0);
    require(aliases.try_reserve_output(0, target, unit), "allowed alias output reservation failed");
    std::array<fs::path, 1> alias{directory / "alias-a"}; aliases.restrict_grants(alias); aliases.seal_recovery();
    require(aliases.grant(0, unit, unit, unit, 2).has_value(), "enabled scratch alias lost its original directory grant");

    ScratchPool frozen({saved_root, enabled}, 0);
    require(frozen.try_reserve_output(0, target, unit, 0, true) && frozen.try_reserve_output(1, target, unit),
        "independent saved-scratch output reservation failed");
    frozen.restore(0, saved, occupied); frozen.restrict_grants({}); frozen.seal_recovery();
    require(frozen.try_io(0).has_value() && !frozen.grant(1, unit, unit, unit, 2),
        "independent scratch restriction blocked exact recovery or spent an unavailable writer's possible quota");
    frozen.release_scratch_after_cleanup(0);
    require(!frozen.grant(1, unit, unit, unit, 2), "local scratch cleanup reopened unaccounted shared storage grants");

    ScratchPool journals({saved_root}, 0);
    journals.reserve_metadata(saved_root, 20 * unit, 5 * unit);
    require(journals.try_reserve_output(0, saved_root, 20 * unit), "metadata-protected output reservation failed");
    journals.seal_recovery();
    auto bounded = journals.grant(0, 100 * unit, unit, unit, 2);
    require(bounded && quota(*bounded) == 65 * unit,
        "scratch borrowed the durable journal's unused replacement allowance or credited allocated metadata twice");
    rejected([&] { journals.reserve_metadata(saved_root, unit, 0); }, "journal promise changed after scratch admission");
}
void saved_aliases(fs::path const& directory)
{
    auto a = root(directory / "a", "shared", {"one"});
    auto b = root(directory / "b", "shared", {"one"});
    auto target = root(directory / "c", "target", {"target"});
    ScratchPool pool({a, b}, 0, 64 * unit);
    require(pool.try_reserve_output(0, target, unit), "saved alias output failed");
    ExternalConfig shared{{{a.directory, 40 * unit}, {b.directory, 40 * unit}}, unit, 2};
    std::array<uint64_t, 2> occupied{30 * unit, 30 * unit}; pool.restore(0, shared, occupied);
    rejected([&] { pool.seal_recovery(); }, "saved sibling scratch roots bypassed the filesystem cap");

    ScratchPool alias({a}, 0);
    ExternalConfig duplicate{{{a.directory, 20 * unit}, {(directory / "alias-a").string(), 20 * unit}}, unit, 2};
    std::array<uint64_t, 2> duplicate_allocated{10 * unit, 10 * unit};
    rejected([&] { alias.restore(0, duplicate, duplicate_allocated); }, "aliased saved scratch earned duplicate physical credit");
    ExternalConfig missing{{{b.directory, 20 * unit}}, unit, 2};
    std::array<uint64_t, 1> one{unit};
    rejected([&] { alias.restore(1, missing, one); }, "an unsupplied saved scratch directory was admitted");
}
void topology(fs::path const& directory, bool nonrotating, bool unknown)
{
    auto scratch = root(directory / "a", "scratch", unknown ? std::vector<std::string>{} : std::vector<std::string>{"ssd"}, nonrotating);
    auto first = root(directory / "c", "target-a", {"hdd-a"});
    auto second = root(directory / "d", "target-b", {"hdd-b"});
    auto shared_destination = root(directory / "e", "target-partition", {"hdd-a"});
    auto scratch_destination = root(directory / "f", "scratch-partition", {"ssd"}, true);
    ScratchPool pool({scratch}, 0);
    require(pool.try_reserve_output(0, first, unit) && pool.try_reserve_output(1, second, unit) &&
        pool.try_reserve_output(2, shared_destination, unit) && pool.try_reserve_output(3, scratch_destination, unit),
        "topology output reservations failed");
    require(!pool.try_reserve_output(4, first, UINT64_MAX), "inactive output fixture unexpectedly reserved capacity");
    ScratchPool const& view = pool;
    require(!view.io_compatible(0, 1) && !view.target_io_compatible(second.device, 0),
        "I/O compatibility preceded saved ownership admission");
    pool.seal_recovery();
    require(pool.grant(0, 30 * unit, 30 * unit, unit, 2).has_value() &&
        pool.grant(1, 30 * unit, 30 * unit, unit, 2).has_value(), "shared scratch quotas failed");
    auto const memory = pool.memory_bytes(), capacity = pool.available_for_output(0, first);
    bool const compatible = nonrotating && !unknown;
    require(view.target_io_compatible(second.device, 0) == !unknown &&
        !view.target_io_compatible(shared_destination.device, 0) && !view.target_io_compatible(scratch_destination.device, 0) &&
        !view.target_io_compatible(second.device, 4) && !view.target_io_compatible(second.device, 5),
        "a lane journal must exclude aliased, unbound or unknown drives and admit an independent target");
    require(view.io_compatible(0, 1) == compatible && view.io_compatible(1, 0) == compatible,
        "full I/O compatibility disagreed with shared scratch topology");
    require(!view.io_compatible(0, 2) && !view.io_compatible(2, 0) &&
        !view.io_compatible(0, 3) && !view.io_compatible(3, 0),
        "full I/O compatibility ignored shared output or scratch-versus-output resources");
    require(!view.io_compatible(0, 0) && !view.io_compatible(0, 4) && !view.io_compatible(4, 0) &&
        !view.io_compatible(0, 5) && !view.io_compatible(5, 0),
        "I/O compatibility admitted a duplicate, absent or unreserved output owner");
    require(pool.memory_bytes() == memory && pool.available_for_output(0, first) == capacity,
        "I/O compatibility changed resource ownership or capacity");
    auto first_io = pool.try_io(0); require(first_io.has_value(), "first I/O lease failed");
    require(view.io_compatible(0, 1) == compatible, "a live full lease changed snapshot compatibility");
    auto second_io = pool.try_io(1);
    require(second_io.has_value() == (nonrotating && !unknown), "scratch topology sharing policy was not enforced");
    require(!pool.try_io(2), "different partitions of a destination drive ran concurrently");
    require(!pool.try_io(3), "scratch-vs-destination overlap was allowed on shared SSD storage");
    rejected([&] { pool.release_scratch_after_cleanup(0); }, "active I/O ownership was released");
    first_io.reset();
    if (!second_io) second_io = pool.try_io(1);
    require(second_io.has_value(), "serialized scratch did not become available after completion");
    second_io.reset();
    require(pool.try_io(2).has_value(), "ordinary destination remained blocked after I/O completion");
    pool.cancel(0); pool.cancel(1); pool.cancel(2); pool.cancel(3); pool.cancel(4);
}
void staged_topology(fs::path const& directory, bool nonrotating, bool unknown)
{
    auto scratch = root(directory / "a", "scratch", unknown ? std::vector<std::string>{} :
        std::vector<std::string>{"scratch"}, nonrotating);
    auto target = root(directory / "c", "target", {"target"});
    auto sibling = root(directory / "d", "target-partition", {"target"});
    ScratchPool pool({scratch}, 0);
    require(pool.try_reserve_output(0, target, unit) && pool.try_reserve_output(1, sibling, unit) &&
        pool.try_reserve_output(2, sibling, unit), "staging output reservations failed");
    rejected([&] { (void)pool.try_stage_io(0); }, "staging preceded saved ownership admission");
    pool.seal_recovery();
    require(pool.grant(0, 20 * unit, 20 * unit, unit, 2).has_value() &&
        pool.grant(1, 20 * unit, 20 * unit, unit, 2).has_value(), "staging scratch grants failed");
    require(!pool.try_stage_io(2), "an owner without external scratch obtained a staging lease");
    auto const before = pool.available_for_output(0, target);
    auto packed = pool.try_io(0); require(packed.has_value(), "packing lease failed");
    require(!pool.try_io(1), "ordinary writers sharing an output drive ran concurrently");
    auto staged = pool.try_stage_io(1);
    require(staged.has_value() == (nonrotating && !unknown),
        "staging and packing ignored shared scratch topology");
    require(!pool.io_compatible(0, 1) && !pool.io_compatible(1, 0),
        "a live stage lease weakened the query's full-output exclusion");
    packed.reset();
    if (staged)
    {
        packed = pool.try_io(0);
        require(packed.has_value(), "packing behind an independent staging lease was asymmetric");
        packed.reset();
        std::optional<ScratchPool::IoLease> moved(std::move(staged)); staged.reset();
        rejected([&] { pool.cancel(1); }, "a moved staging lease lost its owner exclusion");
        rejected([&] { pool.release_scratch_after_cleanup(1); }, "active staging scratch was released");
        rejected([&] { (void)pool.try_reserve_output(1, sibling, 2 * unit); }, "active staging output was resized");
        rejected([&] { (void)pool.try_io(1); }, "staging owner obtained overlapping lease modes");
        moved.reset();
    }
    auto first = pool.try_stage_io(0);
    require(first.has_value() == !unknown, "staging admitted unknown or rejected independent scratch");
    if (first)
    {
        auto second = pool.try_stage_io(1);
        require(second.has_value() == nonrotating, "staging owners shared rotating bulk scratch");
        require(!pool.io_compatible(0, 1) && !pool.io_compatible(1, 0),
            "live stage modes changed full I/O compatibility");
    }
    first.reset();
    require(pool.available_for_output(0, target) == before, "I/O phase leases changed capacity reservations");
    require(pool.try_io(1).has_value(), "staging completion did not restore ordinary I/O admission");
    pool.cancel(0); pool.cancel(1); pool.cancel(2);
}
void staged_aliases(fs::path const& directory)
{
    auto scratch = root(directory / "a", "scratch", {"scratch"}, true);
    auto other_scratch = root(directory / "b", "other-scratch", {"other"}, true);
    auto target = root(directory / "c", "target", {"target"});
    auto scratch_target = root(directory / "d", "scratch-target", {"scratch"}, true);
    auto mixed_target = root(directory / "e", "mixed-target", {"target", "scratch"});
    auto unknown_target = root(directory / "f", "unknown-target", {});
    ScratchPool pool({scratch, other_scratch}, 0);
    for (auto const& [owner, output] : std::array<std::pair<uint64_t, ScratchRoot>, 5>{{
        {0, target}, {1, target}, {2, scratch_target}, {3, mixed_target}, {4, unknown_target}}})
        require(pool.try_reserve_output(owner, output, unit), "staging alias output reservation failed");
    std::array<uint64_t, 1> occupied{0};
    pool.restore(0, {{{other_scratch.directory, 10 * unit}}, unit, 2}, occupied);
    pool.restore(1, {{{scratch.directory, 10 * unit}}, unit, 2}, occupied);
    pool.restore(2, {{{other_scratch.directory, 10 * unit}}, unit, 2}, occupied);
    pool.restore(3, {{{scratch.directory, 10 * unit}}, unit, 2}, occupied);
    pool.restore(4, {{{scratch.directory, 10 * unit}}, unit, 2}, occupied);
    pool.seal_recovery();
    require(!pool.try_stage_io(3), "partially overlapping stage target and scratch were treated as independent");
    require(!pool.try_stage_io(4), "unknown staging target was treated as independent");
    auto first = pool.try_stage_io(1); require(first.has_value(), "alias fixture staging lease failed");
    require(!pool.try_io(2) && !pool.try_stage_io(2), "another output overlapped staging bulk scratch");
    require(!pool.try_io(3) && !pool.try_io(4), "mixed or unknown output bypassed staging scratch exclusion");
    first.reset();
    auto packed = pool.try_io(2); require(packed.has_value(), "reverse alias packing lease failed");
    require(!pool.try_stage_io(1), "staging bulk scratch overlapped another active output");
    packed.reset();
    // A staging target also cannot disturb another owner's bulk scratch.
    auto ordinary = pool.try_io(1); require(ordinary.has_value(), "reverse scratch alias lease failed");
    require(!pool.try_stage_io(2), "staging metadata target overlapped another owner's scratch");
    ordinary.reset();
    for (uint64_t owner = 0; owner < 5; ++owner) pool.release_after_cleanup(owner, 0);
}
void saved_staging(fs::path const& directory)
{
    auto scratch = root(directory / "a", "scratch", {"scratch"}, true);
    auto target = root(directory / "c", "target", {"target"});
    ScratchPool pool({scratch}, 0);
    ExternalConfig saved{{{scratch.directory, 20 * unit}}, unit, 2};
    std::array<uint64_t, 1> occupied{unit};
    for (uint64_t owner : {0u, 1u})
    {
        require(pool.try_reserve_output(owner, target, 2 * unit, unit, true), "saved staging output failed");
        pool.restore(owner, saved, occupied);
    }
    pool.seal_recovery();
    auto packed = pool.try_io(0); auto staged = pool.try_stage_io(1);
    require(packed && staged, "saved consecutive owners could not resume pack and independent staging");
    rejected([&] { pool.release_after_cleanup(0, unit); }, "packing owner was released before joining I/O");
    rejected([&] { pool.cancel(1); }, "saved staging owner was cancelled before cleanup");
    packed.reset(); pool.release_after_cleanup(0, unit);
    rejected([&] { pool.release_after_cleanup(1, unit); }, "earlier cleanup released the following owner's lease");
    staged.reset(); pool.release_after_cleanup(1, unit);
}
void staged_distributed(fs::path const& directory)
{
    auto first = root(directory / "a", "first-scratch", {"first"});
    auto second = root(directory / "b", "second-scratch", {"second"});
    auto target = root(directory / "c", "target", {"target"});
    ScratchPool pool({first, second}, 0);
    for (uint64_t owner : {0u, 1u, 2u})
        require(pool.try_reserve_output(owner, target, unit), "distributed staging output failed");
    std::array<uint64_t, 1> occupied{0}; std::array<uint64_t, 2> both{0, 0};
    pool.restore(0, {{{first.directory, 10 * unit}}, unit, 2}, occupied);
    pool.restore(1, {{{second.directory, 10 * unit}}, unit, 2}, occupied);
    pool.restore(2, {{{first.directory, 10 * unit}, {second.directory, 10 * unit}}, unit, 2}, both);
    pool.seal_recovery();
    auto packed = pool.try_io(0); auto staged = pool.try_stage_io(1);
    require(packed && staged, "independent rotating scratch could not stage beside a shared-target pack");
    require(!pool.try_stage_io(2), "a partially shared rotating scratch grant bypassed exclusion");
    packed.reset(); staged.reset();
    auto first_stage = pool.try_stage_io(0); auto second_stage = pool.try_stage_io(1);
    require(first_stage && second_stage, "independent rotating staging owners were needlessly serialized");
    first_stage.reset(); second_stage.reset();
    for (uint64_t owner : {0u, 1u, 2u}) pool.release_after_cleanup(owner, 0);
}
void distributed(fs::path const& directory)
{
    auto a = root(directory / "a", "scratch-a", {"drive-a"}, false, 40 * unit);
    auto b = root(directory / "b", "scratch-b", {"drive-b"}, false, 40 * unit);
    auto output = root(directory / "c", "target", {"target"});
    ScratchPool pool({a, b}, 0);
    require(pool.try_reserve_output(0, output, unit) && pool.try_reserve_output(1, output, unit), "distributed output reservation failed");
    pool.seal_recovery(); auto first = pool.grant(0, 30 * unit, 30 * unit, unit, 2);
    require(first && first->scratch.size() == 1 && first->scratch[0].directory == a.directory,
        "fresh grants needlessly claimed every physical scratch drive");
    auto next = pool.grant(1, 30 * unit, 30 * unit, unit, 2);
    require(next && quota(*next) == 30 * unit && next->scratch.size() == 1 && next->scratch[0].directory == b.directory,
        "a second owner shared rotating scratch while an independent drive was available");
}
void automatic_storage(fs::path const& directory)
{
    auto hdd = root(directory / "a", "hdd", {"hdd"});
    auto ssd = root(directory / "b", "ssd", {"ssd"}, true);
    auto target = root(directory / "c", "target", {"target"}, true);
    ScratchPool preferred({hdd, ssd}, 0);
    require(preferred.try_reserve_output(0, target, unit), "automatic output reservation failed");
    preferred.seal_recovery(); auto grant = preferred.grant(0, 20 * unit, unit, unit, 2, true, 8);
    require(grant && grant->scratch.size() == 1 && grant->scratch[0].directory == ssd.directory,
        "automatic scratch selected rotating storage ahead of a supplied SSD");
    require(grant->fan_in == 2 && grant->packing_inputs == 8,
        "SSD run retention changed compaction arity or ignored the admitted reader set");
    ScratchPool slower({hdd}, 0);
    require(slower.try_reserve_output(0, target, unit), "slower scratch output reservation failed");
    slower.seal_recovery();
    require(!slower.grant(0, 20 * unit, unit, unit, 2, true), "automatic scratch slowed a known SSD destination");
    auto rotating = slower.grant(0, 20 * unit, unit, unit, 2, false, 8);
    require(rotating && rotating->packing_inputs == rotating->fan_in,
        "explicit rotating scratch ignored the storage choice or expanded its reader set");
    auto rotating_target = target; rotating_target.device.nonrotating = false;
    for (auto const [buffers, readers] : {std::pair{16ull, 2u}, {64ull, 4u}, {128ull, 8u}, {1024ull, 8u}})
    {
        ScratchPool buffered({hdd}, 0);
        require(buffered.try_reserve_output(0, rotating_target, unit), "buffered HDD output reservation failed");
        buffered.seal_recovery();
        auto retained = buffered.grant(0, 20 * unit, unit, unit, 2, true, 8, buffers * 1024 * 1024);
        require(retained && retained->fan_in == 2 && retained->packing_inputs == readers,
            "HDD run retention ignored its reader buffer or changed compaction arity");
    }
    auto unknown = ssd; unknown.device.drives.clear();
    ScratchPool unclassified({unknown}, 0);
    require(unclassified.try_reserve_output(0, target, unit), "unknown scratch output reservation failed");
    unclassified.seal_recovery(); auto conservative = unclassified.grant(0, 20 * unit, unit, unit, 2, true, 8, 128ull * 1024 * 1024);
    require(conservative && conservative->packing_inputs == conservative->fan_in,
        "unknown scratch expanded its reader set");
}
void guards(fs::path const& directory)
{
    auto a = root(directory / "a", "scratch", {"one"});
    ScratchPool pool({a}, 0);
    fs::rename(directory / "a", directory / "old-a"); fs::create_directory(directory / "a");
    rejected([&] { pool.restrict_grants(std::array{directory / "a"}); }, "fresh scratch accepted a replacement at the supplied path");
    rejected([&] { pool.restrict_grants(std::array{directory / "old-a"}); }, "matching alias masked a replaced scratch root");
    rejected([&] { pool.seal_recovery(); }, "replaced scratch root was accepted before modification");
    fs::remove(directory / "a"); fs::rename(directory / "old-a", directory / "a");
}
void unavailable_roots(fs::path const& directory)
{
    auto spent = root(directory / "a", "spent", {"ssd"}, true);
    auto file_limited = root(directory / "b", "small", {"small"}); file_limited.file_limit = unit;
    auto coarse = root(directory / "c", "coarse", {"coarse"}); coarse.alignment = 2 * unit;
    auto ready = root(directory / "d", "ready", {"ready"});
    ScratchPool pool({spent, file_limited, coarse, ready}, 0, 2 * unit);
    require(pool.try_reserve_output(0, root(directory / "e", "first", {"first"}), unit, 0, true) &&
        pool.try_reserve_output(1, root(directory / "f", "second", {"second"}), unit), "offline scratch output reservation failed");
    ExternalConfig saved{{{spent.directory, 2 * unit}}, 2 * unit, 2};
    pool.restore(0, saved, std::array<uint64_t, 1>{unit}); pool.seal_recovery();
    auto active = pool.try_io(0); require(active.has_value(), "saved scratch lease failed");

    // The saved grant consumes the SSD cap. Neither the small file limit
    // nor the larger allocation unit can accommodate the next request.
    for (std::string name : {"a", "b", "c", "d"}) fs::rename(directory / name, directory / ("old-" + name));
    fs::create_directory(directory / "a");
    auto grant = [&](bool preview) { return pool.grant(1, unit, unit, 2 * unit, 2, false, 0, 0, 1, SIZE_MAX, {}, preview); };
    rejected([&] { grant(true); }, "a missing eligible scratch root was accepted");
    fs::rename(directory / "old-d", directory / "d");
    for (bool preview : {true, false})
    {
        auto next = grant(preview);
        require(next && next->scratch.size() == 1 && next->scratch.front().directory == ready.directory && quota(*next) == unit,
            "an ineligible offline root blocked an independent scratch grant");
    }
    require(pool.try_io(1).has_value(), "independent scratch was blocked by the earlier lease");
    active.reset();
    rejected([&] { pool.try_io(0); }, "saved I/O accepted a replacement on a fully reserved drive");
    rejected([&] { pool.try_stage_io(0); }, "saved staging accepted a replacement on a fully reserved drive");
    fs::remove(directory / "a");
    for (std::string name : {"a", "b", "c"}) fs::rename(directory / ("old-" + name), directory / name);
    require(pool.try_io(0).has_value(), "reconnected scratch lost its saved grant");
}
void sustained_writes(fs::path const& directory)
{
    auto a = root(directory / "a", "cached", {"ssd-a"}, true);
    auto b = root(directory / "b", "steady", {"ssd-b"}, true);
    auto target = root(directory / "c", "target", {"target"});
    ScratchPool pool({a, b}, 0); pool.set_io_governor({});
    require(pool.try_reserve_output(0, target, unit), "cannot reserve sustained-write fixture output");
    pool.seal_recovery();
    auto const writes = pool.bandwidth_feedback();
    auto grant = [&](uint64_t amount)
    { return pool.grant(0, amount, amount, unit, 2, true, 0, 0, 1, SIZE_MAX, {}, true); };
    auto first = [&](ScratchRoot const& disk)
    {
        auto choice = grant(20 * unit);
        return choice && choice->scratch.front().directory == disk.directory && !choice->io_governor;
    };
    constexpr uint64_t mib = 1024 * 1024;
    auto const earlier = DiskIoGovernor::Clock::now() - std::chrono::seconds(30);
    for (auto gap : {0u, 5u, 10u})
        writes->observe_durable_write(a.device, 8 * mib, 350'000'000, 1'000'000, earlier + std::chrono::seconds(gap));
    writes->observe_durable_write(a.device, 8 * mib, 1'000'000, 1'000'000);
    require(!writes->write_ns_per_byte(a.device) && first(a), "separate short cache bursts changed cold scratch routing");
    writes->observe_durable_write(b.device, 128 * mib, 999'000'000, 1'000'000);
    require(first(a), "an unmeasured SSD lost its ordinary production trial");
    writes->observe_durable_write(a.device, 128 * mib, 20'000'000, 5'000'000'000);
    auto const slow = writes->write_ns_per_byte(a.device), steady = writes->write_ns_per_byte(b.device);
    writes->observe_durable_write(a.device, 8 * mib, 1'000'000, 1'000'000);
    require(slow > steady && first(b), "a slow flush behind cached writes did not move scratch to the faster writer");
    auto alias = a.device; alias.filesystem = "other-partition";
    require(writes->write_ns_per_byte(alias) == slow && !writes->status().farming_known && !writes->status().pressured,
        "sustained write service lost its physical writer or manufactured reader pressure");
    auto full = grant(150 * unit);
    require(full && full->scratch.size() == 2 && quota(*full) == 150 * unit,
        "a slow writer's capacity was excluded from a larger grant");
    ExecutionWork mixed; mixed.destination = 10; mixed.destination_bytes = 1024 * mib;
    mixed.price_destination_writes(slow);
    require(mixed.destination == 10, "write service priced a read-only workload");
    mixed.destination_write_bytes = 128 * mib;
    mixed.price_destination_writes(slow);
    require(mixed.destination == mixed.destination_write_bytes * slow, "writer scheduling omitted the sustained write floor");
    std::array<ExecutionReady, 2> ready{{{0}, {1}}};
    ready[0].write_ns_per_byte = slow; ready[1].write_ns_per_byte = steady;
    require(execution_generation_order(ready) == 1, "new work did not prefer an otherwise equal faster destination");
    ready[0].deferrals = ready.size();
    require(execution_generation_order(ready) == 0, "a slow destination lost its turn");

    a.device.nonrotating = b.device.nonrotating = false;
    a.device.rotating = b.device.rotating = true; a.device.zoned = true;
    auto cached_output = target; cached_output.device.nonrotating = true;
    ScratchPool mixed_media({b}, 0); mixed_media.set_io_governor({});
    require(mixed_media.try_reserve_output(0, cached_output, unit), "cannot reserve cached output fixture");
    mixed_media.seal_recovery();
    auto mixed_feedback = mixed_media.bandwidth_feedback();
    mixed_feedback->observe_durable_write(cached_output.device, 128 * mib, 20'000'000, 5'000'000'000);
    mixed_feedback->observe_durable_write(b.device, 128 * mib, 999'000'000, 1'000'000);
    auto measured_choice = mixed_media.grant(0, 20 * unit, 20 * unit, unit, 2, true);
    require(measured_choice && measured_choice->scratch.front().directory == b.directory,
        "a cached SSD output excluded a measured faster scratch disk");
    for (bool alone : {false, true})
    {
        ScratchPool spindles(alone ? std::vector{a} : std::vector{a, b}, 0);
        spindles.set_io_governor({});
        require(spindles.try_reserve_output(0, target, unit), "cannot reserve zoned fixture output");
        spindles.seal_recovery();
        for (unsigned width : {1u, 2u})
        {
            auto choice = spindles.grant(0, 20 * unit, 20 * unit, unit, 2, true, 0, 0, width, 1, {}, true);
            require(choice && quota(*choice) == 20 * unit && choice->scratch.size() == 1 &&
                choice->scratch.front().directory == (alone ? a.directory : b.directory),
                "cold zoned scratch displaced a conventional disk or stranded the sole writer");
        }
        auto observed = spindles.bandwidth_feedback();
        observed->observe_transfer(a.device, 128 * mib, 300'000'000, DiskIoGovernor::Transfer::read);
        require(!observed->write_ns_per_byte(a.device), "a read-only transfer established a durable write price");
    }
}
void headroom(fs::path const& directory)
{
    auto full = root(directory / "a", "full", {"one"}, false, unit);
    auto output = root(directory / "c", "target", {"two"});
    ScratchPool pool({full}, 2 * unit);
    require(!pool.try_reserve_output(0, full, 4 * unit, 4 * unit, true),
        "saved physical credit bypassed filesystem headroom");
    require(pool.try_reserve_output(1, output, unit), "an unused full temp filesystem blocked another destination");
    pool.seal_recovery(); require(!pool.grant(1, unit, unit, unit, 2), "scratch used filesystem headroom");
}
void many_owners(fs::path const& directory)
{
    auto scratch = root(directory / "a", "shared-ssd", {"ssd"}, true, 1024 * unit);
    ScratchPool pool({scratch}, 0); pool.seal_recovery();
    std::vector<ScratchPool::IoLease> leases;
    for (uint64_t i = 0; i < 64; ++i)
    {
        auto const path = directory / ("destination-" + std::to_string(i)); fs::create_directory(path);
        auto target = root(path, "filesystem-" + std::to_string(i), {"drive-" + std::to_string(i)});
        require(pool.try_reserve_output(i, target, unit), "many-owner output admission failed");
        require(pool.grant(i, unit, unit, unit, 2).has_value(), "many-owner shared SSD grant failed");
        auto lease = pool.try_io(i); require(lease.has_value(), "independent final writers could not share known SSD scratch");
        leases.push_back(std::move(*lease));
    }
    require(pool.memory_bytes() > sizeof(ScratchPool), "pool metadata allocations were omitted from RAM accounting");
    leases.clear();
    for (uint64_t i = 0; i < 64; ++i)
    {
        pool.cancel(i); auto const path = directory / ("destination-" + std::to_string(i));
        require(fs::is_empty(path), "many-owner admission wrote an output"); fs::remove(path);
    }
}
void ssd_backlog(fs::path const& directory)
{
    auto a = root(directory / "a", "scratch-a", {"ssd-a"}, true, 1024 * unit);
    auto alias = root(directory / "b", "scratch-partition", {"ssd-a"}, true, 1024 * unit);
    auto b = root(directory / "e", "scratch-b", {"ssd-b"}, true, 1024 * unit);
    auto target = root(directory / "c", "output", {"output"});
    ScratchPool pool({a, alias, b}, 0);
    require(pool.try_reserve_output(0, target, unit) && pool.try_reserve_output(1, target, unit),
        "SSD backlog fixture output admission failed");
    pool.seal_recovery();
    auto first = pool.grant(0, 20 * unit, 20 * unit, unit, 2);
    auto next = pool.grant(1, 20 * unit, 20 * unit, unit, 2);
    require(first && next && first->scratch.front().directory == a.directory && next->scratch.front().directory == b.directory,
        "SSD routing ignored a physical sibling's reserved backlog");
    pool.cancel(0); pool.cancel(1);

    ScratchPool balanced({a, b}, 0); balanced.seal_recovery();
    uint64_t a_bytes = 0, b_bytes = 0;
    for (uint64_t i = 0; i < 60; ++i)
    {
        auto const path = directory / ("balanced-destination-" + std::to_string(i)); fs::create_directory(path);
        auto output = root(path, "balanced-filesystem-" + std::to_string(i), {"balanced-drive-" + std::to_string(i)});
        require(balanced.try_reserve_output(i, output, unit), "many-destination backlog output admission failed");
        auto grant = balanced.grant(i, unit, unit, unit, 2);
        require(grant && quota(*grant) == unit, "backlog ranking changed an exact capacity grant");
        if (grant->scratch.front().directory == a.directory) a_bytes += quota(*grant);
        else if (grant->scratch.front().directory == b.directory) b_bytes += quota(*grant);
        else throw std::runtime_error("backlog routing selected an unsupplied root");
        require(a_bytes <= b_bytes + unit && b_bytes <= a_bytes + unit,
            "known independent SSD reservations did not balance conservatively");
    }
    for (uint64_t i = 0; i < 60; ++i)
    {
        balanced.cancel(i); fs::remove(directory / ("balanced-destination-" + std::to_string(i)));
    }

    a.device.drives.clear(); b.device.drives.clear();
    ScratchPool unknown({a, b}, 0);
    require(unknown.try_reserve_output(0, target, unit) && unknown.try_reserve_output(1, target, unit),
        "unknown backlog fixture output admission failed");
    unknown.seal_recovery();
    require(unknown.grant(0, unit, unit, unit, 2).has_value(), "unknown first grant failed");
    auto fallback = unknown.grant(1, unit, unit, unit, 2);
    require(fallback && fallback->scratch.front().directory == a.directory,
        "unknown scratch acquired an invented physical routing advantage");
    auto io = unknown.try_io(0);
    require(io && !unknown.try_io(1), "backlog ranking weakened unknown-resource I/O exclusion");
    io.reset(); unknown.cancel(0); unknown.cancel(1);
}
void rotating_aliases(fs::path const& directory)
{
    // Exercise the same conflicts on a small stripe and after enough
    // independent HDDs to index the earlier candidates.
    auto target = root(directory, "output", {"output"});
    for (size_t count : {0u, 32u})
    {
        std::vector<ScratchRoot> disks{root(directory / "a", "first", {"left", "right"})};
        disks.front().device.aliases = {"lun"};
        for (size_t i = 0; i < count; ++i)
        {
            auto const name = "independent-" + std::to_string(i);
            fs::create_directory(directory / name);
            disks.push_back(root(directory / name, name, {name}));
        }
        disks.push_back(root(directory / "b", "first", {"other"}));
        disks.push_back(root(directory / "c", "array", {"spare", "right"}));
        disks.push_back(root(directory / "d", "alternate", {"path"}));
        disks.back().device.aliases = {"unused", "lun"};
        // A rejected array does not claim its other leaves. Drive names
        // and persistent aliases also occupy separate namespaces.
        disks.push_back(root(directory / "e", "next", {"spare", "lun"}));
        disks.back().device.aliases = {"unused", "left"};
        disks.push_back(root(directory / "f", "duplicate", {"final"}));
        disks.back().device.aliases = {"unused"};
        for (auto& disk : disks) disk.device.rotating = true;
        ScratchPool pool(disks, 0);
        require(pool.try_reserve_output(0, target, unit), "rotating alias output reservation failed");
        pool.seal_recovery();
        auto grant = pool.grant(0, 100 * unit, 100 * unit, unit, 2, false, 0, 0, disks.size());
        require(grant && grant->striped && quota(*grant) == 100 * unit && grant->scratch.size() == count + 2 &&
            grant->scratch.front().directory == disks.front().directory && grant->scratch.back().directory == disks[disks.size() - 2].directory,
            "a rotating stripe duplicated a filesystem, drive or alias or excluded an independent spindle");
    }
}
void rotating_bandwidth(fs::path const& directory)
{
    std::vector<ScratchRoot> disks;
    for (std::string name : {"a", "b", "c", "d"})
    {
        disks.push_back(root(directory / name, name, {name}));
        disks.back().device.rotating = true;
    }
    auto first = root(directory / "e", "output-1", {"output-1"});
    auto second = root(directory / "f", "output-2", {"output-2"});
    {
        // The first stream borrows the second output's spindle. Its idle
        // network time can overlap generation onto a different scratch HDD.
        ScratchPool lent(disks, 0);
        require(lent.try_reserve_output(0, first, unit) && lent.try_reserve_output(1, disks[0], 0),
            "lent target reservations failed");
        std::array<uint64_t, 1> empty{0};
        lent.restore(0, ExternalConfig{{{disks[0].directory, 20 * unit}}, unit, 2}, empty);
        lent.seal_recovery();
        require(!lent.separate_receive_scratch(1, 0) && !lent.try_reserve_output(1, disks[0], 90 * unit) &&
            lent.try_reserve_output(1, disks[0], 70 * unit), "a receiver counted space already lent to the other stream");
        auto next = lent.grant(1, 10 * unit, 10 * unit, unit, 2, true, 4, unit, 2, 1);
        require(next && lent.separate_receive_scratch(1, 0) && !lent.separate_receive_scratch(0, 1) &&
            !lent.io_compatible(1, 0), "receiving for a lent target requires disjoint scratch and distinct writers");
        auto writing = lent.try_io(0);
        require(writing && !lent.try_io(1), "overlapping physical writes escaped the full I/O lease");
        writing.reset();
        require(bool(lent.try_io(1)), "the receiver could not write during a network wait");
    }
    ScratchPool probe(disks, 0);
    require(probe.try_reserve_output(0, first, unit), "probe output reservation failed");
    for (size_t i = 1; i < disks.size(); ++i)
        require(probe.try_reserve_output(i, disks[i - 1], unit), "queued writer reservation failed");
    probe.seal_recovery();
    auto const room = probe.available_for_output(0, first);
    auto const ordinary = probe.grant(0, 16 * unit, 16 * unit, unit, 2, true, 4, unit, 2, 1, {}, true);
    require(ordinary && ordinary->scratch.size() == 2 &&
        std::any_of(ordinary->scratch.begin(), ordinary->scratch.end(), [&](auto const& part)
        { return part.directory == disks.back().directory; }),
        "an ordinary stripe delayed two queued writers when an equally fast unreserved HDD had room");
    auto const candidate = probe.grant(0, 16 * unit, 16 * unit, unit, 2, true, 4, unit, 1, 1, {}, true, true);
    require(candidate && candidate->scratch.size() == 1 && candidate->scratch.front().directory == disks.back().directory &&
        probe.scratch_devices(0).empty() && probe.available_for_output(0, first) == room &&
        probe.scratch_devices(*candidate).front().drives == disks.back().device.drives,
        "pricing an optional route claimed capacity or included an already queued writer in its stripe");
    auto const commit = probe.grant(0, 16 * unit, 16 * unit, unit, 2, true, 4, unit, 4, 1, {}, false, true);
    require(commit && commit->scratch.front().directory == candidate->scratch.front().directory &&
        probe.try_io(1).has_value(), "the optional receiver stranded a ready writer after its checked grant");
    require(!probe.grant(1, 120 * unit, 120 * unit, unit, 2, true, 4, unit, 4, 1, {}, true, true),
        "a narrow optional grant occupied extra spindles to meet its capacity request");
    for (size_t count : {4u, 16u})
    {
        std::vector<ScratchRoot> roots;
        for (size_t i = 0; i < count; ++i)
        {
            auto const name = "cold-hdd-" + std::to_string(i);
            fs::create_directory(directory / name);
            roots.push_back(root(directory / name, name, {name}));
            roots.back().device.rotating = true;
        }
        ScratchPool cold(roots, 0);
        for (size_t i = 0; i < count; ++i)
            require(cold.try_reserve_output(i, roots[i], unit), "cold receiver output reservation failed");
        cold.seal_recovery();
        require(cold.try_reserve_output(1, roots[1], 0) && cold.deferred_output_room(1) == cold.available_for_output(1, roots[1]) &&
            !cold.deferred_output_room(0) && !cold.deferred_output_room(count),
            "deferred output forecast lost available space or counted an unregistered or funded destination");
        auto const late = cold.grant(0, 16 * unit, 16 * unit, unit, 2, true, 4, unit, count, 2, {}, true, 1);
        auto const preview = cold.grant(0, 16 * unit, 16 * unit, unit, 2, true, 4, unit, count, 2, {}, true, 6);
        require(late && late->scratch.size() == 1 && late->scratch.front().directory == roots[0].directory &&
            preview && preview->scratch.size() == (count == 16 ? 2 : 1) && cold.scratch_devices(0).empty(),
            "cold probes failed to distinguish spare bandwidth from a live or tightly provisioned receiver");
        auto const admitted = cold.grant(0, 16 * unit, 16 * unit, unit, 2, true, 4, unit, count, 2, {}, false, 6);
        auto const same_grant = [](auto const& a, auto const& b)
        { return a.directory == b.directory && a.capacity_bytes == b.capacity_bytes; };
        require(admitted && std::equal(admitted->scratch.begin(), admitted->scratch.end(),
            preview->scratch.begin(), preview->scratch.end(), same_grant) && quota(*admitted) == 16 * unit &&
            cold.io_compatible(0, 1) && cold.io_compatible(0, 2) && cold.try_io(1),
            "a cold scratch trial changed after pricing or occupied a peer's writer");
        for (size_t i = 1; i < count; ++i)
        {
            require(cold.try_reserve_output(i, roots[i], 0), "cannot defer an idle output for the forecast");
            auto const room = cold.available_for_output(i, roots[i]);
            require(cold.deferred_output_room(i) == (cold.io_compatible(0, i) ? room : 0),
                "deferred work hid a slow transfer on a spindle still needed by another receiver");
            require(cold.try_reserve_output(i, roots[i], unit), "forecast claimed the deferred destination");
        }
        for (size_t i = 1; i < 3; ++i)
        {
            auto const next = cold.grant(i, 16 * unit, 16 * unit, unit, 2, true, 4, unit, count, 1, {}, false, 2 * (3 - i));
            require(next && next->scratch.size() == (count == 16 ? 2 : 1) && cold.io_compatible(0, i) &&
                (i == 1 || cold.io_compatible(1, i)), "later cold receivers lost their share of independent HDD bandwidth");
        }
    }
    auto observe = std::make_shared<DiskIoGovernor>(DiskIoGovernor::Sampler{});
    ScratchPool pool(disks, 0); pool.set_io_governor(observe);
    for (size_t i = 0; i < disks.size(); ++i) observe->observe_transfer(disks[i].device, (4 - i) * unit, unit);
    require(pool.try_reserve_output(0, first, unit) && pool.try_reserve_output(1, second, unit), "HDD output admission failed");
    pool.seal_recovery();
    auto a = pool.grant(0, 50 * unit, 50 * unit, unit, 2, false, 0, 0, 4, 2);
    auto b = pool.grant(1, 50 * unit, 50 * unit, unit, 2, false, 0, 0, 4, 1);
    auto check = [&](ExternalConfig const& grant, size_t root, uint64_t bytes)
    { return std::any_of(grant.scratch.begin(), grant.scratch.end(), [&](auto const& part)
        { return part.directory == disks[root].directory && part.capacity_bytes == bytes; }); };
    require(a && b && a->striped && b->striped && pool.io_compatible(0, 1) &&
        check(*a, 0, 40 * unit) && check(*a, 3, 10 * unit) &&
        check(*b, 1, 30 * unit) && check(*b, 2, 20 * unit),
        "unequal HDDs failed to balance simultaneous owner bandwidth and proportional capacity");
    pool.cancel(0); pool.cancel(1);

    // A measured successor must fit on a separate, sufficiently fast stripe
    // while the original final writer still owns the shared output spindle.
    for (auto [rate, demand, measured, split] : std::array<std::tuple<long double, uint64_t, bool, bool>, 4>{{
        {2.L, 60 * unit, true, true}, {2.1L, 60 * unit, true, false},
        {2.L, 210 * unit, true, false}, {2.L, 60 * unit, false, false}}})
    {
        ScratchPool adjacent(disks, 0);
        auto rates = std::make_shared<DiskIoGovernor>(DiskIoGovernor::Sampler{});
        adjacent.set_io_governor(rates);
        if (measured) for (auto const& disk : disks) rates->observe_transfer(disk.device, unit, unit);
        require(adjacent.try_reserve_output(0, first, unit) && adjacent.try_reserve_output(1, first, unit),
            "adjacent output reservations did not fit");
        adjacent.seal_recovery();
        auto prior = adjacent.grant(0, demand, demand, unit, 2, true, 4, unit, 4, 1, {}, false, false, rate);
        require(prior && prior->scratch.size() == (split ? 2 : 4), "successor stripe lost capacity or measured service");
        if (!split) continue;
        auto packing = adjacent.try_io(0);
        auto incoming = adjacent.grant(1, demand, demand, unit, 2, true, 4, unit, 4, 1);
        require(packing && incoming && incoming->scratch.size() == 2 && !adjacent.try_io(1) && adjacent.try_stage_io(1),
            "disjoint successor input could not overlap packing with its target write still fenced");
    }

    ScratchPool rotating_owners(disks, 0);
    require(rotating_owners.try_reserve_output(0, first, unit) && rotating_owners.try_reserve_output(1, second, unit) &&
        rotating_owners.try_reserve_output(2, first, unit), "rotating output reservations failed");
    rotating_owners.seal_recovery();
    auto narrow = rotating_owners.grant(0, 30 * unit, 30 * unit, unit, 2);
    auto replacement = rotating_owners.grant(1, 30 * unit, 30 * unit, unit, 2, false, 0, 0, 4, 1);
    require(narrow && narrow->scratch.size() == 1 && replacement && replacement->scratch.size() == 2 &&
        quota(*replacement) == 30 * unit && rotating_owners.io_compatible(0, 1),
        "a replacement stripe took the next writer's share of the available HDDs");
    rotating_owners.cancel(0); rotating_owners.cancel(1); rotating_owners.cancel(2);

    auto writer = second; writer.device.rotating = true;
    struct SuccessorCase { uint64_t demand; uint64_t writer_rate; bool free_target; };
    for (auto [demand, writer_rate, free_target] : std::array<SuccessorCase, 3>{{
        {30 * unit, 1, true}, {150 * unit, 1, false}, {30 * unit, 4, false}}})
    {
        auto rates = std::make_shared<DiskIoGovernor>(DiskIoGovernor::Sampler{});
        ScratchPool tail(disks, 0); tail.set_io_governor(rates);
        require(tail.try_reserve_output(0, first, unit) && tail.try_reserve_output(1, writer, unit) &&
            tail.try_reserve_output(2, disks[1], 0), "queued successor outputs were not admitted");
        for (auto const& disk : disks) rates->observe_transfer(disk.device, unit, unit);
        rates->observe_transfer(writer.device, writer_rate * unit, unit);
        tail.seal_recovery();
        auto running = tail.grant(0, 30 * unit, 30 * unit, unit, 2, false, 0, 0, 4, 2);
        auto stripe = tail.grant(1, demand, demand, unit, 2, false, 0, 0, 4, 1);
        require(running && stripe && quota(*stripe) == demand && tail.io_compatible(0, 1) &&
            tail.target_io_compatible(disks[1].device, 1) == free_target,
            "a scratch stripe must free the next writer when enough capacity and bandwidth remain");
    }

    struct ReplacementCase { uint64_t room, spare_rate, writer_rate; bool free_target; };
    for (auto [room, spare_rate, writer_rate, free_target] : std::array<ReplacementCase, 4>{{
        {100 * unit, 3, 3, true}, {100 * unit, 4, 5, true},
        {100 * unit, 3, 4, false}, {20 * unit, 3, 3, false}}})
    {
        auto roots = disks;
        roots[2].available_bytes = room;
        auto rates = std::make_shared<DiskIoGovernor>(DiskIoGovernor::Sampler{});
        ScratchPool tail(roots, 0); tail.set_io_governor(rates);
        require(tail.try_reserve_output(0, first, unit) && tail.try_reserve_output(1, writer, unit) &&
            tail.try_reserve_output(2, roots[0], 0) && tail.try_reserve_output(3, roots[1], 0) &&
            tail.try_reserve_output(4, roots[2], unit), "replacement scratch fixture output admission failed");
        tail.seal_recovery();
        tail.release_after_cleanup(4, unit);
        auto running = tail.grant(0, 30 * unit, 30 * unit, unit, 2);
        auto running_io = tail.try_io(0);
        require(running && running_io && check(*running, 0, 30 * unit) && !tail.try_io(2),
            "replacement scratch fixture did not block the earlier queued output");
        rates->observe_transfer(roots[0].device, unit, unit);
        rates->observe_transfer(roots[1].device, 4 * unit, unit);
        rates->observe_transfer(roots[2].device, spare_rate * unit, unit);
        rates->observe_transfer(roots[3].device, unit, unit);
        rates->observe_transfer(writer.device, writer_rate * unit, unit);
        auto stripe = tail.grant(1, 30 * unit, 30 * unit, unit, 2, false, 0, 0, 4, 1);
        auto stripe_io = tail.try_io(1);
        require(stripe && stripe_io && stripe->scratch.size() == 1 &&
            check(*stripe, free_target ? 2 : 1, 30 * unit) && bool(tail.try_io(3)) == free_target,
            "scratch failed to preserve a runnable output within the stripe bandwidth and capacity");
    }

    ScratchPool queued(disks, 0);
    require(queued.try_reserve_output(0, first, unit) && queued.try_reserve_output(1, first, unit) &&
        queued.try_reserve_output(2, disks.front(), unit), "queued physical output admission failed");
    queued.seal_recovery();
    auto parallel = queued.grant(0, 50 * unit, 50 * unit, unit, 2, false, 0, 0, 4, 2);
    require(parallel && parallel->striped && queued.io_compatible(0, 2) && !queued.io_compatible(0, 1),
        "a queued file on the same output took the scratch bandwidth of an independent writer");

    ScratchPool farm(disks, 0);
    for (size_t i = 0; i < disks.size(); ++i)
        require(farm.try_reserve_output(i, disks[i], i ? 0 : 80 * unit), "farm output registration failed");
    farm.seal_recovery();
    auto paired = farm.grant(0, 60 * unit, 60 * unit, unit, 2, true, 0, 0, 4, 2);
    require(paired && paired->scratch.size() == 1 && farm.io_compatible(0, 1),
        "a second eligible output lost its independent writer or scratch bandwidth");
    farm.release_scratch_after_cleanup(0);
    auto scratch = farm.grant(0, 60 * unit, 60 * unit, unit, 2, true, 0, 0, 4, 1);
    require(scratch && scratch->striped && scratch->scratch.size() == 3 &&
        farm.available_for_output(1, disks[1]) == 80 * unit && farm.available_for_output(1, disks[1], true) == 100 * unit &&
        !farm.io_compatible(0, 1) && !farm.try_reserve_output(1, disks[1], 100 * unit),
        "idle output disks failed to lend scratch exclusively to a striped farm group");
    farm.release_after_cleanup(0, unit);
    require(farm.try_reserve_output(1, disks[1], 100 * unit), "cleaned scratch could not become a full output");
    auto rotated = farm.grant(1, 60 * unit, 60 * unit, unit, 2, true, 0, 0, 4, 1);
    require(rotated && rotated->scratch.size() == 3 && check(*rotated, 0, 20 * unit),
        "a completed output could not contribute scratch to the next group");

    for (auto const [limit, tight, readers] : {std::tuple{24u, false, 16u}, {6u, false, 6u}, {24u, true, 4u}})
    {
        Config work; work.memory_limit_bytes = 4ull << 30;
        ScratchPool striped(disks, 0);
        require(striped.try_reserve_output(0, first, unit), "striped reader fixture output admission failed");
        striped.seal_recovery();
        auto layout = [&](ExternalConfig& external)
        {
            if (tight)
            {
                auto serial = external; serial.striped = false;
                work.memory_limit_bytes = std::max(
                    ExternalEngine::phase_memory_bytes(26, work, serial, ExternalEngine::MemoryPhase::staging, UINT16_MAX),
                    ExternalEngine::phase_memory_bytes(26, work, serial, ExternalEngine::MemoryPhase::packing));
            }
            return ExternalEngine::striped_reader_bytes(26, work, external);
        };
        auto grant = striped.grant(0, 80 * unit, 80 * unit, unit, 4, false, limit, 8 * work.window_bytes, 4, 1, layout);
        require(grant && grant->striped && grant->scratch.size() == 4 && grant->packing_inputs == readers,
            "striped run retention did not respect the admitted reader cache and membership limit");
    }

    auto alias = disks.front(); alias.directory = first.directory; alias.directory_inode = first.directory_inode;
    alias.device.filesystem = "other-partition";
    disks.push_back(alias);
    ScratchPool alone(disks, 0);
    require(alone.try_reserve_output(0, second, unit) && alone.try_reserve_output(1, second, unit), "queued HDD output admission failed");
    alone.seal_recovery();
    auto wide = alone.grant(0, 100 * unit, 100 * unit, unit, 2, true, 0, 0, 8, 1);
    require(wide && wide->scratch.size() == 4 && quota(*wide) == 100 * unit,
        "a queued owner stranded bandwidth or a partition multiplied one HDD");

    using namespace std::chrono;
    std::array<DiskIoGovernor::Counters, 2> counters{};
    DiskIoGovernor shared([&](std::string const& name) { return std::optional{counters[name == "a" ? 0 : 1]}; });
    std::array<StorageDevice, 2> pair{disks[0].device, disks[1].device};
    for (auto const& device : pair) shared.register_device(device);
    auto const begin = DiskIoGovernor::Clock::now(); shared.poll(begin);
    shared.observe_transfer(pair[0], 200000 * 512, 0, DiskIoGovernor::Transfer::read, begin + milliseconds(100));
    counters[0].read_sectors = 200000; counters[0].busy_ms = 1000;
    require(!shared.concurrent_bandwidth(pair, begin + seconds(1)), "an isolated drive supplied aggregate controller bandwidth");
    shared.observe_transfer(pair[0], 100000 * 512, 0, DiskIoGovernor::Transfer::read, begin + milliseconds(1100));
    shared.observe_transfer(pair[1], 150000 * 512, 0, DiskIoGovernor::Transfer::write, begin + milliseconds(1100));
    counters[0].read_sectors += 100000; counters[0].busy_ms += 1000;
    counters[1].write_sectors = 150000; counters[1].busy_ms = 1000;
    require(std::abs(shared.concurrent_bandwidth(pair, begin + seconds(2)) - 250000 * 512.L / 1000000000) < 1e-15L,
        "shared paths were priced at isolated rates despite concurrent block measurements");
    counters[0].read_sectors += 100000; counters[0].busy_ms += 500;
    auto const concurrent = shared.concurrent_bandwidth(pair, begin + seconds(3));
    auto const available = shared.bandwidth(pair[0], begin + seconds(3));
    auto const observed = shared.observed_bulk_bandwidth(pair[0].drives.front(), begin + seconds(3));
    require(observed && observed->first >= observed->second && std::abs(observed->second - available) < 1e-15L &&
        !shared.observed_bulk_bandwidth("unobserved"), "read-only disk telemetry disagreed with scheduler bandwidth");
    require(concurrent > 0 && available < shared.bandwidth(pair[0], begin + seconds(5)),
        "a partial foreign load failed to reserve its bandwidth or erased a joint measurement");
    require(std::abs(concurrent - 200000 * 512.L / 1000000000) < 1e-15L &&
        std::abs(shared.concurrent_bandwidth(pair, begin + seconds(5)) - 250000 * 512.L / 1000000000) < 1e-15L,
        "shared bandwidth credited another reader's active share or failed to recover when it stopped");

    // Both disks complete our writes. A competing sequential reader on one
    // of them cannot turn its extra sectors into bandwidth for this plot.
    DiskIoGovernor competing([&](std::string const& name) { return std::optional{counters[name == "a" ? 0 : 1]}; });
    for (auto const& device : pair) competing.register_device(device);
    competing.poll(begin);
    constexpr uint64_t mib = 1024 * 1024;
    for (size_t i = 0; i < pair.size(); ++i)
    {
        competing.observe_transfer(pair[i], 16 * mib, 0, DiskIoGovernor::Transfer::write, begin + milliseconds(100));
        counters[i].write_sectors += 16 * mib / 512;
        counters[i].busy_ms += i ? 100 : 1000;
    }
    counters[0].read_sectors += 144 * mib / 512;
    auto const busy = competing.bandwidth(pair[0], begin + seconds(1));
    require(busy > 0 && busy < competing.bandwidth(pair[1], begin + seconds(1)) / 5,
        "another reader's throughput was credited to an active scratch writer");
    competing.observe_transfer(pair[1], 32 * mib, 0, DiskIoGovernor::Transfer::write, begin + milliseconds(1100));
    competing.poll(begin + seconds(2));
    counters[1].write_sectors += 32 * mib / 512; counters[1].busy_ms += 1000;
    auto const writeback = competing.bandwidth(pair[1], begin + seconds(3));
    competing.observe_transfer(pair[1], 32 * mib, 1000000, DiskIoGovernor::Transfer::flush, begin + milliseconds(3100));
    counters[1].write_sectors += 32 * mib / 512; counters[1].busy_ms += 1000;
    require(writeback > 0 && competing.bandwidth(pair[1], begin + seconds(4)) < writeback / 5,
        "deferred own writeback or its flush hid a subsequent outside writer");
}
void lookup_forecast_parity()
{
    using namespace group_grow::farm;
    // SHA-256 prefixes for the zero group ID followed by 32 bytes of
    // 0, 1 or 2. Enumerate every point independently of the skip logic.
    constexpr uint32_t earlier = 0xf5a5fd42, previous = 0x5c85955f, current = 0x36b7217f;
    for (bool extended : {false, true})
    for (unsigned index : {1u, 15u, 16u, 63u})
    for (unsigned base : {0u, 2u, 8u, 32u})
    {
        FarmingFilterAnchor a;
        a.index = index; a.total = 64; a.window_size = 16;
        a.min_strength = 2; a.max_strength = 8; a.base_bits = uint8_t(base); a.max_effective_bits = 32;
        if (index >= 16) a.challenge.fill(1);
        if (extended) { a.slots.emplace(); a.slots->previous.fill(1); a.slots->current.fill(2); }
        auto const end = extended ? 144 : (index / 16 + 1) * 16;
        FarmingFilterScores scores;
        for (unsigned strength : {2u, 3u, 8u})
        for (unsigned collection = 0; collection < 256; ++collection)
        {
            auto const mask = (uint64_t{1} << std::min(32u, base + strength - 2)) - 1;
            std::vector<uint32_t> expected, actual;
            for (unsigned p = index + 1; p < end; ++p)
            {
                auto const score = p < 16 ? earlier : p < 80 ? previous : current;
                if (((score ^ collection ^ (p % 16)) & mask) == 0) expected.push_back(p);
            }
            FarmingFilterPlot plot{"plot", {}, uint8_t(strength), uint8_t(collection)};
            scores.visit(a, plot, [&](uint32_t p) { actual.push_back(p); return true; });
            require(actual == expected, "lookup forecast disagreed with point-by-point filter evaluation");
        }
    }
}
void extended_lookup_forecast(fs::path const& directory)
{
    using namespace group_grow::farm;
    using namespace std::chrono;
    FarmingFilterAnchor a;
    a.period = seconds(1); a.index = 13; a.total = 64; a.window_size = 16;
    a.min_strength = 2; a.max_strength = 8; a.base_bits = a.max_effective_bits = 8;
    a.slots.emplace(); a.slots->previous.fill(1); a.slots->current.fill(2);
    // For group ID zero, the three challenge scores end in 42, 5f, 7f.
    // Check the first and last windows across both sub-slot boundaries.
    FarmingFilterScores scores;
    auto hits = [&](uint8_t collection) {
        std::vector<uint32_t> points;
        scores.visit(a, FarmingFilterPlot{"plot", {}, 2, collection}, [&](uint32_t i) { points.push_back(i); return true; });
        return points;
    };
    require(hits(0x4d) == std::vector<uint32_t>{15} && hits(0x5f) == std::vector<uint32_t>{16, 32, 48, 64} &&
        hits(0x70) == std::vector<uint32_t>{95, 111, 127, 143} && hits(0xff).empty(),
        "the extended forecast mixed up a challenge, collection, filter window or sub-slot boundary");
    auto first = root(directory / "a", "42", {"left"}, false, 1ull << 30);
    auto other = root(directory / "b", "43", {"right"}, false, 1ull << 30);
    first.device.rotating = other.device.rotating = true;
    StorageDevice alias{"44", {"left"}};
    auto governor = std::make_shared<DiskIoGovernor>(DiskIoGovernor::Sampler{}, 32, DiskIoGovernor::Mode::observed_farm);
    ScratchPool pool({first, other}, 0); pool.set_io_governor(governor);
    governor->register_device(first.device, 42); governor->register_device(alias, 44);
    require(pool.try_reserve_output(0, root(directory / "c", "output", {"target"}), unit), "cannot reserve forecast test output");
    pool.seal_recovery();
    constexpr uint64_t bytes = 128ull << 20;
    for (auto const* disk : {&first, &other}) governor->observe_durable_write(disk->device, bytes, 3999000000, 1000000);
    auto pick = [&] {
        auto grant = pool.grant(0, bytes, bytes, unit, 2, false, 0, 0, 1, 1, {}, true);
        require(grant && grant->scratch.size() == 1, "a forecast changed scratch capacity");
        return grant->scratch[0].directory;
    };
    require(pick() == first.directory, "unexpected order before a lookup forecast");
    std::array<FarmingFilterPlot, 2> plots{{{"one", {}, 2, 0x5f}, {"two", {}, 2, 0x5f}}};
    FarmingFilterSchedule schedule;
    auto resolve = [](size_t i) -> std::optional<uint64_t> { return i ? 44 : 42; };
    a.at = steady_clock::now() - seconds(1);
    schedule.prepare(a, plots, 4096, resolve);
    ++a.index; a.at += seconds(1);
    schedule.update(*governor, 0, 4000000000, a, plots, 4096);
    auto const window = governor->farming_service(a.at);
    auto const price = governor->scratch_time_ns(first.device, 4e9L, a.at);
    auto stripe = pool.grant(0, 2 * bytes, 2 * bytes, unit, 2, false, 0, 0, 2, 1, {}, true);
    require(stripe && stripe->striped && quota(*stripe) == 2 * bytes && stripe->scratch[0].directory == other.directory &&
        stripe->scratch[0].capacity_bytes > bytes, "a balanced stripe ignored the forecast or changed its total grant");
    require(window.forecast_point == 16 && window.forecast_in_ms == 2000 && window.forecast_plots == 2 &&
        price > 4e9L && price <= 4.25e9L && governor->scratch_time_ns(alias, 4e9L, a.at) == price &&
        governor->scratch_time_ns(first.device, 1e9L, a.at) == 1e9L && governor->scratch_time_ns(other.device, 4e9L, a.at) == 4e9L &&
        !governor->lookup_due(a.at + milliseconds(1950)) && pick() == other.directory,
        "a distant lookup failed to steer the grant, paused plotting early or charged the same spindle twice");
    require(!governor->farming_service(a.at + seconds(2)).forecast_plots &&
        governor->scratch_time_ns(first.device, 4e9L, a.at + seconds(2)) == 4e9L, "a stale observation still affected routing");
    FarmingFilterSchedule limited;
    DiskIoGovernor limited_governor({}, 8, DiskIoGovernor::Mode::observed_farm);
    limited.prepare(a, plots, 256, resolve);
    ++a.index; a.at += seconds(1);
    limited.update(limited_governor, 0, 4000000000, a, plots, 256);
    require(limited_governor.farming_service(a.at).forecast_plots == 1 &&
        limited_governor.lookup_due(first.device, a.at + milliseconds(950)),
        "a small grant lost a known near lookup or counted a disk beyond its budget");
    schedule.update(*governor, 0, 4000000000, a, plots, 4096);
    require(governor->lookup_due(alias, a.at + milliseconds(950)), "last point in a window lost its imminent lookup hold");
    a.slots.reset();
    schedule.update(*governor, 0, 4000000000, a, plots, 4096);
    require(!governor->lookup_due(alias, a.at + milliseconds(950)) && !governor->farming_service(a.at).forecast_plots &&
        pick() == first.directory, "loss of slot context retained a forecast or changed measured bandwidth");
}
void signage_lookup_priority()
{
    using namespace std::chrono;
    using namespace group_grow::farm;
    auto const start = DiskIoGovernor::Clock::now();
    FarmingFilterAnchor a;
    a.at = start; a.period = seconds(1); a.total = 64; a.window_size = 16; a.index = 2;
    a.min_strength = 2; a.max_strength = 8; a.max_effective_bits = 8; a.base_bits = 4;
    FarmingHash id{};
    auto const score = farming_filter_score(id, a.challenge);
    require(score == 0xf5a5fd42 && next_eligible_farming_index(a, 2, score, 2, 1) == 3 &&
        !next_eligible_farming_index(a, 2, score, 2, 2) && !next_eligible_farming_index(a, 2, score, 1, 1) &&
        !next_farming_index(a, 15) && !next_farming_index(a, 63), "PoS2 filter score, collection, strength or window differs");
    a.base_bits = 0; a.max_effective_bits = 0;
    require(next_eligible_farming_index(a, 2, score, 8, 201) == 3, "zero-bit filter must admit every collection");
    a.base_bits = 32; a.max_effective_bits = 32;
    require(next_eligible_farming_index(a, 2, 2, 2, 1) == 3 && !next_eligible_farming_index(a, 2, 0x80000002, 2, 1),
        "full-width plot filter lost a high bit");
    a.base_bits = 4; a.max_effective_bits = 8;
    DiskIoGovernor g({}, 16, DiskIoGovernor::Mode::observed_farm);
    StorageDevice first{"42", {"spindle"}}, alias{"another partition", {"spindle"}}, independent{"43", {"ssd"}, true};
    g.register_device(first, 42); g.register_device(independent, 43);
    FarmingFilterSchedule schedule;
    std::array<FarmingFilterPlot, 3> plots{{{"first", id, 2, 6}, {"second", id, 2, 7}, {"unknown", id, 2, 6}}};
    schedule.prepare(a, plots, 4096, [](fs::path const& path) -> std::optional<uint64_t> {
        if (path == "first") return 42;
        if (path == "second") return 43;
        return {};
    });
    ++a.index; a.at += seconds(1);
    schedule.update(g, 0, 4000000000, a, plots, 4096);
    auto const during = a.at + milliseconds(900), after = a.at + milliseconds(1251);
    auto const observed = g.farming_service(a.at);
    require(observed.forecast_plots == 1 && observed.forecast_point == 4 && observed.forecast_in_ms == 1000 &&
        !observed.completions && !observed.lookup_pressure && !g.limits_io(a.at) && g.limits_io(during) &&
        !g.farming_pressured(independent, during) && g.farming_pressured(alias, during) && !g.farming_pressured(alias, after),
        "predicted eligibility escaped its time, volume or measured-latency scope");
    require(!g.try_acquire(alias, 4096, during) && g.try_acquire(independent, 4096, during) &&
        g.try_acquire(alias, 4096, after) && !g.farming_service(after).forecast_plots,
        "bulk plotting did not yield and resume on the specific predicted disk");
    ++a.index; a.at += seconds(1);
    schedule.update(g, 0, 4000000000, a, plots, 4096);
    require(!g.try_acquire(first, 4096, a.at + milliseconds(50)) && g.try_acquire(independent, 4096, a.at + milliseconds(50)) &&
        !g.try_acquire(independent, 4096, a.at + milliseconds(900)) && g.try_acquire(first, 4096, a.at + milliseconds(900)),
        "SSD priority did not follow the new eligible collection");
    g.clear_farming_forecast(0);
    require(!g.limits_io(a.at + milliseconds(900)), "an invalidated forecast kept throttling the farm");
    std::array<uint64_t, 1> ssd{43};
    g.forecast_farming(0, DiskIoGovernor::Clock::now() - seconds(1), 4, seconds(1), 4000000000, 1, ssd, seconds(1));
    unsigned checks = 0;
    auto permit = g.acquire(independent, 4096, [&] { if (++checks == 2) g.clear_farming_forecast(0); });
    require(checks >= 2 && permit.bytes() == 4096, "blocking SSD I/O did not resume after its lookup reservation");
    permit.complete(4096, 100);

    FarmingFilterSchedule adaptive;
    a.base_bits = a.max_effective_bits = 0; a.window_size = 32; a.index = 1; a.at = start;
    adaptive.prepare(a, std::span(plots).first(1), 4096, [](fs::path const&) { return std::optional<uint64_t>{42}; });
    auto advance = [&](milliseconds gap) {
        ++a.index; a.at += gap;
        adaptive.update(g, 0, 4000000000, a, std::span(plots).first(1), 4096);
    };
    for (unsigned i = 0; i < 5; ++i) advance(milliseconds(1200));
    require(g.farming_service(a.at).forecast_in_ms == 1200 && g.farming_service(a.at + milliseconds(700)).forecast_in_ms == 500,
        "upcoming point ignored the recently observed signage cadence");
    auto uncertain = [&] {
        auto const w = g.farming_service(a.at);
        require(w.forecast_plots == 1 && w.forecast_point == a.index + 1 && !w.forecast_in_ms &&
            !g.farming_service(a.at + seconds(2)).forecast_plots, "erratic timing lost or overstated known next-point eligibility");
        require(!g.try_acquire(alias, 4096, a.at + milliseconds(50)) && g.try_acquire(independent, 4096, a.at + milliseconds(50)),
            "the observed point did not give its matching disk lookup priority");
        for (auto ms : {251, 650, 900, 1200, 1450, 1800})
            require(!g.lookup_due(a.at + milliseconds(ms)) && g.try_acquire(alias, 4096, a.at + milliseconds(ms)),
                "erratic timing scheduled a speculative disk hold");
    };
    advance(milliseconds(1550)); uncertain(); // A single change after four stable samples.
    advance(milliseconds(100)); uncertain();
    for (auto ms : {650, 1350, 650, 1350, 650}) { advance(milliseconds(ms)); uncertain(); }
    for (unsigned i = 0; i < 5; ++i) advance(milliseconds(650));
    require(g.farming_service(a.at).forecast_in_ms == 650, "consistent signage gaps did not restore the countdown");
    advance(milliseconds(1700)); uncertain(); // Late relative to the measured pace, still a fresh observed point.
    ++a.index; advance(seconds(1)); // One log poll delivered multiple points before the scheduler ran.
    auto const skipped = g.farming_service(a.at);
    require(skipped.forecast_plots == 1 && skipped.forecast_point == a.index + 1 && !skipped.forecast_in_ms &&
        !g.lookup_due(a.at + milliseconds(900)), "coalesced point observations invented a fresh cadence");
    a.index = 31; a.at += seconds(9);
    adaptive.update(g, 0, 4000000000, a, std::span(plots).first(1), 4096);
    require(!g.farming_service(a.at).forecast_plots, "lookahead extrapolated across a new filter window");

    auto confirmed_hold = [&](milliseconds lookup, seconds deadline, milliseconds expected, bool timed) {
        DiskIoGovernor service({}, 16, DiskIoGovernor::Mode::observed_farm);
        service.register_device(first, 42); service.register_device(independent, 43);
        auto const deadline_ns = uint64_t(duration_cast<nanoseconds>(deadline).count());
        service.record_farming_service({start, uint64_t(duration_cast<nanoseconds>(lookup).count()), 1, 10, true}, deadline_ns);
        auto const period = milliseconds(9400), lead = farming_log_poll_interval;
        auto const at = start + period;
        std::array<uint64_t, 1> filesystem{42};
        service.forecast_farming(0, start, 8, period, deadline_ns, 1, filesystem, timed ? std::optional(period) : std::nullopt);
        require(!service.lookup_due(first, at - lead - milliseconds(1)) && service.lookup_due(first, at - lead) == timed &&
            !service.lookup_due(first, at + period / 4), "speculative lookup hold escaped its bounds");
        service.begin_farming_point(0, 8, at, deadline_ns);
        require(service.lookup_due(first, at + expected - milliseconds(1)) && !service.lookup_due(first, at + expected) &&
            !service.lookup_due(independent, at + milliseconds(1)), "confirmed lookup ignored its drive, service time or deadline bounds");
    };
    confirmed_hold(milliseconds(3640), seconds(8), milliseconds(3640), true);
    confirmed_hold(milliseconds(6000), seconds(18), milliseconds(4700), false);
    confirmed_hold(milliseconds(3640), seconds(6), milliseconds(3000), true);

    FarmingServiceHistory history;
    FarmingServiceRecord pass; pass.at = start; pass.eligible = 3; pass.filter_pass = true;
    history.add(pass, 4000000000);
    require(history.window(start).filtered_plots == 3 && !history.window(start).completions &&
        !history.window(start).lookup_pressure && !history.window(start + milliseconds(251)).filtered_plots,
        "an observed filter pass became a slow completion or an indefinite hold");
    FarmingServiceRecord done; done.at = start; done.eligible = 1; done.counts_known = true; done.response_ns = 600000000;
    history.add(done, 4000000000); pass.at += seconds(1); history.add(pass, 4000000000);
    require(history.window(pass.at + milliseconds(550)).filtered_plots == 3 &&
        !history.window(pass.at + milliseconds(601)).filtered_plots, "recent eligible completions did not bound the lookup reservation");
}

void disk_feedback(fs::path const& directory)
{
    using Clock = DiskIoGovernor::Clock;
    using namespace std::chrono;
    auto const begin = Clock::time_point(seconds(100));
    StorageDevice a{"a", {"disk-a"}}, alias{"alias", {"disk-a"}}, b{"b", {"disk-b"}}, c{"c", {"disk-c"}};
    StorageDevice ssd{"ssd", {"ssd"}, true};
    DiskIoGovernor governor([](std::string const&) { return std::optional<DiskIoGovernor::Counters>{}; });
    for (auto const* device : {&a, &alias, &b, &c, &ssd}) governor.register_device(*device);
    governor.observe_farming(10000000, 1000000000, false, begin);
    auto first = governor.try_acquire(a, 8 * 1024 * 1024, begin);
    require(first && first->bytes() <= 1024 * 1024 && !governor.try_acquire(b, unit, begin),
        "cold disk feedback admitted an unbounded burst or an unmeasured working set");
    first->complete(1024 * 1024, 10000000, begin + milliseconds(10));
    governor.poll(begin + seconds(2));
    require(governor.status(begin + seconds(2)).limit == 2, "completed throughput and independent backlog did not trial another HDD");
    first = governor.try_acquire(a, unit, begin + seconds(2));
    auto second = governor.try_acquire(b, unit, begin + seconds(2));
    require(first && second && !governor.try_acquire(alias, unit, begin + seconds(2)),
        "independent HDDs did not overlap or aliases doubled physical concurrency");
    auto flash = governor.try_acquire(ssd, 8 * 1024 * 1024, begin + seconds(2));
    require(flash && flash->bytes() == 8 * 1024 * 1024 && governor.status(begin + seconds(2)).drives == 3,
        "farm disk feedback changed known SSD transfers or counted physical aliases twice");
    first->complete(2 * 1024 * 1024, 10000000, begin + seconds(2));
    second->complete(2 * 1024 * 1024, 10000000, begin + seconds(2));
    governor.poll(begin + seconds(4));
    require(governor.status(begin + seconds(4)).limit == 2, "a successful throughput trial was discarded");
    first = governor.try_acquire(a, unit, begin + seconds(4));
    second = governor.try_acquire(b, unit, begin + seconds(4));
    require(first && second && !governor.try_acquire(c, unit, begin + seconds(4)), "HDD trial exceeded its current working set");
    first->complete(2 * 1024 * 1024, 10000000, begin + seconds(4));
    second->complete(2 * 1024 * 1024, 10000000, begin + seconds(4));
    governor.poll(begin + seconds(6));
    require(governor.status(begin + seconds(6)).limit == 3, "healthy farm feedback did not expand gradually");
    governor.observe_farming(600000000, 1000000000, false, begin + seconds(6));
    require(governor.status(begin + seconds(6)).limit == 1 && governor.status(begin + seconds(6)).pressured,
        "real farming response pressure did not reduce rotating disk activity");
    first = governor.try_acquire(a, unit, begin + seconds(7));
    require(first && !governor.try_acquire(b, unit, begin + seconds(7)), "pressure blocked all forward progress or admitted another HDD");
    first->complete(2 * 1024 * 1024, 10000000, begin + seconds(7));
    governor.observe_farming(10000000, 1000000000, false, begin + seconds(8));
    governor.poll(begin + seconds(8));
    require(governor.status(begin + seconds(8)).limit == 1, "one healthy sample bypassed recovery hold");
    first = governor.try_acquire(a, unit, begin + seconds(10));
    require(first && !governor.try_acquire(b, unit, begin + seconds(10)), "recovery working set escaped its current bound");
    first->complete(2 * 1024 * 1024, 10000000, begin + seconds(10));
    governor.poll(begin + seconds(12));
    require(governor.status(begin + seconds(12)).limit == 2, "safe completed work could not recover after pressure");
    first = governor.try_acquire(a, unit, begin + seconds(12));
    second = governor.try_acquire(b, unit, begin + seconds(12));
    require(first && second, "recovered independent disks were not usable");
    first->complete(2 * 1024 * 1024, 10000000, begin + seconds(12));
    second->complete(2 * 1024 * 1024, 10000000, begin + seconds(12));
    governor.poll(begin + seconds(14)); // Accept the recovery trial.
    first = governor.try_acquire(a, unit, begin + seconds(14));
    second = governor.try_acquire(b, unit, begin + seconds(14));
    require(first && second && !governor.try_acquire(c, unit, begin + seconds(14)), "controller trial escaped its current bound");
    first->complete(2 * 1024 * 1024, 10000000, begin + seconds(14));
    second->complete(2 * 1024 * 1024, 10000000, begin + seconds(14));
    governor.poll(begin + seconds(16));
    first = governor.try_acquire(a, unit, begin + seconds(16));
    second = governor.try_acquire(b, unit, begin + seconds(16));
    auto third = governor.try_acquire(c, unit, begin + seconds(16));
    require(first && second && third, "bounded controller throughput trial did not start");
    first->complete(1024 * 1024, 10000000, begin + seconds(16));
    second->complete(1024 * 1024, 10000000, begin + seconds(16));
    third->complete(1024 * 1024, 10000000, begin + seconds(16));
    governor.poll(begin + seconds(18));
    require(governor.status(begin + seconds(18)).limit == 2, "additional disks without a throughput gain ignored a shared-controller ceiling");
    governor.poll(begin + seconds(60));
    require(!governor.status(begin + seconds(60)).farming_known && governor.status(begin + seconds(60)).limit <= 2,
        "stale farming feedback retained an expanded disk working set");

    DiskIoGovernor::Counters writeback;
    DiskIoGovernor cached([&](std::string const&) { return std::optional(writeback); });
    auto buffered = cached.try_acquire(a, 1024 * 1024, begin);
    require(buffered.has_value(), "cached-write fixture was not admitted");
    auto const initial_quantum = buffered->bytes(); buffered->complete(initial_quantum, 1000, begin + milliseconds(1));
    writeback.busy_ms = 100; writeback.write_sectors = 2048; writeback.queue_ms = 100;
    cached.poll(begin + milliseconds(250));
    buffered = cached.try_acquire(a, 8 * 1024 * 1024, begin + milliseconds(250));
    require(buffered && buffered->bytes() < initial_quantum && !cached.status(begin + milliseconds(250)).pressured,
        "kernel service behind cached writes was ignored or our own I/O became foreign farm pressure");
    buffered->complete(buffered->bytes(), 1000, begin + milliseconds(250));
    require(!cached.try_acquire(a, unit, begin + milliseconds(251)) && cached.try_acquire(a, unit, begin + milliseconds(500)),
        "cached writes bypassed physical service pacing or self-saturation blocked recovery indefinitely");

    // Busy counters only on an inactive drive are foreign-load evidence.
    // A continuously active own writer must not permanently throttle itself.
    std::map<std::string, DiskIoGovernor::Counters> samples{{"disk-a", {}}, {"disk-b", {}}};
    auto live = std::make_shared<DiskIoGovernor>([&](std::string const& name) -> std::optional<DiskIoGovernor::Counters>
    { if (auto at = samples.find(name); at != samples.end()) return at->second; return {}; });
    live->register_device(a); live->register_device(b); live->selected(a); live->selected(b); live->poll();
    samples["disk-a"].busy_ms = 1000000; samples["disk-a"].queue_ms = 1000000;
    std::this_thread::sleep_for(milliseconds(300)); live->poll();
    require(live->routing_cost(a) > live->routing_cost(b),
        "live foreign disk queue pressure did not change scratch routing");
    auto ra = root(directory / "a", "a", a.drives), rb = root(directory / "b", "b", b.drives);
    ScratchPool pool({ra, rb}, 0); pool.set_io_governor(live);
    require(pool.try_reserve_output(0, root(directory / "c", "target", {"target"}), unit), "feedback output reservation failed");
    pool.seal_recovery();
    auto grant = pool.grant(0, 20 * unit, 20 * unit, unit, 2);
    require(grant && quota(*grant) == 20 * unit && grant->scratch.front().directory == rb.directory && grant->io_governor == live,
        "runtime disk feedback changed full scratch capacity or lost its actual-I/O hook");
    auto const retained = quota(*grant); live->observe_pressure(true);
    require(quota(*grant) == retained, "farming pressure changed retained checkpoint quotas");
    for (size_t i = 0; i < 2 * live->status().drives; ++i) live->selected(b);
    require(live->routing_cost(a) < live->routing_cost(b), "a slow/contended physical drive was permanently starved");
    pool.cancel(0);

    ra.device.rotating = rb.device.rotating = true;
    std::vector<DiskIoGovernor::FarmingScope> scopes{{"first.log", {ra.device}}, {"other.log", {ra.device}}};
    std::map<std::string, DiskIoGovernor::Counters> physical;
    std::map<std::string, unsigned> reads;
    auto scoped = std::make_shared<DiskIoGovernor>([&](std::string const& name)
        { ++reads[name]; return std::optional{physical[name]}; }, 32, DiskIoGovernor::Mode::observed_farm, scopes);
    auto const sampled = Clock::now();
    FarmingServiceRecord late{sampled, 500000000, 1, 20, true};
    scoped->record_farming_service(late, 1000000000, 0);
    scoped->refresh_farming_sources(sampled);
    ScratchPool choices({ra, rb}, 0); choices.set_io_governor(scoped);
    require(choices.try_reserve_output(0, root(directory / "c", "target", {"target"}), unit), "scoped scratch output admission failed");
    choices.seal_recovery();
    scoped->poll(sampled);
    for (size_t width : {1u, 2u})
    {
        auto chosen = choices.grant(0, 20 * unit, 20 * unit, unit, 2, false, 0, 0, width, 1, {}, true);
        require(chosen && quota(*chosen) == 20 * unit && chosen->scratch.size() == 1 &&
            chosen->scratch.front().directory == rb.directory, "new scratch did not prefer an equally eligible unpressured HDD");
    }
    // Both reader mappings share one physical sample. The unthrottled native
    // write still contributes its submitted bytes exactly once.
    constexpr uint64_t bulk = 16 * 1024 * 1024;
    auto native = scoped->try_acquire(rb.device, bulk, sampled + milliseconds(100));
    require(native && native->bytes() == bulk, "an unrelated HDD inherited another reader's transfer limit");
    native->complete(bulk, 1000, sampled + milliseconds(100), DiskIoGovernor::Transfer::write);
    physical["disk-b"].write_sectors += 2 * bulk / 512; physical["disk-b"].busy_ms = 1000;
    scoped->poll(sampled + seconds(1));
    auto const observed = scoped->observed_bulk_bandwidth("disk-b", sampled + seconds(1));
    require(reads["disk-a"] == 2 && reads["disk-b"] == 2 && observed && observed->first > 0 &&
        std::abs(observed->second / observed->first - .5L) < 1e-6L,
        "multiple readers sampled a physical disk twice or lost an unrelated native transfer");
    auto timely = late; timely.response_ns = 1000;
    for (unsigned i = 0; i < 25; ++i) scoped->record_farming_service(timely, 1000000000, 0);
    scoped->refresh_farming_sources(Clock::now());
    auto recovered = choices.grant(0, 20 * unit, 20 * unit, unit, 2);
    require(recovered && recovered->scratch.front().directory == ra.directory, "scratch ordering did not recover after timely lookups");
    choices.cancel(0);

    DiskIoGovernor cancellable;
    auto held = cancellable.acquire(a, unit);
    std::atomic<bool> cancel{false}; std::promise<void> waiting; bool signalled = false;
    auto waiter = std::async(std::launch::async, [&]
    {
        try
        {
            auto permit = cancellable.acquire(b, unit, [&]
            {
                if (!signalled) { waiting.set_value(); signalled = true; }
                if (cancel.load()) throw ConstructionInterrupted();
            });
            return false;
        }
        catch (ConstructionInterrupted const&) { return true; }
    });
    require(waiting.get_future().wait_for(seconds(5)) == std::future_status::ready, "disk cancellation waiter never started");
    cancel.store(true);
    require(waiter.wait_for(seconds(5)) == std::future_status::ready && waiter.get(), "queued disk I/O could not drain on cancellation");
    held.complete(unit, 0);
    require(cancellable.try_acquire(b, unit).has_value(), "cancelled FIFO disk ticket blocked its successor permanently");

    DiskIoGovernor independent;
    auto warm = independent.try_acquire(a, unit, begin);
    require(warm && !independent.try_acquire(b, unit, begin), "independent FIFO fixture did not observe cold contention");
    warm->complete(unit, 0, begin); independent.poll(begin + seconds(2));
    auto slow = independent.acquire(a, unit);
    std::promise<void> queued; bool notified = false;
    auto same_disk = std::async(std::launch::async, [&]
    {
        auto permit = independent.acquire(alias, unit, [&]
        { if (!notified) { queued.set_value(); notified = true; } });
    });
    require(queued.get_future().wait_for(seconds(5)) == std::future_status::ready, "slow-drive FIFO waiter never started");
    auto other_disk = std::async(std::launch::async, [&] { auto permit = independent.acquire(b, unit); });
    bool const progressed = other_disk.wait_for(seconds(5)) == std::future_status::ready;
    slow.complete(unit, 0); same_disk.get(); other_disk.get();
    require(progressed, "a queued slow-drive request stalled a ready independent HDD");
}
void storage_paths()
{
    StorageDevice a{"first", {"disk-a"}, false, true}, b{"second", {"disk-b"}, false, true};
    a.links = b.links = {{"usb:1-2", 1000000000}};
    StorageDevice nas{"nfs-export", {}}, alias{"smb-export", {}};
    nas.remote_endpoint = "192.0.2.1"; alias.remote_endpoint = "2001:db8::1";
    nas.links = alias.links = {{"net:7", 1000000000, true}};
    std::vector<StorageDevice> disks{a, b, nas, alias, a};
    auto groups = writer_groups(disks);
    require(groups == std::vector<size_t>{0, 1, 2, 2, 0} && !storage_may_overlap(a, nas) &&
        storage_may_overlap(nas, alias), "an off-host mount disabled local parallelism or assumed independent NAS spindles");
    auto ram = StorageDevice{"tmpfs", {}}; ram.ram_backed = true;
    auto other_ram = ram; other_ram.filesystem = "ramfs";
    require(writer_groups(std::array{a, nas, ram, other_ram}) == std::vector<size_t>{0, 1, 2, 2} &&
        !storage_may_overlap(ram, a) && !storage_may_overlap(ram, nas) && storage_may_overlap(ram, other_ram),
        "verified memory filesystems disabled independent physical writers");
    require(!construction_storage_scope(nas).empty() && construction_storage_scope(nas) != construction_storage_scope(alias) &&
        construction_storage_scope(StorageDevice{"unknown", {}}).empty(), "live NAS measurement escaped its confirmed mount scope");
    auto ceilings = storage_read_ceilings(disks, groups);
    require(ceilings[0] == a.links.front().bytes_per_second / 2 && ceilings[4] == ceilings[0] &&
        ceilings[2] == nas.links.front().bytes_per_second, "transport shares counted mount aliases as independent writers");
    auto forecasts_on_link = storage_read_ceilings(disks, groups, std::array<size_t, 5>{0, 0, 1, 2, 0});
    require(std::all_of(forecasts_on_link.begin(), forecasts_on_link.end(), [](uint64_t rate) { return rate == UINT64_MAX; }),
        "joint assessment changed a saved rate in the absence of newly competing writers");
    forecasts_on_link = storage_read_ceilings(disks, groups, std::array<size_t, 5>{0, 1, 1, 2, 0});
    require(forecasts_on_link[0] == ceilings[0] && forecasts_on_link[1] == ceilings[1] && forecasts_on_link[2] == UINT64_MAX,
        "joint assessment missed transport competition between separate saved jobs");
    auto alternate = a; alternate.filesystem = "alternate"; alternate.drives = {"disk-path-b"};
    alternate.aliases = a.aliases = {"scsi:naa.50014"}; auto joined = writer_groups(std::array{a, alternate});
    require(joined.front() == joined.back() && storage_may_overlap(a, alternate), "two paths to the same SCSI LUN had independent service");
    disks.push_back({"opaque", {}});
    groups = writer_groups(disks);
    require(groups == std::vector<size_t>{0, 1, 2, 2, 0, 3} && storage_may_overlap(a, disks.back()) && storage_may_overlap(b, disks.back()),
        "unresolved backing did not conflict independently with each known writer");
    auto forecasts = farming_forecast_groups(std::array{a, b, StorageDevice{a.filesystem, {}},
        StorageDevice{b.filesystem, {}}, disks.back()});
    require(forecasts[0] != forecasts[1] && forecasts[2] == forecasts[0] && forecasts[3] == forecasts[1] &&
        forecasts[4] != forecasts[0] && forecasts[4] != forecasts[1],
        "offline forecasts merged independent disks or lost their matching filesystem");
    auto ambiguous = b; ambiguous.filesystem = a.filesystem;
    forecasts = farming_forecast_groups(std::array{a, ambiguous, StorageDevice{a.filesystem, {}}});
    require(forecasts[0] != forecasts[1] && forecasts[2] != forecasts[0] && forecasts[2] != forecasts[1],
        "an ambiguous saved filesystem was assigned to an observed writer");

    auto mirror = storage_detail::array_layout("raid1", 2), stripe = storage_detail::array_layout("raid0", 2);
    require(mirror.columns == 1 && mirror.read_queues == 2 && stripe.columns == 2 &&
        storage_detail::array_layout("raid6", 6).columns == 4 && storage_detail::array_layout("raid10", 6, 2).columns == 3 &&
        storage_detail::array_layout("linear", 2).layout.empty(), "stripe, mirror or parity data width was inferred from leaf count alone");
    a.array = mirror; b.array = stripe;
    auto ra = farming_device_profile(a, {}), rb = farming_device_profile(b, {});
    require(ra.read_bytes_per_second * 2 == rb.read_bytes_per_second && ra.read_concurrency == 2,
        "healthy mirror and stripe randomized and bulk read profiles were conflated");
    FarmingDestination sample; sample.read_bytes_per_second = 37; sample.read_latency_seconds = 0.032L; sample.read_concurrency = 2;
    a.rotating = false;
    auto mixed = farming_device_profile(a, sample, 31);
    require(!mixed.nonrotating && mixed.read_bytes_per_second == 31 && mixed.read_latency_seconds == sample.read_latency_seconds &&
        mixed.read_concurrency == sample.read_concurrency, "mixed-media direct-read evidence was lost or multiplied by the array width");

    std::istringstream spaces("pool-A 1000 250 100 1 Mirror 2 2 1 4 disk-a SSD disk-b HDD disk-c HDD disk-d HDD");
    StorageDevice virtual_disk{"v", {}};
    require(storage_detail::spaces_layout(spaces, virtual_disk) && !virtual_disk.rotating && !virtual_disk.nonrotating &&
        virtual_disk.drives.size() == 4 && virtual_disk.array.columns == 2 && virtual_disk.array.physical_columns == 4 &&
        virtual_disk.pool_free_bytes == 1000 - 250 && virtual_disk.thin, "Storage Spaces columns, backing pool and media identities were lost");
    std::istringstream incomplete("pool-A 1000 250 100 1 Parity 4 1 1 4 disk-a HDD disk-b HDD");
    require(!storage_detail::spaces_layout(incomplete, virtual_disk), "truncated Spaces report granted extra service");
#ifdef __linux__
    std::istringstream status("config:\n\n\tNAME STATE READ WRITE CKSUM\n\ttank ONLINE 0 0 0\n"
        "\t  mirror-0 ONLINE 0 0 0\n\t    /dev/sda ONLINE 0 0 0\n\t    /dev/sdb ONLINE 0 0 0\n"
        "\t  mirror-1 ONLINE 0 0 0\n\t    /dev/sdc ONLINE 0 0 0\n\t    /dev/sdd ONLINE 0 0 0\n\nerrors: none\n");
    auto pool = storage_detail::zpool_layout(status, "tank");
    std::istringstream properties("guid 1234\navailable 0\n");
    storage_detail::zfs_available(properties, pool);
    require(pool.pool_id == "zfs:1234" && pool.available == 0, "a full ZFS pool lost its root dataset GUID or reported unknown headroom");
    require(pool.disks.size() == 4 && pool.array.columns == 2 && pool.array.physical_columns == 4,
        "separate mirrored ZFS vdevs were treated as a four-data-column stripe");
    std::istringstream degraded("NAME STATE READ WRITE CKSUM\ntank ONLINE 0 0 0\n  raidz1-0 DEGRADED 0 0 0\n");
    require(storage_detail::zpool_layout(degraded, "tank").disks.empty(), "unresolved ZFS pool was granted independent media");
    std::istringstream sockets("0: 010200C0:ABCD 090200C0:0801 01\n1: 020200C0:ABCD 090200C0:0801 02\n");
    std::set<std::string> sources;
    if constexpr (std::endian::native == std::endian::little)
    {
        storage_detail::mount_socket_sources(sockets, "192.0.2.9", 2049, AF_INET, sources);
        require(sources == std::set<std::string>{"192.0.2.1"}, "mount route included a different peer or an unestablished socket");
    }
    StorageDevice local; storage_detail::network_mount(local, "rw,addr=127.0.0.1", 2049);
    require(local.remote_endpoint.empty() && storage_detail::link_rate("5.0 GT/s PCIe", "GT/s", 1000000000, 4) ==
        5000000000ULL * 4 / 8 && !storage_detail::link_rate("Unknown", "GT/s", 1000000000, 4),
        "loopback or unavailable negotiated transport speed established independent service");
#endif
    auto forecast = [&](std::vector<ExecutionLane> lanes, std::span<StorageDevice const> paths,
                        uint64_t (*rate)(uint32_t) = nullptr, bool expect_unknown = false)
    {
        auto const [links, missing] = execution_links(lanes, paths, rate);
        require(missing == expect_unknown, "link measurement status disagrees with the negotiated rate");
        return pipeline_execution_estimate(lanes, lanes.size(), 4, 1, paths.size(), true, 0, SIZE_MAX, 0, links);
    };
    ExecutionWork work; work.batches = 1; work.known = work.io_overlap = true;
    work.destination = 1; work.destination_write_bytes = work.destination_bytes = 100;
    std::vector<ExecutionLane> lanes{{work, 0}, {work, 1}};
    StorageDevice one{"one", {"one"}}, two{"two", {"two"}}, hidden{"hidden", {}};
    auto deliveries = lanes;
    for (auto& lane : deliveries)
    {
        lane.work.generation = 1; lane.work.ingress.add(7, 100);
    }
    auto const physical = std::array{one, two};
    auto const speed = [](uint32_t index) -> uint64_t { return index == 7 || index == 8 ? 1000000000 : 0; };
    auto const shared_ingress = forecast(deliveries, physical, speed);
    deliveries.back().work.ingress.adapter = 8;
    auto const separate_ingress = forecast(deliveries, physical, speed);
    auto const fast_ingress = forecast(deliveries, physical, [](uint32_t) -> uint64_t { return 1250000000; });
    auto cohorts = deliveries;
    cohorts.front().work.add_files(deliveries.back().work, 2);
    cohorts.front().work.add_files(work, 1);
    require(forecast(cohorts, physical, speed).lower_bound == 300,
        "a local group or a second adapter erased the earlier receipt or serialized independent links");
    deliveries.front().work.ingress.adapter = deliveries.back().work.ingress.adapter = 9;
    auto const unknown_ingress = forecast(deliveries, physical, speed, true);
    require(shared_ingress.limit == ExecutionLimit::worker_link && shared_ingress.lower_bound == 200 &&
        shared_ingress.service_ns[size_t(ExecutionLimit::shared_storage) - 1] == 200 &&
        separate_ingress.lower_bound == 100 && unknown_ingress.lower_bound == 2,
        "worker traffic on local destinations lost its shared adapter or priced an unknown one");
    require(shared_ingress.upgraded_link_ns == 160 && separate_ingress.upgraded_link_ns == 80 &&
        shared_ingress.worker_wire_saved_ns == 40 && separate_ingress.worker_wire_saved_ns == 40 &&
        !fast_ingress.worker_wire_saved_ns && !unknown_ingress.worker_wire_saved_ns,
        "10 GbE comparison changed an unknown or fast route or combined independent receivers");
    auto mixed_paths = std::array{one, two, hidden};
    auto tested = forecast({{work, 0}, {work, 2}, {work, 1}}, mixed_paths);
    require(tested.known && tested.completion == 2 * work.destination,
        "hidden writer overlapped a known writer or serialized the two independent peers");
    std::vector<farming_detail::Resource> readers(3);
    for (auto& reader : readers) { reader.families = 1; reader.storage = farming_storage_profile({}); }
    readers.back().storage.opaque_backing = true;
    require(farming_detail::reader_contention(readers) == 2 && readers.front().reads.families == 2 && readers.back().reads.families == 3,
        "unknown lookup work was omitted from a possible backing disk or duplicated across independent known families");
    disks = {a, b};
    auto const shared = forecast(lanes, disks);
    disks[1].links.front().id = "usb:2-1"; auto const separate = forecast(lanes, disks);
    require(shared.known && separate.known && shared.completion == work.destination_bytes * 3 &&
        separate.completion == work.destination_bytes * 2 && shared.limit == ExecutionLimit::shared_storage,
        "independent disk writers ignored shared transport or mirror write traffic");
    disks = {nas, b};
    lanes.front().work.destination_write_bytes = 0;
    lanes.back().work.destination_bytes = lanes.back().work.destination_write_bytes = 0;
    lanes.back().work.generation = 1; lanes.back().work.ingress.add(7, 100);
    auto const inbound = forecast(lanes, disks, speed);
    disks.front().links.front().bytes_per_second = 0;
    require(forecast(lanes, disks, speed).lower_bound == inbound.lower_bound,
        "missing NAS speed hid worker ingress on a measured adapter");
    disks.front() = nas;
    lanes.front().work.destination_write_bytes = work.destination_bytes;
    auto const duplex = forecast(lanes, disks, speed);
    require(inbound.upgraded_link_ns == 180 && duplex.upgraded_link_ns == 100 &&
        inbound.worker_wire_saved_ns == 20 && duplex.worker_wire_saved_ns == 20,
        "worker link comparison accelerated NAS traffic or lost full-duplex service");
    lanes.front().work.destination_write_bytes = 0; lanes.back().work.ingress.adapter = 9;
    auto const unrelated = forecast(lanes, disks);
    require(inbound.lower_bound == lanes.back().work.ingress.bytes + work.destination_bytes &&
        duplex.lower_bound == work.destination_bytes && unrelated.lower_bound == work.destination_bytes,
        "worker ingress was charged to an independent link or the opposite side of full-duplex NAS traffic");
    alias.links.front().id = "net:9"; alias.links.front().bytes_per_second /= 2;
    disks = {nas, alias}; groups = writer_groups(disks); ceilings = storage_read_ceilings(disks, groups);
    require(groups[0] == groups[1] && ceilings[0] == nas.links.front().bytes_per_second &&
        ceilings[1] == alias.links.front().bytes_per_second, "two NAS interfaces shared one negotiated budget");
    lanes.back().work.ingress.adapter = 7; lanes.back().work.destination_bytes = work.destination_bytes;
    auto const [paths, missing] = execution_links(lanes, disks);
    require(paths == 4 && !missing && lanes[0].links.size() == 1 && lanes[1].links.size() == 2 &&
        std::any_of(lanes[1].links.begin(), lanes[1].links.end(), [&](auto const& link)
        { return link.id == lanes[0].links.front().id && link.generation > 0 && !link.destination; }),
        "NAS on a second interface consumed the worker's first-interface budget");
}
void nvme_topology()
{
    auto field = [](std::string_view name)
    {
        std::array<uint8_t, 256> encoded{};
        require(name.size() < encoded.size(), "NQN test fixture is too large");
        std::copy(name.begin(), name.end(), encoded.begin()); return encoded;
    };
    std::string const first = "nqn.2026-11.com.example:namespace-\xc3\xa9-\xf0\x9f\x8c\xb1";
    std::string const second = "nqn.2014-08.org.nvmexpress:uuid:f81d4fae-7dec-11d0-a765-00a0c91e6bf6";
    require(storage_detail::nvme_subsystem_name(field(first)) == first && storage_detail::nvme_subsystem_name(field(second)) == second,
        "documented Unicode/domain or UUID subsystem identity was changed");
    for (auto const& invalid : std::vector<std::string>{
        "", "independent-controller", "nqn.", "nqn.0000-11.com.example:value", "nqn.2026-00.com.example:value",
        "nqn.2026-13.com.example:value", "nqn.2026-11.example:value", "nqn.2026-11.com..example:value",
        "nqn.2026-11.com.example.:value", "nqn.2026-11.com.-example:value", "nqn.2026-11.com.example",
        "nqn.2026-11.com.example:", "nqn.2026-11.com.example:value\n", "nqn.2026-11.com.example:value with space",
        "nqn.2026-11.com.example:\xed\xa0\x80", "nqn.2026-11.com.example:\xe2\x82",
        "nqn.2014-08.org.nvmexpress:arbitrary", "nqn.2014-08.ORG.NVMEXPRESS:arbitrary",
        "nqn.2014-08.org.nvmexpress:uuid:f81d4fae-7dec-11d0-a765-00a0c91e6bfz",
        "nqn.2014-08.org.nvmexpress:uuid:f81d4fae_7dec-11d0-a765-00a0c91e6bf6"})
        require(storage_detail::nvme_subsystem_name(field(invalid)).empty(), "malformed NQN established independent storage");
    auto maximum = std::string("nqn.2026-11.com.example:"); maximum.append(223 - maximum.size(), 'x');
    require(storage_detail::nvme_subsystem_name(field(maximum)) == maximum &&
        storage_detail::nvme_subsystem_name(field(maximum + 'x')).empty(), "NQN byte limit was not enforced");
    auto unterminated = field(first); unterminated.fill('x');
    auto const complete = field(first);
    require(storage_detail::nvme_subsystem_name(unterminated).empty() &&
        storage_detail::nvme_subsystem_name(std::span(complete).first(223)).empty(),
        "unterminated or truncated subsystem identity was accepted");
    std::vector<StorageDevice> devices{
        {"a", {"windows:disk:0", "windows:nvme:" + first}},
        {"b", {"windows:disk:1", "windows:nvme:" + first}},
        {"c", {"windows:disk:2", "windows:nvme:" + second}},
        {"alias-a", {"windows:disk:0", "windows:nvme:" + first}}};
    auto groups = writer_groups(devices);
    require(groups[0] == groups[1] && groups[0] == groups[3] && groups[0] != groups[2],
        "NVMe namespace/partition aliases or distinct subsystems received incorrect writer groups");
    devices.push_back({"unresolved", {}}); groups = writer_groups(devices);
    require(groups[0] == groups[1] && groups[0] != groups[2] && storage_may_overlap(devices.front(), devices.back()) &&
        storage_may_overlap(devices[2], devices.back()), "unresolved NVMe topology masked disjoint controllers or escaped conflict admission");
#ifdef _WIN32
    constexpr size_t offset = sizeof(STORAGE_PROTOCOL_DATA_DESCRIPTOR);
    std::vector<uint8_t> reply(offset + sizeof(NVME_IDENTIFY_CONTROLLER_DATA));
    STORAGE_PROTOCOL_DATA_DESCRIPTOR descriptor{}; descriptor.Version = descriptor.Size = sizeof(descriptor);
    auto& protocol = descriptor.ProtocolSpecificData; protocol.ProtocolType = ProtocolTypeNvme; protocol.DataType = NVMeDataTypeIdentify;
    protocol.ProtocolDataRequestValue = NVME_IDENTIFY_CNS_CONTROLLER;
    protocol.ProtocolDataOffset = sizeof(protocol); protocol.ProtocolDataLength = sizeof(NVME_IDENTIFY_CONTROLLER_DATA);
    NVME_IDENTIFY_CONTROLLER_DATA controller{}; controller.VID = 1; controller.NN = 1;
    std::copy(first.begin(), first.end(), controller.SUBNQN);
    auto encode = [&]
    { std::memcpy(reply.data(), &descriptor, sizeof(descriptor)); std::memcpy(reply.data() + offset, &controller, sizeof(controller)); };
    encode(); require(storage_detail::nvme_subsystem_reply(reply) == first, "valid Windows Identify reply lost subsystem identity");
    require(storage_detail::nvme_subsystem_reply(std::span(reply).first(sizeof(descriptor) - 1)).empty(),
        "short Windows Identify descriptor was accepted");
    for (unsigned invalid = 0; invalid < 10; ++invalid)
    {
        auto changed = descriptor;
        switch (invalid)
        {
        case 0: changed.Version = 0; break;
        case 1: changed.Size = 0; break;
        case 2: changed.Size = DWORD(reply.size() + 1); break;
        case 3: changed.ProtocolSpecificData.ProtocolType = ProtocolTypeUnknown; break;
        case 4: changed.ProtocolSpecificData.DataType = NVMeDataTypeLogPage; break;
        case 5: changed.ProtocolSpecificData.ProtocolDataRequestValue = NVME_IDENTIFY_CNS_SPECIFIC_NAMESPACE; break;
        case 6: changed.ProtocolSpecificData.ProtocolDataOffset = 0; break;
        case 7: changed.ProtocolSpecificData.ProtocolDataOffset = UINT32_MAX; break;
        case 8: changed.ProtocolSpecificData.ProtocolDataLength = UINT32_MAX; break;
        case 9: changed.ProtocolSpecificData.ProtocolDataLength = sizeof(NVME_IDENTIFY_CONTROLLER_DATA) - 1; break;
        }
        std::memcpy(reply.data(), &changed, sizeof(changed));
        require(storage_detail::nvme_subsystem_reply(reply).empty(), "malformed Windows Identify descriptor established independence");
    }
    encode(); require(storage_detail::nvme_subsystem_reply(std::span(reply).first(reply.size() - 1)).empty(), "truncated controller payload was accepted");
    controller.VID = 0; encode(); require(storage_detail::nvme_subsystem_reply(reply).empty(), "missing controller vendor was accepted");
    controller.VID = 1; controller.NN = 0; encode();
    require(storage_detail::nvme_subsystem_reply(reply).empty(), "missing controller namespaces were accepted");
#endif
}
#ifdef _WIN32
void windows_disk_identity()
{
    STORAGE_DEVICE_NUMBER_EX disk{};
    disk.Size = disk.Version = sizeof(disk);
    disk.DeviceType = FILE_DEVICE_DISK; disk.DeviceNumber = 3;
    require(storage_detail::disk_guid(3, disk, sizeof(disk)).empty(), "missing disk GUID established a measurement identity");
    disk.DeviceGuid.Data1 = 1;
    auto const original = storage_detail::disk_guid(3, disk, sizeof(disk));
    require(original.size() == 32, "Windows disk GUID missing from measurement identity");
    ++disk.DeviceGuid.Data1;
    require(storage_detail::disk_guid(3, disk, sizeof(disk)) != original,
        "Windows disk number reuse retained the previous measurement identity");
    require(storage_detail::disk_guid(4, disk, sizeof(disk)).empty() &&
        storage_detail::disk_guid(3, disk, sizeof(disk) - 1).empty(), "mismatched or short Windows disk identity was accepted");
    disk.DeviceNumber = MAXDWORD;
    require(storage_detail::disk_guid(MAXDWORD, disk, sizeof(disk)).empty(), "an MPIO path established a physical disk identity");
}
#endif
int main() try
{
    nvme_topology(); storage_paths(); signage_lookup_priority();
#ifdef _WIN32
    windows_disk_identity();
    fs::path directory;
    std::random_device random;
    for (unsigned attempt = 0; attempt < 32; ++attempt)
    {
        directory = fs::temp_directory_path() / ("xchplot2-scratch-test-" + std::to_string(random()) + "-" + std::to_string(random()));
        if (!file_io::make_directory(directory)) break;
        require(errno == EEXIST, "cannot create private scratch pool test directory"); directory.clear();
    }
    require(!directory.empty(), "cannot create unique scratch pool test directory");
#else
    std::string pattern = (fs::temp_directory_path() / "xchplot2-scratch-test-XXXXXX").string();
    require(::mkdtemp(pattern.data()), "cannot create scratch pool test directory");
    fs::path const directory(pattern);
#endif
    for (std::string const name : {"a", "b", "c", "d", "e", "f"}) fs::create_directory(directory / name);
    fs::create_directory_symlink(directory / "a", directory / "alias-a");
    backing_capacity(directory); whole_file_placement(directory);
    shared_capacity(directory); output_adjustment(directory); bounded_output(directory); saved_capacity(directory); saved_only_roots(directory); saved_aliases(directory);
    topology(directory, true, false); topology(directory, false, false); topology(directory, true, true);
    staged_topology(directory, true, false); staged_topology(directory, false, false); staged_topology(directory, true, true);
    staged_aliases(directory); saved_staging(directory); staged_distributed(directory);
    distributed(directory); automatic_storage(directory); guards(directory); unavailable_roots(directory);
    headroom(directory); many_owners(directory); ssd_backlog(directory);
    rotating_aliases(directory); rotating_bandwidth(directory); disk_feedback(directory); sustained_writes(directory);
    lookup_forecast_parity(); extended_lookup_forecast(directory);
    for (std::string const name : {"a", "b", "c", "d", "e", "f"})
        require(fs::is_empty(directory / name), "capacity discovery or admission wrote to a supplied directory");
    fs::remove_all(directory);
    std::cout << "shared scratch capacity, saved ownership and physical-drive admission checks passed\n";
}
catch (std::exception const& error) { std::cerr << error.what() << '\n'; return 1; }
