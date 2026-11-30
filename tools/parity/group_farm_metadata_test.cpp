#include "host/GroupPublication.hpp"
#include <fstream>
#include <iostream>
#include <random>

using namespace group_grow;
namespace fs = std::filesystem;
void check(bool value, char const* message) { if (!value) throw std::runtime_error(message); }
template<class Function> void rejects(Function action, char const* message)
{
    bool rejected = false;
    try { action(); } catch (std::runtime_error const&) { rejected = true; }
    check(rejected, message);
}
struct Directory
{
    fs::path path;
    std::vector<fs::path> nested;
    Directory()
    {
        std::random_device random;
        for (unsigned attempt = 0; attempt < 32; ++attempt)
        {
            path = fs::temp_directory_path() / ("group-farm-metadata-test-" + std::to_string(random()) + '-' + std::to_string(random()));
            if (!file_io::make_directory(path)) return;
            check(errno == EEXIST, "cannot create metadata test directory");
        }
        throw std::runtime_error("cannot create unique metadata test directory");
    }
    ~Directory()
    {
        for (auto it = nested.rbegin(); it != nested.rend(); ++it) file_io::remove_directory(*it);
        std::error_code error; fs::remove_all(path, error);
    }
};
void record(fs::path const& path)
{ std::ofstream file(path); file << "unchanged legacy bytes\n"; check(bool(file), "cannot write metadata test record"); }
void shared_checkpoints(fs::path const& directory)
{
    fs::create_directory(directory);
    auto const target = directory / std::string(publication::component_limit(directory), 'p');
    auto const name = target.filename(), own = directory / farm_metadata_detail::group_index_name();
    auto const foreign = directory / (own.filename() == ".xchplot2-work-42" ? ".xchplot2-work-43" : ".xchplot2-work-42");
    auto const legacy = directory / farm_metadata_detail::group_work_directory;
    auto const staged = directory / ".xchplot2-index-1rJ2k3";
    fs::create_directory(staged);
    rejects([&] { require_unmanaged_group_output(staged / "plot"); }, "writer entered an unfinished name index");
    require_unmanaged_group_output(directory / ".xchplot2-index-1234567" / "plot");
    bool visited = false;
    publication::for_each_entry(directory, [](auto const&) { return true; }, [&](auto const&, auto const&) { visited = true; });
    check(!visited, "unfinished index was inspected as a checkpoint or output");
    check(!file_io::make_directory(foreign) && !file_io::make_directory(foreign / "other"), "cannot create shared fixture");
    rejects([&] { require_unmanaged_group_output(foreign / "other" / "group.partial"); }, "writer entered another owner's workspace");
    auto create = [&] {
        int fd = publication::open(target, file_io::create | file_io::exclusive | file_io::read_write, true);
        check(fd >= 0 && !file_io::close_file(fd), "unrelated workspace blocked a new private checkpoint");
    };
    create();
    check(file_io::native_path(publication::path(target)) == own / name / "group.partial", "new checkpoint used the wrong index");
#ifdef _WIN32
    std::wstring short_name(32768, L'\0');
    DWORD const length = ::GetShortPathNameW(pos2gpu::private_storage_path(own).c_str(), short_name.data(), DWORD(short_name.size()));
    check(length && length < short_name.size(), "cannot query native spelling of group filename index");
    short_name.resize(length);
    rejects([&] { require_unmanaged_group_output(fs::path(short_name) / "other"); }, "short name escaped the group filename index");
#endif
    publication::publish(target);
    check(!farm_metadata_detail::present(own / name) && farm_metadata_detail::present(target), "empty publication claim was retained");
    check(!file_io::unlink_file(target) && !file_io::make_directory(foreign / name), "cannot create competing claim");
    rejects([&] { (void)publication::path(target); }, "foreign target claim was ignored");
    check(!file_io::remove_directory(foreign / name) && !file_io::make_directory(legacy) &&
        !file_io::make_directory(legacy / name), "cannot create legacy workspace");
    create();
    check(file_io::native_path(publication::path(target)) == legacy / name / "group.partial", "older checkpoint moved to a new index");
    check(!file_io::make_directory(own / name), "cannot create conflicting workspace");
    rejects([&] { (void)publication::path(target); }, "simultaneous new and legacy claims were accepted");
    check(!file_io::remove_directory(own / name), "cannot restore legacy fixture");
    publication::publish(target);
    check(farm_metadata_detail::present(target) && !farm_metadata_detail::present(legacy / name / "group.partial"),
        "legacy checkpoint could not be published");
    check(!file_io::unlink_file(target), "cannot remove completed metadata fixture");
}
#ifdef __linux__
void casefolded_checkpoints(fs::path const& path)
{
    fs::create_directory(path);
    farm::inventory_detail::Handle directory(::open(path.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC));
    int flags = 0;
    if (::ioctl(directory.fd, FS_IOC_GETFLAGS, &flags)) return;
    flags |= FS_CASEFOLD_FL;
    if (::ioctl(directory.fd, FS_IOC_SETFLAGS, &flags)) return;
    fs::create_directory(path / ".xchplot2-index-K12345");
    rejects([&] { require_unmanaged_group_output(path / ".xchplot2-index-K12345" / "plot"); },
        "case-folded spelling exposed an unfinished name index");
    record(path / "unrelated.partial");
    for (bool long_first : {false, true})
    {
        auto const stem = std::string(237, long_first ? 'a' : 'b');
        auto const short_name = path / (stem + "KK.gplot"), long_name = path / (stem + "KK.gplot");
        auto const& original = long_first ? long_name : short_name;
        auto const& alias = long_first ? short_name : long_name;
        int fd = publication::open(original, file_io::create | file_io::exclusive | file_io::read_write, true);
        check(fd >= 0 && !file_io::close_file(fd), "cannot create case-folded checkpoint");
        check(publication::pending(alias) && fs::equivalent(publication::path(alias), publication::path(original)),
            "case-folded spellings selected different checkpoints");
        publication::publish(alias);
        check(fs::equivalent(original, alias) && !publication::pending(original), "case-folded publication lost its original name");
    }
}
#endif
int main() try
{
    Directory fixture;
    auto const fresh = fixture.path / "fresh", legacy = fixture.path / "legacy", missing = fixture.path / "missing";
    fs::create_directory(fresh); fs::create_directory(legacy); fs::create_directory(missing);
    shared_checkpoints(fixture.path / "shared-checkpoints");
#ifdef __linux__
    casefolded_checkpoints(fixture.path / "casefold");
#endif
    std::string const job(64, 'a');
    check(farming_metadata_namespace(fresh / ".xchplot2") &&
        farming_metadata_namespace(fresh / ".xchplot2" / "replot-absent" / "nested") &&
        farming_metadata_namespace(fresh / ".xchplot2-work" / "plot.gplot" / "group.partial") &&
        !farming_metadata_namespace(fresh / ".xchplot2-other"), "reserved destination namespace classification differs");
    check(!fs::exists(fresh / ".xchplot2") && !fs::exists(fresh / ".xchplot2-work"),
        "namespace classification created an absent directory");
    for (auto const& name : {std::string(".xchplot2"), std::string(".xchplot2-work"), ".xchplot2-replot-" + job, ".xchplot2-retire-" + job})
    {
        rejects([&] { require_unmanaged_group_output(fresh / name); }, "standalone writer claimed a reserved directory name");
        check(!fs::exists(fresh / name), "rejected standalone filename created bookkeeping");
    }
    require_unmanaged_group_output(fresh / ".xchplot2-other");
#ifdef _WIN32
    check(farming_metadata_namespace(fresh / ".XCHPLOT2" / "nested"), "reserved namespace ignored Windows case equivalence");
    rejects([&] { require_unmanaged_group_output(fresh / ".XChPlot2. "); }, "standalone filename ignored Windows name equivalence");
    rejects([&] { require_unmanaged_group_output(fresh / ".XChPlot2-WORK. " / "plot"); },
        "standalone output ignored the Win32 spelling of the private group directory");
#else
    auto const uppercase = fresh / ".XCHPLOT2-WORK";
    fs::create_directory(uppercase);
    check(farming_metadata_namespace(uppercase) == fs::exists(fresh / ".xchplot2-work"),
        "private group directory selection disagrees with native case sensitivity");
#endif
    {
        FarmingMetadataDirectory metadata(fresh);
        check(!metadata.legacy && !metadata.recorded && metadata.path == fresh / ".xchplot2",
            "fresh metadata did not select the private namespace");
        metadata.check();
        FarmingReplotDirectory migration(fresh, job, false);
        check(!migration.pin && !fs::exists(fresh / ".xchplot2"), "read-only metadata discovery created a directory");
    }
    {
        FarmingMetadataDirectory metadata(fresh); metadata.create();
        check(fs::is_directory(metadata.path) && !metadata.recorded, "private metadata directory was not created");
        FarmingReplotDirectory migration(fresh, job, true);
        check(migration.path == fresh / ".xchplot2" / ("replot-" + job) && migration.pin,
            "migration bookkeeping escaped its private destination namespace");
        (void)metadata.allocation(); (void)migration.allocation();
        metadata.check(); migration.check();
        rejects([&] { require_farming_export_path(metadata.path / "review.plan"); },
            "portable review claimed the private recovery namespace");
        rejects([&] { require_farming_export_path(migration.path / "successor.plan"); },
            "portable successor claimed the private job namespace");
        for (auto const* name : {"grow-replot.plan", "grow-replot.review", "grow-farm.plan.next", "grow-farm.update.controls"})
        {
            rejects([&] { require_farming_export_path(fresh / name); }, "portable export claimed an absent recovery record");
            rejects([&] { require_unmanaged_group_output(fresh / name); }, "standalone output claimed an absent recovery record");
            check(!fs::exists(fresh / name), "refused output created a recovery record");
        }
        require_farming_export_path(fixture.path / "review.plan");
        check(!fs::exists(metadata.path / "review.plan") && !fs::exists(migration.path / "successor.plan"),
            "reserved review path validation wrote a file");
    }
    auto const orphan = fixture.path / "orphan"; fs::create_directory(orphan);
    {
        FarmingMetadataDirectory metadata(orphan); metadata.create();
        record(metadata.path / "unrelated");
        rejects([&] { metadata.require_fresh(); }, "fresh job adopted populated bookkeeping without its saved record");
        check(fs::exists(metadata.path / "unrelated") && !fs::exists(metadata.path / "grow-farm.plan"),
            "fresh namespace rejection changed orphan bookkeeping");
    }
    record(legacy / "grow-farm.plan.next");
    {
        // An unrelated private directory cannot relocate an established job.
        FarmingMetadataDirectory empty(missing); empty.create();
        record(missing / ".xchplot2" / "unrelated");
        std::vector<fs::path> roots{missing, legacy};
        check(farming_metadata_legacy(roots), "pending legacy record did not bind missing replicas");
        FarmingMetadataDirectory copy(missing, farming_metadata_legacy(roots));
        check(copy.legacy && copy.path == missing, "missing legacy replica moved to a different metadata layout");
        copy.create(); copy.check();
        check(!fs::exists(missing / ".xchplot2" / "grow-farm.plan"), "legacy recovery created a replacement private record");
    }
    {
        FarmingMetadataDirectory saved(legacy);
        check(saved.legacy && saved.recorded && saved.path == legacy && !saved.allocation(), "legacy record changed its path or allocation");
        saved.create(); saved.check();
        check(!fs::exists(legacy / ".xchplot2"), "legacy metadata discovery or execution created a new directory");
        FarmingReplotDirectory migration(legacy, job, true);
        check(migration.path == legacy / (".xchplot2-replot-" + job), "legacy migration bookkeeping changed location");
    }
    record(fresh / ".xchplot2" / "grow-replot.plan");
    rejects([&] { std::vector<fs::path> roots{legacy, fresh}; (void)farming_metadata_legacy(roots); },
        "conflicting replica layouts were accepted");
    record(fresh / "grow-farm.plan");
    rejects([&] { FarmingMetadataDirectory metadata(fresh); }, "simultaneous legacy/private fixed records were accepted");
    fs::remove(fresh / "grow-farm.plan");
    auto const unavailable = fixture.path / "offline";
    {
        FarmingMetadataDirectory metadata(unavailable, true);
        FarmingReplotDirectory migration(unavailable, job, false, true);
        check(!metadata.root_pin && !migration.pin && !fs::exists(unavailable), "read-only missing destination was recreated");
    }
    auto const invalid = fixture.path / "invalid"; fs::create_directory(invalid);
    record(invalid / ".xchplot2");
    rejects([&] { FarmingMetadataDirectory metadata(invalid); }, "regular file was accepted as a metadata directory");
    fs::remove(invalid / ".xchplot2");
#ifndef _WIN32
    auto const shared = fixture.path / "shared", alias = fixture.path / "shared-link";
    fs::create_directory(shared);
    fs::create_directory_symlink(shared, alias);
    auto const target = alias / "short.gplot", private_root = shared / ".xchplot2-work";
    fs::create_directory(private_root);
    fs::permissions(private_root, fs::perms::none);
    if (!farm_metadata_detail::casefold_directory(shared)) {
        record(shared / "short.gplot.partial");
        publication::publish(target);
        publication::sync_private_parent(target);
        check(fs::is_regular_file(shared / "short.gplot") && !publication::pending(target),
            "publication through a directory link required an unrelated private workspace");
        publication::hide(target);
        fs::create_symlink(shared / "unrelated", target);
        rejects([&] { publication::publish(target); }, "publication replaced a final symlink");
        check(fs::is_symlink(target) && fs::is_regular_file(shared / "short.gplot.partial"), "conflicting output changed");
        fs::remove(target);
        publication::publish(target);
    }
    fs::permissions(private_root, fs::perms::owner_all);
    fs::create_directory_symlink(fresh / ".xchplot2", fixture.path / "metadata-alias");
    check(farming_metadata_namespace(fixture.path / "metadata-alias" / "nested"), "canonical alias escaped reserved namespace");
    fs::remove(fixture.path / "metadata-alias");
    fs::create_directory_symlink(fresh / ".xchplot2", invalid / ".xchplot2");
    rejects([&] { FarmingMetadataDirectory metadata(invalid); }, "metadata directory followed a symbolic link");
    fs::remove(invalid / ".xchplot2");
    fs::create_directory(invalid / ".xchplot2");
    fs::permissions(invalid / ".xchplot2", fs::perms::owner_all | fs::perms::group_read);
    rejects([&] { FarmingMetadataDirectory metadata(invalid); }, "non-private metadata directory permissions were accepted");
    fs::permissions(invalid / ".xchplot2", fs::perms::owner_all);
    {
        FarmingMetadataDirectory metadata(invalid);
        fs::rename(metadata.path, invalid / "retained"); fs::create_directory(metadata.path);
        fs::permissions(metadata.path, fs::perms::owner_all);
        rejects([&] { metadata.check(); }, "metadata directory native substitution bypassed its pin");
    }
    fs::remove(invalid / ".xchplot2");
    fs::rename(invalid / "retained", invalid / ".xchplot2");
    {
        FarmingReplotDirectory metadata(invalid, job, true);
        fs::rename(metadata.path, invalid / ".xchplot2" / "retained"); fs::create_directory(metadata.path);
        fs::permissions(metadata.path, fs::perms::owner_all);
        rejects([&] { metadata.check(); }, "migration directory native substitution bypassed its pin");
    }
#endif
    auto long_path = fixture.path;
#ifdef _WIN32
    auto const dos = fs::absolute(long_path).make_preferred().native();
    if (!dos.starts_with(L"\\\\?\\")) long_path = fs::path(L"\\\\?\\" + dos);
#endif
    for (unsigned depth = 0; depth < 8; ++depth) {
        long_path /= std::string(80, 'p');
        check(!file_io::make_directory(long_path), "cannot create long metadata fixture directory");
        fixture.nested.push_back(long_path);
    }
    {
        FarmingReplotDirectory metadata(long_path, job, false);
        check(farming_metadata_memory_bound(long_path, job) > farming_metadata_memory_bound(fixture.path, job) &&
            !farm_metadata_detail::present(long_path / ".xchplot2"), "long-path metadata memory or read-only behavior changed");
    }
    std::cout << "private farm metadata, legacy layouts and native directory pins passed\n";
    return 0;
}
catch (std::exception const& error) { std::cerr << error.what() << '\n'; return 1; }
