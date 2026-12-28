#include <stdexcept>
#include <string>
// GroupEngine imports this helper before GroupPlotter includes the profile.
// Keep that actual inclusion-order collision visible in this focused target.
namespace group_tools { inline void require(bool condition, std::string const& message) { if (!condition) throw std::runtime_error(message); } }
namespace group_grow { using group_tools::require; }
#include "host/GroupHarvesterProfile.hpp"
#include "host/GroupComputeSettings.hpp"
#include <iostream>
#ifdef _WIN32
#include <shellapi.h>
#endif

namespace fs = std::filesystem;
using namespace group_grow;
void check(bool condition, char const* message)
{ if (!condition) throw std::runtime_error(message); }
template<class Function> void rejects(Function function, char const* message)
{
    try { function(); }
    catch (std::runtime_error const&) { return; }
    throw std::runtime_error(message);
}
FarmingProfile profile(std::string const& text)
{ std::istringstream in(text); return read_farming_profile(in); }
profile_detail::ChiaConfig config(std::string const& text)
{ std::istringstream in(text); return profile_detail::read_chia_config(in); }
void write(fs::path const& path, std::string const& text)
{ std::ofstream file(path, std::ios::binary); file << text; check(bool(file), "cannot write test fixture"); }
void memory_bound_tests()
{
#ifdef __linux__
    auto const root = fs::temp_directory_path() / ("xchplot2-memory-bound-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    fs::create_directories(root / "child" / "leaf");
    struct Remove { fs::path path; ~Remove() { std::error_code error; fs::remove_all(path, error); } } remove{root};
    write(root / "memory.max", "1024"); write(root / "memory.current", "256");
    write(root / "child" / "memory.max", "768"); write(root / "child" / "memory.current", "512");
    auto const mounts = "20 10 0:28 /slice " + root.string() + " rw - cgroup2 cgroup rw\n";
    auto const legacy = "21 10 0:29 /slice " + root.string() + " rw - cgroup cgroup rw,memory,cpu,cpuacct\n";
    auto visit = [&](std::string controller, bool unified, auto observer) {
        std::istringstream memberships(unified ? "0::/slice/child/leaf" : "5:cpu,cpuacct,memory:/slice/child/leaf");
        std::istringstream filesystems(unified ? mounts : legacy);
        profile_detail::visit_cgroup_ancestors(controller, memberships, filesystems, observer);
    };
    auto memory = [&](bool unified = true, uint64_t host_available = 4096) {
        profile_detail::HostMemoryBound result{4096, host_available};
        visit("memory", unified, [&](auto const& path, bool current) { profile_detail::tighten_memory_bound(result, path, current); });
        return result;
    };
    auto bound = memory();
    check(bound.capacity == 768 && bound.available == 768 - 512, "ancestor cgroup limits did not bound effective free memory");
    write(root / "child/memory.stat", "inactive_file 384\nfile_dirty 64\nfile_writeback 32\nshmem 500\nunevictable 125\n");
    check(memory().available == 544 && memory(true, 300).available == 300, "clean cache credit escaped the cgroup or host bounds");
    write(root / "child/memory.high", "640");
    bound = memory();
    check(bound.capacity == 768 && bound.available == 416 && bound.reclaim_limited && !memory(true, 300).reclaim_limited,
        "throttling must respect clean cache and host headroom without changing physical capacity");
    write(root / "child/memory.high", "1024");
    check(memory().available == 544 && !memory().reclaim_limited, "a loose throttle boundary masked a hard cgroup limit");
    write(root / "child/memory.high", "max");
    write(root / "child/memory.stat", "inactive_file 384\nfile_dirty 1024\nfile_writeback 32\n");
    check(memory().available == 256, "dirty cache increased the memory offer");
    write(root / "child/memory.stat", "inactive_file 384\nfile_dirty 0\n");
    check(memory().available == 256, "incomplete cache counters increased the memory offer");
    write(root / "child" / "memory.max", "max");
    bound = memory();
    check(bound.capacity == 1024 && bound.available == 1024 - 256, "unlimited child hid an inherited cgroup limit");
    write(root / "child/memory.high", "560");
    bound = memory();
    check(bound.capacity == 1024 && bound.available == 48 && bound.reclaim_limited,
        "an unlimited hard cap hid an inherited throttle boundary");
    write(root / "child/memory.high", "511");
    check(!memory().available && memory().reclaim_limited, "charged memory above memory.high granted new work");
    write(root / "child/memory.high", "max");
    check(!memory().reclaim_limited && memory().available == 768, "unlimited throttle changed parent headroom");
    write(root / "memory.stat", "inactive_file 1024\nfile_dirty 0\nfile_writeback 0\n");
    check(memory().available == 1024, "cache credit exceeded charged memory");
    fs::remove(root / "memory.current");
    bound = memory();
    check(bound.capacity == 1024 && !bound.available, "unobservable cgroup usage granted host headroom");
    write(root / "memory.limit_in_bytes", "512"); write(root / "memory.usage_in_bytes", "128");
    bound = memory(false);
    check(bound.capacity == 512 && bound.available == 512 - 128, "legacy memory-controller limit was ignored");
    write(root / "memory.stat", "inactive_file 25\ndirty 10\nwriteback 5\ntotal_inactive_file 96\ntotal_dirty 32\ntotal_writeback 8\n");
    check(memory(false).available == 440, "hierarchical v1 charges used local cache statistics");
    write(root / "memory.use_hierarchy", "0");
    check(memory(false).available == 394, "local v1 charges used hierarchical cache statistics");

    double allowance = 0;
    auto cpus = [&](unsigned inherited, bool unified = true) {
        allowance = inherited;
        visit("cpu", unified, [&](auto const& path, bool current) {
            inherited = profile_detail::cgroup_cpu_lanes(path, current, inherited, &allowance);
        });
        return inherited;
    };
    write(root / "cpu.max", "250000 100000"); write(root / "child/cpu.max", "max 100000");
    check(cpus(24) == 2 && allowance == 2.5 && cpus(1) == 1 && allowance == 1, "CPU bandwidth must bound the inherited affinity");
    write(root / "child/cpu.max", "5000 10000");
    check(cpus(24) == 1 && allowance == 0.5 && cpus(0) == 0 && allowance == 0, "a fractional CPU must grant one lane within the inherited affinity");
    write(root / "cpu.cfs_quota_us", "300000"); write(root / "cpu.cfs_period_us", "100000");
    write(root / "child/cpu.cfs_quota_us", "-1"); write(root / "child/cpu.cfs_period_us", "100000");
    check(cpus(8, false) == 3, "an unlimited v1 child hid its parent CPU quota");
    write(root / "cpu.cfs_period_us", "0");
    check(cpus(8, false) == 8, "an invalid quota period changed CPU capacity");
    profile_detail::CgroupCpuWindow cpu;
    auto const start = std::chrono::steady_clock::now();
    auto observe = [&](int ms, unsigned quota, uint64_t used, std::optional<uint64_t> own, unsigned active) {
        cpu.observe(start + std::chrono::milliseconds(ms), {quota, 100000}, {used, {}}, own, own, active);
    };
    observe(0, 100000, 0, {}, 0);
    observe(100, 100000, 100000000, {}, 0);
    check(!cpu.lanes && cpu.busy_permille == 1000, "another process consuming the quota left an available CPU");
    observe(200, 100000, 101000000, {}, 0);
    check(cpu.lanes == 1 && cpu.busy_permille == 10, "service overhead hid an idle CPU");
    observe(200, 100000, 101000000, {}, 0);
    check(cpu.lanes == 1 && cpu.busy_permille == 10, "a second mount of the same quota erased available CPU");
    observe(300, 200000, 102000000, 0, 1);
    check(!cpu.lanes && !cpu.busy_permille, "new quota reused usage from a different limit");
    observe(400, 200000, 302000000, 100000000, 1);
    check(cpu.lanes == 1 && cpu.busy_permille == 500, "active worker CPU credit concealed competing work");
    observe(500, 50000, 302000000, {}, 0);
    observe(600, 50000, 302000000, {}, 0);
    check(cpu.lanes == 1, "idle fractional quota lost its one throttled lane");
    observe(700, 50000, 352000000, {}, 0);
    check(!cpu.lanes, "saturated fractional quota granted another lane");
    write(root / "cpu.stat", "usage_usec 1000\nnr_periods 10\nnr_throttled 2\n");
    check(profile_detail::cgroup_cpu_counters(root, true).usage_ns == 1000000, "v2 CPU usage units changed");
    write(root / "cpuacct.usage", "12345");
    write(root / "cpu.stat", "nr_periods 10\nnr_throttled 2\nthrottled_time 15\n");
    auto const counters = profile_detail::cgroup_cpu_counters(root, false);
    check(counters.usage_ns == 12345 && counters.throttled_periods == 2, "v1 CPU accounting counters were lost");
    profile_detail::CgroupCpuWindow separate_accounting;
    auto sample_throttling = [&](int ms, uint64_t throttled) {
        separate_accounting.observe(start + std::chrono::milliseconds(ms), {200000, 100000},
            {{}, throttled}, {}, {}, 0);
    };
    sample_throttling(0, 2);
    sample_throttling(100, 2);
    check(separate_accounting.lanes == 1 && !separate_accounting.busy_permille,
        "an unthrottled v1 group without usage accounting may probe one lane but cannot establish idle");
    sample_throttling(200, 3);
    check(!separate_accounting.lanes && !separate_accounting.busy_permille,
        "a throttled v1 group without usage accounting offered CPU or reported a measurement");
    separate_accounting.observe(start + std::chrono::milliseconds(300), {200000, 100000}, {0, 3}, {}, {}, 0);
    check(!separate_accounting.busy_permille, "a first usage counter was treated as an interval");
    separate_accounting.observe(start + std::chrono::milliseconds(400), {200000, 100000}, {0, 3}, {}, {}, 0);
    check(separate_accounting.lanes == 2 && separate_accounting.busy_permille == 0,
        "CPU activity did not recover after accounting became available");
    // A subtree bind may retain its host root while membership names a path
    // in the cgroup namespace. Only the mount containing this thread applies.
    write(root / "child/cgroup.threads", std::to_string(::syscall(SYS_gettid)));
    std::istringstream members("0::/child"), mounted(mounts + "22 10 0:28 /other " + (root / "elsewhere").string() + " rw - cgroup2 cgroup rw\n");
    std::vector<fs::path> visited;
    profile_detail::visit_cgroup_ancestors("cpu", members, mounted, [&](auto const& path, bool) { visited.push_back(path); });
    check(visited == std::vector<fs::path>{root / "child", root}, "namespace-relative membership matched the wrong subtree");
    check(profile_detail::cgroup_mount_path("/memory\\040limit\\134name") == "/memory limit\\name", "escaped cgroup mount path changed identity");
#endif
}
fs::path utf8_path(std::string const& value)
{ return fs::path(reinterpret_cast<char8_t const*>(value.c_str())); }
int fake_chia(int argc, char** argv)
{
    if (argc != 6 || std::string_view(argv[3]) != "rpc" || std::string_view(argv[4]) != "harvester") return 30;
#ifdef _WIN32
    int wide_count = 0; auto wide = ::CommandLineToArgvW(::GetCommandLineW(), &wide_count);
    if (!wide || wide_count != argc) { if (wide) ::LocalFree(wide); return 34; }
    fs::path root(wide[2]); ::LocalFree(wide);
#else
    fs::path root = utf8_path(argv[2]);
#endif
    if (fs::exists(root / "slow")) std::this_thread::sleep_for(std::chrono::seconds(5));
    if (fs::exists(root / "fail")) return 31;
    if (std::string_view(argv[5]) == "probe_stdio")
    {
        if (std::cin.get() != std::char_traits<char>::eof()) return 35;
        std::cout << "stdout" << std::flush;
        std::cerr << "stderr";
    }
    else if (std::string_view(argv[5]) == "get_version") std::cout << "{\"success\":true,\"version\":\"fixture-development\"}";
    else if (std::string_view(argv[5]) == "get_plots")
    {
        std::ifstream input(root / "rpc.json", std::ios::binary); if (!input) return 32;
        std::cout << input.rdbuf();
    }
    else return 33;
    return 0;
}
void json_tests()
{
    std::string const prefix = "{\"schema_version\":1,\"model\":\"" + std::string(farming_model_identity) + '"';
    auto partial = profile(prefix + ",\"lookup_workers\":12,\"source\":\"explicit\"}");
    check(partial.config.lookup_workers == 12 && partial.config.memory_bytes == FarmingConfig{}.memory_bytes,
        "hand-edited profile did not preserve omitted assumptions");
    partial.config.reader = FarmingReader::cached; partial.config.index_cache_bytes = 4096;
    partial.config.cpu_work_weight = 0.125L; partial.config.io_work_weight = 2.5L;
    partial.config.filter_bits = 7; partial.config.future_filter_bits = 6;
    partial.config.group_members_override = 100; partial.config.collection_order = group_grow::FarmingCollectionOrder::fixed; partial.config.collection_override = 9;
    partial.config.k = 18; partial.config.strength = 3;
    partial.captured_at = "2026-11-03T19:00:00Z"; partial.chia_version = "development";
    partial.host_name = "final-harvester";
    partial.assumptions.push_back("Unicode \xf0\x9f\x8c\xb1 and \"quotes\"\n");
    std::ostringstream out; write_farming_profile_json(out, partial);
    auto copied = profile("{\"farming_plan\":true,\"farming_profile\":" + out.str() + ",\"destinations\":[]}");
    auto expected = partial.config; expected.k = FarmingConfig{}.k; expected.strength = FarmingConfig{}.strength;
    expected.group_members_override = 0; expected.collection_order = group_grow::FarmingCollectionOrder::automatic; expected.collection_override = 0;
    check(copied.config == expected && copied.assumptions == partial.assumptions && copied.captured_at == partial.captured_at && copied.host_name == partial.host_name,
        "portable profile lost harvester inputs or imported plot assignments");
    check(out.str().find("\"k\"") == out.str().npos && out.str().find("group_members") == out.str().npos,
        "portable profile contains plot-specific inputs");
    auto native = partial; native.host_name = "native-byte-\xff";
    native.assumptions.push_back("truncated-\xe2\x82 surrogate-\xed\xa0\x80");
    std::ostringstream escaped; write_farming_profile_json(escaped, native);
    auto imported = profile(escaped.str());
    check(imported.host_name == native.host_name && imported.assumptions == native.assumptions &&
        escaped.str().find(R"("host_name":{"bytes_hex":"6e61746976652d627974652dff"})") != std::string::npos,
        "native text bytes did not round-trip through a portable profile");
    check(profile_detail::JsonReader(R"({"bytes_hex":"ff"})").read().kind == profile_detail::Json::object,
        "external RPC JSON was interpreted as xchplot2 native text");
    for (auto const& bad : std::vector<std::string>{
        "", "{", prefix, prefix + ",}", prefix + ",\"lookup_workers\":1,\"lookup_workers\":2}",
        prefix + ",\"lookup_workers\":01}", prefix + ",\"lookup_workers\":-1}",
        prefix + ",\"lookup_workers\":1.5}", prefix + ",\"lookup_workers\":18446744073709551616}",
        prefix + ",\"lookup_workers\":0}", prefix + ",\"harvester_cores\":1025}",
        prefix + ",\"reader\":\"future-reader\"}", prefix + ",\"memory_bytes\":0}",
        prefix + ",\"deadline_seconds\":1e9999}", prefix + ",\"deadline_seconds\":-2}",
        prefix + ",\"source\":\"\\ud800\"}", prefix + ",\"source\":\"\\udc00\"}",
        prefix + R"(,"source":"caf\xE9"})", prefix + R"(,"source":"\U0001F331"})",
        prefix + R"(,"source":{"bytes_hex":"f"}})", prefix + R"(,"source":{"bytes_hex":"fg"}})",
        prefix + R"(,"source":{"bytes_hex":"c3bf"}})", prefix + R"(,"source":{"bytes_hex":1}})",
        prefix + ",\"source\":\"\xc0\xaf\"}", prefix + ",\"source\":\"\xed\xa0\x80\"}",
        prefix + ",\"unknown\":{\"duplicate\":1,\"duplicate\":2}}", prefix + ",\"inventory_available\":true}", prefix + "} trailing",
        "{\"schema_version\":2,\"model\":\"group-farming-3\"}",
        "{\"schema_version\":1,\"model\":\"other-model\"}", "{\"farming_profile\":null}"})
        rejects([&] { profile(bad); }, "malformed profile was accepted");
    std::string nested = "0"; for (unsigned i = 0; i < 40; ++i) nested = '[' + nested + ']';
    rejects([&] { profile(prefix + ",\"unknown\":" + nested + '}'); }, "unbounded JSON nesting accepted");
    rejects([&] { profile(std::string(profile_detail::profile_bytes + 1, ' ')); }, "oversized profile was accepted");
    auto unicode = profile(prefix + ",\"source\":\"\\ud83c\\udf31\"}");
    check(unicode.source == "\xf0\x9f\x8c\xb1", "valid Unicode surrogate pair was not decoded");
    FarmingProfile retained; auto const initial_memory = farming_profile_memory(retained);
    retained.host_name.reserve(4096); retained.assumptions.reserve(64); retained.assumptions.emplace_back(8192, 'a');
    check(farming_profile_memory(retained) >= sizeof(FarmingProfile) + retained.host_name.capacity() +
        retained.assumptions.capacity() * sizeof(std::string) + retained.assumptions.back().capacity() &&
        farming_profile_memory(retained) > initial_memory, "retained profile string/vector capacity was not accounted");
    rejects([&] { std::istringstream input(out.str()); read_farming_profile(input, 16); }, "profile parsing memory budget was ignored");
    rejects([&] { profile_detail::JsonReader("[0,0,0,0]", 1024).read(); }, "JSON structure allocation budget was ignored");
}
void compute_settings_tests()
{
    using namespace pos2gpu;
    GroupOptions original;
#ifndef _WIN32
    auto const root = fs::temp_directory_path() / ("xchplot2-compute-path-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    fs::create_directories(root / "physical" / "child");
    struct Remove { fs::path path; ~Remove() { std::error_code error; fs::remove_all(path, error); } } remove{root};
    fs::create_directory_symlink(root / "physical" / "child", root / "alias");
    fs::create_directory_symlink(root / "physical" / "child", root / "physical" / "config");
    for (auto key : {"--compute-directory", "--compute-ca", "--compute-cert", "--compute-key"})
    {
        GroupOptions nested;
        set_group_compute_setting(nested, key, (root / "alias" / ".." / "config").string());
        check(nested.compute_settings.at(key) == (root / "physical" / "config").string(),
            "saved compute path changed its physical parent or followed the final name");
    }
#endif
    auto const directory = fs::absolute(utf8_path("compute \xc3\xa9 ' pool")).u8string();
    std::string const path(reinterpret_cast<char const*>(directory.data()), directory.size());
    for (auto const& [key, value] : std::vector<std::pair<std::string, std::string>>{
        {"--compute-directory", path}, {"--compute-local", "off"}, {"--compute-broker", "[::1]:18444"},
        {"--compute-owner-id", "farm owner"}, {"--compute-codec-ram", "0"}, {"--compute-inflight", "2"},
        {"--compute-output", "packed"}, {"--compute-writers", "3"},
        {"--compute-timeout-ms", "120000"}, {"--compute-socket-timeout-ms", "2000"}, {"--compute-frame-bytes", "65536"}})
        check(set_group_compute_setting(original, key, value), "compute option was not captured");
    std::ostringstream saved; saved << "{\"compute_settings\":"; write_group_compute_settings(saved, original); saved << '}';
    auto const document = profile_detail::JsonReader(saved.str()).read();
    GroupOptions resumed;
    check(apply_group_compute_settings(resumed, document) && resumed.pool_directory == path && !resumed.automatic_local_compute &&
        resumed.pool_broker == "[::1]:18444" && resumed.pool_owner == "farm owner" && resumed.pool_owner_explicit &&
        resumed.pool_output == "packed" && resumed.pool_writers == 3 &&
        !resumed.pool_codec_auto && !resumed.pool_codec_ram && resumed.pool_inflight == 2 && resumed.pool_frame_bytes == 65536 &&
        resumed.pool_timeout_ms == 120000 && resumed.pool_socket_timeout_ms == 2000,
        "local profile continuation lost compute selection");
    check(!apply_group_compute_settings(resumed, document), "unchanged local settings were reapplied");
    GroupOptions older;
    apply_group_compute_settings(older, profile_detail::JsonReader(
        R"({"compute_settings":{"schema":1,"options":{"--compute-offer-ram":"1048576"}}})").read());
    check(older.pool_offer_ram == 1048576 && older.compute_settings.contains("--offer-ram"),
        "an existing profile lost its local RAM ceiling");
    GroupOptions override;
    set_group_compute_setting(override, "--compute-local", "on"); set_group_compute_setting(override, "--compute-codec-ram", "auto");
    apply_group_compute_settings(override, document);
    check(override.automatic_local_compute && override.pool_codec_auto && override.pool_directory == path,
        "explicit on/auto did not override saved preferences");
    GroupOptions disabled; set_group_compute_setting(disabled, "--compute", "off");
    apply_group_compute_settings(disabled, document);
    check(disabled.compute_mode == "off" && disabled.pool_broker.empty() && disabled.pool_owner.empty() && disabled.pool_codec_auto,
        "explicit compute off retained incompatible inherited connections");
    rejects([&] { GroupOptions invalid; apply_group_compute_settings(invalid,
        profile_detail::JsonReader("{\"compute_settings\":{\"schema\":1,\"options\":{\"--seed\":\"secret\"}}}").read()); },
        "compute settings accepted unrelated private-key options");
    rejects([&] { GroupOptions invalid; apply_group_compute_settings(invalid,
        profile_detail::JsonReader("{\"compute_settings\":{\"schema\":2,\"options\":{}}}").read()); },
        "unknown compute settings version was accepted");
}
void calibration_scope_tests()
{
    FarmingProfile scoped; scoped.config.k = 18; scoped.config.strength = 3; scoped.config.reader = FarmingReader::cached;
    scoped.reader_calibration = ReaderCalibrationScope{18, 3, FarmingReader::cached, reader_calibration_method,
        std::nextafter(2.0L, 3.0L)};
    scoped.source = "local-detection"; scoped.host_name = "imported-harvester"; scoped.captured_at = "2025-01-02T03:04:05Z";
    scoped.config_status = "original configuration"; scoped.inventory_status = "original inventory";
    scoped.inventory_available = true; scoped.inventory_v2_files = 3; scoped.inventory_v2_members = 12;
    scoped.detected_logical_cpus = 8; scoped.detected_available_memory_bytes = 8192;
    scoped.reader_calibration->host_name = "calibration-machine";
    scoped.reader_calibration->captured_at = "2026-11-03T20:00:00Z";
    std::ostringstream out; write_farming_profile_json(out, scoped);
    auto const copied = profile("{\"reader_calibration\":true,\"farming_profile\":" + out.str() + '}');
    check(out.str().find("\"schema_version\":2") != std::string::npos && copied.reader_calibration == scoped.reader_calibration &&
        copied.config.k == 18 && copied.config.strength == 3 && copied.config.reader == FarmingReader::cached,
        "scoped reader calibration lost parameters, method or full-precision margin");
    check(static_cast<FarmingProfileMetadata const&>(copied) == static_cast<FarmingProfileMetadata const&>(scoped),
        "reader calibration relabeled an imported host/configuration/inventory snapshot");
    validate_reader_calibration_scope(copied, copied.config);
    auto sparse = scoped;
    sparse.config.reader = sparse.reader_calibration->reader = FarmingReader::sparse;
    std::ostringstream sparse_json; write_farming_profile_json(sparse_json, sparse);
    auto const imported = profile(sparse_json.str());
    check(imported.config.reader == FarmingReader::sparse && imported.reader_calibration == sparse.reader_calibration,
        "sparse reader changed during profile export");
    rejects([&] { validate_reader_calibration_scope(imported, copied.config); },
        "sparse reader calibration was reused for an expanded cache");
    auto changed = scoped.config; changed.k = 28;
    rejects([&] { validate_reader_calibration_scope(copied, changed); }, "calibration accepted another k");
    changed = scoped.config; changed.strength = 4;
    rejects([&] { validate_reader_calibration_scope(copied, changed); }, "calibration accepted another strength");
    changed = scoped.config; changed.reader = FarmingReader::stateless;
    rejects([&] { validate_reader_calibration_scope(copied, changed); }, "calibration accepted another reader");
    auto replace = [&](std::string const& from, std::string const& to)
    {
        auto text = out.str(); auto const at = text.find(from); check(at != text.npos, "missing scoped profile fixture field");
        text.replace(at, from.size(), to); return text;
    };
    check(profile(replace("\"plot_format\":\"pos2-1.0\",", "")).reader_calibration == scoped.reader_calibration,
        "a legacy reader profile lost its original format");
    rejects([&] { profile("{\"plot_format\":\"future\",\"farming_profile\":" + out.str() + '}'); },
        "another format's report was used to calibrate this build");
    rejects([&] { profile("{\"farming_profile\":{\"plot_format\":\"future\"," + out.str().substr(1) + '}'); },
        "another format's embedded profile overrode the calibration scope");
    for (auto const& bad : {replace("\"schema_version\":2", "\"schema_version\":1"),
             replace("\"plot_format\":\"pos2-1.0\"", "\"plot_format\":\"future\""),
             replace(farming_model_identity, farming_sparse_model_identity),
             replace("\"k\":18", "\"k\":256"), replace("\"k\":18", "\"k\":19"),
             replace("\"strength\":3", "\"strength\":63"),
             replace(reader_calibration_method, "unknown-reader-method"),
             replace("\"margin\":2.", "\"margin\":0.")})
        rejects([&] { profile(bad); }, "unsupported or inconsistent calibration scope was accepted");
    auto mismatch = scoped; mismatch.config.k = 28;
    rejects([&] { std::ostringstream text; write_farming_profile_json(text, mismatch); },
        "calibrated profile was re-exported with mismatched target parameters");
    auto ranged = profile("{\"reader_calibration\":true,\"sampled_members\":{\"min\":3,\"max\":7},\"farming_profile\":" + out.str() + '}');
    check(ranged.reader_calibration->coverage(1, 3) == "extrapolated" &&
        ranged.reader_calibration->coverage(4, 7) == "within-sampled-range" &&
        ranged.reader_calibration->coverage(7, 8) == "extrapolated" &&
        copied.reader_calibration->coverage(4, 4) == "unknown-sampled-range",
        "legacy report membership was discarded or standalone legacy range was invented");
    std::ostringstream extended; write_farming_profile_json(extended, ranged);
    check(extended.str().find("\"schema_version\":3") != std::string::npos &&
        profile(extended.str()).reader_calibration == ranged.reader_calibration, "scoped membership did not survive profile export");
    rejects([&] { profile("{\"reader_calibration\":true,\"sampled_members\":{\"min\":4,\"max\":7},\"farming_profile\":" + extended.str() + '}'); },
        "conflicting report/profile membership range was accepted");
    auto measured = ranged;
    auto& devices = measured.reader_calibration->storage;
    devices.push_back({std::string(64, 'a'), 180000000, 750000, 2});
    std::ostringstream measured_json; write_farming_profile_json(measured_json, measured);
    check(measured_json.str().find("\"schema_version\":4") != std::string::npos &&
        profile(measured_json.str()).reader_calibration == measured.reader_calibration, "scoped storage costs did not survive profile export");
    auto invalid = [&] { std::ostringstream out; write_farming_profile_json(out, measured); };
    devices.push_back(devices.front());
    rejects(invalid, "duplicate storage scope was exported");
    devices.pop_back(); devices.front().concurrency = 3;
    rejects(invalid, "unmeasured storage concurrency was exported");
    devices.front().concurrency = 2; devices.front().device_key.clear();
    rejects(invalid, "an unidentified storage sample was exported");
    ranged.reader_calibration->sampled_min_members = 8;
    rejects([&] { std::ostringstream invalid; write_farming_profile_json(invalid, ranged); }, "inverted calibration membership range was exported");
}
void config_tests()
{
    auto observed = config("self_hostname: &self_hostname \"localhost\"\r\nharvester:\r\n  farmer_peers:\r\n  - host: *self_hostname\r\n    port: 8447\r\n  num_threads: 30 # shared v1/v2 executor\r\n  logging: *logging\r\nfarmer:\r\n  num_threads: 999\r\n");
    check(observed.workers == 30 && observed.local_rpc, "conventional Chia config was not detected");
    auto services = config("selected_network: &selected_network \"testnet11\" # shared\nfarmer:\n  selected_network: *selected_network\n"
        "solver:\n  nested:\n    selected_network: testnet11\n  selected_network: 'mainnet' # old default\n");
    check(services.farmer_network == "testnet11" && services.solver_network == "mainnet",
        "the service override was hidden by a nested key or the shared Chia network");
    services = config("solver:\n  selected_network: mainnet\n  selected_network: testnet11\nfarmer:\n  selected_network: *unknown\n");
    check(services.farmer_network.empty() && services.solver_network.empty(), "ambiguous service settings were trusted");
    check(!config("self_hostname: remote.example\nharvester:\n  num_threads: 30\n").local_rpc,
        "remote RPC endpoint was accepted for local detection");
    for (auto const& unsupported : std::vector<std::string>{
        "harvester: {num_threads: 30}\n", "harvester: *harvester\n", "harvester:\n  num_threads: *threads\n",
        "harvester:\n  num_threads: 30\n  num_threads: 20\n", "harvester:\n  num_threads: 30\nharvester:\n  num_threads: 20\n",
        "harvester:\n  num_threads: 30\n  <<: *defaults\n", "harvester:\n  num_threads: 30\n\"harvester\": {num_threads: 20}\n",
        "self_hostname: localhost\n\"self_hostname\": remote.example\nharvester:\n  num_threads: 30\n",
        "harvester:\n  \"num_threads\": 30\n", "harvester:\n\tnum_threads: 30\n",
        "harvester:\n  num_threads: 0\n", "harvester:\n  num_threads: 1025\n", "harvester:\n  num_threads: 30\n---\n",
        "harvester:\n  num_threads: 30.0\n", "harvester:\n  num_threads: \"30\"\n", "harvester:\n  plot_directories: []\n"})
    {
        auto value = config(unsupported);
        check(!value.workers && value.status.starts_with("unsupported:"), "unsupported Chia config was treated as observed");
    }
}
#ifdef _WIN32
void windows_chia_installations(fs::path const& root)
{
    struct Environment
    {
        wchar_t const* name;
        std::wstring previous;
        Environment(wchar_t const* key, fs::path const& directory) : name(key)
        {
            if (auto const* value = ::_wgetenv(name)) previous = value;
            check(!::_wputenv_s(name, directory.c_str()), "could not isolate the Chia installation fixture");
        }
        ~Environment() { ::_wputenv_s(name, previous.c_str()); }
    };
    auto const account = root / L"local data", shared = root / L"program files";
    auto const daemon = fs::path(L"resources/app.asar.unpacked/daemon/chia.exe");
    auto const user_cli = account / L"Programs/Chia" / daemon, machine_cli = shared / L"Chia" / daemon;
    for (auto const& path : {user_cli, machine_cli})
    {
        fs::create_directories(path.parent_path());
        write(path, "Chia CLI fixture");
    }
    write(shared / L"Chia/Chia.exe", "Chia desktop fixture");
    Environment local(L"LOCALAPPDATA", account), program_files(L"ProgramFiles", shared);
    {
        Environment search(L"PATH", shared / L"Chia");
        check(profile_detail::find_chia_executable() == fs::canonical(machine_cli), "installer root on PATH did not select its daemon CLI");
    }
    Environment search(L"PATH", root / L"absent");
    check(profile_detail::find_chia_executable() == fs::canonical(user_cli), "per-user Chia installation was not found");
    fs::remove(user_cli);
    check(profile_detail::find_chia_executable() == fs::canonical(machine_cli), "machine-wide Chia installation was not found");
}
#endif
void process_tests(fs::path const& executable)
{
    auto root = fs::temp_directory_path() / utf8_path("xchplot2-profile-test space-\xc3\xa9-" +
        std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    fs::create_directories(root / "config");
    struct Cleanup { fs::path root; ~Cleanup() { std::error_code error; fs::remove_all(root, error); } } cleanup{root};
#ifdef _WIN32
    windows_chia_installations(root);
#endif
    auto const config_path = root / "config/config.yaml";
    // A reader probe must not consume the plotting command's input, even
    // when the command's own output streams were closed before launch.
    write(root / "operator-input", "x");
    auto probe_stdio = [&] {
        auto result = profile_detail::run_chia(executable, root, "probe_stdio", std::chrono::seconds(5), 1024);
        return result.exit_code == 0 && result.output == "stdoutstderr";
    };
#ifdef _WIN32
    SECURITY_ATTRIBUTES attributes{sizeof(attributes), nullptr, TRUE};
    auto input = ::CreateFileW((root / "operator-input").c_str(), GENERIC_READ, FILE_SHARE_READ,
        &attributes, OPEN_EXISTING, 0, nullptr);
    auto saved = ::GetStdHandle(STD_INPUT_HANDLE);
    check(input != INVALID_HANDLE_VALUE && ::SetStdHandle(STD_INPUT_HANDLE, input), "cannot set probe input");
    bool const captured = probe_stdio();
    ::SetStdHandle(STD_INPUT_HANDLE, saved); ::CloseHandle(input);
    check(captured, "reader inherited the operator's input or lost output");
#else
    auto const child = ::fork();
    check(child >= 0, "cannot start redirected reader fixture");
    if (!child)
    {
        int input = ::open((root / "operator-input").c_str(), O_RDONLY);
        if (input < 0 || ::dup2(input, STDIN_FILENO) < 0) ::_exit(1);
        if (input != STDIN_FILENO) ::close(input);
        ::close(STDOUT_FILENO); ::close(STDERR_FILENO);
        ::_exit(probe_stdio() ? 0 : 1);
    }
    int status;
    pid_t waited;
    do { waited = ::waitpid(child, &status, 0); } while (waited < 0 && errno == EINTR);
    check(waited == child && WIFEXITED(status) && WEXITSTATUS(status) == 0,
        "reader inherited the operator's input or lost output");
    struct sigaction ignore{}, previous{};
    ignore.sa_handler = SIG_IGN; sigemptyset(&ignore.sa_mask);
    check(!::sigaction(SIGCHLD, &ignore, &previous), "cannot set automatic child reaping");
    auto reaped = profile_detail::run_chia(executable, root, "get_version", std::chrono::seconds(5), 1024);
    check(!::sigaction(SIGCHLD, &previous, nullptr), "cannot restore child reaping");
    check(reaped.started && !reaped.timed_out && reaped.exit_code == -1,
        "reader reported success without observing its exit status");
#endif
    std::string const response = std::string(32768, ' ') + "{\"success\":true}";
    write(root / "rpc.json", response);
    auto complete = profile_detail::run_chia(executable, root, "get_plots", std::chrono::seconds(5), response.size());
    check(complete.exit_code == 0 && complete.output == response, "reader lost the final bytes at process exit");
    std::string const local = "self_hostname: localhost\nharvester:\n  num_threads: 30\n";
    std::string const inventory = "{\"success\":true,\"plots\":[{\"size\":32},{\"size\":130,\"group_size\":25},{\"size\":131,\"group_size\":7}],\"failed_to_open_filenames\":[\"private/path\"],\"not_found_filenames\":[\"no-key\"]}";
    write(config_path, local); write(root / "rpc.json", inventory);
    ChiaDetectionOptions options; options.root = root; options.executable = executable;
    auto detected = detect_farming_profile(options);
    check(detected.inventory_available && detected.inventory_v1_files == 1 && detected.inventory_v2_files == 2 &&
        detected.inventory_v2_members == 32 && detected.inventory_failed_files == 1 && detected.inventory_no_key_files == 1,
        "actual subprocess RPC inventory was not counted");
    std::string const id(64, 'a');
    auto const current = "{\"success\":true,\"plots\":[{\"size\":32,\"plot_id\":\"" + id +
        "\",\"compression_level\":0,\"group_plot_id\":null,\"strength\":null,\"group_size\":null,\"meta_group\":null},"
        "{\"size\":null,\"plot_id\":null,\"compression_level\":null,\"group_plot_id\":\"0x" + id +
        "\",\"strength\":2,\"group_size\":25,\"meta_group\":3}],\"failed_to_open_filenames\":[\"private/path\"],\"not_found_filenames\":[\"no-key\"]}";
    write(root / "rpc.json", current); detected = detect_farming_profile(options);
    check(detected.inventory_available && detected.inventory_v1_files == 1 && detected.inventory_v2_files == 1 &&
        detected.inventory_v2_members == 25 && detected.inventory_failed_files == 1 && detected.inventory_no_key_files == 1,
        "current Chia snapshot lost a loaded file or counted its V2 members as separate files");
    auto sized = current; sized.replace(sized.find("\"size\":null"), 11, "\"filename\":\"/plots/test.gplot\",\"size\":28");
    write(root / "rpc.json", sized);
    std::vector<LoadedPlot> loaded;
    auto const modern = detect_farming_profile(options, &loaded);
    check(modern.inventory_available && modern.inventory_v2_members == 25 && modern.inventory_v1_files == 1 &&
        loaded.size() == 1 && loaded[0].group_k == 28 && loaded[0].size == 130 && loaded[0].id == id,
        "explicit k was mistaken for a V1 plot or lost during registry normalization");
    for (auto value : {"130", "0", "27", "256", "\"28\""})
    {
        auto conflict = current; conflict.replace(conflict.find("\"size\":null"), 11, std::string("\"size\":") + value);
        write(root / "rpc.json", conflict);
        check(!detect_farming_profile(options).inventory_available, "conflicting explicit Chia registry fields supplied a partial count");
    }
    write(root / "rpc.json", current);
    check(detected.config.lookup_workers == 30 && detected.config.reader == FarmingReader::stateless &&
        detected.config.memory_bytes == FarmingConfig{}.memory_bytes && !detected.captured_at.empty() &&
        detected.chia_version == "fixture-development" && !detected.host_name.empty(), "detection confused observed and assumed inputs");
    std::ostringstream exported; write_farming_profile_json(exported, detected);
    auto const root_encoded = root.generic_u8string(); std::string const root_text(root_encoded.begin(), root_encoded.end());
    check(exported.str().find("private/path") == exported.str().npos && exported.str().find("no-key") == exported.str().npos &&
        exported.str().find(root_text) == exported.str().npos, "private inventory details leaked into profile");
    options.lookup_workers = 3; detected = detect_farming_profile(options);
    check(detected.config.lookup_workers == 3 && detected.inventory_available, "explicit remaining worker budget did not override config");
    write(config_path, "self_hostname: remote.example\nharvester:\n  num_threads: 30\n");
    write(root / "fail", ""); detected = detect_farming_profile(options);
    check(!detected.inventory_available && detected.inventory_status.find("loopback") != std::string::npos,
        "local detection attempted a remote Chia RPC");
    fs::remove(root / "fail"); write(config_path, local);
    for (auto const& malformed : {"{", "{\"success\":false}", "{\"success\":true,\"plots\":[{\"size\":130}],\"failed_to_open_filenames\":[],\"not_found_filenames\":[]}",
        "{\"success\":true,\"plots\":[{\"size\":128,\"group_size\":1}],\"failed_to_open_filenames\":[],\"not_found_filenames\":[]}",
        "{\"success\":true,\"plots\":[{\"size\":0}],\"failed_to_open_filenames\":[],\"not_found_filenames\":[]}",
        "{\"success\":true,\"plots\":[],\"failed_to_open_filenames\":[123],\"not_found_filenames\":[]}",
        "{\"success\":true,\"plots\":[],\"plots\":[],\"failed_to_open_filenames\":[],\"not_found_filenames\":[]}"})
    { write(root / "rpc.json", malformed); check(!detect_farming_profile(options).inventory_available, "unsupported RPC inventory was accepted"); }
    write(root / "rpc.json", "{\"success\":true,\"plots\":[],\"failed_to_open_filenames\":[],\"not_found_filenames\":[]}");
    check(detect_farming_profile(options).inventory_available, "observed empty inventory was not distinguished from unavailable");
    options.max_output_bytes = 8;
    check(detect_farming_profile(options).inventory_status.find("byte limit") != std::string::npos, "subprocess output limit was not enforced");
    options.max_output_bytes = 1024; options.timeout = std::chrono::milliseconds(50); write(root / "slow", "");
    check(detect_farming_profile(options).inventory_status.find("timed out") != std::string::npos, "subprocess timeout was not enforced");
    fs::remove(root / "slow"); options.timeout = std::chrono::seconds(5); write(root / "fail", "");
    check(detect_farming_profile(options).inventory_status.find("failed") != std::string::npos, "subprocess failure was not retained");
    fs::remove(root / "fail"); options.executable = root / "missing-chia";
    check(detect_farming_profile(options).inventory_status.find("started") != std::string::npos, "missing Chia CLI was treated as empty inventory");
    fs::remove(config_path); detected = detect_farming_profile(options);
    check(!detected.inventory_available && detected.config_status.find("not found") != std::string::npos && detected.config.lookup_workers == 3,
        "missing Chia config did not retain explicit budget and unavailable inventory");
    write(config_path, local); options.executable = executable; options.max_memory_bytes = 16;
    check(!detect_farming_profile(options).inventory_available, "detection memory cap was ignored");
    check(profile_detail::windows_argument(L"") == L"\"\"" &&
        profile_detail::windows_argument(L"C:\\path with space\\") == L"\"C:\\path with space\\\\\"" &&
        profile_detail::windows_argument(L"a\\\"b") == L"\"a\\\\\\\"b\"", "Windows argv quoting does not preserve spaces, quotes and trailing slashes");
}
int main(int argc, char** argv) try
{
    if (argc > 1 && std::string_view(argv[1]) == "--root-path") return fake_chia(argc, argv);
#ifdef _WIN32
    std::wstring module(32768, L'\0'); auto const count = ::GetModuleFileNameW(nullptr, module.data(), DWORD(module.size()));
    check(count && count < module.size(), "cannot locate native Windows test executable"); module.resize(count); fs::path executable(module);
#else
    auto executable = fs::absolute(utf8_path(argv[0]));
#endif
    json_tests(); compute_settings_tests(); calibration_scope_tests(); config_tests(); memory_bound_tests(); process_tests(executable);
    std::cout << "Harvester profile parsing and local Chia detection passed\n"; return 0;
}
catch (std::exception const& error) { std::cerr << error.what() << '\n'; return 1; }
