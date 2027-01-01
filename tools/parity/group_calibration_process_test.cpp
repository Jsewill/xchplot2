#include "host/GroupCalibrationProcess.hpp"
#include "host/GroupFarmResources.hpp"
#include "host/HostMemory.hpp"
#include <iostream>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#include <shellapi.h>
#else
#include <sys/mman.h>
#ifdef __linux__
#include <linux/filter.h>
#include <linux/seccomp.h>
#include <sys/prctl.h>
#endif
#endif

namespace fs = std::filesystem;
namespace process = group_grow::calibration_process;
#ifdef __linux__
namespace io_priority = process::io_priority;
#endif
using process::check;
constexpr uint64_t allowance = uint64_t(256) << 20;

uint64_t baseline()
{
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS_EX value{};
    check(::K32GetProcessMemoryInfo(::GetCurrentProcess(), reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&value), sizeof(value)),
        "cannot read fixture process commitment");
    return value.PrivateUsage;
#else
    std::ifstream input("/proc/self/statm"); uint64_t pages = 0;
    check(bool(input >> pages), "cannot read fixture address space");
    auto const page = ::sysconf(_SC_PAGESIZE); check(page > 0 && pages <= UINT64_MAX / uint64_t(page), "invalid fixture address space");
    return pages * uint64_t(page);
#endif
}
uint64_t budget()
{
    auto const used = baseline(); check(used <= UINT64_MAX - allowance, "fixture memory budget overflow");
    return used + allowance;
}
std::string text(fs::path const& path)
{ auto const value = path.u8string(); return {reinterpret_cast<char const*>(value.data()), value.size()}; }
fs::path native(std::string const& value)
{ return fs::path(reinterpret_cast<char8_t const*>(value.c_str())); }
template<class Function> void rejected(Function operation)
{
    try { operation(); } catch (std::exception const&) { return; }
    throw std::runtime_error("calibration failure fixture unexpectedly succeeded");
}
void scoped_cpu_fixture()
{
#ifdef _WIN32
    DWORD_PTR original = 0, system = 0;
    check(::GetProcessAffinityMask(::GetCurrentProcess(), &original, &system) && original, "cannot save fixture CPU affinity");
    auto unchanged = [&]
    { DWORD_PTR actual = 0; check(::GetProcessAffinityMask(::GetCurrentProcess(), &actual, &system) && actual == original, "scoped CPU cap did not restore original affinity"); };
    {
        process::ScopedCpuCap cap(1);
        check(cap.lanes() == 1 && group_grow::profile_detail::logical_cpus() == 1, "scoped process CPU cap not enforced");
        uint64_t inherited = 0; std::thread worker([&] { inherited = group_grow::profile_detail::logical_cpus(); }); worker.join();
        check(inherited == 1, "ordinary generation worker did not inherit scoped process CPU affinity");
    }
    unchanged();
    rejected([] { process::ScopedCpuCap cap(1); throw std::runtime_error("scoped generation failure"); }); unchanged();
    { process::ScopedCpuCap cap(1); cap.restore(); unchanged(); }
    rejected([&] { process::ScopedCpuCap impossible(uint64_t(std::popcount(original)) + 1); }); unchanged();
#elif defined(__linux__)
    pos2gpu::LinuxCpuMask original, restored;
    check(original.read() && original.count(), "cannot save fixture CPU affinity");
    auto unchanged = [&]
    { check(restored.read() && restored == original, "scoped CPU cap did not restore original affinity"); };
    int last = original.width() - 1;
    while (!original.contains(last)) --last;
    int const selected[] = {-1, original.width(), last, last};
    for (auto width : {1u, original.count()})
    {
        process::ScopedCpuCap cap(width, selected);
        pos2gpu::LinuxCpuMask child;
        bool readable = false;
        std::thread producer([&] { readable = child.read(); }); producer.join();
        check(readable && child.count() == width && child.contains(last), "construction lost a selected NUMA CPU");
        if (width == original.count()) check(child == original, "construction widened the inherited CPU mask");
    }
    unchanged();
    rejected([&] { process::ScopedCpuCap cap(1, std::span(selected).first(2)); });
    unchanged();
    {
        process::ScopedCpuCap cap(1);
        check(cap.lanes() == 1 && group_grow::profile_detail::logical_cpus() == 1, "scoped calling thread CPU cap not enforced");
        uint64_t inherited = 0; std::thread worker([&] { inherited = group_grow::profile_detail::logical_cpus(); }); worker.join();
        check(inherited == 1, "ordinary generation worker did not inherit scoped CPU affinity");
    }
    unchanged();
    rejected([] { process::ScopedCpuCap cap(1); throw std::runtime_error("scoped generation failure"); });
    unchanged();
    {
        process::ScopedCpuCap cap(1); cap.restore(); unchanged();
        check(cap.lanes() == 1, "restoration changed admitted CPU lanes");
    }
    unchanged();
    rejected([&] { process::ScopedCpuCap impossible(uint64_t(original.count()) + 1); });
    unchanged();
#else
    rejected([] { process::ScopedCpuCap unsupported(1); });
#endif
}
int launch_direct(std::string const& mode);
int direct(std::string const& mode)
{
#ifdef _WIN32
    if (mode == "--direct-shared-job-child")
    {
        auto const job = group_grow::profile_detail::windows_job_memory();
        check(job && job->job_limit > allowance / 8 &&
            job->job_available <= job->job_limit - allowance / 8,
            "worker ignored memory committed by another process in its job");
        return 0;
    }
    if (mode == "--direct-job-memory")
    {
        process::NativeHandle job(::CreateJobObjectW(nullptr, nullptr));
        auto const limit = budget();
        JOBOBJECT_EXTENDED_LIMIT_INFORMATION limits{};
        limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_JOB_MEMORY;
        limits.JobMemoryLimit = SIZE_T(limit);
        check(job.value && ::SetInformationJobObject(job.value, JobObjectExtendedLimitInformation, &limits, sizeof(limits)) &&
            ::AssignProcessToJobObject(job.value, ::GetCurrentProcess()), "cannot create shared job commitment fixture");
        using namespace group_grow;
        auto const before = profile_detail::memory_bound();
        check(before.capacity <= limit && before.available > allowance / 8, "shared job capacity or headroom unavailable");
        auto* pages = ::VirtualAlloc(nullptr, allowance / 8, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
        check(pages, "cannot charge fixture pages to job");
        auto const after = profile_detail::memory_bound();
        check(after.available <= before.available - allowance / 8, "unfaulted job commit did not reduce available RAM");
        check(launch_direct("--direct-shared-job-child") == 0, "shared-job child observed excess headroom");
        farm::Profile profile; auto const host = profile_detail::host_name();
        farm::Resource ram; ram.kind = farm::ResourceKind::host_memory; ram.host = host; ram.id = "memory";
        profile.resources.push_back(ram); farm::LocalPressureSampler sampler(host);
        auto const sample = sampler.sample(profile);
        check(sampler.host_capacity() <= limit && sample.resources.size() == 1 &&
            sample.resources[0].available_known && sample.resources[0].available_units <= limit - allowance / 8,
            "farm pressure ignored shared job commitment");
        auto const cap = process::install_memory_cap(limit * 2);
        auto const nested = profile_detail::memory_bound();
        check(cap.enforced_bytes <= limit && nested.capacity <= limit && nested.available <= limit - allowance / 8,
            "a nested calibration worker lost the enclosing job's memory limit");
        check(::VirtualFree(pages, 0, MEM_RELEASE), "cannot release fixture commitment");
        return 0;
    }
#endif
    if (mode == "--direct-priority-unavailable")
    {
#if defined(__linux__) && defined(SYS_ioprio_get) && defined(SYS_ioprio_set)
        // A real unsupported-system-call response must leave priority hints
        // unapplied without preventing the worker's mandatory checks.
        sock_filter rules[]{
            BPF_STMT(BPF_LD | BPF_W | BPF_ABS, offsetof(seccomp_data, nr)),
            BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, SYS_getpriority, 0, 1),
            BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ERRNO | ENOSYS),
            BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, SYS_ioprio_get, 0, 1),
            BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ERRNO | ENOSYS),
            BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, SYS_ioprio_set, 0, 1),
            BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ERRNO | ENOSYS),
            BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ALLOW)};
        sock_fprog filter{static_cast<unsigned short>(std::size(rules)), rules};
        if (::prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) || ::prctl(PR_SET_SECCOMP, SECCOMP_MODE_FILTER, &filter))
        { std::cout << "background priority fallback fixture skipped: syscall filtering unavailable\n"; return 0; }
        auto const priority = process::install_background_priority();
        check(!priority.cpu_applied && !priority.io_applied, "unsupported priority calls claimed a background setting");
#endif
        return 0;
    }
    if (mode == "--direct-priority")
    {
#ifdef __linux__
        errno = 0; int const before = ::getpriority(PRIO_PROCESS, 0);
        check(before != -1 || !errno, "cannot read direct priority fixture baseline");
        auto const priority = process::install_background_priority();
        errno = 0; int const after = ::getpriority(PRIO_PROCESS, 0);
        check((after != -1 || !errno) && after >= before, "background worker raised its inherited CPU priority");
        if (priority.cpu_applied) check(after >= 10, "background CPU setting was reported without enforcement");
#if defined(SYS_ioprio_get) && defined(SYS_ioprio_set)
        auto const io = ::syscall(SYS_ioprio_get, io_priority::who_process, 0);
        if (priority.io_applied) check(io >= 0 && ((io & io_priority::class_mask) == io_priority::idle ||
            io == io_priority::lowest_best_effort),
            "background I/O setting was reported without enforcement");
        long inherited_io = -1; int inherited_cpu = 0;
        std::thread worker([&] { inherited_cpu = ::getpriority(PRIO_PROCESS, 0); inherited_io = ::syscall(SYS_ioprio_get, io_priority::who_process, 0); });
        worker.join();
        if (priority.cpu_applied) check(inherited_cpu == after, "solver thread did not inherit background CPU priority");
        if (priority.io_applied) check(inherited_io == io, "solver thread did not inherit background I/O priority");
        if (!::syscall(SYS_ioprio_set, io_priority::who_process, 0, io_priority::idle))
        {
            auto const retained = process::install_background_priority();
            auto const actual = ::syscall(SYS_ioprio_get, io_priority::who_process, 0);
            check(retained.io_applied && actual >= 0 && (actual & io_priority::class_mask) == io_priority::idle,
                "background worker raised an inherited idle I/O priority");
        }
#endif
#elif defined(_WIN32)
        auto const priority = process::install_background_priority();
        check(priority.cpu_applied == priority.io_applied, "Windows background mode reported a partial resource preference");
        if (priority.cpu_applied)
        {
            check(!::SetPriorityClass(::GetCurrentProcess(), PROCESS_MODE_BACKGROUND_BEGIN) &&
                ::GetLastError() == ERROR_PROCESS_MODE_ALREADY_BACKGROUND, "Windows background setting was reported without enforcement");
            auto const retained = process::install_background_priority();
            check(retained.cpu_applied && retained.io_applied, "inherited Windows background mode was not retained");
        }
#else
        auto const priority = process::install_background_priority();
        check(!priority.cpu_applied && !priority.io_applied, "unsupported platform reported background settings");
#endif
        return 0;
    }
#ifdef __linux__
    if (mode == "--direct-peak-rss")
    {
        using namespace group_grow::profile_detail;
        auto const before = linux_status_bytes("/proc/self/status", "VmHWM:");
        auto const peak = peak_resident_bytes();
        auto const after = linux_status_bytes("/proc/self/status", "VmHWM:");
        check(before && after && *before <= peak && peak <= *after, "resident peak includes the launcher's address space");
        return 0;
    }
    if (mode == "--direct-active-pressure")
    {
        process::ScopedCpuCap cap(1);
        using namespace group_grow::farm;
        auto const host = group_grow::profile_detail::host_name();
        Profile profile; profile.source = "actual-process-pressure-fixture"; profile.producer = "test"; profile.native.host = host;
        Resource cpu; cpu.id = "cpu"; cpu.host = host; cpu.capacity = 1; cpu.capacity_known = true;
        Resource ram; ram.id = "ram"; ram.host = host; ram.kind = ResourceKind::host_memory;
        ram.capacity = group_grow::profile_detail::available_memory(); ram.capacity_known = true; profile.resources = {cpu, ram};
        profile.gate.recovery_hold_ms = 0; profile.gate.recovery_samples = 1;
        check(profile.gate.max_cpu_busy_permille == 950, "actual pressure fixture disabled the default CPU guard");
        Stage stage; stage.name = "actual-active-construction"; stage.scope_complete = true;
        Demand compute; compute.resource = "cpu"; compute.required_units = 1; compute.work_us = 1; compute.period_us = compute.deadline_us = 1000000; compute.bounded = true;
        Demand memory; memory.resource = "ram"; memory.transient_units = uint64_t(32) << 20; memory.bounded = true;
        stage.construction = {compute, memory}; LocalPressureSampler sampler(host);
        (void)sampler.sample(profile); std::this_thread::sleep_for(std::chrono::milliseconds(80)); (void)sampler.sample(profile);
        std::vector<uint8_t> held(size_t(8) << 20, 0x5a);
        // Touch each page observably. An optimizer can elide the allocation
        // entirely when the only later use is held.size().
        volatile uint8_t* touch = held.data();
        for (size_t i = 0; i < held.size(); i += 4096) touch[i] = 0x5a;
        std::atomic<bool> stop{false};
        struct Work
        {
            std::atomic<bool>& stop; std::thread worker;
            explicit Work(std::atomic<bool>& stop_) : stop(stop_), worker([&] { while (!stop.load(std::memory_order_relaxed)) std::atomic_signal_fence(std::memory_order_seq_cst); }) {}
            ~Work() { stop.store(true); worker.join(); }
        };
        uint64_t own_busy = 0, raw_busy = 0;
        {
            Work work(stop); std::this_thread::sleep_for(std::chrono::milliseconds(300));
            auto observed = sampler.sample(profile, Clock::now(), 1); auto const anon = sampler.own_anon_bytes();
            auto cpu_reading = [&](Telemetry const& value) -> ResourceSample const&
            { auto at = std::find_if(value.resources.begin(), value.resources.end(), [](ResourceSample const& r) { return r.resource == "cpu"; });
              check(at != value.resources.end() && at->cpu_busy_known, "actual CPU pressure evidence unavailable"); return *at; };
            own_busy = cpu_reading(observed).cpu_busy_permille;
            check(anon && *anon >= held.size(), "active memory credit did not observe the held private anonymous pages");
            AdmissionGate active_gate(profile); check(active_gate.observe(observed), "active process observation rejected");
            check(active_gate.evaluate(stage, Clock::now(), anon).allowed, "default CPU guard cancelled its own admitted generation work");
            auto rapid = sampler.sample(profile, Clock::now(), 1);
            check(cpu_reading(rapid).cpu_busy_permille == own_busy && !rapid.recovery_observation,
                "rapid horizon check discarded a valid active interval or invented a recovery vote");
            auto inactive = sampler.sample(profile); raw_busy = cpu_reading(inactive).cpu_busy_permille;
            check(raw_busy > own_busy && inactive.epoch > observed.epoch && !sampler.own_anon_bytes(), "active discount leaked into inactive telemetry");
            if (raw_busy >= profile.gate.max_cpu_busy_permille)
            {
                check(active_gate.observe(inactive) && !active_gate.evaluate(stage).allowed,
                    "inactive admission ignored default-threshold CPU contention");
            }
        }
        pid_t child = ::fork(); check(child >= 0, "cannot start isolated foreign-load fixture");
        if (!child)
        {
            ::alarm(2);
            // A signal fence alone need not emit any instructions.
            volatile unsigned work = 0;
            for (;;) work = work + 1;
        }
        struct Child { pid_t pid; ~Child() { ::kill(pid, SIGKILL); int status = 0; while (::waitpid(pid, &status, 0) < 0 && errno == EINTR) {} } } cleanup{child};
        std::this_thread::sleep_for(std::chrono::milliseconds(300));
        auto foreign = sampler.sample(profile, Clock::now(), 1); auto raw = sampler.sample(profile);
        siginfo_t exited{};
        check(::waitid(P_PID, child, &exited, WEXITED | WNOHANG | WNOWAIT) == 0 && !exited.si_pid,
            "foreign CPU load exited before the pressure sample");
        auto cpu_busy = [](Telemetry const& value)
        { for (auto const& r : value.resources) if (r.resource == "cpu" && r.cpu_busy_known) return r.cpu_busy_permille;
          throw std::runtime_error("foreign-load CPU counters unavailable"); };
        check(cpu_busy(foreign) == cpu_busy(raw) && cpu_busy(foreign) > own_busy,
            "another process's CPU work was credited to active construction");
        std::cout << "actual default CPU pressure own=" << own_busy << " raw=" << raw_busy << " foreign=" << cpu_busy(foreign) << '\n';
        return 0;
    }
#endif
    if (mode == "--direct-cpu")
    {
#if defined(__linux__) || defined(_WIN32)
        check(process::install_cpu_cap(1) == 1 && group_grow::profile_detail::logical_cpus() == 1, "direct proof CPU cap not installed");
        uint64_t inherited = 0; std::thread worker([&] { inherited = group_grow::profile_detail::logical_cpus(); }); worker.join();
        check(inherited == 1, "solver thread did not inherit bounded proof CPU affinity");
        group_grow::farm::Profile profile; group_grow::farm::Resource cpu;
        cpu.id = "cpu"; cpu.host = group_grow::profile_detail::host_name(); cpu.capacity = 1; cpu.capacity_known = true; profile.resources = {cpu};
        group_grow::farm::LocalPressureSampler sampler(cpu.host); (void)sampler.sample(profile);
        std::this_thread::sleep_for(std::chrono::milliseconds(80)); auto observation = sampler.sample(profile);
        check(observation.resources.size() == 1 && observation.resources[0].cpu_busy_known,
            "local pressure source did not measure the enforced CPU affinity rows"); return 0;
#else
        rejected([] { process::install_cpu_cap(1); }); return 0;
#endif
    }
    auto bytes = budget();
#ifdef __linux__
    if (mode == "--direct-data-cap")
    {
        using namespace group_grow::profile_detail;
        auto const used = linux_status_bytes("/proc/self/status", "VmData:");
        struct rlimit limit{};
        check(used && !::getrlimit(RLIMIT_DATA, &limit), "cannot inspect inherited data limit");
        limit.rlim_cur = std::min(limit.rlim_cur, rlim_t(*used + allowance / 4 + 1));
        size_t const reserved = allowance / 16;
        check(limit.rlim_cur > *used + reserved && !::setrlimit(RLIMIT_DATA, &limit), "cannot install fixture data limit");
        long const page = ::sysconf(_SC_PAGESIZE);
        check(page > 0, "cannot inspect fixture page size");
        auto const usable_limit = limit.rlim_cur - limit.rlim_cur % rlim_t(page);
        auto const before = memory_bound();
        check(before.observed && before.capacity <= usable_limit && before.available <= usable_limit - *used,
            "planner ignored existing data mappings under the soft data limit");
        void* mapping = ::mmap(nullptr, reserved, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        check(mapping != MAP_FAILED, "cannot reserve writable data pages");
        auto const after = memory_bound();
        check(after.available <= usable_limit - *used - reserved, "untouched writable pages escaped the data limit");
        check(!::munmap(mapping, reserved), "cannot release data mapping");
        return 0;
    }
#endif
#ifndef _WIN32
    if (mode == "--direct-cap")
    {
        // Relative to this fresh executable's measured baseline, so sanitizer
        // startup/shadow mappings are not mistaken for plot-driven allocation.
        auto const used = baseline(); struct rlimit inherited{};
        check(!::getrlimit(RLIMIT_AS, &inherited), "cannot read inherited fixture limit");
        rlim_t hard = rlim_t(used + allowance / 2), soft = rlim_t(used + allowance / 4);
        if (inherited.rlim_max != RLIM_INFINITY) hard = std::min(hard, inherited.rlim_max);
        if (inherited.rlim_cur != RLIM_INFINITY) soft = std::min(soft, inherited.rlim_cur);
        soft = std::min(soft, hard); check(uint64_t(soft) > used, "inherited address-space cap cannot fit fixture startup");
        struct rlimit limits{soft, hard}; check(!::setrlimit(RLIMIT_AS, &limits), "cannot install inherited fixture limit");
        auto const cap = process::install_memory_cap(bytes);
        struct rlimit actual{}; check(!::getrlimit(RLIMIT_AS, &actual), "cannot read back fixture limit");
        check(cap.enforced_bytes == uint64_t(soft) && actual.rlim_cur == soft && actual.rlim_max == soft,
            "calibration raised an inherited soft or hard address-space limit");
#ifdef __linux__
        auto const bound = group_grow::profile_detail::memory_bound();
        check(bound.capacity && bound.capacity <= uint64_t(soft) && bound.available <= uint64_t(soft) - cap.baseline_bytes,
            "planner ignored mapped pages or the soft address-space limit");
        size_t const reserved = size_t(std::min<uint64_t>(allowance / 16, (uint64_t(soft) - cap.baseline_bytes) / 2));
        check(reserved, "fixture has no address space to reserve");
        auto reservation = ::mmap(nullptr, reserved, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        check(reservation != MAP_FAILED, "cannot reserve uncommitted address space");
        auto const after = group_grow::profile_detail::memory_bound();
        check(after.available <= uint64_t(soft) - cap.baseline_bytes - reserved,
            "planner treated uncommitted mappings as available address space");
        check(!::munmap(reservation, reserved), "cannot release address-space reservation");
#endif
        errno = 0; auto mapping = ::mmap(nullptr, size_t(cap.enforced_bytes), PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        check(mapping == MAP_FAILED && errno == ENOMEM, "allocation escaped the hard calibration address-space cap");
        return 0;
    }
#endif
    auto const cap = process::install_memory_cap(bytes);
    check(cap.enforced_bytes && cap.enforced_bytes <= bytes && cap.baseline_bytes <= cap.enforced_bytes,
        "direct worker did not install a verifiable memory cap");
    if (mode == "--direct-cap")
    {
#ifdef _WIN32
        auto const bound = group_grow::profile_detail::memory_bound();
        check(bound.capacity && bound.capacity <= cap.enforced_bytes && bound.available <= cap.enforced_bytes - cap.baseline_bytes,
            "planner ignored the enforced process commitment limit");
        auto memory = ::VirtualAlloc(nullptr, SIZE_T(cap.enforced_bytes), MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
        check(!memory, "allocation escaped the calibration commitment cap");
#endif
        return 0;
    }
    process::Deadline watchdog(40, mode == "--direct-cancel" ? std::function<bool()>([] { return true; }) : std::function<bool()>{});
    std::this_thread::sleep_for(std::chrono::seconds(10));
    return 9;
}
int fake_worker(std::vector<std::string> args)
{
#ifdef _WIN32
    // The parent checks the exact bytes its bounded pipe collected.
    check(::_setmode(::_fileno(stdout), _O_BINARY) != -1, "cannot set fixture worker output to binary mode");
#endif
    bool const proof_worker = args.size() >= 18 && args[12] == "--replot-proof-worker";
    bool const structure_worker = args.size() >= 18 && args[12] == "--replot-structure-worker";
    if (proof_worker || structure_worker) args.erase(args.begin() + 12);
    bool const solve_budget = proof_worker && args.size() >= 17 && args[12] == "--replot-proof-solves" && args[13] == "1";
    check(!proof_worker || solve_budget, "proof worker omitted its explicit solve budget");
    if (solve_budget) args.erase(args.begin() + 12, args.begin() + 14);
    bool const cpu_cap = args.size() == 17 && args[12] == "--replot-proof-cpus" && args[13] == "1";
    check(!structure_worker || cpu_cap, "structural worker omitted its single-CPU cap");
    if (cpu_cap) args.erase(args.begin() + 12, args.begin() + 14);
    check(args.size() == 15 && args[1] == "plan" && args[2] == "--config" &&
#ifdef _WIN32
        args[3] == "NUL" &&
#else
        args[3] == "/dev/null" &&
#endif
        args[4] == "--calibrate" && args[5] == "--calibration-worker" && args[6] == "--calibration-samples" &&
        args[7] == "1" && args[8] == "--calibration-memory-bytes" && args[10] == "--calibration-timeout-ms" &&
        args[12] == "--json" && args[13] == "--" && native(args[14]).is_absolute(), "private worker argv is not isolated from user defaults");
    auto const cap = process::install_memory_cap(std::stoull(args[9]));
    if (cpu_cap) check(process::install_cpu_cap(1) == 1, "hidden proof worker did not enforce CPU cap");
    check(cap.enforced_bytes, "fake hidden worker did not install its own cap");
    auto const mode = text(native(args[14]).filename());
    if (mode == "hang")
    {
        // Deliberately simulate a broken/unresponsive worker to exercise the
        // parent's timeout independently of the production hard watchdog.
        std::this_thread::sleep_for(std::chrono::seconds(10)); return 9;
    }
    process::Deadline watchdog(std::stoull(args[11]));
    if (mode.starts_with("exit-gap-"))
    {
        auto ready = native(args[14]); ready += ".ready"; auto finish = native(args[14]); finish += ".exit";
        { std::ofstream signal(ready); signal << '1'; check(bool(signal), "cannot announce controlled exit fixture"); }
        while (!fs::exists(finish)) std::this_thread::yield();
        if (mode == "exit-gap-failure") { std::cout << "{\"ok\":false}\n" << std::flush; return 7; }
        if (mode == "exit-gap-empty") return 0;
        if (mode == "exit-gap-flood") { for (unsigned i = 0; i < 64; ++i) std::cout.put('x'); std::cout.flush(); return 0; }
    }
    if (mode == "observe-quiet" || mode == "observe-busy")
    {
        std::vector<uint8_t> resident(size_t(8) << 20, 0x5a);
        auto const until = process::Clock::now() + std::chrono::milliseconds(400);
        if (mode == "observe-quiet") std::this_thread::sleep_until(until);
        else while (process::Clock::now() < until) std::atomic_signal_fence(std::memory_order_seq_cst);
        check(resident.back() == 0x5a, "observed worker lost its private allocation");
    }
    if (mode == "flood") { for (unsigned i = 0; i < 65536; ++i) std::cout.put('x'); std::cout.flush(); return 0; }
    if (mode == "failure") { std::cerr << "fixture failure\n"; return 7; }
    if (mode == "empty") return 0;
    std::cout << (structure_worker ? "{\"structure_worker\":true,\"cpu_cap\":1}\n" : cpu_cap ?
        "{\"proof_worker\":true,\"cpu_cap\":1}\n" : proof_worker ? "{\"proof_worker\":true}\n" : "{\"ok\":true}\n") << std::flush; return 0;
}
void monitor_fixture(process::Limits const& limits)
{
#if defined(__linux__) || defined(_WIN32)
    using namespace group_grow::farm;
    auto const host = group_grow::profile_detail::host_name();
    Profile profile; profile.source = profile.producer = "held-proof-process-fixture"; profile.native.host = host;
    Resource cpu; cpu.id = "cpu"; cpu.host = host; cpu.capacity = group_grow::profile_detail::logical_cpus(); cpu.capacity_known = true;
    Resource ram; ram.id = "ram"; ram.host = host; ram.kind = ResourceKind::host_memory;
    ram.capacity = group_grow::profile_detail::available_memory(); ram.capacity_known = true; profile.resources = {cpu, ram};
    LocalPressureSampler sampler(host); (void)sampler.sample(profile);
    std::this_thread::sleep_for(std::chrono::milliseconds(80)); (void)sampler.sample(profile);
    uint64_t generation = 0, maximum_resident = 0, last_generation = 0, last_epoch = 0;
    unsigned observations = 0, known_cpu = 0;
    auto observe = [&](SupervisedProcess const& held)
    {
        check(held.generation && (!generation || held.generation == generation), "one worker changed observation generation");
        generation = held.generation; ++observations;
#ifdef _WIN32
        auto const allowed = group_grow::profile_detail::windows_cpu_scope();
        auto const actual = group_grow::profile_detail::windows_cpu_scope(held.handle);
        check(allowed && actual && actual->processors() == 1 && resource_detail::proof_affinity(held, *allowed),
            "proof ran before its suspended-process CPU cap");
#else
        pos2gpu::LinuxCpuMask allowed;
        check(allowed.read(), "cannot inspect fixture affinity");
        auto const scope = resource_detail::proof_affinity(held, allowed);
        check(scope && std::count(scope->begin(), scope->end(), ',') == 1, "proof did not inherit the spawning-thread CPU cap");
#endif
        auto const reading = sampler.sample(profile, Clock::now(), cpu.capacity, &held, true);
        if (last_generation && held.generation != last_generation)
            check(reading.epoch > last_epoch, "a new proof reused the previous child's pressure epoch");
        last_generation = held.generation; last_epoch = reading.epoch;
        auto const bytes = sampler.child_anon_bytes(); check(bytes.has_value(), "held child private resident observation is missing");
        maximum_resident = std::max(maximum_resident, *bytes);
        for (auto const& value : reading.resources) if (value.resource == "cpu" && value.cpu_busy_known) ++known_cpu;
        return true;
    };
    auto const original_cpus = group_grow::profile_detail::logical_cpus();
    auto output = process::run_worker("observe-quiet", 1, limits, process::Worker::migration_proof, 1, 1, observe);
    check(output == "{\"proof_worker\":true,\"cpu_cap\":1}\n" && observations > 2 && known_cpu > 1 && maximum_resident >= (uint64_t(8) << 20),
        "quiet child did not retain valid repeated CPU/RSS evidence");
    check(group_grow::profile_detail::logical_cpus() == original_cpus, "supervised proof changed its parent's CPU scope");
    auto const first_generation = generation; generation = 0; observations = known_cpu = 0;
    Stage stage; stage.name = "held-proof"; stage.scope_complete = true;
    Demand memory; memory.resource = "ram"; memory.transient_units = uint64_t(64) << 20; memory.bounded = true; stage.verification = {memory};
    AdmissionGate gate(profile); bool paused = false;
    try
    {
        process::run_worker("observe-busy", 1, limits, process::Worker::migration_proof, 1, 1, [&](SupervisedProcess const& held)
        {
            observe(held); check(held.generation != first_generation, "proof retry reused a child observation epoch");
            if (observations < 4) return true;
            Telemetry pressure; pressure.producer = "fixture-current-headroom-loss"; pressure.epoch = held.generation;
            pressure.sequence = pressure.producer_tick_ms = observations; pressure.bounded_source_age_ms = 0;
            ResourceSample sample; sample.resource = "ram"; sample.available_known = true; sample.available_units = 0; pressure.resources = {sample};
            check(gate.observe(pressure), "current pressure fixture was rejected");
            OwnMemoryCredit credit; credit.child_limit_bytes = memory.transient_units; credit.child_resident_bytes = sampler.child_anon_bytes().value();
            return gate.evaluate_owned(stage, Clock::now(), credit).allowed;
        });
    }
    catch (process::WorkerPaused const&) { paused = true; }
    check(paused && observations >= 4, "headroom loss did not terminate and drain the held proof process");
    paused = false;
    try
    {
        process::run_worker("hang", 1, limits, process::Worker::migration_proof, 1, 1, [&](SupervisedProcess const& held) -> bool
        {
#ifdef _WIN32
            // The supervisor can still wait for this exact child, but neither
            // source of resident-memory counters may credit a wait-only handle.
            process::NativeHandle wait_only;
            check(::DuplicateHandle(::GetCurrentProcess(), held.handle, ::GetCurrentProcess(), &wait_only.value, SYNCHRONIZE, FALSE, 0),
                "cannot restrict fixture proof handle");
            auto restricted = held; restricted.handle = wait_only.value;
            check(!resource_detail::private_working_set(restricted.handle), "unqueryable proof handle received resident-memory credit");
            (void)sampler.sample(profile, Clock::now(), cpu.capacity, &restricted, true);
            return true;
#else
            (void)held; throw ProcessObservationUnavailable();
#endif
        });
    }
    catch (process::WorkerPaused const&) { paused = true; }
    check(paused, "missing counters admitted a still-running proof worker");
    output = process::run_worker("observe-quiet", 1, limits, process::Worker::migration_proof, 1, 1,
        [](SupervisedProcess const& held) -> bool
        {
            auto const until = Clock::now() + std::chrono::seconds(2);
            while (!held.exited() && Clock::now() < until) std::this_thread::sleep_for(std::chrono::milliseconds(10));
            check(held.exited(), "exit-race fixture did not complete");
            throw ProcessObservationUnavailable();
        });
    check(output == "{\"proof_worker\":true,\"cpu_cap\":1}\n", "a confirmed child exit lost its final bounded result");
    rejected([&] { process::run_worker("hang", 1, limits, process::Worker::migration_proof, 1, 1,
        [](SupervisedProcess const&) -> bool { throw std::runtime_error("proof observation failure"); }); });
#else
    (void)limits;
#endif
}
void exit_observation_fixture(process::Limits const& limits)
{
#if defined(__linux__) || defined(_WIN32)
#if defined(__linux__)
    // Unsupported or blocked exit notifications retain conservative pausing;
    // only exercise successful convergence where the native facility exists.
#ifdef SYS_pidfd_open
    int const notification = int(::syscall(SYS_pidfd_open, ::getpid(), 0));
    if (notification < 0) return;
    ::close(notification);
#else
    return;
#endif
#endif
    using namespace group_grow::farm;
    auto const root = fs::temp_directory_path() / ("xchplot2-exit-observation-" + std::to_string(process::Clock::now().time_since_epoch().count()));
    check(fs::create_directory(root), "cannot create controlled exit fixture directory");
    struct Remove { fs::path path; ~Remove() { std::error_code error; fs::remove_all(path, error); } } cleanup{root};
    for (auto const* mode : {"exit-gap-success", "exit-gap-failure", "exit-gap-empty", "exit-gap-flood"})
    {
        auto const input = root / mode; auto ready = input; ready += ".ready"; auto finish = input; finish += ".exit";
        bool requested = false, rejected_output = false; std::string output;
        auto bounded = limits; if (std::string_view(mode) == "exit-gap-flood") bounded.output_bytes = 32;
        try
        {
            output = process::run_worker(input, 1, bounded, process::Worker::migration_proof, 0, 1, [&](SupervisedProcess const& held)
            {
                if (!fs::exists(ready)) return true;
                check(!held.exited() && !requested, "controlled counter loss did not begin with the held live worker"); requested = true;
                { std::ofstream signal(finish); signal << '1'; check(bool(signal), "cannot request controlled worker exit"); }
                throw ProcessObservationUnavailable();
            });
        }
        catch (process::WorkerPaused const&) { throw std::runtime_error("controlled worker exit was mistaken for unavailable live telemetry"); }
        catch (std::runtime_error const&) { rejected_output = true; }
        check(requested && (std::string_view(mode) == "exit-gap-success" ? !rejected_output && output == "{\"proof_worker\":true}\n" : rejected_output),
            "exit convergence bypassed the successful-exit, nonempty-result or output-bound checks");
    }
    bool unavailable = false, cancelled = false;
    auto cancellable = limits; cancellable.cancelled = [&] { return unavailable; };
    try { process::run_worker("hang", 1, cancellable, process::Worker::migration_proof, 0, 1,
        [&](SupervisedProcess const&) -> bool { unavailable = true; throw ProcessObservationUnavailable(); }); }
    catch (std::runtime_error const& error) { cancelled = std::string_view(error.what()) == "calibration cancelled"; }
    check(cancelled, "exit convergence suppressed cancellation after counter loss");
    auto bounded = limits; bounded.timeout_ms = 200;
    auto const started = process::Clock::now(); bool timed_out = false; unavailable = false;
    try { process::run_worker("hang", 1, bounded, process::Worker::migration_proof, 0, 1, [&](SupervisedProcess const&) -> bool
        {
            unavailable = true; std::this_thread::sleep_until(started + std::chrono::milliseconds(195)); throw ProcessObservationUnavailable();
        }); }
    catch (std::runtime_error const& error) { timed_out = std::string_view(error.what()) == "calibration deadline expired"; }
    check(unavailable && timed_out, "exit convergence extended the original worker deadline");
#else
    (void)limits;
#endif
}
int launch_direct(std::string const& mode)
{
    auto const self = process::worker_executable(); auto const until = process::Clock::now() + std::chrono::seconds(5);
#ifdef _WIN32
    auto command = group_grow::profile_detail::windows_argument(self.wstring()) + L" " + std::wstring(mode.begin(), mode.end());
    PROCESS_INFORMATION child{}; STARTUPINFOW startup{}; startup.cb = sizeof(startup);
    check(::CreateProcessW(self.c_str(), command.data(), nullptr, nullptr, FALSE, CREATE_NO_WINDOW, nullptr, nullptr, &startup, &child),
        "cannot launch direct calibration fixture");
    process::NativeHandle thread(child.hThread), handle(child.hProcess);
    while (::WaitForSingleObject(handle.value, 20) != WAIT_OBJECT_0)
        if (process::Clock::now() >= until)
        { ::TerminateProcess(handle.value, 9); ::WaitForSingleObject(handle.value, INFINITE); throw std::runtime_error("direct watchdog did not terminate worker"); }
    DWORD code = 0; check(::GetExitCodeProcess(handle.value, &code), "cannot read direct fixture exit"); return int(code);
#else
    std::string executable = self.string(), option = mode;
    std::array<char*, 3> argv{executable.data(), option.data(), nullptr}; pid_t child = 0;
    check(!::posix_spawn(&child, argv[0], nullptr, nullptr, argv.data(), environ), "cannot launch direct calibration fixture");
    int status = 0;
    for (;;)
    {
        auto const waited = ::waitpid(child, &status, WNOHANG);
        if (waited == child) break;
        if (process::Clock::now() >= until)
        { ::kill(child, SIGKILL); while (::waitpid(child, &status, 0) < 0 && errno == EINTR) {} throw std::runtime_error("direct watchdog did not terminate worker"); }
        check(waited >= 0 || errno == EINTR, "cannot reap direct calibration fixture");
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    return WIFEXITED(status) ? WEXITSTATUS(status) : 9;
#endif
}
size_t handles()
{
#ifdef _WIN32
    DWORD count = 0; check(::GetProcessHandleCount(::GetCurrentProcess(), &count), "cannot count fixture handles"); return count;
#else
    size_t count = 0; for (auto const& entry : fs::directory_iterator("/proc/self/fd")) { (void)entry; ++count; } return count;
#endif
}
int main(int argc, char** argv) try
{
    std::vector<std::string> args;
#ifdef _WIN32
    int count = 0; auto wide = ::CommandLineToArgvW(::GetCommandLineW(), &count); check(wide, "cannot read Unicode fixture argv");
    for (int i = 0; i < count; ++i) args.push_back(text(fs::path(wide[i]))); ::LocalFree(wide);
#else
    for (int i = 0; i < argc; ++i) args.emplace_back(argv[i]);
#endif
    if (args.size() > 1 && args[1].starts_with("--direct-")) return direct(args[1]);
    if (args.size() > 1 && args[1] == "plan") return fake_worker(args);
    scoped_cpu_fixture();
    process::Limits limits{budget(), 3000, 4096, {}};
    auto const input = native("calibration fixture-\xc3\xa9-\"quoted");
    check(process::run_worker(input, 1, limits) == "{\"ok\":true}\n", "successful calibration output changed");
    check(process::run_worker(input, 1, limits, process::Worker::migration_proof) == "{\"proof_worker\":true}\n",
        "bounded migration proof worker did not receive its isolated typed mode");
#if defined(__linux__) || defined(_WIN32)
    check(process::run_worker(input, 1, limits, process::Worker::migration_proof, 1) == "{\"proof_worker\":true,\"cpu_cap\":1}\n",
        "bounded migration proof worker did not enforce its CPU request");
    check(process::run_worker(input, 1, limits, process::Worker::migration_structure, 1) == "{\"structure_worker\":true,\"cpu_cap\":1}\n",
        "bounded structural worker confused structural success with full proofs");
#endif
    rejected([&] { (void)process::run_worker(input, 1, limits, process::Worker::migration_structure); });
    rejected([&] { (void)process::run_worker(input, 1, limits, process::Worker::migration_structure, 2); });
    rejected([&] { (void)process::run_worker(input, 2, limits, process::Worker::migration_structure, 1); });
    rejected([&] { (void)process::run_worker(input, 1, limits, process::Worker::migration_proof, 1, 0); });
    rejected([&] { (void)process::run_worker(input, 1, limits, process::Worker::migration_proof, 1, 2); });
#ifdef _WIN32
    DWORD const owner_priority = ::GetPriorityClass(::GetCurrentProcess());
    int const owner_thread_priority = ::GetThreadPriority(::GetCurrentThread());
    check(owner_priority && owner_thread_priority != THREAD_PRIORITY_ERROR_RETURN, "cannot inspect owner priority");
#elif defined(__linux__)
    errno = 0; int const owner_priority = ::getpriority(PRIO_PROCESS, 0);
    check(owner_priority != -1 || !errno, "cannot inspect owner CPU priority");
#if defined(SYS_ioprio_get)
    auto const owner_io_priority = ::syscall(SYS_ioprio_get, io_priority::who_process, 0);
#endif
#endif
    check(launch_direct("--direct-priority") == 0 && launch_direct("--direct-priority-unavailable") == 0,
        "isolated background priority enforcement or unsupported fallback failed");
#ifdef _WIN32
    check(::GetPriorityClass(::GetCurrentProcess()) == owner_priority && ::GetThreadPriority(::GetCurrentThread()) == owner_thread_priority,
        "background worker changed its owner's priority");
#elif defined(__linux__)
    errno = 0; int const actual_owner_priority = ::getpriority(PRIO_PROCESS, 0);
    check((actual_owner_priority != -1 || !errno) && actual_owner_priority == owner_priority, "background worker changed its owner's CPU priority");
#if defined(SYS_ioprio_get)
    check(::syscall(SYS_ioprio_get, io_priority::who_process, 0) == owner_io_priority, "background worker changed its owner's I/O priority");
#endif
#endif
    check(launch_direct("--direct-cpu") == 0, "direct proof CPU-affinity enforcement failed");
#ifdef __linux__
    {
        // Make inherited pre-exec usage larger than the short-lived worker.
        std::vector<char> launcher(16 << 20);
        volatile char* touch = launcher.data();
        for (size_t i = 0; i < launcher.size(); i += 4096) touch[i] = 1;
        check(launch_direct("--direct-peak-rss") == 0, "worker reported an inherited memory peak");
    }
    check(launch_direct("--direct-active-pressure") == 0, "active/inactive default pressure enforcement failed");
#endif
    auto const before = handles();
    monitor_fixture(limits);
    exit_observation_fixture(limits);
    for (unsigned i = 0; i < 8; ++i)
        check(process::run_worker(input, 1, limits) == "{\"ok\":true}\n", "final worker output was lost at process exit");
    rejected([&] { (void)process::run_worker("failure", 1, limits); });
    rejected([&] { (void)process::run_worker("empty", 1, limits); });
    auto startup = limits; startup.memory_bytes = 1;
    rejected([&] { (void)process::run_worker(input, 1, startup); });
    auto bounded = limits; bounded.output_bytes = 32;
    rejected([&] { (void)process::run_worker("flood", 1, bounded); });
    bounded = limits; bounded.timeout_ms = 40;
    rejected([&] { (void)process::run_worker("hang", 1, bounded); });
    bounded = limits; unsigned calls = 0; bounded.cancelled = [&] { return ++calls > 3; };
    rejected([&] { (void)process::run_worker("hang", 1, bounded); });
    bounded = limits; calls = 0; bounded.cancelled = [&]() -> bool { if (++calls > 3) throw std::runtime_error("fixture callback"); return false; };
    rejected([&] { (void)process::run_worker("hang", 1, bounded); });
    bounded = limits; bounded.cancelled = [] { return true; };
    rejected([&] { (void)process::run_worker(input, 1, bounded); });
    check(launch_direct("--direct-cap") == 0, "direct hidden process memory cap failed");
#ifdef __linux__
    check(launch_direct("--direct-data-cap") == 0, "process data limit did not constrain plot memory");
#endif
#ifdef _WIN32
    check(launch_direct("--direct-job-memory") == 0, "shared Windows job memory-cap fixture failed");
#endif
    check(launch_direct("--direct-timeout") == 4 && launch_direct("--direct-cancel") == 4,
        "direct hidden invocation bypassed timeout/cancellation watchdog");
    check(handles() == before, "calibration process cleanup leaked handles or descriptors");
#ifndef _WIN32
    int status = 0; errno = 0;
    check(::waitpid(-1, &status, WNOHANG) == -1 && errno == ECHILD, "calibration cleanup left an unreaped child");
#endif
    std::cout << "calibration caps, private argv, deadlines, cancellation, output and child cleanup passed\n";
    return 0;
}
catch (std::exception const& error) { std::cerr << error.what() << '\n'; return 1; }
