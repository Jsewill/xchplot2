// The SDK's COM declarations use interface before the project headers
// remove that macro for ordinary C++ identifiers.
#include <shlobj.h>
#include <taskschd.h>
#ifdef interface
#undef interface
#endif
#include "group_commands.hpp"
#include "compute_output.hpp"
#include "compute_pairing.hpp"
#include "host/ComputeIdentity.hpp"
#include "host/ShellArgument.hpp"
#include "host/WindowsFile.hpp"
#include <chrono>
#include <iostream>
#include <memory>
#include <thread>

namespace
{
namespace fs = std::filesystem;
namespace pool = group_grow::pool;
void require(bool value, std::string const& message)
{ if (!value) throw std::invalid_argument(message); }
void checked(HRESULT result, char const* operation)
{ if (FAILED(result)) throw std::system_error(static_cast<int>(result), std::system_category(), operation); }
template<class T> struct Com
{
    T* value = nullptr;
    ~Com() { if (value) value->Release(); }
    T* operator->() const { return value; }
    T** out() { return &value; }
    Com() = default;
    Com(Com const&) = delete;
    Com& operator=(Com const&) = delete;
};
struct Bstr
{
    BSTR value = nullptr;
    Bstr() = default;
    explicit Bstr(std::wstring const& text) : value(::SysAllocStringLen(text.data(), UINT(text.size())))
    { if (!value) throw std::bad_alloc(); }
    ~Bstr() { ::SysFreeString(value); }
    Bstr(Bstr const&) = delete;
    Bstr& operator=(Bstr const&) = delete;
};
struct ComApartment
{
    ComApartment() { checked(::CoInitializeEx(nullptr, COINIT_MULTITHREADED), "initialize Task Scheduler COM"); }
    ~ComApartment() { ::CoUninitialize(); }
};
std::wstring wide(std::string const& text)
{ return fs::path(reinterpret_cast<char8_t const*>(text.c_str())).native(); }
std::string utf8(std::wstring const& text)
{
    auto value = fs::path(text).u8string(); return {reinterpret_cast<char const*>(value.data()), value.size()};
}
std::wstring quoted(std::wstring const& argument)
{
    // Windows CommandLineToArgv/CRT quoting. Never pass arguments through cmd.exe.
    std::wstring result = L"\""; size_t slashes = 0;
    for (wchar_t c : argument)
    {
        require(c >= 32 && c != 127, "service paths cannot contain control characters");
        if (c == L'\\') { ++slashes; continue; }
        result.append(slashes * (c == L'"' ? 2 : 1), L'\\'); slashes = 0;
        if (c == L'"') result += L'\\';
        result += c;
    }
    result.append(slashes * 2, L'\\'); return result + L'"';
}
std::wstring xml(std::wstring_view text)
{
    std::wstring result;
    for (auto c : text)
    {
        require(c >= 32 || c == L'\n' || c == L'\r' || c == L'\t', "invalid task definition text");
        if (c == L'&') result += L"&amp;";
        else if (c == L'<') result += L"&lt;";
        else if (c == L'>') result += L"&gt;";
        else if (c == L'"') result += L"&quot;";
        else if (c == L'\'') result += L"&apos;";
        else result += c;
    }
    return result;
}
std::wstring executable()
{
    std::wstring result(32768, L'\0');
    auto size = ::GetModuleFileNameW(nullptr, result.data(), DWORD(result.size()));
    require(size && size < result.size(), "cannot locate the installed executable"); result.resize(size); return result;
}
void check_task(IRegisteredTask* task, std::wstring const& marker)
{
    Com<ITaskDefinition> definition; checked(task->get_Definition(definition.out()), "read installed task definition");
    Com<IRegistrationInfo> info; checked(definition->get_RegistrationInfo(info.out()), "read task registration");
    Bstr description; checked(info->get_Description(&description.value), "read task ownership marker");
    require(description.value && std::wstring_view(description.value, SysStringLen(description.value)) == marker,
        "refusing to modify a task not generated for this compute identity");
}
using ProcessHandle = std::unique_ptr<void, decltype(&::CloseHandle)>;
std::wstring enrollment_path(fs::path const& path)
{
    ProcessHandle directory(pos2gpu::open_private_directory(path), ::CloseHandle);
    std::wstring result(MAX_PATH, L'\0');
    for (;;)
    {
        auto const count = ::GetFinalPathNameByHandleW(directory.get(), result.data(), DWORD(result.size()), VOLUME_NAME_DOS);
        if (!count)
        {
            auto const error = ::GetLastError();
            throw fs::filesystem_error("resolve compute service directory", path, {static_cast<int>(error), std::system_category()});
        }
        if (count < result.size()) { result.resize(count); return result; }
        result.resize(count + 1);
    }
}
ProcessHandle running_action(IRegisteredTask* task)
{
    ProcessHandle process(nullptr, ::CloseHandle);
    Com<IRunningTaskCollection> instances;
    checked(task->GetInstances(0, instances.out()), "inspect running compute task instances");
    LONG count = 0; checked(instances->get_Count(&count), "count running compute task instances");
    if (!count) return process;
    // The generated task has one Exec action and ignores additional instances.
    VARIANT first{}; first.vt = VT_I4; first.lVal = 1;
    Com<IRunningTask> running; DWORD pid = 0; Bstr action;
    if (FAILED(instances->get_Item(first, running.out())) || !running.value || FAILED(running->get_EnginePID(&pid)) || !pid ||
        FAILED(running->get_CurrentAction(&action.value)) || !::SysStringLen(action.value)) return process;
    process.reset(::OpenProcess(SYNCHRONIZE | PROCESS_QUERY_LIMITED_INFORMATION, FALSE, pid));
    if (!process) return process;
    // Some tasks run in a shared scheduler engine. Only wait on the executable
    // that Task Scheduler identifies as this instance's current action.
    std::wstring image(32768, L'\0'); DWORD length = DWORD(image.size());
    if (!::QueryFullProcessImageNameW(process.get(), 0, image.data(), &length) ||
        ::CompareStringOrdinal(image.data(), int(length), action.value, int(::SysStringLen(action.value)), TRUE) != CSTR_EQUAL)
        process.reset();
    return process;
}
void stop(IRegisteredTask* task)
{
    TASK_STATE state{}; checked(task->get_State(&state), "inspect task state");
    if (state != TASK_STATE_RUNNING && state != TASK_STATE_QUEUED) return;
    auto const process = running_action(task);
    checked(task->Stop(0), "stop compute task");
    auto const deadline = std::chrono::steady_clock::now() + std::chrono::seconds(45);
    do
    {
        checked(task->get_State(&state), "wait for compute task shutdown");
        // The task can report ready while its previous process still owns the worker identity.
        auto const exit = process ? ::WaitForSingleObject(process.get(), 0) : WAIT_OBJECT_0;
        if (exit == WAIT_FAILED) checked(HRESULT_FROM_WIN32(::GetLastError()), "wait for compute action exit");
        if (exit == WAIT_OBJECT_0 && state != TASK_STATE_RUNNING && state != TASK_STATE_QUEUED) return;
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    } while (std::chrono::steady_clock::now() < deadline);
    throw std::runtime_error("compute task has not stopped within 45 seconds");
}
void start(IRegisteredTask* task)
{
    TASK_STATE state{}; checked(task->get_State(&state), "inspect compute task state");
    if (state == TASK_STATE_RUNNING) return;
    VARIANT empty{}; Com<IRunningTask> running;
    checked(task->Run(empty, running.out()), "start compute task for the logged-in user");
    auto const deadline = std::chrono::steady_clock::now() + std::chrono::seconds(45);
    do
    {
        auto const result = running.value ? running->get_State(&state) : SCHED_E_TASK_NOT_RUNNING;
        if (result == SCHED_E_TASK_NOT_RUNNING)
        {
            // IgnoreNew can discard this instance when another start won the race.
            checked(task->get_State(&state), "inspect compute task startup");
            require(state == TASK_STATE_RUNNING, "Task Scheduler did not start the compute task");
            return;
        }
        checked(result, "wait for compute task startup");
        if (state == TASK_STATE_RUNNING)
        {
            Bstr action; checked(running->get_CurrentAction(&action.value), "inspect running compute action");
            if (::SysStringLen(action.value)) return;
        }
        require(state != TASK_STATE_READY && state != TASK_STATE_DISABLED, "compute task stopped before starting its action");
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    } while (std::chrono::steady_clock::now() < deadline);
    throw std::runtime_error("compute task has not started its action within 45 seconds");
}
} // namespace

int pos2gpu::run_compute_service(int argc, char** argv, bool manage_worker_lifetime, bool restart_installed) try
{
    if (argc > 1 && std::string_view(argv[1]) == "run") return run_compute_worker(argc - 1, argv + 1);
    auto help = []
    {
        std::cout << "Usage: " << shell_program() << " compute service COMMAND [OPTIONS]\n"
            "  install  Register a Task Scheduler task for this user and start it\n"
            "  start / stop / restart / status / remove  Manage that task\n"
            "  print    Print the task XML without registering or starting it\n"
            "  --role worker|broker  Task role, default worker\n"
            "  --directory DIR       Saved pool membership\n"
            << pos2gpu::compute_output_help <<
            "The task starts at login and runs as this user, without elevation.\n"
            "Resource and network defaults come from compute configure.\n"
            "Use compute leave to finish accepted tasks and stop lending across logins.\n"
            "After restarting a drained worker, run compute resume to accept new tasks.\n";
    };
    if (argc < 2) { help(); return 1; }
    std::string command, role = "worker"; auto directory = pool::pool_directory();
    ComputeOutputOptions output;
    for (int i = 1; i < argc; ++i)
    {
        std::string const option = argv[i];
        if (option == "--help" || option == "-h" || option == "--help-all") { help(); return 0; }
        if (output.parse(option)) continue;
        if (!option.starts_with('-'))
        { require(command.empty(), "unexpected compute service argument: " + option); command = option; continue; }
        require(i + 1 < argc, "missing value for " + option); std::string value = argv[++i];
        if (option == "--role") role = value;
        else if (option == "--directory") directory = fs::path(reinterpret_cast<char8_t const*>(value.c_str()));
        else throw std::invalid_argument("unknown compute service option: " + option);
    }
    output.validate();
    require(command == "install" || command == "start" || command == "stop" || command == "restart" ||
        command == "status" || command == "remove" || command == "print", "unknown compute service command: " + command + "; use compute service --help");
    require(role == "worker" || role == "broker", "--role requires worker or broker");
    auto identity = pool::load_pool(directory); require(bool(identity), "shared compute is not configured; use compute create on a plotting host or compute join on a worker");
    if (manage_worker_lifetime && role == "worker" && (command == "install" || command == "remove"))
        return set_worker_service(directory, command == "install", output);
    auto const name = wide("xchplot2-compute-" + role + '-' + identity->node_id);
    auto const marker = wide("xchplot2 compute service " + role + ' ' + identity->node_id);
    auto const enrollment = quoted(enrollment_path(identity->directory));
    pos2gpu::PrivateFileSecurity security;
    auto const user = std::wstring(security.sid_text);
    // The same XML is printed as UTF-8 and registered through a UTF-16 BSTR.
    auto definition = [&](bool legacy) { return L"<?xml version=\"1.0\"?>\n"
        L"<Task version=\"1.3\" xmlns=\"http://schemas.microsoft.com/windows/2004/02/mit/task\">\n"
        L"<RegistrationInfo><Description>" + xml(marker) + L"</Description></RegistrationInfo>\n"
        L"<Triggers><LogonTrigger><Enabled>true</Enabled><UserId>" + xml(user) + L"</UserId></LogonTrigger></Triggers>\n"
        L"<Principals><Principal id=\"User\"><UserId>" + xml(user) + L"</UserId><LogonType>InteractiveToken</LogonType>"
        L"<RunLevel>LeastPrivilege</RunLevel></Principal></Principals>\n"
        L"<Settings><MultipleInstancesPolicy>IgnoreNew</MultipleInstancesPolicy><DisallowStartIfOnBatteries>false</DisallowStartIfOnBatteries>"
        L"<StopIfGoingOnBatteries>false</StopIfGoingOnBatteries><AllowHardTerminate>true</AllowHardTerminate>"
        L"<StartWhenAvailable>true</StartWhenAvailable><Enabled>true</Enabled><ExecutionTimeLimit>PT0S</ExecutionTimeLimit>"
        L"<RestartOnFailure><Interval>PT1M</Interval><Count>255</Count></RestartOnFailure></Settings>\n"
        L"<Actions Context=\"User\"><Exec><Command>" + xml(executable()) + L"</Command><Arguments>" +
        xml((role == "worker" ? L"compute service run --directory " : legacy ? L"compute broker --directory " :
            L"compute broker --service --directory ") + enrollment + L" --config NUL") +
        L"</Arguments></Exec></Actions>\n</Task>\n"; };
    if (command == "print") { std::cout << utf8(definition(false)); return 0; }
    ComApartment apartment;
    Com<ITaskService> service;
    checked(::CoCreateInstance(CLSID_TaskScheduler, nullptr, CLSCTX_INPROC_SERVER, IID_ITaskService,
        reinterpret_cast<void**>(service.out())), "connect to Task Scheduler");
    VARIANT empty{}; checked(service->Connect(empty, empty, empty, empty), "connect to local Task Scheduler");
    Com<ITaskFolder> folder; Bstr root(L"\\"); checked(service->GetFolder(root.value, folder.out()), "open task folder");
    Com<IRegisteredTask> task; Bstr task_name(name);
    auto const found = folder->GetTask(task_name.value, task.out());
    bool legacy = false, reuse = false;
    if (SUCCEEDED(found))
    {
        check_task(task.value, marker);
        if (role == "broker" && (command == "install" || command == "start" || command == "restart"))
        {
            // A running pre-marker task keeps its action so that subsequent
            // installs can authenticate the same broker without restarting it.
            Bstr body; checked(task->get_Xml(&body.value), "read installed compute task");
            legacy = std::wstring_view(body.value, ::SysStringLen(body.value)).find(L"<Arguments>compute broker --directory ") != std::wstring_view::npos;
            if (legacy && !restart_installed && command != "restart")
            {
                TASK_STATE state{}; checked(task->get_State(&state), "inspect compute task state");
                reuse = state == TASK_STATE_RUNNING;
            }
        }
    }
    else
    {
        bool const missing = found == HRESULT_FROM_WIN32(ERROR_FILE_NOT_FOUND) || found == HRESULT_FROM_WIN32(ERROR_PATH_NOT_FOUND);
        if (missing && !manage_worker_lifetime && role == "worker" && (command == "remove" || command == "stop")) return 0;
        if (!missing) checked(found, "inspect compute task");
        if (command != "install")
            throw std::invalid_argument("compute task is not installed. To install it, run " + shell_program() +
                " compute service install --role " + role + compute_profile_options(directory));
    }
    if (command == "install")
    {
        return start_compute_service(directory, role, command, manage_worker_lifetime, [&]
        {
            Com<IRegisteredTask> registered; Bstr body(definition(reuse));
            VARIANT account{}; account.vt = VT_BSTR; Bstr account_name(user); account.bstrVal = account_name.value;
            checked(folder->RegisterTask(task_name.value, body.value, TASK_CREATE_OR_UPDATE, account, empty,
                TASK_LOGON_INTERACTIVE_TOKEN, empty, registered.out()), "register compute task");
            if (!output.quiet) std::cout << "Installed Task Scheduler task " << utf8(name) << '\n';
            if (restart_installed) stop(registered.value);
            start(registered.value); return 0;
        }, reuse, reuse ? &*identity : nullptr);
    }
    if (command == "status")
    {
        TASK_STATE state{}; LONG result = 0;
        checked(task->get_State(&state), "read task state"); checked(task->get_LastTaskResult(&result), "read task result");
        char const* label = state == TASK_STATE_RUNNING ? "running" : state == TASK_STATE_QUEUED ? "queued" :
            state == TASK_STATE_READY ? "ready" : state == TASK_STATE_DISABLED ? "disabled" : "unknown";
        if (output.details()) std::cout << utf8(name);
        else std::cout << "Compute " << role << " service";
        std::cout << ": " << label;
        if (output.details() || result) std::cout << "; last result " << result;
        std::cout << '\n'; return 0;
    }
    if (command == "start" || command == "restart")
        return start_compute_service(directory, role, command, manage_worker_lifetime, [&]
        {
            if (command == "restart") stop(task.value);
            start(task.value); return 0;
        }, legacy, reuse ? &*identity : nullptr);
    if (command == "stop" || command == "remove") stop(task.value);
    if (command == "remove")
    { checked(folder->DeleteTask(task_name.value, 0), "remove compute task"); std::cout << "Removed " << utf8(name) << '\n'; }
    return 0;
}
catch (std::exception const& error) { std::cerr << "compute service: " << error.what() << '\n'; return 1; }
