// Exercise foreground keyboard input against a private Windows console.
#include "host/GroupDashboard.hpp"
#include "../xchplot2/windows_pool_input.hpp"
#include <fcntl.h>
#include <stdexcept>
#include <utility>

namespace
{
void check(bool ok, char const* message)
{ if (!ok) throw std::runtime_error(message); }

// Preserve the exact stderr bytes while forwarding them to the console.
class ConsoleOutput : public std::streambuf
{
    std::streambuf* destination_ = std::cerr.rdbuf(this);
    std::string bytes_;
    std::streamsize xsputn(char const* data, std::streamsize count) override
    {
        bytes_.append(data, size_t(count));
        return destination_->sputn(data, count);
    }
    int_type overflow(int_type c) override
    {
        if (traits_type::eq_int_type(c, traits_type::eof())) return traits_type::not_eof(c);
        bytes_ += traits_type::to_char_type(c);
        return destination_->sputc(traits_type::to_char_type(c));
    }
    int sync() override { return destination_->pubsync(); }
public:
    ~ConsoleOutput() { std::cerr.rdbuf(destination_); }
    std::string take() { return std::exchange(bytes_, {}); }
};

void key(HANDLE input, WORD key_code, wchar_t character, WORD repeat, DWORD modifiers)
{
    INPUT_RECORD events[2]{};
    auto& down = events[0].Event.KeyEvent;
    events[0].EventType = KEY_EVENT; down.bKeyDown = TRUE; down.wRepeatCount = repeat;
    down.wVirtualKeyCode = key_code;
    down.wVirtualScanCode = WORD(::MapVirtualKeyW(key_code, MAPVK_VK_TO_VSC));
    down.uChar.UnicodeChar = character; down.dwControlKeyState = modifiers;
    events[1] = events[0]; events[1].Event.KeyEvent.bKeyDown = FALSE;
    DWORD sent = 0;
    check(::WriteConsoleInputW(input, events, 2, &sent) && sent == 2, "failed to inject console key records");
}

void keys(HANDLE input, std::wstring_view characters)
{
    for (wchar_t c : characters)
    {
        auto const code = ::VkKeyScanW(c);
        check(code != -1, "test console keyboard cannot represent the requested key");
        key(input, LOBYTE(code), c, 1, ((HIBYTE(code) & 1) ? SHIFT_PRESSED : 0) |
            ((HIBYTE(code) & 2) ? LEFT_CTRL_PRESSED : 0) | ((HIBYTE(code) & 4) ? LEFT_ALT_PRESSED : 0));
    }
}

HANDLE native(FILE* file) { return reinterpret_cast<HANDLE>(::_get_osfhandle(::_fileno(file))); }
void bind_console_streams()
{
    check(std::freopen("CONIN$", "r+", stdin) && std::freopen("CONOUT$", "r+", stderr), "cannot open the private console streams");
    check(::SetStdHandle(STD_INPUT_HANDLE, native(stdin)) && ::SetStdHandle(STD_ERROR_HANDLE, native(stderr)),
        "could not bind the console streams");
}

void numbered_pool_input()
{
    ::FreeConsole();
    check(::AllocConsole(), "cannot allocate a private console for the pool picker");
    bind_console_streams();
    auto const input = native(stdin);
    DWORD mode = 0;
    check(::GetConsoleMode(input, &mode) && ::SetConsoleMode(input, mode | ENABLE_PROCESSED_INPUT | ENABLE_LINE_INPUT | ENABLE_ECHO_INPUT),
        "cannot enable cooked console input");
    check(::SetConsoleCtrlHandler(nullptr, FALSE), "cannot enable Ctrl-C in the private console");
    pos2gpu::install_cancel_signal_handlers();
    keys(input, L"12");
    key(input, VK_BACK, L'\b', 1, 0);
    keys(input, L"7\r");
    check(pos2gpu::pool_number_input() == "17", "the numbered pool picker lost native line editing");

    keys(input, L"2");
    bool sent = false, needed_enter = false;
    std::jthread interrupt([&](std::stop_token stop)
    {
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        DWORD processes[2]{};
        sent = ::GetConsoleProcessList(processes, 2) == 1 && processes[0] == ::GetCurrentProcessId() &&
            ::GenerateConsoleCtrlEvent(CTRL_C_EVENT, 0);
        for (int i = 0; i < 100 && !stop.stop_requested(); ++i)
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        if (!stop.stop_requested())
        {
            needed_enter = true;
            key(input, VK_RETURN, L'\r', 1, 0);
        }
    });
    std::string error;
    try { (void)pos2gpu::pool_number_input(); }
    catch (std::runtime_error const& e) { error = e.what(); }
    interrupt.request_stop();
    interrupt.join();
    check(sent && pos2gpu::cancel_requested(), "the private console did not deliver Ctrl-C to the picker");
    check(!needed_enter && error == "pool selection cancelled", "Ctrl-C did not cancel the pool picker without Enter");
}

void foreground(bool private_console)
{
    // CTest may inherit a terminal belonging to its shell. Give this process
    // its own console before changing modes or inserting keyboard records.
    DWORD processes[2]{};
    if (!private_console && ::GetConsoleProcessList(processes, 2) != 1)
    {
        ::FreeConsole();
        check(::AllocConsole(), "could not allocate a private Windows test console");
    }
    bind_console_streams();
    auto input = native(stdin), output = native(stderr);
    DWORD initial_input = 0, initial_output = 0;
    check(::GetConsoleMode(input, &initial_input) && ::GetConsoleMode(output, &initial_output), "could not inspect initial console modes");
    initial_output &= ~DWORD(ENABLE_VIRTUAL_TERMINAL_PROCESSING);
    check(::SetConsoleMode(output, initial_output), "could not establish the initial console mode");
    CONSOLE_SCREEN_BUFFER_INFO screen{};
    CONSOLE_CURSOR_INFO cursor{};
    check(::GetConsoleScreenBufferInfo(output, &screen) && ::GetConsoleCursorInfo(output, &cursor), "cannot inspect the original screen");
    COORD const top{screen.srWindow.Left, screen.srWindow.Top};
    DWORD cells = 0;
    check(::WriteConsoleOutputCharacterW(output, L"~", 1, top, &cells) && cells == 1, "cannot mark the original screen");
    auto restored = [&]
    {
        // In a pseudoconsole the display host owns the alternate screen.
        // Check its enter/leave stream below and these Win32-owned modes here.
        DWORD in = 0, out = 0; CONSOLE_CURSOR_INFO visible{};
        return ::GetConsoleMode(input, &in) && in == initial_input && ::GetConsoleMode(output, &out) && out == initial_output &&
            ::GetConsoleCursorInfo(output, &visible) && visible.bVisible == cursor.bVisible;
    };

    int channel[2];
    check(!::_pipe(channel, 65536, _O_BINARY), "could not create machine output pipe");
    check(!::_dup2(channel[1], ::_fileno(stdout)) && ::SetStdHandle(STD_OUTPUT_HANDLE, native(stdout)), "could not redirect machine output");
    ::_close(channel[1]); ::_putenv("TERM=xterm"); ::_putenv("NO_COLOR=");
    std::cout << "{\"durable\":1}\n" << std::flush;
    group_grow::DashboardFrame frame;
    frame.title = "Private console";
    frame.sharing = group_grow::DashboardFrame::Sharing::enrolled;
    frame.add(group_grow::DashboardFrame::workers, "Online worker");
    frame.add(group_grow::DashboardFrame::workers, "Local CPU");
    frame.add(group_grow::DashboardFrame::workers, "Local GPU");
    ConsoleOutput console;
    {
        group_grow::DashboardTerminal dashboard(true);
        check(dashboard.active() && dashboard.interactive(), "foreground dashboard did not claim its terminal");
        DWORD active_input = 0;
        check(::GetConsoleMode(input, &active_input) && !(active_input & (ENABLE_ECHO_INPUT | ENABLE_LINE_INPUT | ENABLE_VIRTUAL_TERMINAL_INPUT)) &&
            (active_input & ENABLE_PROCESSED_INPUT) == (initial_input & ENABLE_PROCESSED_INPUT),
            "foreground keyboard mode echoes commands, buffers lines, or changes Ctrl-C handling");
        dashboard.draw(frame);
        check(console.take().find("\033[?1049h") != std::string::npos, "foreground dashboard did not open its screen");
        dashboard.draw(frame);
        check(console.take().empty(), "unchanged dashboard frame was redrawn");
        INPUT_RECORD resize{}; resize.EventType = WINDOW_BUFFER_SIZE_EVENT;
        resize.Event.WindowBufferSizeEvent.dwSize = screen.dwSize;
        DWORD sent = 0;
        check(::WriteConsoleInputW(input, &resize, 1, &sent) && sent == 1 && !dashboard.keys(),
            "a console resize waited for a keystroke or changed keyboard navigation");
        auto press = [&](std::wstring_view input_keys, char const* expected)
        {
            keys(input, input_keys);
            check(dashboard.foreground_keys(), "dashboard did not receive a console key");
            dashboard.draw(frame);
            auto output = console.take();
            check(output.find(expected) != std::string::npos, expected);
            return output;
        };
        using group_grow::DashboardAppearance;
        using group_grow::DashboardLayout;
        using group_grow::DashboardTheme;
        press(L"t", "> Instrument panel");
        press(L"e", "> Farm explorer");
        auto const amber = press(L"3", "> 3  Amber");
        auto const mono = press(L"6", "> 6  Monochrome");
        check(amber.find("\033[0;") != std::string::npos && mono.find("\033[0;") == std::string::npos,
            "color and monochrome previews did not use different terminal attributes");
        key(input, VK_ESCAPE, 27, 1, 0);
        press(L"", "Operations");
        check(dashboard.appearance() == DashboardAppearance{}, "Escape did not discard the appearance preview");
        press(L"te6\r", "Operations");
        check(dashboard.appearance() == DashboardAppearance{DashboardLayout::explorer, DashboardTheme::mono},
            "Enter did not apply the layout and theme to this session");
        auto const applied = press(L"t", "> Farm explorer");
        check(applied.find("> 6  Monochrome") != std::string::npos, "reopening Appearance lost the active theme");
        press(L"i\r", "Operations");
        frame.add(group_grow::DashboardFrame::stages, "Encoding tables", "Group 7");
        frame.activity_start = 1;
        frame.add(group_grow::DashboardFrame::stages, "Group 6 published", "Verified on disk",
            group_grow::DashboardFrame::Section::published);
        frame.add(group_grow::DashboardFrame::decisions, "Awaiting disk", "Restore the selected drive",
            group_grow::DashboardFrame::Section::waiting);
        auto const activity = press(L"4", "Plot activity");
        auto const current = activity.find("In progress"), waiting = activity.find("Waiting"), recent = activity.find("Recent activity");
        check(current < waiting && waiting < recent && recent != std::string::npos &&
            activity.find("Encoding tables") != std::string::npos && activity.find("Awaiting disk") != std::string::npos &&
            activity.find("Group 6 published") != std::string::npos,
            "Plot activity did not group current stages, blocked work and published events in order");
        auto has = [](std::string const& output, std::string_view marker) { return output.find(marker) != output.npos; };
        frame.add_destination({"W:/farm/original", "offline", false, {}, {}, {}, {}, 2, 4});
        frame.add_destination({"W:/farm/second", "online", true, 3, 6, 1, 2, 4, 8});
        press(L"5", "Farm");
        auto offline = press(L"\r", "Destination details");
        check(has(offline, "W:/farm/original") && has(offline, "Captured on open") && has(offline, "Saved progress") &&
            has(offline, "Unobserved") && has(offline, "2 groups / 4 members") && has(offline, "original drive") &&
            !has(offline, "Up/Down Scroll"), "offline destination did not distinguish the saved state, limits and next action");
        std::swap(frame.ledger[0], frame.ledger[1]);
        frame.ledger[1].state = "online"; frame.ledger[1].inspected = true;
        frame.ledger[1].files = 1; frame.ledger[1].members = 2;
        dashboard.draw(frame);
        check(console.take().empty(), "a moved or returning destination replaced the captured detail");
        key(input, VK_ESCAPE, 27, 1, 0); press(L"", "Farm ledger");
        auto returned = press(L"\r", "Destination details");
        check(has(returned, "W:/farm/original") && has(returned, "On disk") && has(returned, "1 group / 2 members"),
            "Back did not return to the original destination at its new position");
        press(L"\r", "Farm ledger");
        frame.add_destination({"W:/farm/complete", "complete", true, 2, 4, 0, 0, 2, 4});
        frame.add_destination({"W:/farm/new", "planned", false, {}, {}, {}, {}, 2, 4});
        press(L"/missing\r", "1 match");
        press(L"\r", "W:/farm/second");
        press(L"\r", "Farm ledger");
        press(L"/planned\r", "1 match");
        press(L"\r", "W:/farm/new");
        press(L"\r", "Farm ledger");
        press(L"/\r", "W:/farm/original");
        group_grow::FarmingServiceWindow mixed;
        mixed.completions = 3; mixed.incomplete = true; mixed.log_observed = true; mixed.lookup_pressure = true;
        mixed.p50_ns = 700'000'000; mixed.p95_ns = mixed.max_ns = 2'300'000'000; mixed.missed_deadline = 1;
        group_grow::FarmingServiceWindow quiet; quiet.log_observed = true;
        std::string scope;
        for (unsigned n = 0; n < 240; ++n) scope += "original-storage-scope ";
        frame.farm_observations = {{"covered-reader", "farm", quiet, {}}, {"absent-reader", "farm", {}, {}},
            {"mixed-reader", scope, mixed, 2'000'000'000}};
        press(L"2", "Resources");
        press(L"5o\r", "Farm ledger");
        press(L"", "Farm observations");
        press(L"", "Captured on open");
        press(L"\r", "Farm observations");
        press(L"do\r", "Farm ledger");
        press(L"", "Farm observations");
        press(L"", "Captured on open");
        press(L"\r", "Farm observations");
        auto filtered_source = [&](std::wstring_view input_keys) {
            press(input_keys, "1 match");
            return press(L"\r", "Farm observation");
        };
        press(L"/absent-reader\r\r", "1 match");
        auto cold = press(L"", "Farm observation");
        check(has(cold, "absent-reader") && has(cold, "Completed lookups") && has(cold, "Unobserved") &&
            has(cold, "Next check") && !has(cold, "Eligible completions"),
            "an unreadable source invented observed completions or eligibility");
        press(L"\r", "1 match");
        auto empty = filtered_source(L"/covered-reader\r");
        check(has(empty, "Completed lookups") && has(empty, "No completed lookups to assess") &&
            !has(empty, "Eligible completions") && !has(empty, "Next check"),
            "observed quiet coverage was not distinguished from an unreadable source");
        press(L"\r", "1 match");
        press(L"/median 2.30 s\r", "No matching rows");
        auto top = filtered_source(L"/median 700 ms\r");
        check(has(top, "Lines 1-") && has(top, "mixed-reader"),
            "filtering by the detail-only median did not open the matching source");
        frame.farm_observations.pop_back();
        dashboard.draw(frame);
        check(console.take().empty(), "removing a filtered farm source replaced its open record");
        std::string pages;
        for (unsigned n = 0; n < 24; ++n)
        {
            key(input, VK_NEXT, 0, 1, ENHANCED_KEY);
            check(dashboard.keys(), "Page Down was not consumed");
            dashboard.draw(frame);
            auto page = console.take(); if (page.empty()) break;
            if (!n) check(has(page, "mixed-reader"), "paging hid the identity of the captured source");
            pages += page;
        }
        check(has(pages, "Median") && has(pages, "700 ms") && has(pages, "At least 1") &&
            has(pages, "Elevated lookup pressure") && has(pages, "Partial (a gap was observed)") &&
            has(pages, "Unavailable for some completions") && !has(pages, "Loaded plots"),
            "paging lost the observed overrun, controller feedback, missing eligibility or coverage");
        key(input, VK_PRIOR, 0, 1, ENHANCED_KEY); press(L"", "Lines ");
        key(input, VK_ESCAPE, 27, 1, 0);
        auto removed = press(L"", "No matching rows");
        check(has(removed, "The previous selection is no longer in this list."), "returning from a removed source silently changed the selection");
        dashboard.draw(frame);
        check(console.take().empty(), "the unavailable-selection notice disappeared during a redraw");
        frame.rows[group_grow::DashboardFrame::stages].clear();
        frame.activity_start.reset();
        press(L"?", "Dashboard help");
        auto back = press(L"\r", "No matching rows");
        check(!has(back, "The previous selection"), "an old selection notice survived navigation");
        press(L"a", "xchplot2 compute join");
        press(L"3", "Online worker");
        key(input, VK_DOWN, 0, 2, ENHANCED_KEY);
        press(L"", "> Local GPU");
        press(L"/absent\r", "No matching rows");
        auto const hidden = press(L"q", "\033[?25h\033[?1049l");
        check(!dashboard.active() && restored() && has(hidden, "Press Enter here to reopen"),
            "q did not restore the console and explain how to return");
        keys(input, L"test\r");
        check(!dashboard.foreground_keys() && !dashboard.active() && restored(), "a nonempty line reopened the dashboard");
        auto const reopened = press(L"\r", "\033[?1049h");
        check(dashboard.active() && dashboard.interactive() && has(reopened, "No matching rows"),
            "Enter did not reopen the filtered Workers view");
        press(L"q", "\033[?25h\033[?1049l");
        check(restored(), "dismissing the reopened dashboard did not restore the console");
    }
    {
        group_grow::DashboardTerminal dashboard(true, group_grow::DashboardTerminal::PoolPicker::Dashboard,
            {}, group_grow::DashboardStart::on_request);
        check(dashboard.can_display() && !dashboard.active() && restored(), "plain worker changed the original console mode");
        keys(input, L"\r");
        check(dashboard.foreground_keys() && dashboard.interactive(), "Enter did not open the ordinary worker console");
        frame.role = group_grow::DashboardFrame::Role::worker;
        frame.metrics[0] = {"In flight", "2 members / 0 chunks"};
        frame.add(group_grow::DashboardFrame::stages, "Accepted 2 members");
        dashboard.draw(frame);
        auto const operations = console.take();
        check(operations.find("Operations") != std::string::npos && operations.find("2 members / 0 chunks") != std::string::npos,
            "worker Operations did not show its in-flight members");
        keys(input, L"2");
        check(dashboard.keys(), "worker Activity key was not consumed");
        dashboard.draw(frame);
        check(console.take().find("Accepted 2 members") != std::string::npos, "worker Activity did not show its event");
        keys(input, L"/members\r");
        check(dashboard.keys(), "worker Activity filter keys were not consumed");
        dashboard.draw(frame);
        check(console.take().find("1 match") != std::string::npos, "filter did not count its matching event");
        keys(input, L"\r");
        check(dashboard.keys(), "worker Activity detail key was not consumed");
        dashboard.draw(frame);
        auto const record = console.take();
        check(record.find("Worker activity") != std::string::npos && record.find("Captured on open") != std::string::npos &&
            record.find("No additional detail was reported.") != std::string::npos, "the complete compact worker activity record did not open");
        auto& events = frame.rows[group_grow::DashboardFrame::stages];
        events.insert(events.begin(), {"New worker event", "Subsequent delivery of 2 members"});
        dashboard.draw(frame);
        check(console.take().empty(), "a new worker event replaced the open event details");
        keys(input, L"\r");
        check(dashboard.keys(), "worker Activity return key was not consumed");
        dashboard.draw(frame);
        auto const live = console.take();
        check(live.find("New worker event") != std::string::npos && live.find("2 matches") != std::string::npos &&
            live.find("> Accepted 2 members") != std::string::npos,
            "closing details did not restore the live filtered list and its original event after an insertion");
    }
    check(console.take().find("\033[?25h\033[?1049l") != std::string::npos && restored(),
        "dashboard destruction did not restore cursor, screen and console modes");
    {
        using Frame = group_grow::DashboardFrame;
        group_grow::DashboardTerminal dashboard(true);
        dashboard.broker_routes(2);
        Frame broker;
        broker.role = Frame::Role::broker;
        broker.title = "Pool broker";
        broker.metrics[0] = {"Generation pace", "2.20 s/member"};
        broker.job_pools.push_back({std::string(64, 'a'), "Farm pool", "192.0.2.2:18444", "open", false, true});
        broker.add(Frame::workers, "Barn worker", "Ready");
        broker.add(Frame::stages, "Task 12", "Generate k28");
        dashboard.observe(broker);
        auto const home = console.take();
        check(home.find("2.20 s/member") != home.npos && home.find("Overview") != home.npos, "broker overview lost its rate or navigation");
        auto press = [&](wchar_t c) {
            keys(input, std::wstring(1, c)); dashboard.navigate(); return console.take();
        };
        check(press(L'2').find("Barn worker") != home.npos, "the Workers tab did not open the broker roster");
        check(press(L'3').find("Task 12") != home.npos, "the Tasks tab did not open the broker queue");
        check(press(L'a').find("xchplot2 compute join") != home.npos, "the broker did not offer worker setup");
        key(input, VK_ESCAPE, 27, 1, 0); dashboard.navigate(); console.take();
        press(L']');
        check(dashboard.take_broker_change() == 1 && !dashboard.take_broker_change(), "the selected broker did not advance once");
        press(L'q');
        check(!dashboard.active() && restored(), "closing the broker observer did not restore the console");
    }
    std::cout << "{\"durable\":2}\n" << std::flush;
    ::_close(::_fileno(stdout));
    char machine[64];
    int const count = ::_read(channel[0], machine, sizeof(machine));
    check(count > 0 && std::string_view(machine, size_t(count)) == "{\"durable\":1}\n{\"durable\":2}\n" &&
        ::_read(channel[0], machine, 1) == 0, "dashboard controls contaminated machine-readable stdout");
    ::_close(channel[0]);
}
}

int main(int argc, char** argv)
{
    auto report = ::_fdopen(::_dup(::_fileno(stdout)), "w");
    try
    {
        bool const private_console = argc == 2 && std::string_view(argv[1]) == "--private-console";
        check(argc == 1 || private_console, "supply --private-console only inside an isolated test terminal");
        foreground(private_console);
        numbered_pool_input();
        if (report) std::fputs("Windows foreground console passed\n", report);
    }
    catch (std::exception const& error)
    {
        if (report) { std::fprintf(report, "%s (Win32 %lu)\n", error.what(), ::GetLastError()); std::fclose(report); }
        return 1;
    }
    if (report) std::fclose(report);
}
