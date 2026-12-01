#pragma once
#include "host/Cancel.hpp"
#include <chrono>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

namespace pos2gpu
{
inline std::string pool_number_input()
{
    std::string line;
    if (!cancel_requested())
    {
        struct Reader
        {
            HANDLE thread = ::OpenThread(THREAD_TERMINATE, FALSE, ::GetCurrentThreadId());
            ~Reader() { if (thread) ::CloseHandle(thread); }
        } reader;
        if (!reader.thread) throw std::runtime_error("cannot monitor pool selection");
        // The console handler runs on a separate thread. A cooked console read
        // can still be waiting for Enter after the handler returns. Retry the
        // cancellation in case Ctrl-C arrived just before the read started.
        std::jthread cancel_read([&](std::stop_token stop)
        {
            while (!stop.stop_requested())
            {
                if (cancel_requested()) ::CancelSynchronousIo(reader.thread);
                std::this_thread::sleep_for(std::chrono::milliseconds(40));
            }
        });
        std::getline(std::cin, line);
    }
    if (cancel_requested()) throw std::runtime_error("pool selection cancelled");
    return line;
}
}
