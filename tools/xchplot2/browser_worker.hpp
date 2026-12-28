// Shared with keygen-rs/src/desktop.rs. Only the desktop joins the native
// pool. The browser sees one assignment at a time, without its credentials.
#pragma once
#include <cstddef>
#include <cstdint>

struct BrowserCallbacks {
    void* context;
    bool (*active)(void*);
    void (*pending)(void*, char const* pool, char const* request, char const* code);
    void (*progress)(void*, char const* instance, bool connected, uint64_t sent, uint64_t failed, char const* waiting);
    bool (*begin)(void*, uint8_t k, uint8_t strength, uint8_t const* plot_id);
    // Return the frame length in bytes, zero to poll again, SIZE_MAX to abort.
    size_t (*read)(void*, uint8_t*, size_t);
    void (*finish)(void*, bool complete);
    void (*error)(void*, char const*);
};
using BrowserWorker = void(BrowserCallbacks const&, char const* directory, char const* broker,
    char const* expected_pool, char const* local_address, bool full_size);
BrowserWorker run_browser_worker;
