#pragma once

#include "host/GroupFile.hpp"
#include "host/WindowsFile.hpp"
#include <cstdio>
#include <system_error>
#include <utility>

namespace pos2gpu {

// Plot files and their job manifests both publish a flushed, owner-only
// sibling. Its name must fit even when the destination uses a full component.
struct PlotOutputTemp {
    std::string path;
    std::FILE* file = nullptr;
    bool renamed = false;

    explicit PlotOutputTemp(std::filesystem::path const& destination) {
        using namespace group_grow::file_io;
        // The exclusive temporary name can never be the requested destination.
        auto const pattern = destination.filename().native().starts_with('.') ?
            "plot.partial.XXXXXX" : ".partial.XXXXXX";
        path = path_text(destination.parent_path() / pattern);
#ifdef _WIN32
        int const fd = create_private_temp(path);
#else
        int const fd = ::mkstemp(path.data());
#endif
        if (fd < 0) throw std::system_error(errno, std::generic_category(), "create temporary file for " + path_text(destination));
#ifdef _WIN32
        file = ::_fdopen(fd, "wb");
#else
        file = ::fdopen(fd, "wb");
#endif
        if (!file) {
            int const error = errno;
            close_file(fd);
            remove();
            throw std::system_error(error, std::generic_category(), "open temporary file " + path);
        }
    }

    PlotOutputTemp(PlotOutputTemp const&) = delete;
    PlotOutputTemp& operator=(PlotOutputTemp const&) = delete;
    ~PlotOutputTemp() {
        if (file) std::fclose(file);
        if (!renamed) remove();
    }

    void sync_and_close() {
        if (std::fflush(file)) throw std::system_error(errno, std::generic_category(), "flush " + path);
#ifdef _WIN32
        int const result = ::_commit(::_fileno(file));
#else
        int const result = ::fsync(::fileno(file));
#endif
        if (result) throw std::system_error(errno, std::generic_category(), "sync " + path);
        if (std::fclose(std::exchange(file, nullptr)))
            throw std::system_error(errno, std::generic_category(), "close " + path);
    }

private:
    void remove() noexcept {
        try {
            std::error_code ignored;
            std::filesystem::remove(private_storage_path(group_grow::file_io::native_path(path)), ignored);
        } catch (...) { } // Best effort when unwinding a failed write.
    }
};

} // namespace pos2gpu
