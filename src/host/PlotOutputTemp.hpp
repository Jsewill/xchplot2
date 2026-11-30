#pragma once

#include "host/GroupFile.hpp"
#include "host/WindowsFile.hpp"
#include <cstdio>
#include <system_error>
#include <utility>

namespace pos2gpu {

// Publish from an exclusive sibling, including when the final name fills a component.
// Check the actual permissions before writing material from a private job.
struct PlotOutputTemp {
    std::string path;
    std::FILE* file = nullptr;
    bool renamed = false;

    PlotOutputTemp(std::filesystem::path const& destination, OutputAccess permissions) {
        using namespace group_grow::file_io;
        // The exclusive temporary name can never be the requested destination.
        auto const pattern = destination.filename().native().starts_with('.') ?
            "plot.partial.XXXXXX" : ".partial.XXXXXX";
        path = path_text(destination.parent_path() / pattern);
#ifdef _WIN32
        int const fd = create_storage_temp(path, 0, permissions);
#else
        int const fd = ::mkstemp(path.data());
#endif
        if (fd < 0) throw std::system_error(errno, std::generic_category(), "create temporary file for " + path_text(destination));
#ifndef _WIN32
        if (permissions == OutputAccess::private_record) {
            struct stat actual{};
            int const observed = ::fstat(fd, &actual);
            int const error = errno;
            if (observed || actual.st_uid != ::geteuid() || (actual.st_mode & 0077)) {
                close_file(fd);
                remove();
                if (observed) throw std::system_error(error, std::generic_category(), "inspect private file " + path);
                throw PrivateStorageUnavailable("this filesystem cannot protect private records with owner-only permissions");
            }
        }
#endif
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

    void sync_and_close(group_grow::file_io::Stat* identity = nullptr) {
        namespace io = group_grow::file_io;
        if (std::fflush(file)) throw std::system_error(errno, std::generic_category(), "flush " + path);
#ifdef _WIN32
        int const fd = ::_fileno(file);
        int const result = ::_commit(fd);
#else
        int const fd = ::fileno(file);
        int const result = io::flush(fd, io::FileUse::ordinary);
#endif
        if (result) throw std::system_error(errno, std::generic_category(), "sync " + path);
#ifdef _WIN32
        // The final last-write time is available after the writer closes.
        // Keep a metadata-only handle to the same file across that close.
        struct Metadata {
            HANDLE file = INVALID_HANDLE_VALUE;
            ~Metadata() { if (file != INVALID_HANDLE_VALUE) ::CloseHandle(file); }
        } metadata;
        if (identity) {
            metadata.file = ::ReOpenFile(io::handle(fd), FILE_READ_ATTRIBUTES, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, 0);
            if (metadata.file == INVALID_HANDLE_VALUE)
                throw std::system_error(int(::GetLastError()), std::system_category(), "identify " + path);
        }
#else
        if (identity && io::inspect_fd(fd, identity, io::FileUse::ordinary))
            throw std::system_error(errno, std::generic_category(), "identify " + path);
#endif
        if (std::fclose(std::exchange(file, nullptr)))
            throw std::system_error(errno, std::generic_category(), "close " + path);
#ifdef _WIN32
        if (identity && io::inspect_handle(metadata.file, identity, io::FileUse::ordinary))
            throw std::system_error(errno, std::generic_category(), "identify " + path);
#endif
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
