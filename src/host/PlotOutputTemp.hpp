#pragma once

#include "host/GroupFile.hpp"
#include "host/WindowsFile.hpp"
#include <chrono>
#include <cstdio>
#include <memory>
#include <system_error>
#include <utility>

namespace pos2gpu {

// A benchmark removes only the regular file its writer published.
struct PublishedPlotFile {
    group_grow::file_io::Stat info{};
#ifdef _WIN32
    struct Close { void operator()(void* file) const { ::CloseHandle(file); } };
    using Handle = std::unique_ptr<void, Close>;
    Handle guarded_file;

    void confirm_rename(std::filesystem::path const& path) {
        if (!guarded_file) return;
        namespace io = group_grow::file_io;
        io::Stat held{}, named{};
        if (io::inspect_handle(guarded_file.get(), &held, io::FileUse::ordinary) ||
            io::inspect_link(path, &named, io::FileUse::ordinary))
            throw std::filesystem::filesystem_error("inspect published plot", path, {errno, std::generic_category()});
        // FAT can assign a different file ID to this same object at the final name.
        if (!io::same_file(held, named) || !same_write_stamp(held) || !same_write_stamp(named))
            throw std::runtime_error("Plot output changed during publication: " + io::path_text(path));
        info = held;
    }
#endif
    bool same_write_stamp(group_grow::file_io::Stat const& current) const {
        namespace io = group_grow::file_io;
        return io::is_regular(current.st_mode) && info.st_size == current.st_size &&
            io::modified_time(info).tv_sec == io::modified_time(current).tv_sec &&
            io::modified_time(info).tv_nsec == io::modified_time(current).tv_nsec;
    }
    bool matches(group_grow::file_io::Stat const& current) const {
        namespace io = group_grow::file_io;
#ifdef _WIN32
        if (guarded_file) {
            io::Stat held{};
            if (io::inspect_handle(guarded_file.get(), &held, io::FileUse::ordinary) || !io::same_file(held, current)) return false;
        }
#endif
        return io::same_file(info, current) && same_write_stamp(current);
    }
};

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

    struct CloseTimings {
        using Clock = std::chrono::steady_clock;
        Clock::time_point flushed, synced, closing, closed;
    };
    void sync_and_close(group_grow::file_io::Stat* identity = nullptr, CloseTimings* timing = nullptr) {
        close_output(identity, nullptr, timing);
    }
    void sync_for_publication(PublishedPlotFile& output, CloseTimings* timing = nullptr) {
        close_output(&output.info, &output, timing);
    }

private:
    void close_output(group_grow::file_io::Stat* identity, PublishedPlotFile* output, CloseTimings* timing) {
        namespace io = group_grow::file_io;
        if (std::fflush(file)) throw std::system_error(errno, std::generic_category(), "flush " + path);
        if (timing) timing->flushed = CloseTimings::Clock::now();
#ifdef _WIN32
        int const fd = ::_fileno(file);
        int const result = ::_commit(fd);
#else
        int const fd = ::fileno(file);
        int const result = io::flush(fd, io::FileUse::ordinary);
#endif
        if (result) throw std::system_error(errno, std::generic_category(), "sync " + path);
        if (timing) timing->synced = CloseTimings::Clock::now();
#ifdef _WIN32
        // Retain the writer's object while closing its writable handle.
        PublishedPlotFile::Handle metadata;
        if (identity) {
            HANDLE held = ::ReOpenFile(io::handle(fd), FILE_READ_ATTRIBUTES, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, 0);
            if (held == INVALID_HANDLE_VALUE)
                throw std::system_error(int(::GetLastError()), std::system_category(), "identify " + path);
            metadata.reset(held);
        }
#else
        if (identity && io::inspect_fd(fd, identity, io::FileUse::ordinary))
            throw std::system_error(errno, std::generic_category(), "identify " + path);
#endif
        if (timing) timing->closing = CloseTimings::Clock::now();
        if (std::fclose(std::exchange(file, nullptr)))
            throw std::system_error(errno, std::generic_category(), "close " + path);
        if (timing) timing->closed = CloseTimings::Clock::now();
#ifdef _WIN32
        bool legacy_id = false;
        if (identity && io::inspect_handle(metadata.get(), identity, io::FileUse::ordinary, nullptr, &legacy_id))
            throw std::system_error(errno, std::generic_category(), "identify " + path);
        if (output) {
            wchar_t name[64]{};
            if (!legacy_id && !::GetVolumeInformationByHandleW(metadata.get(), nullptr, 0, nullptr, nullptr, nullptr, name, 64)) {
                DWORD const error = ::GetLastError();
                if (error != ERROR_NOT_SUPPORTED && error != ERROR_INVALID_FUNCTION && error != ERROR_INVALID_PARAMETER)
                    throw std::system_error(int(error), std::system_category(), "identify filesystem for benchmark cleanup at " + path);
                name[0] = L'\0';
            }
            std::wstring_view const filesystem(name);
            if (legacy_id || (filesystem != L"NTFS" && filesystem != L"ReFS")) {
                // FAT has coarse timestamps. Some legacy providers finalize the
                // write time only after the last handle closes, even a reader.
                // Keep a reader on this same object through benchmark cleanup.
                auto const native = private_storage_path(io::native_path(path));
                HANDLE held = ::CreateFileW(native.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_DELETE,
                    nullptr, OPEN_EXISTING, FILE_FLAG_OPEN_REPARSE_POINT, nullptr);
                if (held == INVALID_HANDLE_VALUE)
                    throw std::system_error(int(::GetLastError()), std::system_category(), "protect benchmark plot " + path);
                output->guarded_file.reset(held);
                io::Stat guarded{};
                if (io::inspect_handle(held, &guarded, io::FileUse::ordinary))
                    throw std::system_error(errno, std::generic_category(), "identify protected benchmark plot " + path);
                if (!io::same_file(*identity, guarded) || !output->same_write_stamp(guarded))
                    throw std::runtime_error("Plot output changed before publication: " + path);
            }
        }
#else
        (void)output;
#endif
    }

    void remove() noexcept {
        try {
            std::error_code ignored;
            std::filesystem::remove(private_storage_path(group_grow::file_io::native_path(path)), ignored);
        } catch (...) { } // Best effort when unwinding a failed write.
    }
};

} // namespace pos2gpu
