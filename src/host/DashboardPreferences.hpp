#pragma once
#include "host/ConfigFile.hpp"
#include "host/DashboardAppearance.hpp"
#include "host/GroupFile.hpp"
#include <fstream>
#include <sstream>

namespace group_grow
{
inline DashboardAppearance resolve_dashboard_appearance(DashboardAppearanceOptions const& options)
{
    if (options.layout && options.theme) return options.apply();
    auto const directory = pos2gpu::user_config_directory();
    if (!directory.is_absolute()) return options.apply();
    auto const path = directory / "dashboard.appearance";
    std::error_code error;
    if (!std::filesystem::is_regular_file(std::filesystem::symlink_status(path, error))) return options.apply();
    std::ifstream file(path, std::ios::binary);
    char data[96];
    file.read(data, sizeof(data));
    if (!file.eof() || file.bad()) return options.apply();
    std::istringstream input(std::string(data, static_cast<size_t>(file.gcount())));
    std::string version, layout, theme, extra;
    if (!(input >> version >> layout >> theme) || version != "xchplot2-dashboard-v1" || input >> extra) return options.apply();
    DashboardAppearanceOptions saved;
    try { saved.set("--tui-layout", layout); saved.set("--tui-theme", theme); }
    catch (std::invalid_argument const&) { return options.apply(); }
    return options.apply(saved.apply());
}

// Store only the explicit appearance choice. The user's config.toml can carry
// other settings and per-command overrides and is never rewritten by the TUI.
inline std::string save_dashboard_appearance(DashboardAppearance const& appearance)
{
    auto const directory = pos2gpu::user_config_directory();
    if (!directory.is_absolute()) return "Cannot save appearance. Set a user configuration directory first.";
    auto const path = directory / "dashboard.appearance";
    std::string body = "xchplot2-dashboard-v1\n" + std::string(dashboard_layout_name(appearance.layout)) + " " +
        std::string(dashboard_theme_name(appearance.theme)) + "\n";
    std::error_code error;
    std::filesystem::create_directories(directory, error);
    if (!error)
    {
        auto const status = std::filesystem::symlink_status(path, error);
        if (error == std::errc::no_such_file_or_directory) error.clear();
        if (!error && std::filesystem::exists(status) && !std::filesystem::is_regular_file(status))
            return "Cannot save appearance. The dashboard.appearance path in your configuration directory needs to be a regular file.";
    }
    if (!error)
    {
        std::string temporary = file_io::path_text(path) + ".partial.XXXXXX";
        int const fd = file_io::temp_file(temporary.data());
        if (fd < 0) error = {errno, std::generic_category()};
        else
        {
            size_t written = 0;
            while (written < body.size())
            {
                auto const count = file_io::write_file(fd, body.data() + written, body.size() - written);
                if (count < 0 && errno == EINTR) continue;
                if (count <= 0) { error = {count < 0 ? errno : EIO, std::generic_category()}; break; }
                written += static_cast<size_t>(count);
            }
            if (!error && file_io::flush(fd)) error = {errno, std::generic_category()};
            if (file_io::close_file(fd) && !error) error = {errno, std::generic_category()};
            if (!error && file_io::publish_temporary_file(file_io::native_path(temporary), path, true))
                error = {errno, std::generic_category()};
            if (error) (void)file_io::unlink_file(temporary);
        }
    }
    return error ? "Cannot save appearance in your configuration directory. " + error.message() : std::string{};
}
}
