#pragma once
#include <array>
#include <optional>
#include <stdexcept>
#include <string_view>

namespace group_grow
{
enum class DashboardStart { off, on_request, open };
enum class DashboardLayout { instrument, explorer };
enum class DashboardTheme { automatic, mint, amber, light, terminal, mono };

struct DashboardAppearance
{
    DashboardLayout layout = DashboardLayout::instrument;
    DashboardTheme theme = DashboardTheme::automatic;
    bool operator==(DashboardAppearance const&) const = default;
};

inline constexpr std::array<std::string_view, 2> dashboard_layout_names{"instrument", "explorer"};
inline constexpr std::array<std::string_view, 6> dashboard_theme_names{"auto", "mint", "amber", "light", "terminal", "mono"};
inline std::string_view dashboard_layout_name(DashboardLayout layout) { return dashboard_layout_names.at(static_cast<unsigned>(layout)); }
inline std::string_view dashboard_theme_name(DashboardTheme theme) { return dashboard_theme_names.at(static_cast<unsigned>(theme)); }

inline constexpr std::string_view dashboard_appearance_help =
    "  --tui-layout MODE         instrument or explorer\n"
    "  --tui-theme THEME         auto, mint, amber, light, terminal or mono\n";

inline constexpr std::string_view dashboard_plot_views_help =
    "                            1 Operations, 2 Resources, 3 Workers, 4 Plot activity, 5 Farm, 6 Actions\n"
    "                            Plot activity shows In progress, Waiting and Recent activity\n";

struct DashboardAppearanceOptions
{
    std::optional<DashboardLayout> layout;
    std::optional<DashboardTheme> theme;

    static bool accepts(std::string_view key) { return key == "--tui-layout" || key == "--tui-theme"; }
    void set(std::string_view key, std::string_view value)
    {
        if (key == "--tui-layout")
        {
            for (unsigned i = 0; i < dashboard_layout_names.size(); ++i)
                if (value == dashboard_layout_names[i]) { layout = static_cast<DashboardLayout>(i); return; }
            throw std::invalid_argument("--tui-layout requires instrument or explorer");
        }
        for (unsigned i = 0; i < dashboard_theme_names.size(); ++i)
            if (value == dashboard_theme_names[i]) { theme = static_cast<DashboardTheme>(i); return; }
        throw std::invalid_argument("--tui-theme requires auto, mint, amber, light, terminal or mono");
    }

    DashboardAppearance apply(DashboardAppearance defaults = {}) const
    { return {layout.value_or(defaults.layout), theme.value_or(defaults.theme)}; }
};
}
