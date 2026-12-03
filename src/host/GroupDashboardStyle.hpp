#pragma once
#include "host/DashboardAppearance.hpp"
#include <array>
#include <cstdint>
#include <string>
#include <utility>

namespace group_grow::dashboard_style
{
enum class Depth { plain, basic, indexed, rgb };
enum Tone { plain, banner, heading, emphasis, selected, keys_color, muted, rule, track, filled, panel_value, filled_graph, attention };
using Ink = std::array<std::string, attention + 1>;

struct Color
{
    uint32_t rgb;
    unsigned index, ansi;
};
struct Palette
{
    Color base, text, panel, secondary, border, accent, accent_text, focus, warning;
};

inline Ink make_ink(DashboardTheme theme, Depth depth)
{
    constexpr Palette mint{
        {0x10191a, 233, 0}, {0xedf4ed, 255, 15}, {0x213236, 236, 0}, {0xabc3ba, 250, 7},
        {0x45625b, 240, 8}, {0x8de0bc, 115, 10}, {0x10251d, 233, 0}, {0x29463b, 23, 0}, {0xf0c27e, 222, 11}};
    constexpr Palette amber{
        {0x1b1820, 234, 0}, {0xf2eee7, 255, 15}, {0x322c36, 236, 0}, {0xc5b7b0, 251, 7},
        {0x68565a, 241, 8}, {0xedb370, 215, 11}, {0x2f2117, 234, 0}, {0x513c2a, 58, 0}, {0xffad8c, 216, 9}};
    constexpr Palette light{
        {0xf5f7f2, 255, 15}, {0x1b302b, 234, 0}, {0xe0e9e1, 254, 7}, {0x40574e, 238, 0},
        {0x82958a, 245, 8}, {0x155e53, 23, 4}, {0xffffff, 231, 15}, {0xc5dfd0, 151, 7}, {0x7a410c, 94, 1}};
    if (theme == DashboardTheme::mono || depth == Depth::plain) return {};
    if (theme == DashboardTheme::terminal)
        return {"\033[0m", "\033[0;1;7m", "\033[0;1;36m", "\033[0;1m", "\033[0;7m",
            "\033[0;36m", "\033[0m", "\033[0;36m", "\033[0;47m", "\033[0;46m", "\033[0;1m", "\033[0;36m", "\033[0;1;33m"};
    auto const& p = theme == DashboardTheme::amber ? amber : theme == DashboardTheme::light ? light : mint;
    auto channel = [&](Color c, bool background) {
        if (depth == Depth::basic)
            return std::to_string((background ? 40u : 30u) + c.ansi % 8 + (c.ansi >= 8 ? 60u : 0u));
        std::string lead = background ? "48;" : "38;";
        if (depth == Depth::indexed) return lead + "5;" + std::to_string(c.index);
        return lead + "2;" + std::to_string(c.rgb >> 16) + ";" + std::to_string(c.rgb >> 8 & 255) + ";" +
               std::to_string(c.rgb & 255);
    };
    auto style = [&](Color fg, Color bg, bool bold = false) {
        return std::string(bold ? "\033[0;1;" : "\033[0;") + channel(fg, false) + ";" + channel(bg, true) + 'm';
    };
    // Basic palettes have few distinct surfaces. Give the selected row an explicit contrast pair.
    auto focus = depth == Depth::basic ? style(p.accent_text, p.accent, true) : style(p.accent, p.focus, true);
    return {style(p.text,p.base), style(p.accent_text,p.accent,true), style(p.accent,p.base,true),
        style(p.text,p.base,true), std::move(focus), style(p.secondary,p.panel), style(p.secondary,p.base),
        style(p.border,p.base), style(p.secondary,p.border), style(p.accent_text,p.accent),
        style(p.text,p.panel,true), style(p.accent,p.panel), style(p.warning,p.base,true)};
}
} // namespace group_grow::dashboard_style
