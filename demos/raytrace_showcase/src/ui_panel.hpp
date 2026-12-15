// SPDX-License-Identifier: MIT
// Copyright (c) 2026 polypp contributors
//
// Zero-dependency Interactive Bottom Settings Panel (clickable pills, toggles, and draggable sliders)
// rendered directly into the native 32-bit BGRA framebuffer.
#pragma once

#include "hud_font.hpp"
#include "solvers.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <deque>
#include <string>

namespace showcase {

constexpr int kSettingsPanelHeight = 86;

struct UiRect {
    int x = 0, y = 0, w = 0, h = 0;
    bool contains(int mx, int my) const noexcept {
        return mx >= x && mx < (x + w) && my >= y && my < (y + h);
    }
};

enum class UiControlId {
    NONE = 0,
    PRESET_1,
    PRESET_2,
    PRESET_3,
    PRESET_4,
    PRESET_5,
    LEFT_SOLVER,
    RIGHT_SOLVER,
    TOGGLE_DIFF,
    TOGGLE_HEAT,
    CYCLE_RES,
    CYCLE_VIEW,
    TOGGLE_PAUSE,
    PACE_AUTO,
    PACE_FIXED,
    PACE_UNCAPPED,
    SLIDER_FPS,
    SLIDER_LOAD,
    TOGGLE_GLASS,
    TOGGLE_REFL,
    BTN_SAVE_PNG,
};

struct UiInteractionState {
    int mouse_x = -1;
    int mouse_y = -1;
    UiControlId hover = UiControlId::NONE;
    UiControlId active_drag = UiControlId::NONE; // SLIDER_FPS or SLIDER_LOAD when dragging
    int save_flash_frames = 0;
};

struct UiPanelLayout {
    UiRect panel;
    UiRect preset[5];
    UiRect left_solver;
    UiRect right_solver;
    UiRect toggle_diff;
    UiRect toggle_heat;
    UiRect cycle_res;
    UiRect cycle_view;
    UiRect toggle_pause;

    UiRect pace_auto;
    UiRect pace_fixed;
    UiRect pace_uncapped;
    UiRect slider_fps;
    UiRect slider_fps_track;
    UiRect slider_load;
    UiRect slider_load_track;
    UiRect toggle_glass;
    UiRect toggle_refl;
    UiRect btn_save_png;
    UiRect sparkline;

    static UiPanelLayout compute(int W, int H) noexcept {
        UiPanelLayout L{};
        const int py = H - kSettingsPanelHeight;
        L.panel = {0, py, W, kSettingsPanelHeight};

        const int r1 = py + 10;
        const int r2 = py + 48;
        const int bh = 28;

        // Row 1: Presets (5 pills) + Left/Right Solvers + Mode/Res/View Toggles (aligned to x=1102!)
        int x = 12;
        for (int i = 0; i < 5; ++i) {
            L.preset[i] = {x, r1, 82, bh};
            x += 86;
        }
        x += 6;
        L.left_solver = {x, r1, 176, bh};
        x += 180;
        L.right_solver = {x, r1, 176, bh};
        x += 184;
        L.toggle_diff = {x, r1, 50, bh};
        x += 54;
        L.toggle_heat = {x, r1, 50, bh};
        x += 54;
        L.cycle_res = {x, r1, 52, bh};
        x += 56;
        L.cycle_view = {x, r1, 62, bh};
        x += 66;
        L.toggle_pause = {x, r1, 60, bh};

        // Row 2: Pace Radio + FPS Slider + Workload Slider + Glass/Refl Toggles + Save PNG (aligned to x=1102!)
        x = 12;
        L.pace_auto = {x, r2, 76, bh};
        x += 78;
        L.pace_fixed = {x, r2, 58, bh};
        x += 60;
        L.pace_uncapped = {x, r2, 82, bh};
        x += 92;

        L.slider_fps = {x, r2, 296, bh};
        L.slider_fps_track = {x + 76, r2 + 11, 208, 6};
        x += 306;

        L.slider_load = {x, r2, 200, bh};
        L.slider_load_track = {x + 68, r2 + 11, 120, 6};
        x += 210;

        L.toggle_glass = {x, r2, 102, bh};
        x += 106;
        L.toggle_refl = {x, r2, 118, bh};
        x += 122;
        L.btn_save_png = {x, r2, 116, bh};

        // Far-right dual-trace CPU% sparkline (spans both rows cleanly at x=1114..W-12)
        const int sp_x = 1114;
        const int sp_w = std::max(100, W - sp_x - 12);
        L.sparkline = {sp_x, r1, sp_w, 66};
        return L;
    }

    UiControlId hit_test(int mx, int my) const noexcept {
        if (!panel.contains(mx, my)) return UiControlId::NONE;
        for (int i = 0; i < 5; ++i) {
            if (preset[i].contains(mx, my)) {
                return static_cast<UiControlId>(static_cast<int>(UiControlId::PRESET_1) + i);
            }
        }
        if (left_solver.contains(mx, my)) return UiControlId::LEFT_SOLVER;
        if (right_solver.contains(mx, my)) return UiControlId::RIGHT_SOLVER;
        if (toggle_diff.contains(mx, my)) return UiControlId::TOGGLE_DIFF;
        if (toggle_heat.contains(mx, my)) return UiControlId::TOGGLE_HEAT;
        if (cycle_res.contains(mx, my)) return UiControlId::CYCLE_RES;
        if (cycle_view.contains(mx, my)) return UiControlId::CYCLE_VIEW;
        if (toggle_pause.contains(mx, my)) return UiControlId::TOGGLE_PAUSE;
        if (pace_auto.contains(mx, my)) return UiControlId::PACE_AUTO;
        if (pace_fixed.contains(mx, my)) return UiControlId::PACE_FIXED;
        if (pace_uncapped.contains(mx, my)) return UiControlId::PACE_UNCAPPED;
        if (slider_fps.contains(mx, my)) return UiControlId::SLIDER_FPS;
        if (slider_load.contains(mx, my)) return UiControlId::SLIDER_LOAD;
        if (toggle_glass.contains(mx, my)) return UiControlId::TOGGLE_GLASS;
        if (toggle_refl.contains(mx, my)) return UiControlId::TOGGLE_REFL;
        if (btn_save_png.contains(mx, my)) return UiControlId::BTN_SAVE_PNG;
        return UiControlId::NONE;
    }
};

inline const char* solver_button_label(SolverKind k) noexcept {
    switch (k) {
        case SolverKind::POLYPP_CPU_FP32:  return "POLYPP CPU F32";
        case SolverKind::POLYPP_CPU_FP64:  return "POLYPP CPU F64";
        case SolverKind::POLYPP_CUDA_FP32: return "POLYPP CUDA F32";
        case SolverKind::POLYPP_CUDA_FP64: return "POLYPP CUDA F64";
        case SolverKind::YUKSEL_CPU_FP32:  return "YUKSEL CPU F32";
        case SolverKind::YUKSEL_CPU_FP64:  return "YUKSEL CPU F64";
        case SolverKind::EIGEN_CPU_FP64:   return "EIGEN 3.4 F64";
        case SolverKind::FERRARI_CPU_FP32: return "FERRARI F32";
        default: return "UNKNOWN";
    }
}

inline void draw_ui_button(
    std::uint32_t* fb, int W, int H,
    const UiRect& r, const char* label,
    bool active, bool hovered,
    std::uint8_t ar, std::uint8_t ag, std::uint8_t ab) {
    if (active) {
        fill_rect_alpha(fb, W, H, r.x, r.y, r.w, r.h,
                        static_cast<std::uint8_t>(ar / 3),
                        static_cast<std::uint8_t>(ag / 3),
                        static_cast<std::uint8_t>(ab / 3), 240);
        draw_rect_border(fb, W, H, r.x, r.y, r.w, r.h, ar, ag, ab, 255);
    } else if (hovered) {
        fill_rect_alpha(fb, W, H, r.x, r.y, r.w, r.h, 42, 52, 74, 240);
        draw_rect_border(fb, W, H, r.x, r.y, r.w, r.h, 130, 165, 215, 245);
    } else {
        fill_rect_alpha(fb, W, H, r.x, r.y, r.w, r.h, 24, 30, 44, 232);
        draw_rect_border(fb, W, H, r.x, r.y, r.w, r.h, 66, 80, 108, 215);
    }
    const int tw = static_cast<int>(std::strlen(label)) * 6;
    const int tx = r.x + std::max(4, (r.w - tw) / 2);
    const int ty = r.y + (r.h - 7) / 2;
    const std::uint8_t tr = active ? 245 : (hovered ? 235 : 195);
    const std::uint8_t tg = active ? 255 : (hovered ? 245 : 210);
    const std::uint8_t tb = active ? 250 : (hovered ? 255 : 230);
    draw_text(fb, W, H, tx, ty, 1, label, tr, tg, tb);
}

inline void draw_ui_slider(
    std::uint32_t* fb, int W, int H,
    const UiRect& box, const UiRect& track,
    const char* label, double frac,
    bool active, bool hovered,
    std::uint8_t ar, std::uint8_t ag, std::uint8_t ab) {
    fill_rect_alpha(fb, W, H, box.x, box.y, box.w, box.h,
                    hovered ? 34 : 22, hovered ? 42 : 28, hovered ? 60 : 42, 235);
    draw_rect_border(fb, W, H, box.x, box.y, box.w, box.h,
                     active ? ar : (hovered ? 120 : 66),
                     active ? ag : (hovered ? 150 : 80),
                     active ? ab : (hovered ? 195 : 108), 225);

    draw_text(fb, W, H, box.x + 8, box.y + (box.h - 7) / 2, 1, label,
              active ? 240 : 195, active ? 252 : 210, active ? 248 : 228);

    // Track groove
    fill_rect_alpha(fb, W, H, track.x, track.y, track.w, track.h, 12, 16, 26, 245);
    draw_rect_border(fb, W, H, track.x, track.y, track.w, track.h, 60, 74, 98, 220);

    const double f = std::max(0.0, std::min(1.0, frac));
    const int fill_w = static_cast<int>(f * static_cast<double>(track.w - 2) + 0.5);
    if (fill_w > 0) {
        fill_rect_alpha(fb, W, H, track.x + 1, track.y + 1, fill_w, track.h - 2, ar, ag, ab, 235);
    }
    // Glowing thumb knob
    const int kx = track.x + static_cast<int>(f * static_cast<double>(track.w)) - 4;
    const int ky = track.y - 4;
    fill_rect_alpha(fb, W, H, kx, ky, 9, track.h + 8, 235, 248, 255, 250);
    draw_rect_border(fb, W, H, kx, ky, 9, track.h + 8, ar, ag, ab, 255);
}

inline double slider_frac_from_x(const UiRect& track, int mx) noexcept {
    if (track.w <= 1) return 0.0;
    return std::max(0.0, std::min(1.0, static_cast<double>(mx - track.x) / static_cast<double>(track.w)));
}

} // namespace showcase
