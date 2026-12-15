// SPDX-License-Identifier: MIT
// Copyright (c) 2026 polypp contributors
#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace showcase {

enum class CocoaSpecialKey {
    NONE = 0,
    ESCAPE,
    TAB,
    SPACE,
    UP,
    DOWN,
};

struct CocoaHostCallbacks {
    // Called at ~60 Hz on main UI thread; must populate fb_bgra with width * height BGRA pixels.
    // Returns false to request window close.
    std::function<bool(std::vector<std::uint32_t>& fb_bgra)> on_frame;
    // button: 0 = left, 1 = right; coordinates in top-left framebuffer pixels [0..W) x [0..H).
    std::function<void(int button, int mx, int my)> on_mouse_down;
    std::function<void(int button, int mx, int my)> on_mouse_drag;
    std::function<void(int button)> on_mouse_up;
    std::function<void(int mx, int my)> on_mouse_move;
    // ch = ASCII character (0 if special != NONE).
    std::function<void(char ch, CocoaSpecialKey special)> on_key_down;
};

// Native zero-dependency macOS Cocoa (AppKit) interactive presenter.
int run_cocoa_window(int width, int height, const std::string& title, CocoaHostCallbacks cb);

} // namespace showcase
