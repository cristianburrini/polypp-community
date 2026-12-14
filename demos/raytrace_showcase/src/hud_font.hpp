// SPDX-License-Identifier: MIT
// Copyright (c) 2026 polypp contributors
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>

namespace showcase {

// Zero-dependency crisp 5x7 ASCII bitmap font + alpha-blended HUD overlay drawing primitives.
// Renders clean readable typography, translucent glass HUD cards, speedup pills, and sparklines
// directly into the BGRA framebuffer (works identically on Win32, X11/WSLg, and Headless PNG).

inline std::uint32_t pack_bgra(std::uint8_t r, std::uint8_t g, std::uint8_t b, std::uint8_t a = 255) {
    return (static_cast<std::uint32_t>(a) << 24) |
           (static_cast<std::uint32_t>(r) << 16) |
           (static_cast<std::uint32_t>(g) << 8) |
           static_cast<std::uint32_t>(b);
}

inline void blend_pixel(std::uint32_t* fb, int w, int h, int x, int y,
                        std::uint8_t r, std::uint8_t g, std::uint8_t b, std::uint8_t alpha) {
    if (x < 0 || y < 0 || x >= w || y >= h) return;
    std::uint32_t& dst = fb[static_cast<std::size_t>(y) * static_cast<std::size_t>(w) + static_cast<std::size_t>(x)];
    if (alpha == 255) {
        dst = pack_bgra(r, g, b, 255);
        return;
    }
    const std::uint32_t dr = (dst >> 16) & 0xFFu;
    const std::uint32_t dg = (dst >> 8) & 0xFFu;
    const std::uint32_t db = dst & 0xFFu;
    const std::uint32_t a = alpha;
    const std::uint32_t ia = 255u - a;
    const std::uint8_t or_ = static_cast<std::uint8_t>((r * a + dr * ia) / 255u);
    const std::uint8_t og_ = static_cast<std::uint8_t>((g * a + dg * ia) / 255u);
    const std::uint8_t ob_ = static_cast<std::uint8_t>((b * a + db * ia) / 255u);
    dst = pack_bgra(or_, og_, ob_, 255);
}

inline void fill_rect_alpha(std::uint32_t* fb, int w, int h, int x0, int y0, int rw, int rh,
                            std::uint8_t r, std::uint8_t g, std::uint8_t b, std::uint8_t alpha) {
    const int x1 = std::min(w, x0 + rw);
    const int y1 = std::min(h, y0 + rh);
    x0 = std::max(0, x0);
    y0 = std::max(0, y0);
    for (int y = y0; y < y1; ++y) {
        for (int x = x0; x < x1; ++x) {
            blend_pixel(fb, w, h, x, y, r, g, b, alpha);
        }
    }
}

inline void draw_rect_border(std::uint32_t* fb, int w, int h, int x0, int y0, int rw, int rh,
                             std::uint8_t r, std::uint8_t g, std::uint8_t b, std::uint8_t alpha = 220) {
    for (int x = x0; x < x0 + rw; ++x) {
        blend_pixel(fb, w, h, x, y0, r, g, b, alpha);
        blend_pixel(fb, w, h, x, y0 + rh - 1, r, g, b, alpha);
    }
    for (int y = y0; y < y0 + rh; ++y) {
        blend_pixel(fb, w, h, x0, y, r, g, b, alpha);
        blend_pixel(fb, w, h, x0 + rw - 1, y, r, g, b, alpha);
    }
}

inline void draw_line(std::uint32_t* fb, int w, int h, int x0, int y0, int x1, int y1,
                      std::uint8_t r, std::uint8_t g, std::uint8_t b, std::uint8_t alpha = 255) {
    int dx = std::abs(x1 - x0), sx = x0 < x1 ? 1 : -1;
    int dy = -std::abs(y1 - y0), sy = y0 < y1 ? 1 : -1;
    int err = dx + dy;
    while (true) {
        blend_pixel(fb, w, h, x0, y0, r, g, b, alpha);
        if (x0 == x1 && y0 == y1) break;
        const int e2 = 2 * err;
        if (e2 >= dy) { err += dy; x0 += sx; }
        if (e2 <= dx) { err += dx; y0 += sy; }
    }
}

// Compact 5x7 uppercase/lowercase/digit/symbol font (7 rows of 5-bit masks, MSB=left)
inline void glyph_5x7(char ch, std::uint8_t rows[7]) {
    if (ch >= 'a' && ch <= 'z') ch = static_cast<char>(ch - 'a' + 'A');
    auto set = [&](std::uint8_t r0, std::uint8_t r1, std::uint8_t r2, std::uint8_t r3,
                   std::uint8_t r4, std::uint8_t r5, std::uint8_t r6) {
        rows[0] = r0; rows[1] = r1; rows[2] = r2; rows[3] = r3;
        rows[4] = r4; rows[5] = r5; rows[6] = r6;
    };
    switch (ch) {
        case 'A': set(0x0E,0x11,0x11,0x1F,0x11,0x11,0x11); break;
        case 'B': set(0x1E,0x11,0x11,0x1E,0x11,0x11,0x1E); break;
        case 'C': set(0x0E,0x11,0x10,0x10,0x10,0x11,0x0E); break;
        case 'D': set(0x1E,0x11,0x11,0x11,0x11,0x11,0x1E); break;
        case 'E': set(0x1F,0x10,0x10,0x1E,0x10,0x10,0x1F); break;
        case 'F': set(0x1F,0x10,0x10,0x1E,0x10,0x10,0x10); break;
        case 'G': set(0x0E,0x11,0x10,0x17,0x11,0x11,0x0F); break;
        case 'H': set(0x11,0x11,0x11,0x1F,0x11,0x11,0x11); break;
        case 'I': set(0x0E,0x04,0x04,0x04,0x04,0x04,0x0E); break;
        case 'J': set(0x07,0x02,0x02,0x02,0x12,0x12,0x0C); break;
        case 'K': set(0x11,0x12,0x14,0x18,0x14,0x12,0x11); break;
        case 'L': set(0x10,0x10,0x10,0x10,0x10,0x10,0x1F); break;
        case 'M': set(0x11,0x1B,0x15,0x15,0x11,0x11,0x11); break;
        case 'N': set(0x11,0x19,0x15,0x13,0x11,0x11,0x11); break;
        case 'O': set(0x0E,0x11,0x11,0x11,0x11,0x11,0x0E); break;
        case 'P': set(0x1E,0x11,0x11,0x1E,0x10,0x10,0x10); break;
        case 'Q': set(0x0E,0x11,0x11,0x11,0x15,0x12,0x0D); break;
        case 'R': set(0x1E,0x11,0x11,0x1E,0x14,0x12,0x11); break;
        case 'S': set(0x0F,0x10,0x10,0x0E,0x01,0x01,0x1E); break;
        case 'T': set(0x1F,0x04,0x04,0x04,0x04,0x04,0x04); break;
        case 'U': set(0x11,0x11,0x11,0x11,0x11,0x11,0x0E); break;
        case 'V': set(0x11,0x11,0x11,0x11,0x11,0x0A,0x04); break;
        case 'W': set(0x11,0x11,0x11,0x15,0x15,0x1B,0x11); break;
        case 'X': set(0x11,0x11,0x0A,0x04,0x0A,0x11,0x11); break;
        case 'Y': set(0x11,0x11,0x0A,0x04,0x04,0x04,0x04); break;
        case 'Z': set(0x1F,0x01,0x02,0x04,0x08,0x10,0x1F); break;
        case '0': set(0x0E,0x11,0x13,0x15,0x19,0x11,0x0E); break;
        case '1': set(0x04,0x0C,0x04,0x04,0x04,0x04,0x0E); break;
        case '2': set(0x0E,0x11,0x01,0x06,0x08,0x10,0x1F); break;
        case '3': set(0x1E,0x01,0x01,0x0E,0x01,0x01,0x1E); break;
        case '4': set(0x02,0x06,0x0A,0x12,0x1F,0x02,0x02); break;
        case '5': set(0x1F,0x10,0x1E,0x01,0x01,0x11,0x0E); break;
        case '6': set(0x0E,0x10,0x1E,0x11,0x11,0x11,0x0E); break;
        case '7': set(0x1F,0x01,0x02,0x04,0x08,0x08,0x08); break;
        case '8': set(0x0E,0x11,0x11,0x0E,0x11,0x11,0x0E); break;
        case '9': set(0x0E,0x11,0x11,0x0F,0x01,0x01,0x0E); break;
        case '.': set(0x00,0x00,0x00,0x00,0x00,0x0C,0x0C); break;
        case ',': set(0x00,0x00,0x00,0x00,0x04,0x04,0x08); break;
        case ':': set(0x00,0x0C,0x0C,0x00,0x0C,0x0C,0x00); break;
        case '-': set(0x00,0x00,0x00,0x1F,0x00,0x00,0x00); break;
        case '+': set(0x00,0x04,0x04,0x1F,0x04,0x04,0x00); break;
        case '/': set(0x01,0x02,0x02,0x04,0x08,0x08,0x10); break;
        case '(': set(0x02,0x04,0x08,0x08,0x08,0x04,0x02); break;
        case ')': set(0x08,0x04,0x02,0x02,0x02,0x04,0x08); break;
        case '[': set(0x0E,0x08,0x08,0x08,0x08,0x08,0x0E); break;
        case ']': set(0x0E,0x02,0x02,0x02,0x02,0x02,0x0E); break;
        case '=': set(0x00,0x00,0x1F,0x00,0x1F,0x00,0x00); break;
        case '%': set(0x18,0x19,0x02,0x04,0x08,0x13,0x03); break;
        case '|': set(0x04,0x04,0x04,0x04,0x04,0x04,0x04); break;
        case '>': set(0x10,0x08,0x04,0x02,0x04,0x08,0x10); break;
        case '<': set(0x02,0x04,0x08,0x10,0x08,0x04,0x02); break;
        case '!': set(0x04,0x04,0x04,0x04,0x04,0x00,0x04); break;
        case '_': set(0x00,0x00,0x00,0x00,0x00,0x00,0x1F); break;
        case '#': set(0x0A,0x0A,0x1F,0x0A,0x1F,0x0A,0x0A); break;
        case '*': set(0x00,0x0A,0x04,0x1F,0x04,0x0A,0x00); break;
        default:  set(0x00,0x00,0x00,0x00,0x00,0x00,0x00); break;
    }
}

inline void draw_text(std::uint32_t* fb, int w, int h, int x, int y, int scale,
                      const std::string& text,
                      std::uint8_t r, std::uint8_t g, std::uint8_t b, bool shadow = true) {
    int cx = x;
    for (char ch : text) {
        std::uint8_t rows[7];
        glyph_5x7(ch, rows);
        for (int ry = 0; ry < 7; ++ry) {
            for (int rx = 0; rx < 5; ++rx) {
                if (rows[ry] & (1u << (4 - rx))) {
                    if (shadow) {
                        for (int sy = 0; sy < scale; ++sy)
                            for (int sx = 0; sx < scale; ++sx)
                                blend_pixel(fb, w, h, cx + rx * scale + sx + 1, y + ry * scale + sy + 1,
                                            0, 0, 0, 170);
                    }
                    for (int sy = 0; sy < scale; ++sy)
                        for (int sx = 0; sx < scale; ++sx)
                            blend_pixel(fb, w, h, cx + rx * scale + sx, y + ry * scale + sy,
                                        r, g, b, 255);
                }
            }
        }
        cx += 6 * scale;
    }
}

} // namespace showcase
