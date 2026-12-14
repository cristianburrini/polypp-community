// SPDX-License-Identifier: MIT
// Copyright (c) 2026 polypp contributors
#pragma once

#include <cstdint>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

namespace showcase {

// Minimal zero-dependency valid PNG writer (uncompressed zlib blocks + CRC32 + Adler32).
// Writes crisp lossless RGBA -> RGB PNG screenshots on Windows & Linux with zero external libs.
inline bool write_png_rgb(const std::string& path, int width, int height, const std::uint32_t* bgra_pixels) {
    auto put_u32_be = [](std::vector<std::uint8_t>& out, std::uint32_t v) {
        out.push_back(static_cast<std::uint8_t>((v >> 24) & 0xFFu));
        out.push_back(static_cast<std::uint8_t>((v >> 16) & 0xFFu));
        out.push_back(static_cast<std::uint8_t>((v >> 8) & 0xFFu));
        out.push_back(static_cast<std::uint8_t>(v & 0xFFu));
    };

    auto crc32 = [](const std::uint8_t* data, std::size_t len) -> std::uint32_t {
        std::uint32_t c = 0xFFFFFFFFu;
        for (std::size_t i = 0; i < len; ++i) {
            c ^= data[i];
            for (int b = 0; b < 8; ++b) {
                c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
            }
        }
        return c ^ 0xFFFFFFFFu;
    };

    auto append_chunk = [&](std::vector<std::uint8_t>& png, const char type[4], const std::vector<std::uint8_t>& payload) {
        put_u32_be(png, static_cast<std::uint32_t>(payload.size()));
        const std::size_t type_pos = png.size();
        for (int i = 0; i < 4; ++i) png.push_back(static_cast<std::uint8_t>(type[i]));
        png.insert(png.end(), payload.begin(), payload.end());
        const std::uint32_t crc = crc32(png.data() + type_pos, 4 + payload.size());
        put_u32_be(png, crc);
    };

    // Build raw filtered scanlines (filter byte 0 + RGB per pixel)
    const std::size_t stride = static_cast<std::size_t>(width) * 3u + 1u;
    std::vector<std::uint8_t> raw(stride * static_cast<std::size_t>(height));
    for (int y = 0; y < height; ++y) {
        std::uint8_t* row = raw.data() + static_cast<std::size_t>(y) * stride;
        row[0] = 0u;
        const std::uint32_t* src = bgra_pixels + static_cast<std::size_t>(y) * static_cast<std::size_t>(width);
        for (int x = 0; x < width; ++x) {
            const std::uint32_t p = src[x];
            row[1 + x * 3 + 0] = static_cast<std::uint8_t>((p >> 16) & 0xFFu); // R
            row[1 + x * 3 + 1] = static_cast<std::uint8_t>((p >> 8) & 0xFFu);  // G
            row[1 + x * 3 + 2] = static_cast<std::uint8_t>(p & 0xFFu);         // B
        }
    }

    // Wrap raw scanlines in valid zlib stored blocks (max 65535 bytes per block)
    std::vector<std::uint8_t> zdata;
    zdata.reserve(raw.size() + (raw.size() / 65535u + 2u) * 5u + 6u);
    zdata.push_back(0x78u);
    zdata.push_back(0x01u);

    std::uint32_t s1 = 1u, s2 = 0u;
    std::size_t pos = 0;
    while (pos < raw.size()) {
        const std::size_t chunk = std::min<std::size_t>(65535u, raw.size() - pos);
        const bool last = (pos + chunk == raw.size());
        zdata.push_back(last ? 0x01u : 0x00u);
        const std::uint16_t len16 = static_cast<std::uint16_t>(chunk);
        const std::uint16_t nlen16 = static_cast<std::uint16_t>(~len16);
        zdata.push_back(static_cast<std::uint8_t>(len16 & 0xFFu));
        zdata.push_back(static_cast<std::uint8_t>((len16 >> 8) & 0xFFu));
        zdata.push_back(static_cast<std::uint8_t>(nlen16 & 0xFFu));
        zdata.push_back(static_cast<std::uint8_t>((nlen16 >> 8) & 0xFFu));
        for (std::size_t i = 0; i < chunk; ++i) {
            const std::uint8_t b = raw[pos + i];
            zdata.push_back(b);
            s1 += b;
            if (s1 >= 65521u) s1 -= 65521u;
            s2 += s1;
            if (s2 >= 65521u) s2 -= 65521u;
        }
        pos += chunk;
    }
    put_u32_be(zdata, (s2 << 16) | s1);

    std::vector<std::uint8_t> png = {0x89u, 'P', 'N', 'G', 0x0Du, 0x0Au, 0x1Au, 0x0Au};
    std::vector<std::uint8_t> ihdr;
    put_u32_be(ihdr, static_cast<std::uint32_t>(width));
    put_u32_be(ihdr, static_cast<std::uint32_t>(height));
    ihdr.push_back(8u); // bit depth
    ihdr.push_back(2u); // RGB
    ihdr.push_back(0u);
    ihdr.push_back(0u);
    ihdr.push_back(0u);
    append_chunk(png, "IHDR", ihdr);
    append_chunk(png, "IDAT", zdata);
    append_chunk(png, "IEND", {});

    std::ofstream ofs(path, std::ios::binary);
    if (!ofs) return false;
    ofs.write(reinterpret_cast<const char*>(png.data()), static_cast<std::streamsize>(png.size()));
    return ofs.good();
}

} // namespace showcase
