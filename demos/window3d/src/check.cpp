// SPDX-License-Identifier: MIT
// Copyright (c) 2026 polypp contributors
//
// Checks without a camera: images from several eye positions, frame times, and the
// accuracy of the eye position on simulated faces.
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>

#include "head_pose.hpp"
#include "scene.hpp"

using namespace window3d;

static void write_bmp(const std::string& name, const Frame& f) {
    std::FILE* o = std::fopen(name.c_str(), "wb");
    if (!o) return;
    const std::uint32_t size = static_cast<std::uint32_t>(f.bgra.size() * 4);
    std::uint8_t h[54] = {'B', 'M'};
    auto put = [&](int at, std::uint32_t v) {
        for (int i = 0; i < 4; ++i) h[at + i] = static_cast<std::uint8_t>(v >> (8 * i));
    };
    put(2, 54 + size), put(10, 54), put(14, 40), put(18, f.width), put(22, static_cast<std::uint32_t>(-f.height));
    h[26] = 1, h[28] = 32;
    put(34, size);
    std::fwrite(h, 1, 54, o);
    std::fwrite(f.bgra.data(), 4, f.bgra.size(), o);
    std::fclose(o);
}

static int check_pose() {
    std::mt19937_64 g(7);
    std::uniform_real_distribution<double> u(-1, 1);
    std::normal_distribution<double> nn(0, 1);
    FaceModel face;
    PoseSolver solver;
    int bad = 0;
    const double focal = 1280 / (2 * std::tan(0.5 * 78 * M_PI / 180));  // pixels, about 78 degrees wide
    for (double noise : {0.0, 0.5, 1.5}) {
        double worst = 0, sum_xy = 0, sum_z = 0, time = 0;
        int lost = 0;
        const int N = 20000;
        for (int k = 0; k < N; ++k) {
            const double ay = 0.6 * u(g), ax = 0.35 * u(g), az = 0.3 * u(g);
            const double cx = std::cos(ax), sx = std::sin(ax), cy = std::cos(ay), sy = std::sin(ay), cz = std::cos(az), sz = std::sin(az);
            Pose p;
            p.r = {{{cz * cy, cz * sy * sx - sz * cx, cz * sy * cx + sz * sx},
                    {sz * cy, sz * sy * sx + cz * cx, sz * sy * cx - cz * sx},
                    {-sy, cy * sx, cy * cx}}};
            const double z = 650 + 250 * u(g);
            p.t = {0.45 * z * u(g), 0.25 * z * u(g), -z};
            std::array<std::array<double, 2>, FaceModel::COUNT> img;
            for (int i = 0; i < FaceModel::COUNT; ++i) {
                const D3 q = p.apply(face.p[i]);
                img[i] = {-q[0] / q[2] + noise * nn(g) / focal, -q[1] / q[2] + noise * nn(g) / focal};
            }
            const auto t0 = std::chrono::steady_clock::now();
            const PoseResult r = solver.solve(face.p, img);
            time += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            if (!r.ok) {
                ++lost;
                continue;
            }
            const D3 e = sub(r.pose.apply(face.eyes), p.apply(face.eyes));
            worst = std::max(worst, norm(e));
            sum_xy += e[0] * e[0] + e[1] * e[1], sum_z += e[2] * e[2];
        }
        std::printf("pose, noise %.1f px: error sideways %.2f mm, distance %.2f mm (rms), worst %.3g mm, lost %d of %d, %.1f us per image\n",
                    noise, std::sqrt(sum_xy / N), std::sqrt(sum_z / N), worst, lost, N, 1e6 * time / N);
        if (lost || (noise == 0 && worst > 1e-3)) ++bad;
    }
    return bad;
}

// The camera of a simulated viewer: position and centring must be exact.
static int check_mount() {
    std::mt19937_64 g(11);
    std::uniform_real_distribution<double> u(-1, 1);
    double worst = 0, worst_centre = 0;
    for (int k = 0; k < 20000; ++k) {
        CameraMount m;
        m.x = 200 * u(g), m.y = 200 + 60 * u(g), m.tilt = 0.4 * u(g), m.turn = 0.3 * u(g);
        const D3 eye{300 * u(g), 200 * u(g), 650 + 250 * u(g)};
        // Coordinates of the eye along the axes of the turned camera.
        const double ct = std::cos(m.tilt), st = std::sin(m.tilt), cu = std::cos(m.turn), su = std::sin(m.turn);
        const D3 v{eye[0] - m.x, eye[1] - m.y, eye[2]};
        const D3 right{-cu, -st * su, ct * su}, up{0, ct, st}, ahead{su, -st * cu, ct * cu};
        const D3 c{dot(v, right), dot(v, up), dot(v, ahead)};
        worst = std::max(worst, norm(sub(m.to_window(c), eye)));
        m.centre(c);
        const D3 w = m.to_window(c);
        worst_centre = std::max(worst_centre, std::hypot(w[0], w[1]));
    }
    std::printf("camera position: worst error %.2g mm, after centring %.2g mm\n", worst, worst_centre);
    return worst > 1e-6 || worst_centre > 1e-6;
}

int main(int argc, char** argv) {
    const std::string dir = argc > 1 ? argv[1] : ".";
    int bad = check_pose() + check_mount();
    Room room{348, 196, 420};  // 32-inch screen
    Renderer r;
    Frame f;
    const struct {
        const char* name;
        V3 eye;
    } views[] = {{"centre", {0, 0, 650}}, {"left", {-260, 30, 600}}, {"right", {260, 30, 600}}, {"near_low", {40, -120, 380}}};
    const auto scene = make_scene(room, 1.7f);
    for (const auto& v : views) {
        r.render(room, scene, v.eye, 1504, 846, f);
        write_bmp(dir + "/" + v.name + ".bmp", f);
    }
    std::printf("threads: %u\n", r.threads());
    for (int w : {1280, 1504, 1920, 2560}) {
        const int h = w * 9 / 16;
        std::vector<double> ms;
        double share = 0, polys = 0;
        for (int k = 0; k < 60; ++k) {
            const float t = 0.1f * k;
            r.render(room, make_scene(room, t), {250 * std::sin(t), 60 * std::cos(t), 600}, w, h, f);
            ms.push_back(f.total_ms);
            share += f.solver_share / 60, polys += static_cast<double>(f.polynomials) / 60;
        }
        std::sort(ms.begin(), ms.end());
        std::printf("%4d x %4d: %.1f ms median, %.1f ms slowest; %.2f million polynomials per image, %.0f%% of the time in polypp\n",
                    w, h, ms[30], ms.back(), polys / 1e6, 100 * share);
    }
    return bad ? 1 : 0;
}
