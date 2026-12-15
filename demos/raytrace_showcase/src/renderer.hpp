// SPDX-License-Identifier: MIT
// Copyright (c) 2026 polypp contributors
#pragma once

#include "hud_font.hpp"
#include "math3d.hpp"
#include "solvers.hpp"
#include "studio_props.hpp"
#include "sys_affinity.hpp"
#include "ui_panel.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <deque>
#include <string>
#include <vector>

namespace showcase {

enum class ScenePreset {
    SPEED_GALLERY = 0,   // [1] Kinetic 3-ring Gyroscope + 16 chrome tori (D=4 speed & reflections)
    GRAZING_RIM = 1,     // [2] Ultra-thin chrome tori macro silhouette (D=4 grazing tangent precision)
    DEEP_SPACE_CAD = 2,  // [3] Telephoto torus at d=22 unshifted world coords (D=4 dynamic range)
    SEXTIC_STAR = 3,     // [4] Smooth degree-6 octahedral star sculpture (D=6 speed + silhouette)
    SEXTIC_HEART = 4,    // [5] Iconic Taubin degree-6 heart (D=6 triple-root FP32 vs FP64 precision)
    COUNT
};

enum class PaceMode {
    AUTO_80_PCT = 0, // Auto-adjust Target FPS so slower pinned core sits smoothly around ~80% CPU
    FIXED_FPS = 1,   // User-selected fixed Target FPS ([Up]/[Down] arrows: 15..120 FPS)
    UNCAPPED = 2,    // Both pinned cores run uncapped -> immediate visual fluidity race!
};

inline const char* pace_mode_name(PaceMode m) {
    switch (m) {
        case PaceMode::AUTO_80_PCT: return "AUTO-80%";
        case PaceMode::FIXED_FPS:   return "FIXED FPS";
        case PaceMode::UNCAPPED:    return "UNCAPPED";
        default: return "AUTO-80%";
    }
}

inline const char* preset_name(ScenePreset p) {
    switch (p) {
        case ScenePreset::SPEED_GALLERY:  return "1: CRYSTAL GYROSCOPE + MIXED GEOMETRY STUDIO (D=4)";
        case ScenePreset::GRAZING_RIM:    return "2: PRECISION - GRAZING RIM SILHOUETTE (D=4)";
        case ScenePreset::DEEP_SPACE_CAD: return "3: PRECISION - LARGE-WORLD CAD ZOOM D=22 (D=4)";
        case ScenePreset::SEXTIC_STAR:    return "4: HIGH-DEGREE - SEXTIC STAR SCULPTURE (D=6)";
        case ScenePreset::SEXTIC_HEART:   return "5: TRIPLE-ROOT PRECISION - TAUBIN HEART (D=6)";
        default: return "UNKNOWN";
    }
}

inline const char* preset_slug(ScenePreset p) {
    switch (p) {
        case ScenePreset::SPEED_GALLERY:  return "01_speed_gallery_d4";
        case ScenePreset::GRAZING_RIM:    return "02_precision_grazing_rim_d4";
        case ScenePreset::DEEP_SPACE_CAD: return "03_precision_deep_space_d4";
        case ScenePreset::SEXTIC_STAR:    return "04_sextic_star_d6";
        case ScenePreset::SEXTIC_HEART:   return "05_sextic_heart_d6";
        default: return "unknown";
    }
}

enum class SurfaceShape {
    TORUS = 0,
    SEXTIC_STAR = 1,
    TAUBIN_HEART = 2,
};

struct SceneObject {
    int degree = 4;
    SurfaceShape shape = SurfaceShape::TORUS;
    Vec3 center;
    Mat3 rot;       // local -> world
    double R = 1.0; // major radius (torus) or scale (sextic)
    double r = 0.25;// minor radius (torus)
    double bound_radius = 1.3;
    Vec3 albedo = {0.85, 0.72, 0.35};
    double reflectivity = 0.45;
    bool shift_origin = true;
    bool is_glass = false;
    double ior = 1.52;
};

struct Camera {
    Vec3 pos = {0, 2.2, 8.5};
    Vec3 target = {0, 0.2, 0};
    double fov_deg = 42.0;
};

struct SolverFrameMetrics {
    std::size_t rays_tested = 0;
    std::size_t hits = 0;
    double solver_wall_ms = 0.0;
    double solver_kernel_ms = 0.0;
    double total_frame_ms = 0.0;
    double prim_build_ms = 0.0;
    double sec_build_ms = 0.0;
    double shade_ms = 0.0;
    // Live async worker telemetry (used in interactive pinned-core mode)
    double actual_fps = 0.0;
    double thread_cpu_pct = 0.0;
    int pinned_core = -1;
    // Precision metrics vs FP64 oracle (populated when diff_mode is active)
    std::size_t false_miss_pixels = 0;
    std::size_t false_hit_pixels = 0;
    std::size_t high_err_pixels = 0;
    double max_depth_err = 0.0;
};

struct RenderResult {
    SolverFrameMetrics left;
    SolverFrameMetrics right;
    int degree = 4;
    std::size_t total_rays_per_solver = 0;
};

struct ShowcaseConfig {
    int width = 1280;
    int height = 720;
    ScenePreset preset = ScenePreset::SPEED_GALLERY;
    SolverKind left_solver =
#if defined(SHOWCASE_HAS_YUKSEL)
        SolverKind::YUKSEL_CPU_FP32;
#else
        SolverKind::FERRARI_CPU_FP32;
#endif
    SolverKind right_solver =
#if defined(SHOWCASE_HAS_CUDA)
        SolverKind::POLYPP_CUDA_FP32;
#else
        SolverKind::POLYPP_CPU_FP32;
#endif
    double split_frac = 0.5;
    bool split_mode = true;         // false = full-screen single solver (toggle with Tab)
    bool fullscreen_right = true;   // when split_mode == false, show right or left
    bool diff_microscope = false;   // [M] compare against FP64 oracle & highlight false misses/hits
    bool stage_heatmap = false;     // [H] visualize candidate ray density / hit complexity
    bool paused = false;
    bool enable_reflections = true;
    int optics_mode = 1;            // 0=OFF, 1=FAST (fluid 1280x720 glass+props+shadows), 2=FULL (+torus-on-torus)
    bool enable_glass = true;       // [G] toggle true Snell's-Law crystal glass refraction
    int render_scale = 0;           // [V] internal render res: 0=1280x720 (720P), 1=960x540 (540P), 2=640x360 (360P)
    int workload_mult = 1;          // [+/-] multiply reflection/polynomial workload (1..6)
    PaceMode pace_mode = PaceMode::AUTO_80_PCT;
    double target_fps = 30.0;       // Active target FPS (auto-tuned in AUTO_80_PCT, manual in FIXED_FPS)
    double manual_target_fps = 30.0;
    double cam_yaw = 0.0;
    double cam_pitch = 0.0;
    double anim_time = 0.0;
};

inline void get_render_dims(const ShowcaseConfig& cfg, int& rw, int& rh) noexcept {
    if (cfg.render_scale == 1) {
        rw = std::max(320, (cfg.width * 3) / 4);
        rh = std::max(180, (cfg.height * 3) / 4);
    } else if (cfg.render_scale == 2) {
        rw = std::max(320, cfg.width / 2);
        rh = std::max(180, cfg.height / 2);
    } else {
        rw = cfg.width;
        rh = cfg.height;
    }
}

inline const char* render_scale_label(int scale) noexcept {
    if (scale == 1) return "540P";
    if (scale == 2) return "360P";
    return "720P";
}

// Fast inline integer power helpers (eliminates millions of slow std::pow calls per frame!)
inline double fast_pow4(double x) noexcept {
    const double x2 = x * x;
    return x2 * x2;
}
inline double fast_pow64(double x) noexcept {
    double v = x * x; // 2
    v *= v;           // 4
    v *= v;           // 8
    v *= v;           // 16
    v *= v;           // 32
    v *= v;           // 64
    return v;
}

// Precomputed 4096-entry ACES filmic tonemap + sRGB gamma 2.2 LUT (0..6.0 linear HDR -> 0..255 sRGB)
struct FilmicTonemapLut {
    static constexpr int kSize = 4096;
    static constexpr double kMaxLin = 6.0;
    std::array<std::uint8_t, kSize> lut{};

    FilmicTonemapLut() {
        for (int i = 0; i < kSize; ++i) {
            const double x = (static_cast<double>(i) / static_cast<double>(kSize - 1)) * kMaxLin;
            const double v = (x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14);
            const double g = std::pow(clamp01(v), 1.0 / 2.2);
            lut[static_cast<std::size_t>(i)] = static_cast<std::uint8_t>(g * 255.0 + 0.5);
        }
    }

    inline std::uint8_t map(double x) const noexcept {
        if (x <= 0.0) return 0u;
        if (x >= kMaxLin) return lut[kSize - 1];
        const int idx = static_cast<int>(x * (static_cast<double>(kSize - 1) / kMaxLin) + 0.5);
        return lut[static_cast<std::size_t>(idx)];
    }

    inline std::uint32_t pack_hdr_bgra(const Vec3& col) const noexcept {
        return pack_bgra(map(col.x), map(col.y), map(col.z));
    }
};

inline const FilmicTonemapLut& global_tonemap_lut() {
    static const FilmicTonemapLut instance;
    return instance;
}

inline void build_scene_objects(const ShowcaseConfig& cfg, std::vector<SceneObject>& objs, Camera& cam, int& out_degree) {
    objs.clear();
    const double t = cfg.anim_time;

    if (cfg.preset == ScenePreset::SPEED_GALLERY) {
        out_degree = 4;
        cam.pos = {0.0, 2.35, 8.2};
        cam.target = {0.0, 0.35, 0.0};
        cam.fov_deg = 42.0;

        // 1) Hero centerpiece: 3-ring counter-rotating nested CRYSTAL GLASS kinetic gyroscope!
        // Snell's-law refraction + internal exit quartics + Fresnel reflections multiply polynomials per pixel.
        const double gyro_R[3] = {1.46, 1.08, 0.70};
        const double gyro_r[3] = {0.155, 0.135, 0.115};
        const Vec3 gyro_col[3] = {
            {0.98, 0.88, 0.60}, // champagne diamond crystal
            {0.50, 0.92, 1.00}, // sapphire cyan crystal
            {1.00, 0.56, 0.70}, // rose ruby crystal
        };
        for (int g = 0; g < 3; ++g) {
            SceneObject o;
            o.degree = 4;
            o.shape = SurfaceShape::TORUS;
            o.center = {0.0, 0.58, 0.15};
            o.rot = Mat3::from_euler_xyz(
                t * (0.85 + 0.35 * g) + g * 1.05,
                t * (g % 2 == 0 ? 1.05 : -1.25) + g * 0.7,
                0.45 * std::sin(t * 0.7 + g * 1.2));
            o.R = gyro_R[g];
            o.r = gyro_r[g];
            o.bound_radius = o.R + o.r + 1e-4;
            o.albedo = gyro_col[g];
            o.reflectivity = 0.80;
            o.shift_origin = true;
            o.is_glass = cfg.enable_glass;
            o.ior = 1.52;
            objs.push_back(o);
        }

        // 2) 2 large symmetric flanking crystal glass tori (5 hero D=4 polynomial tori + 8 mixed studio props!)
        for (int i = 0; i < 2; ++i) {
            const double side = (i == 0) ? -1.0 : 1.0;
            SceneObject o;
            o.degree = 4;
            o.shape = SurfaceShape::TORUS;
            o.center = {side * 2.85, 0.28 + 0.24 * std::sin(t * 1.1), 1.15};
            o.rot = Mat3::from_euler_xyz(
                0.72 + 0.40 * std::sin(t * 0.75),
                side * (t * 0.65),
                side * 0.35 * std::cos(t * 0.85));
            o.R = 0.86;
            o.r = 0.24;
            o.bound_radius = o.R + o.r + 1e-4;
            o.albedo = {0.84, 0.92, 1.00};
            o.reflectivity = 0.78;
            o.shift_origin = true;
            o.is_glass = cfg.enable_glass;
            o.ior = 1.50;
            objs.push_back(o);
        }
    } else if (cfg.preset == ScenePreset::GRAZING_RIM) {
        out_degree = 4;
        cam.pos = {0.0, 0.14, 3.35};
        cam.target = {0.0, 0.0, 0.0};
        cam.fov_deg = 28.0;

        const double radii_R[3] = {1.15, 0.82, 0.50};
        const double radii_r[3] = {0.042, 0.036, 0.030};
        const Vec3 cols[3] = {
            {0.82, 0.88, 0.96},
            {0.96, 0.72, 0.24},
            {0.22, 0.80, 0.96},
        };
        for (int i = 0; i < 3; ++i) {
            SceneObject o;
            o.degree = 4;
            o.shape = SurfaceShape::TORUS;
            o.center = {0.0, 0.0, 0.0};
            o.rot = Mat3::from_euler_xyz(
                0.18 + 0.14 * std::sin(t * 0.5 + i * 1.1),
                t * 0.35 + i * 0.8,
                0.12 * std::cos(t * 0.4 + i));
            o.R = radii_R[i];
            o.r = radii_r[i];
            o.bound_radius = o.R + o.r + 1e-4;
            o.albedo = cols[i];
            o.reflectivity = 0.70;
            o.shift_origin = true;
            objs.push_back(o);
        }
    } else if (cfg.preset == ScenePreset::DEEP_SPACE_CAD) {
        out_degree = 4;
        const double dist = 22.0;
        cam.pos = {0.0, 1.4, dist};
        cam.target = {0.0, 0.0, 0.0};
        cam.fov_deg = 8.4;

        SceneObject o1;
        o1.degree = 4;
        o1.shape = SurfaceShape::TORUS;
        o1.center = {-0.88, 0.0, 0.0};
        o1.rot = Mat3::from_euler_xyz(0.75 + 0.2 * std::sin(t * 0.6), t * 0.45, 0.25);
        o1.R = 0.78;
        o1.r = 0.22;
        o1.bound_radius = o1.R + o1.r + 1e-4;
        o1.albedo = {0.92, 0.72, 0.25};
        o1.reflectivity = 0.60;
        o1.shift_origin = false;
        objs.push_back(o1);

        SceneObject o2 = o1;
        o2.center = {0.88, 0.0, 0.0};
        o2.rot = Mat3::from_euler_xyz(0.75 + 0.2 * std::sin(t * 0.6), -t * 0.45, -0.25);
        o2.albedo = {0.22, 0.74, 0.96};
        objs.push_back(o2);
    } else if (cfg.preset == ScenePreset::SEXTIC_STAR) {
        out_degree = 6;
        cam.pos = {0.0, 1.85, 6.4};
        cam.target = {0.0, 0.0, 0.0};
        cam.fov_deg = 40.0;

        const Vec3 cols[3] = {
            {0.94, 0.70, 0.22},
            {0.20, 0.76, 0.95},
            {0.90, 0.22, 0.36},
        };
        for (int r = 0; r < 2; ++r) {
            for (int c = 0; c < 4; ++c) {
                const int sc = (c < 2) ? c : (3 - c);
                SceneObject s;
                s.degree = 6;
                s.shape = SurfaceShape::SEXTIC_STAR;
                s.center = {(static_cast<double>(c) - 1.5) * 1.95, 0.05 + 0.25 * std::sin(t + r + sc), (static_cast<double>(r) - 0.5) * 2.3};
                s.rot = Mat3::from_euler_xyz(0.45 + t * 0.5, (c < 2 ? 1.0 : -1.0) * (0.3 + t * 0.6 + sc * 0.5), 0.2);
                s.R = 1.0;
                s.r = 0.0;
                s.bound_radius = 1.12;
                s.albedo = cols[(r + sc) % 3];
                s.reflectivity = 0.62;
                s.shift_origin = true;
                objs.push_back(s);
            }
        }
    } else {
        out_degree = 6;
        cam.pos = {0.0, 0.35, 5.1};
        cam.target = {0.0, 0.05, 0.0};
        cam.fov_deg = 36.0;

        SceneObject h1;
        h1.degree = 6;
        h1.shape = SurfaceShape::TAUBIN_HEART;
        h1.center = {-1.15, 0.15, 0.0};
        h1.rot = Mat3::from_euler_xyz(-1.57079632679 + 0.12 * std::sin(t * 0.7), 0.25 + t * 0.55, 0.0);
        h1.R = 1.0;
        h1.r = 0.0;
        h1.bound_radius = 1.38;
        h1.albedo = {0.88, 0.10, 0.22};
        h1.reflectivity = 0.58;
        h1.shift_origin = true;
        objs.push_back(h1);

        SceneObject h2 = h1;
        h2.center = {1.15, 0.15, 0.0};
        h2.rot = Mat3::from_euler_xyz(-1.57079632679 + 0.12 * std::sin(t * 0.7), -0.25 - t * 0.55, 0.0);
        h2.albedo = {0.94, 0.68, 0.18};
        objs.push_back(h2);
    }

    if (std::fabs(cfg.cam_yaw) > 1e-6 || std::fabs(cfg.cam_pitch) > 1e-6) {
        const Vec3 off = cam.pos - cam.target;
        const double rad = length(off);
        const double base_yaw = std::atan2(off.x, off.z);
        const double base_pitch = std::asin(std::max(-0.99, std::min(0.99, off.y / std::max(1e-9, rad))));
        const double yaw = base_yaw + cfg.cam_yaw;
        const double pitch = std::max(-1.35, std::min(1.35, base_pitch + cfg.cam_pitch));
        cam.pos = cam.target + Vec3{
            rad * std::cos(pitch) * std::sin(yaw),
            rad * std::sin(pitch),
            rad * std::cos(pitch) * std::cos(yaw),
        };
    }
}

inline Vec3 compute_world_normal(const SceneObject& o, const Vec3& p_world) {
    if (o.shape == SurfaceShape::TORUS) {
        const float px = static_cast<float>(p_world.x - o.center.x);
        const float py = static_cast<float>(p_world.y - o.center.y);
        const float pz = static_cast<float>(p_world.z - o.center.z);
        const float lx = static_cast<float>(o.rot.m[0][0]) * px + static_cast<float>(o.rot.m[1][0]) * py + static_cast<float>(o.rot.m[2][0]) * pz;
        const float ly = static_cast<float>(o.rot.m[0][1]) * px + static_cast<float>(o.rot.m[1][1]) * py + static_cast<float>(o.rot.m[2][1]) * pz;
        const float lz = static_cast<float>(o.rot.m[0][2]) * px + static_cast<float>(o.rot.m[1][2]) * py + static_cast<float>(o.rot.m[2][2]) * pz;
        float nlx, nly, nlz;
        torus_normal_local_f32(lx, ly, lz, static_cast<float>(o.R * o.R - o.r * o.r), static_cast<float>(2.0 * o.R * o.R), nlx, nly, nlz);
        const float wx = static_cast<float>(o.rot.m[0][0]) * nlx + static_cast<float>(o.rot.m[0][1]) * nly + static_cast<float>(o.rot.m[0][2]) * nlz;
        const float wy = static_cast<float>(o.rot.m[1][0]) * nlx + static_cast<float>(o.rot.m[1][1]) * nly + static_cast<float>(o.rot.m[1][2]) * nlz;
        const float wz = static_cast<float>(o.rot.m[2][0]) * nlx + static_cast<float>(o.rot.m[2][1]) * nly + static_cast<float>(o.rot.m[2][2]) * nlz;
        return {wx, wy, wz};
    }
    const Vec3 p_loc = o.rot.mul_transpose(p_world - o.center);
    Vec3 n_loc = (o.shape == SurfaceShape::SEXTIC_STAR) ? sextic_star_normal_local(p_loc)
                                                        : taubin_heart_normal_local(p_loc);
    return normalize(o.rot.mul(n_loc));
}

// Studio procedural HDRI environment (overhead softbox + warm key + cool rim — zero std::pow!)
inline Vec3 studio_sky_color(const Vec3& rd) noexcept {
    const double t = clamp01(0.5 * (rd.y + 1.0));
    const Vec3 bot = {0.018, 0.024, 0.045};
    const Vec3 top = {0.055, 0.105, 0.210};
    Vec3 base = bot * (1.0 - t) + top * t;
    // Key studio spotlight
    const double kdot = std::max(0.0, rd.x * 0.4945 + rd.y * 0.7642 + rd.z * 0.4046);
    const double sp = fast_pow64(kdot);
    base = base + Vec3{1.4, 1.28, 1.08} * sp;
    // Overhead cool softbox strip for crisp chrome reflections
    if (rd.y > 0.72 && std::fabs(rd.x) < 0.42 && std::fabs(rd.z) < 0.55) {
        const double soft = clamp01((rd.y - 0.72) * 5.0);
        base = base + Vec3{0.55, 0.68, 0.90} * soft;
    }
    return base;
}

// Fast background + checkerboard floor color evaluation for refracted rays exiting crystal glass!
inline Vec3 evaluate_env_or_floor(const Vec3& ro, const Vec3& rd, bool has_floor) noexcept {
    const Vec3 sky = studio_sky_color(rd);
    if (has_floor && rd.y < -1e-4) {
        const double tf = (-1.35 - ro.y) / rd.y;
        if (tf > 0.0 && tf < 45.0) {
            const double px = ro.x + rd.x * tf;
            const double pz = ro.z + rd.z * tf;
            const int cx = static_cast<int>(std::floor(px * 0.85));
            const int cz = static_cast<int>(std::floor(pz * 0.85));
            const bool chk = ((cx + cz) & 1) == 0;
            const Vec3 fcol = chk ? Vec3{0.24, 0.27, 0.34} : Vec3{0.10, 0.12, 0.17};
            const double fade = std::exp(-tf * 0.055);
            return fcol * fade + sky * (1.0 - fade);
        }
    }
    return sky;
}

inline Vec3 shade_surface_with_normal(
    const SceneObject& o, const Vec3& p, const Vec3& n_in, const Vec3& view_rd,
    bool in_shadow, const Vec3& light_dir) noexcept {
    Vec3 n = (dot(n_in, view_rd) > 0.0) ? -n_in : n_in;
    const Vec3 v = -view_rd;
    const double ndl = std::max(0.0, dot(n, light_dir));
    const Vec3 h = normalize(light_dir + v);
    const double ndh = std::max(0.0, dot(n, h));
    const double spec = fast_pow64(ndh);
    const double fresnel = 0.08 + 0.92 * fast_pow4(1.0 - std::max(0.0, dot(n, v)));

    // Cool studio fill light
    const double fill = std::max(0.0, n.x * (-0.7378) + n.y * 0.4216 + n.z * (-0.5270)) * 0.28;
    const double sh = in_shadow ? 0.18 : 1.0;
    const Vec3 env = studio_sky_color(reflect(view_rd, n));
    return o.albedo * (0.14 + 0.84 * ndl * sh + fill) +
           Vec3{1.0, 0.97, 0.92} * (0.95 * spec * sh) +
           env * (o.reflectivity * fresnel);
}

inline Vec3 shade_surface_fast(
    const SceneObject& o, const Vec3& p, const Vec3& view_rd,
    bool in_shadow, const Vec3& light_dir) noexcept {
    return shade_surface_with_normal(o, p, compute_world_normal(o, p), view_rd, in_shadow, light_dir);
}

// Conservative exact 2D screen-space bounding box of a 3D sphere (center, rad) for fast primary culling.
inline void project_sphere_screen_box(
    const Vec3& center, double rad,
    const Vec3& cam_pos, const Vec3& fwd, const Vec3& right, const Vec3& up,
    double half_w, double half_h, int W, int H,
    int& x0, int& y0, int& x1, int& y1) noexcept {
    const Vec3 rel = center - cam_pos;
    const double cz = dot(rel, fwd);
    const double cx = dot(rel, right);
    const double cy = dot(rel, up);
    if (cz <= rad * 1.05) {
        x0 = 0; y0 = 0; x1 = W - 1; y1 = H - 1;
        return;
    }
    const double d2 = cx * cx + cy * cy + cz * cz;
    const double r2 = rad * rad;
    if (d2 <= r2 * 1.05) {
        x0 = 0; y0 = 0; x1 = W - 1; y1 = H - 1;
        return;
    }
    // Conservative screen-plane half-extents at depth (cz - rad)
    const double inv_near = 1.0 / (cz - rad);
    const double u_min = (cx - rad) * inv_near / half_w;
    const double u_max = (cx + rad) * inv_near / half_w;
    const double v_min = (cy - rad) * inv_near / half_h;
    const double v_max = (cy + rad) * inv_near / half_h;

    const double u_min2 = (cx - rad) / (cz * half_w);
    const double u_max2 = (cx + rad) / (cz * half_w);
    const double v_min2 = (cy - rad) / (cz * half_h);
    const double v_max2 = (cy + rad) / (cz * half_h);

    const double u0 = std::min(u_min, u_min2);
    const double u1 = std::max(u_max, u_max2);
    const double v0 = std::min(v_min, v_min2);
    const double v1 = std::max(v_max, v_max2);

    x0 = std::max(0, static_cast<int>(std::floor((u0 * 0.5 + 0.5) * W)) - 2);
    x1 = std::min(W - 1, static_cast<int>(std::ceil((u1 * 0.5 + 0.5) * W)) + 2);
    y0 = std::max(0, static_cast<int>(std::floor((0.5 - v1 * 0.5) * H)) - 2);
    y1 = std::min(H - 1, static_cast<int>(std::ceil((0.5 - v0 * 0.5) * H)) + 2);
}

inline void build_scene_props(const ShowcaseConfig& cfg, std::vector<StudioProp>& props) {
    props.clear();
    const double t = cfg.anim_time;
    if (cfg.preset == ScenePreset::SPEED_GALLERY) {
        for (int s = 0; s < 2; ++s) {
            const double side = (s == 0) ? -1.0 : 1.0;

            // Static monumental brushed-gold 4-sided pyramid resting on floor y = -1.35 (baked into cache!)
            StudioProp pyr;
            pyr.kind = PropKind::PYRAMID;
            pyr.center = {side * 1.90, -1.35, -1.85};
            pyr.rot = Mat3::from_euler_xyz(0.0, side * 0.42, 0.0);
            pyr.radius = 0.78;
            pyr.height = 1.95;
            pyr.bound_radius = 1.98;
            pyr.albedo = {0.96, 0.74, 0.22};
            pyr.reflectivity = 0.74;
            pyr.is_static = true;
            pyr.finalize_bounds();
            props.push_back(pyr);

            // Static mirror-chrome sphere resting on floor y = -1.35 (baked into cache!)
            StudioProp sph;
            sph.kind = PropKind::SPHERE;
            sph.radius = 0.78;
            sph.center = {side * 3.45, -1.35 + sph.radius, -1.25};
            sph.rot = Mat3{};
            sph.bound_radius = sph.radius + 1e-4;
            sph.albedo = (s == 0) ? Vec3{0.92, 0.24, 0.38} : Vec3{0.18, 0.78, 0.98};
            sph.reflectivity = 0.84;
            sph.is_static = true;
            sph.finalize_bounds();
            props.push_back(sph);

            // Static tall brushed-silver architectural cylinder/pillar (baked into cache!)
            StudioProp cyl;
            cyl.kind = PropKind::CYLINDER;
            cyl.radius = 0.42;
            cyl.height = 1.85;
            cyl.center = {side * 4.75, -1.35 + cyl.height, -2.55};
            cyl.rot = Mat3{};
            cyl.bound_radius = std::sqrt(cyl.radius * cyl.radius + cyl.height * cyl.height) + 1e-4;
            cyl.albedo = {0.82, 0.86, 0.92};
            cyl.reflectivity = 0.76;
            cyl.is_static = true;
            cyl.finalize_bounds();
            props.push_back(cyl);

            // Dynamic floating rotating faceted metallic cube
            StudioProp cub;
            cub.kind = PropKind::CUBE;
            cub.radius = 0.44;
            cub.center = {side * 1.65, 1.72 + 0.18 * std::sin(t * 1.2 + s * 1.5), -0.55};
            cub.rot = Mat3::from_euler_xyz(t * 0.65 + s * 0.8, side * t * 0.85, 0.4);
            cub.bound_radius = cub.radius * 1.75;
            cub.albedo = (s == 0) ? Vec3{0.94, 0.48, 0.22} : Vec3{0.28, 0.56, 0.98};
            cub.reflectivity = 0.72;
            cub.is_static = false;
            cub.finalize_bounds();
            props.push_back(cub);
        }
    } else if (cfg.preset == ScenePreset::SEXTIC_STAR || cfg.preset == ScenePreset::SEXTIC_HEART) {
        for (int s = 0; s < 2; ++s) {
            const double side = (s == 0) ? -1.0 : 1.0;
            StudioProp cyl;
            cyl.kind = PropKind::CYLINDER;
            cyl.radius = 0.36;
            cyl.height = 1.75;
            cyl.center = {side * 3.85, -1.35 + cyl.height, -2.4};
            cyl.rot = Mat3{};
            cyl.bound_radius = std::sqrt(cyl.radius * cyl.radius + cyl.height * cyl.height) + 1e-4;
            cyl.albedo = {0.78, 0.82, 0.90};
            cyl.reflectivity = 0.72;
            cyl.is_static = true;
            cyl.finalize_bounds();
            props.push_back(cyl);
        }
    }
}

inline Vec3 shade_prop_surface(
    const StudioProp& p, const Vec3& hit_pos, const Vec3& n_in, const Vec3& view_rd,
    bool in_shadow, const Vec3& light_dir) noexcept {
    Vec3 n = (dot(n_in, view_rd) > 0.0) ? -n_in : n_in;
    const Vec3 v = -view_rd;
    const double ndl = std::max(0.0, dot(n, light_dir));
    const Vec3 h = normalize(light_dir + v);
    const double spec = fast_pow64(std::max(0.0, dot(n, h)));
    const double fresnel = 0.10 + 0.90 * fast_pow4(1.0 - std::max(0.0, dot(n, v)));
    const double fill = std::max(0.0, n.x * (-0.7378) + n.y * 0.4216 + n.z * (-0.5270)) * 0.28;
    const double sh = in_shadow ? 0.22 : 1.0;
    const Vec3 env = studio_sky_color(reflect(view_rd, n));
    return p.albedo * (0.14 + 0.84 * ndl * sh + fill) +
           Vec3{1.0, 0.97, 0.92} * (0.95 * spec * sh) +
           env * (p.reflectivity * fresnel);
}

// ============================================================================
// SingleSideRenderer — self-contained, thread-local full-frame (1280x720) renderer.
// When an OffloadExecutor is provided, ALL non-solver ray-building & shading runs
// on free helper cores while ONLY ctx.solve_first_root_01(...) executes on the
// pinned solver core — making Resource Monitor CPU#2 vs CPU#4 a 100% PURE solver meter!
// ============================================================================
class SingleSideRenderer {
public:
    SolverFrameMetrics render_single_side(
        const ShowcaseConfig& cfg,
        SolverKind kind,
        ShowcaseSolverContext& ctx,
        std::vector<std::uint32_t>& out_fb,
        OffloadExecutor* offload = nullptr) {
        const auto frame_t0 = std::chrono::steady_clock::now();
        int W = cfg.width;
        int H = cfg.height;
        get_render_dims(cfg, W, H);
        const std::size_t n_pix = static_cast<std::size_t>(W) * static_cast<std::size_t>(H);
        out_fb.resize(n_pix);

        auto run_non_solver = [&](auto&& fn) {
            if (offload) offload->run_single(std::forward<decltype(fn)>(fn));
            else fn();
        };

        int D = 4;
        Camera cam;
        const bool want_soa = solver_uses_soa(kind);
        const bool want_f64 = solver_uses_f64(kind);
        const bool need_f64_oracle = cfg.diff_microscope;
        const int optics = cfg.enable_reflections ? cfg.optics_mode : 0;

        // 1) Primary ray batch + dynamic props ONLY (static props & shadows baked into cache -> 0 ms/frame!)
        const auto pb_t0 = std::chrono::steady_clock::now();
        run_non_solver([&]() {
            build_scene_objects(cfg, objs_, cam, D);
            build_scene_props(cfg, props_);
            ensure_camera_cache(W, H, cfg.preset, cam, props_);
            primary_t_.assign(n_pix, 1e30f);
            primary_obj_.assign(n_pix, -1);
            prop_hit_idx_.assign(n_pix, -1);
            prop_hit_t_ = cached_static_prop_t_;
            prop_hit_n_.resize(n_pix);
            if (cfg.stage_heatmap) primary_cands_.assign(n_pix, 0);
        });
        auto run_dynamic_props = [&]() {
            for (std::size_t pri = 0; pri < props_.size(); ++pri) {
                const auto& pr = props_[pri];
                if (pr.is_static) continue; // Already baked into cached_bg_bgra_ & cached_static_prop_t_!
                int x0 = 0, y0 = 0, x1 = W - 1, y1 = H - 1;
                project_sphere_screen_box(
                    pr.center, pr.bound_radius, cam.pos, cam_fwd_, cam_right_, cam_up_,
                    half_w_, half_h_, W, H, x0, y0, x1, y1);
                for (int y = y0; y <= y1; ++y) {
                    const std::size_t row = static_cast<std::size_t>(y) * static_cast<std::size_t>(W);
                    for (int x = x0; x <= x1; ++x) {
                        const std::size_t pi = row + static_cast<std::size_t>(x);
                        double tp = 0.0;
                        Vec3 np{};
                        if (intersect_prop_world(pr, cam.pos, primary_rd_[pi], 1e-4, static_cast<double>(prop_hit_t_[pi]), tp, np)) {
                            prop_hit_t_[pi] = static_cast<float>(tp);
                            prop_hit_idx_[pi] = static_cast<int>(pri);
                            prop_hit_n_[pi] = np;
                        }
                    }
                }
            }
        };
        if (offload) {
            offload->run_parallel(2, [&](std::size_t tid, std::size_t nt) {
                if (nt == 1) {
                    build_primary_batch_projected(W, H, D, objs_, cam, want_soa, want_f64, need_f64_oracle, primary_batch_);
                    run_dynamic_props();
                } else if (tid == 0) {
                    build_primary_batch_projected(W, H, D, objs_, cam, want_soa, want_f64, need_f64_oracle, primary_batch_);
                } else {
                    run_dynamic_props();
                }
            });
        } else {
            build_primary_batch_projected(W, H, D, objs_, cam, want_soa, want_f64, need_f64_oracle, primary_batch_);
            run_dynamic_props();
        }
        const auto pb_t1 = std::chrono::steady_clock::now();

        SolverFrameMetrics m{};
        m.prim_build_ms = std::chrono::duration<double, std::milli>(pb_t1 - pb_t0).count();

        // === PURE PINNED SOLVER EXECUTION (Primary Polynomials) ===
        const int reps = std::max(1, cfg.workload_mult);
        for (int rep = 0; rep < reps; ++rep) {
            auto pt = ctx.solve_first_root_01(
                kind, D, primary_batch_.n,
                primary_batch_.soa_f32.data(), primary_batch_.aos_f32.data(),
                primary_batch_.soa_f64.data(), primary_batch_.aos_f64.data(),
                u_out_, hit_out_);
            m.rays_tested += pt.rays;
            m.solver_wall_ms += pt.wall_ms;
            m.solver_kernel_ms += pt.kernel_ms;
        }

        const Vec3 light_dir = normalize({0.55, 0.85, 0.45});
        const auto sb_t0 = std::chrono::steady_clock::now();
        double sec_solve_ms = 0.0;
        std::size_t n_hits = 0;
        std::size_t n_glass = 0;

        // Resolve primary hits + build normals/reflections/shadows (offloaded off solver core!)
        run_non_solver([&]() {
            const bool track_cands = cfg.stage_heatmap;
            for (std::size_t i = 0; i < primary_batch_.n; ++i) {
                const std::size_t pi = primary_batch_.pix_idx[i];
                if (track_cands) ++primary_cands_[pi];
                if (hit_out_[i]) {
                    const float t_world = primary_batch_.shift_origin[i]
                                              ? (primary_batch_.t_lo[i] + static_cast<float>(u_out_[i]) * (primary_batch_.t_hi[i] - primary_batch_.t_lo[i]))
                                              : (static_cast<float>(u_out_[i]) * primary_batch_.t_hi[i]);
                    if (t_world > 1e-4f && t_world < primary_t_[pi]) {
                        primary_t_[pi] = t_world;
                        primary_obj_[pi] = primary_batch_.obj_idx[i];
                    }
                }
            }

            in_shadow_.assign(n_pix, 0u);
            refl_t_.assign(n_pix, 1e30f);
            refl_obj_.assign(n_pix, -1);
            shadow_floor_hits_.clear();
            hit_pixels_.clear();
            prop_pixels_.clear();
            for (std::size_t pi = 0; pi < n_pix; ++pi) {
                const bool poly_hit = (primary_obj_[pi] >= 0);
                const float prop_t = prop_hit_t_[pi]; // includes BOTH baked static props & dynamic cubes!
                if (poly_hit && primary_t_[pi] <= prop_t) {
                    hit_pixels_.push_back(pi);
                    prop_hit_idx_[pi] = -1;
                } else if (prop_hit_idx_[pi] >= 0) {
                    primary_obj_[pi] = -1;
                    prop_pixels_.push_back(pi);
                } else if (poly_hit) {
                    // Occluded by a closer baked static prop (already drawn in cached_bg_bgra_!)
                    primary_obj_[pi] = -1;
                }
            }
            n_hits = hit_pixels_.size();

            hit_p_.resize(n_hits);
            hit_n_.resize(n_hits);
            hit_ro_x_.resize(n_hits);
            hit_ro_y_.resize(n_hits);
            hit_ro_z_.resize(n_hits);
            refl_rd_x_.resize(n_hits);
            refl_rd_y_.resize(n_hits);
            refl_rd_z_.resize(n_hits);
        });

        // Parallelize surface normal + reflection ray generation across helper cores!
        auto build_normals_range = [&](std::size_t kb, std::size_t ke) {
            const float cpx = static_cast<float>(cam_pos_.x);
            const float cpy = static_cast<float>(cam_pos_.y);
            const float cpz = static_cast<float>(cam_pos_.z);
            for (std::size_t k = kb; k < ke; ++k) {
                const std::size_t pi = hit_pixels_[k];
                const int oi = primary_obj_[pi];
                const auto& o = objs_[static_cast<std::size_t>(oi)];
                const float tw = primary_t_[pi];
                const float rdx = primary_rd_x_[pi];
                const float rdy = primary_rd_y_[pi];
                const float rdz = primary_rd_z_[pi];
                const Vec3 p{cpx + rdx * tw, cpy + rdy * tw, cpz + rdz * tw};
                const Vec3 n = compute_world_normal(o, p);
                hit_p_[k] = p;
                hit_n_[k] = n;
                const float nx = static_cast<float>(n.x);
                const float ny = static_cast<float>(n.y);
                const float nz = static_cast<float>(n.z);
                hit_ro_x_[k] = static_cast<float>(p.x) + nx * 2e-3f;
                hit_ro_y_[k] = static_cast<float>(p.y) + ny * 2e-3f;
                hit_ro_z_[k] = static_cast<float>(p.z) + nz * 2e-3f;
                const float dn2 = 2.0f * (rdx * nx + rdy * ny + rdz * nz);
                const float rx = rdx - dn2 * nx;
                const float ry = rdy - dn2 * ny;
                const float rz = rdz - dn2 * nz;
                const float inv_l = 1.0f / std::max(1e-20f, std::sqrt(rx * rx + ry * ry + rz * rz));
                refl_rd_x_[k] = rx * inv_l;
                refl_rd_y_[k] = ry * inv_l;
                refl_rd_z_[k] = rz * inv_l;
            }
        };
        if (offload) {
            offload->run_parallel(2, [&](std::size_t tid, std::size_t nt) {
                build_normals_range((n_hits * tid) / nt, (n_hits * (tid + 1)) / nt);
            });
        } else {
            build_normals_range(0, n_hits);
        }

        run_non_solver([&]() {
            glass_k_.clear();
            hit_glass_idx_.assign(n_hits, -1);
            if (optics >= 1 && cfg.preset != ScenePreset::DEEP_SPACE_CAD) {
                for (std::size_t k = 0; k < n_hits; ++k) {
                    if (objs_[static_cast<std::size_t>(primary_obj_[hit_pixels_[k]])].is_glass) {
                        hit_glass_idx_[k] = static_cast<int>(glass_k_.size());
                        glass_k_.push_back(k);
                    }
                }
            }
            n_glass = glass_k_.size();
        });
        m.hits = n_hits + prop_pixels_.size();

        if (optics >= 1 && cfg.preset != ScenePreset::DEEP_SPACE_CAD) {
            // 2a) Floor & surface shadow batch (in FAST mode: crisp floor shadows; in FULL mode: floor + surface!)
            run_non_solver([&]() {
                build_shadow_batch_fast(
                    W, H, D, objs_, cam, light_dir,
                    want_soa, want_f64, sec_batch_, /*include_surface_shadows=*/(optics >= 2));
                // Only cast dynamic prop floor shadows per frame (static prop shadows are already baked!)
                if (!props_.empty()) {
                    const double floor_y = -1.35;
                    const double inv_ly = 1.0 / light_dir.y;
                    for (const auto& pr : props_) {
                        if (pr.is_static) continue;
                        const double dy = pr.center.y - floor_y;
                        const double s = std::max(0.0, dy) * inv_ly;
                        const Vec3 sh_center = {pr.center.x - light_dir.x * s, floor_y, pr.center.z - light_dir.z * s};
                        const double sh_rad = pr.bound_radius * inv_ly + 0.35;
                        int x0 = 0, y0 = 0, x1 = W - 1, y1 = H - 1;
                        project_sphere_screen_box(
                            sh_center, sh_rad, cam.pos, cam_fwd_, cam_right_, cam_up_,
                            half_w_, half_h_, W, H, x0, y0, x1, y1);
                        for (int y = y0; y <= y1; ++y) {
                            const std::size_t row = static_cast<std::size_t>(y) * static_cast<std::size_t>(W);
                            for (int x = x0; x <= x1; ++x) {
                                const std::size_t pi = row + static_cast<std::size_t>(x);
                                if (!has_floor_pix_[pi] || primary_obj_[pi] >= 0 || prop_hit_idx_[pi] >= 0 || in_shadow_[pi]) continue;
                                const Vec3f pf = floor_pos_full_[pi];
                                double tp = 0.0; Vec3 np{};
                                if (intersect_prop_world(pr, {pf.x, pf.y, pf.z}, light_dir, 1e-4, 40.0, tp, np)) {
                                    in_shadow_[pi] = 1u;
                                    shadow_floor_hits_.push_back(pi);
                                }
                            }
                        }
                    }
                }
            });
            if (sec_batch_.n > 0) {
                // === PURE PINNED SOLVER EXECUTION (Shadows) ===
                const auto ss0 = std::chrono::steady_clock::now();
                auto st = ctx.solve_first_root_01(
                    kind, D, sec_batch_.n,
                    sec_batch_.soa_f32.data(), sec_batch_.aos_f32.data(),
                    sec_batch_.soa_f64.data(), sec_batch_.aos_f64.data(),
                    u_out_, hit_out_);
                const auto ss1 = std::chrono::steady_clock::now();
                sec_solve_ms += std::chrono::duration<double, std::milli>(ss1 - ss0).count();
                m.rays_tested += st.rays;
                m.solver_wall_ms += st.wall_ms;
                m.solver_kernel_ms += st.kernel_ms;
                run_non_solver([&]() {
                    for (std::size_t i = 0; i < sec_batch_.n; ++i) {
                        if (hit_out_[i]) {
                            const std::size_t pi = sec_batch_.pix_idx[i];
                            if (!in_shadow_[pi]) {
                                in_shadow_[pi] = 1u;
                                if (primary_obj_[pi] < 0 && prop_hit_idx_[pi] < 0 && has_floor_pix_[pi]) {
                                    shadow_floor_hits_.push_back(pi);
                                }
                            }
                        }
                    }
                });
            }

            // 2b) Optional FULL-mode torus-to-torus reflection batch
            if (optics >= 2 && n_hits > 0) {
                run_non_solver([&]() {
                    build_ray_batch_fast(
                        D, objs_, hit_ro_x_, hit_ro_y_, hit_ro_z_,
                        refl_rd_x_, refl_rd_y_, refl_rd_z_, hit_pixels_, 1e-4f, 40.0f,
                        want_soa, want_f64, sec_batch_);
                });
                if (sec_batch_.n > 0) {
                    // === PURE PINNED SOLVER EXECUTION (Torus-on-Torus Reflections) ===
                    const auto rs0 = std::chrono::steady_clock::now();
                    auto rt = ctx.solve_first_root_01(
                        kind, D, sec_batch_.n,
                        sec_batch_.soa_f32.data(), sec_batch_.aos_f32.data(),
                        sec_batch_.soa_f64.data(), sec_batch_.aos_f64.data(),
                        u_out_, hit_out_);
                    const auto rs1 = std::chrono::steady_clock::now();
                    sec_solve_ms += std::chrono::duration<double, std::milli>(rs1 - rs0).count();
                    m.rays_tested += rt.rays;
                    m.solver_wall_ms += rt.wall_ms;
                    m.solver_kernel_ms += rt.kernel_ms;
                    run_non_solver([&]() {
                        for (std::size_t i = 0; i < sec_batch_.n; ++i) {
                            if (hit_out_[i]) {
                                const std::size_t pi = sec_batch_.pix_idx[i];
                                const float tw = sec_batch_.t_lo[i] + static_cast<float>(u_out_[i]) * (sec_batch_.t_hi[i] - sec_batch_.t_lo[i]);
                                if (tw > 1e-4f && tw < refl_t_[pi]) {
                                    refl_t_[pi] = tw;
                                    refl_obj_[pi] = sec_batch_.obj_idx[i];
                                }
                            }
                        }
                    });
                }
            }

            // 2c) True Snell's-Law Crystal Glass Refraction (Pass G1 internal exit ALWAYS runs in FAST+FULL!)
            if (n_glass > 0) {
                run_non_solver([&]() {
                    glass_in_ro_x_.resize(n_glass); glass_in_ro_y_.resize(n_glass); glass_in_ro_z_.resize(n_glass);
                    glass_in_rd_x_.resize(n_glass); glass_in_rd_y_.resize(n_glass); glass_in_rd_z_.resize(n_glass);
                    glass_out_ro_x_.resize(n_glass); glass_out_ro_y_.resize(n_glass); glass_out_ro_z_.resize(n_glass);
                    glass_out_rd_x_.resize(n_glass); glass_out_rd_y_.resize(n_glass); glass_out_rd_z_.resize(n_glass);
                    glass_thick_.assign(n_glass, 0.25f);
                    glass_pix_.resize(n_glass);
                    refr_t_.assign(n_glass, 1e30f);
                    refr_obj_.assign(n_glass, -1);
                    build_glass_internal_exit_batch(D, objs_, want_soa, want_f64, sec_batch_);
                });
                if (sec_batch_.n > 0) {
                    // === PURE PINNED SOLVER EXECUTION (Crystal Glass Internal Exit Quartics!) ===
                    const auto g1_0 = std::chrono::steady_clock::now();
                    auto g1t = ctx.solve_first_root_01(
                        kind, D, sec_batch_.n,
                        sec_batch_.soa_f32.data(), sec_batch_.aos_f32.data(),
                        sec_batch_.soa_f64.data(), sec_batch_.aos_f64.data(),
                        u_out_, hit_out_);
                    const auto g1_1 = std::chrono::steady_clock::now();
                    sec_solve_ms += std::chrono::duration<double, std::milli>(g1_1 - g1_0).count();
                    m.rays_tested += g1t.rays;
                    m.solver_wall_ms += g1t.wall_ms;
                    m.solver_kernel_ms += g1t.kernel_ms;

                    auto resolve_glass_range = [&](std::size_t ib, std::size_t ie) {
                        for (std::size_t i = ib; i < ie; ++i) {
                            const std::size_t gi = sec_batch_.pix_idx[i];
                            const int oi = sec_batch_.obj_idx[i];
                            const auto& o = objs_[static_cast<std::size_t>(oi)];
                            const float ix = glass_in_rd_x_[gi], iy = glass_in_rd_y_[gi], iz = glass_in_rd_z_[gi];
                            if (hit_out_[i]) {
                                const float te = sec_batch_.t_lo[i] + static_cast<float>(u_out_[i]) * (sec_batch_.t_hi[i] - sec_batch_.t_lo[i]);
                                glass_thick_[gi] = std::max(0.02f, te);
                                const float ex = glass_in_ro_x_[gi] + ix * te;
                                const float ey = glass_in_ro_y_[gi] + iy * te;
                                const float ez = glass_in_ro_z_[gi] + iz * te;
                                Vec3 ne = compute_world_normal(o, {ex, ey, ez});
                                float nex = static_cast<float>(ne.x), ney = static_cast<float>(ne.y), nez = static_cast<float>(ne.z);
                                if (ix * nex + iy * ney + iz * nez > 0.0f) { nex = -nex; ney = -ney; nez = -nez; }
                                float ox, oy, oz;
                                refract_f32(ix, iy, iz, nex, ney, nez, static_cast<float>(o.ior), ox, oy, oz);
                                glass_out_ro_x_[gi] = ex - nex * 3e-3f;
                                glass_out_ro_y_[gi] = ey - ney * 3e-3f;
                                glass_out_ro_z_[gi] = ez - nez * 3e-3f;
                                glass_out_rd_x_[gi] = ox;
                                glass_out_rd_y_[gi] = oy;
                                glass_out_rd_z_[gi] = oz;
                            } else {
                                glass_out_ro_x_[gi] = glass_in_ro_x_[gi];
                                glass_out_ro_y_[gi] = glass_in_ro_y_[gi];
                                glass_out_ro_z_[gi] = glass_in_ro_z_[gi];
                                glass_out_rd_x_[gi] = ix;
                                glass_out_rd_y_[gi] = iy;
                                glass_out_rd_z_[gi] = iz;
                            }
                        }
                    };
                    if (offload) {
                        offload->run_parallel(2, [&](std::size_t tid, std::size_t nt) {
                            resolve_glass_range((sec_batch_.n * tid) / nt, (sec_batch_.n * (tid + 1)) / nt);
                        });
                    } else {
                        resolve_glass_range(0, sec_batch_.n);
                    }

                    // Pass G2 (FULL optics mode): also refract secondary tori behind glass!
                    // (Note: pyramids, spheres, cubes, cylinders & checkerboard ALWAYS refract in FAST+FULL!)
                    if (optics >= 2) {
                        run_non_solver([&]() {
                            for (std::size_t gi = 0; gi < n_glass; ++gi) glass_pix_[gi] = gi;
                            build_ray_batch_fast(
                                D, objs_, glass_out_ro_x_, glass_out_ro_y_, glass_out_ro_z_,
                                glass_out_rd_x_, glass_out_rd_y_, glass_out_rd_z_, glass_pix_, 1e-4f, 40.0f,
                                want_soa, want_f64, sec_batch_);
                        });
                        if (sec_batch_.n > 0) {
                            const auto g2_0 = std::chrono::steady_clock::now();
                            auto g2t = ctx.solve_first_root_01(
                                kind, D, sec_batch_.n,
                                sec_batch_.soa_f32.data(), sec_batch_.aos_f32.data(),
                                sec_batch_.soa_f64.data(), sec_batch_.aos_f64.data(),
                                u_out_, hit_out_);
                            const auto g2_1 = std::chrono::steady_clock::now();
                            sec_solve_ms += std::chrono::duration<double, std::milli>(g2_1 - g2_0).count();
                            m.rays_tested += g2t.rays;
                            m.solver_wall_ms += g2t.wall_ms;
                            m.solver_kernel_ms += g2t.kernel_ms;
                            run_non_solver([&]() {
                                for (std::size_t i = 0; i < sec_batch_.n; ++i) {
                                    if (hit_out_[i]) {
                                        const std::size_t gi = sec_batch_.pix_idx[i];
                                        const float tw = sec_batch_.t_lo[i] + static_cast<float>(u_out_[i]) * (sec_batch_.t_hi[i] - sec_batch_.t_lo[i]);
                                        if (tw > 1e-4f && tw < refr_t_[gi]) {
                                            refr_t_[gi] = tw;
                                            refr_obj_[gi] = sec_batch_.obj_idx[i];
                                        }
                                    }
                                }
                            });
                        }
                    }
                }
            }
        }
        const auto sb_t1 = std::chrono::steady_clock::now();
        m.sec_build_ms = std::max(0.0, std::chrono::duration<double, std::milli>(sb_t1 - sb_t0).count() - sec_solve_ms);

        // 3) Parallel Offloaded LUT-Backed Shading (runs on free helper cores -> 0% CPU on solver core!)
        const auto sh_t0 = std::chrono::steady_clock::now();
        const auto& lut = global_tonemap_lut();
        const bool has_floor = (cfg.preset != ScenePreset::DEEP_SPACE_CAD);

        auto shade_range = [&](std::size_t k_beg, std::size_t k_end) {
            for (std::size_t k = k_beg; k < k_end; ++k) {
                const std::size_t pi = hit_pixels_[k];
                const int oi = primary_obj_[pi];
                const auto& o = objs_[static_cast<std::size_t>(oi)];
                Vec3 col;
                const int gi = (k < hit_glass_idx_.size()) ? hit_glass_idx_[k] : -1;
                if (gi >= 0 && optics >= 1) {
                    const Vec3 rro{hit_ro_x_[k], hit_ro_y_[k], hit_ro_z_[k]};
                    const Vec3 rrd{refl_rd_x_[k], refl_rd_y_[k], refl_rd_z_[k]};
                    Vec3 refl_col = evaluate_env_or_floor(rro, rrd, has_floor);
                    double best_rt = 1e30;
                    if (refl_obj_[pi] >= 0) {
                        best_rt = static_cast<double>(refl_t_[pi]);
                        const auto& ro_obj = objs_[static_cast<std::size_t>(refl_obj_[pi])];
                        refl_col = shade_surface_fast(ro_obj, rro + rrd * best_rt, rrd, false, light_dir);
                    }
                    if (!props_.empty()) {
                        const PropHit rph = trace_studio_props(props_, rro, rrd, 1e-4, best_rt);
                        if (rph.idx >= 0) {
                            refl_col = shade_prop_surface(props_[static_cast<std::size_t>(rph.idx)],
                                                          rro + rrd * static_cast<double>(rph.t), rph.normal, rrd, false, light_dir);
                        }
                    }

                    const Vec3 tro{glass_out_ro_x_[static_cast<std::size_t>(gi)],
                                   glass_out_ro_y_[static_cast<std::size_t>(gi)],
                                   glass_out_ro_z_[static_cast<std::size_t>(gi)]};
                    const Vec3 trd{glass_out_rd_x_[static_cast<std::size_t>(gi)],
                                   glass_out_rd_y_[static_cast<std::size_t>(gi)],
                                   glass_out_rd_z_[static_cast<std::size_t>(gi)]};
                    Vec3 trans_col = evaluate_env_or_floor(tro, trd, has_floor);
                    double best_tt = 1e30;
                    const int bg_oi = refr_obj_[static_cast<std::size_t>(gi)];
                    if (bg_oi >= 0) {
                        best_tt = static_cast<double>(refr_t_[static_cast<std::size_t>(gi)]);
                        const auto& bg_obj = objs_[static_cast<std::size_t>(bg_oi)];
                        trans_col = shade_surface_fast(bg_obj, tro + trd * best_tt, trd, false, light_dir);
                    }
                    if (!props_.empty()) {
                        const PropHit tph = trace_studio_props(props_, tro, trd, 1e-4, best_tt);
                        if (tph.idx >= 0) {
                            trans_col = shade_prop_surface(props_[static_cast<std::size_t>(tph.idx)],
                                                           tro + trd * static_cast<double>(tph.t), tph.normal, trd, false, light_dir);
                        }
                    }

                    const double thick = static_cast<double>(glass_thick_[static_cast<std::size_t>(gi)]);
                    const Vec3 tint{
                        std::exp(-(1.0 - o.albedo.x) * 2.0 * thick),
                        std::exp(-(1.0 - o.albedo.y) * 2.0 * thick),
                        std::exp(-(1.0 - o.albedo.z) * 2.0 * thick),
                    };
                    Vec3 n = hit_n_[k];
                    if (dot(n, primary_rd_[pi]) > 0.0) n = -n;
                    const double cos_t = std::max(0.0, -dot(primary_rd_[pi], n));
                    const double fresnel = 0.06 + 0.94 * fast_pow4(1.0 - cos_t);
                    const Vec3 h = normalize(light_dir - primary_rd_[pi]);
                    const double spec = fast_pow64(std::max(0.0, dot(n, h)));
                    col = (trans_col * tint) * (1.0 - fresnel) + refl_col * fresnel +
                          Vec3{1.15, 1.12, 1.08} * (1.25 * spec);
                } else {
                    col = shade_surface_with_normal(o, hit_p_[k], hit_n_[k], primary_rd_[pi], in_shadow_[pi] != 0u, light_dir);
                    const Vec3 rro{hit_ro_x_[k], hit_ro_y_[k], hit_ro_z_[k]};
                    const Vec3 rrd{refl_rd_x_[k], refl_rd_y_[k], refl_rd_z_[k]};
                    double best_rt = 1e30;
                    Vec3 rcol{};
                    bool has_r = false;
                    if (refl_obj_[pi] >= 0) {
                        best_rt = static_cast<double>(refl_t_[pi]);
                        const auto& ro_obj = objs_[static_cast<std::size_t>(refl_obj_[pi])];
                        rcol = shade_surface_fast(ro_obj, rro + rrd * best_rt, rrd, false, light_dir);
                        has_r = true;
                    }
                    if (!props_.empty() && optics >= 1) {
                        const PropHit rph = trace_studio_props(props_, rro, rrd, 1e-4, best_rt);
                        if (rph.idx >= 0) {
                            rcol = shade_prop_surface(props_[static_cast<std::size_t>(rph.idx)],
                                                      rro + rrd * static_cast<double>(rph.t), rph.normal, rrd, false, light_dir);
                            has_r = true;
                        }
                    }
                    if (has_r) {
                        col = col * (1.0 - 0.35 * o.reflectivity) + rcol * (0.58 * o.reflectivity);
                    }
                }
                out_fb[pi] = lut.pack_hdr_bgra(col);
            }
        };

        auto shade_props_range = [&](std::size_t p_beg, std::size_t p_end) {
            for (std::size_t idx = p_beg; idx < p_end; ++idx) {
                const std::size_t pi = prop_pixels_[idx];
                const auto& pr = props_[static_cast<std::size_t>(prop_hit_idx_[pi])];
                const Vec3 hp = cam_pos_ + primary_rd_[pi] * static_cast<double>(prop_hit_t_[pi]);
                Vec3 n = prop_hit_n_[pi];
                if (dot(n, primary_rd_[pi]) > 0.0) n = -n;
                const bool sh = (optics >= 1) && trace_studio_props_any(props_, hp + n * 2e-3, light_dir, 1e-4, 40.0);
                Vec3 col = shade_prop_surface(pr, hp, n, primary_rd_[pi], sh, light_dir);
                if (optics >= 1 && pr.reflectivity > 0.2) {
                    const Vec3 rrd = normalize(reflect(primary_rd_[pi], n));
                    const Vec3 rro = hp + n * 2e-3;
                    const PropHit rph = trace_studio_props(props_, rro, rrd, 1e-4, 40.0);
                    if (rph.idx >= 0) {
                        const Vec3 rcol = shade_prop_surface(
                            props_[static_cast<std::size_t>(rph.idx)],
                            rro + rrd * static_cast<double>(rph.t), rph.normal, rrd, false, light_dir);
                        col = col * (1.0 - 0.30 * pr.reflectivity) + rcol * (0.50 * pr.reflectivity);
                    } else if (has_floor && rrd.y < -1e-4) {
                        const Vec3 fcol = evaluate_env_or_floor(rro, rrd, true);
                        col = col * (1.0 - 0.20 * pr.reflectivity) + fcol * (0.35 * pr.reflectivity);
                    }
                }
                out_fb[pi] = lut.pack_hdr_bgra(col);
            }
        };

        if (cfg.stage_heatmap) {
            run_non_solver([&]() {
                const std::uint32_t c_miss0 = lut.pack_hdr_bgra({0.03, 0.05, 0.10});
                const std::uint32_t c_s1    = lut.pack_hdr_bgra({0.08, 0.30, 0.72});
                const std::uint32_t c_hit1  = lut.pack_hdr_bgra({0.10, 0.80, 0.65});
                const std::uint32_t c_multi = lut.pack_hdr_bgra({0.98, 0.72, 0.12});
                for (std::size_t pi = 0; pi < n_pix; ++pi) {
                    const std::uint16_t cc = primary_cands_[pi];
                    if (cc == 0) out_fb[pi] = c_miss0;
                    else if (primary_obj_[pi] < 0) out_fb[pi] = c_s1;
                    else if (cc == 1) out_fb[pi] = c_hit1;
                    else out_fb[pi] = c_multi;
                }
            });
        } else {
            run_non_solver([&]() {
                std::memcpy(out_fb.data(), cached_bg_bgra_.data(), n_pix * sizeof(std::uint32_t));
                for (std::size_t pi : shadow_floor_hits_) {
                    out_fb[pi] = cached_bg_shadow_full_[pi];
                }
            });
            if (offload) {
                offload->run_parallel(2, [&](std::size_t tid, std::size_t nt) {
                    const std::size_t hb = (n_hits * tid) / nt;
                    const std::size_t he = (n_hits * (tid + 1)) / nt;
                    shade_range(hb, he);
                    const std::size_t pb = (prop_pixels_.size() * tid) / nt;
                    const std::size_t pe = (prop_pixels_.size() * (tid + 1)) / nt;
                    shade_props_range(pb, pe);
                });
            } else {
                shade_range(0, n_hits);
                shade_props_range(0, prop_pixels_.size());
            }
        }
        const auto sh_t1 = std::chrono::steady_clock::now();
        m.shade_ms = std::chrono::duration<double, std::milli>(sh_t1 - sh_t0).count();

        // 4) Optional Live FP64 Oracle Diff Microscope
        if (cfg.diff_microscope) {
            ctx.solve_first_root_01(
                SolverKind::POLYPP_CPU_FP64, D, primary_batch_.n,
                nullptr, nullptr, primary_batch_.soa_f64.data(), nullptr,
                oracle_u_, oracle_hit_);

            oracle_t_.assign(n_pix, 1e30);
            oracle_obj_.assign(n_pix, -1);
            for (std::size_t i = 0; i < primary_batch_.n; ++i) {
                if (oracle_hit_[i]) {
                    const std::size_t pi = primary_batch_.pix_idx[i];
                    const double tw = primary_batch_.shift_origin[i]
                                          ? (static_cast<double>(primary_batch_.t_lo[i]) + oracle_u_[i] * static_cast<double>(primary_batch_.t_hi[i] - primary_batch_.t_lo[i]))
                                          : (oracle_u_[i] * static_cast<double>(primary_batch_.t_hi[i]));
                    if (tw > 1e-4 && tw < oracle_t_[pi]) {
                        oracle_t_[pi] = tw;
                        oracle_obj_[pi] = primary_batch_.obj_idx[i];
                    }
                }
            }

            std::size_t fmiss = 0, fhit = 0, herr = 0;
            double max_e = 0.0;
            for (std::size_t pi = 0; pi < n_pix; ++pi) {
                const bool o_hit = (oracle_obj_[pi] >= 0);
                const bool s_hit = (primary_obj_[pi] >= 0);
                std::uint32_t p = out_fb[pi];
                std::uint8_t r = static_cast<std::uint8_t>(((p >> 16) & 0xFFu) * 6 / 10);
                std::uint8_t g = static_cast<std::uint8_t>(((p >> 8) & 0xFFu) * 6 / 10);
                std::uint8_t b = static_cast<std::uint8_t>((p & 0xFFu) * 6 / 10);
                if (o_hit && !s_hit) {
                    ++fmiss;
                    out_fb[pi] = pack_bgra(255, 28, 48);
                } else if (!o_hit && s_hit) {
                    ++fhit;
                    out_fb[pi] = pack_bgra(255, 30, 235);
                } else if (o_hit && s_hit) {
                    const double rel = std::fabs(static_cast<double>(primary_t_[pi]) - oracle_t_[pi]) / std::max(1.0, oracle_t_[pi]);
                    if (rel > max_e) max_e = rel;
                    if (rel > 5e-4) {
                        ++herr;
                        out_fb[pi] = pack_bgra(255, 210, 25);
                    } else {
                        out_fb[pi] = pack_bgra(r, g, b);
                    }
                } else {
                    out_fb[pi] = pack_bgra(r, g, b);
                }
            }
            m.false_miss_pixels = fmiss;
            m.false_hit_pixels = fhit;
            m.high_err_pixels = herr;
            m.max_depth_err = max_e;
        }

        const auto frame_t1 = std::chrono::steady_clock::now();
        m.total_frame_ms = std::chrono::duration<double, std::milli>(frame_t1 - frame_t0).count();
        return m;
    }

private:
    struct PolyBatchSingle {
        std::size_t n = 0;
        std::vector<std::size_t> pix_idx;
        std::vector<int> obj_idx;
        std::vector<float> t_lo;
        std::vector<float> t_hi;
        std::vector<std::uint8_t> shift_origin;
        std::vector<float> col_f32[7];  // direct native FP32 SoA columns (zero double->float pass!)
        std::vector<double> col_f64[7]; // direct native FP64 SoA columns
        std::vector<float> soa_f32;
        std::vector<float> aos_f32;
        std::vector<double> soa_f64;
        std::vector<double> aos_f64;

        void clear_all(int D) {
            n = 0;
            pix_idx.clear();
            obj_idx.clear();
            t_lo.clear();
            t_hi.clear();
            shift_origin.clear();
            for (int k = 0; k <= D; ++k) {
                col_f32[k].clear();
                col_f64[k].clear();
            }
            aos_f32.clear();
            aos_f64.clear();
        }

        void finalize_soa(int D, bool need_soa_f32, bool need_soa_f64, bool built_col_f32) {
            n = pix_idx.size();
            if (n == 0) return;
            if (need_soa_f64) {
                soa_f64.resize(static_cast<std::size_t>(D + 1) * n);
                for (int k = 0; k <= D; ++k) {
                    std::memcpy(soa_f64.data() + static_cast<std::size_t>(k) * n,
                                col_f64[k].data(), n * sizeof(double));
                }
            }
            if (need_soa_f32) {
                soa_f32.resize(static_cast<std::size_t>(D + 1) * n);
                if (built_col_f32) {
                    for (int k = 0; k <= D; ++k) {
                        std::memcpy(soa_f32.data() + static_cast<std::size_t>(k) * n,
                                    col_f32[k].data(), n * sizeof(float));
                    }
                } else {
                    for (int k = 0; k <= D; ++k) {
                        float* dst = soa_f32.data() + static_cast<std::size_t>(k) * n;
                        const double* src = col_f64[k].data();
                        for (std::size_t i = 0; i < n; ++i) dst[i] = static_cast<float>(src[i]);
                    }
                }
            }
        }
    };

    struct Vec3f { float x, y, z; };

    // Cached camera rays + static background buffers (contiguous SoA float arrays for AVX2 culling!)
    int cached_W_ = 0, cached_H_ = 0;
    ScenePreset cached_preset_ = ScenePreset::COUNT;
    Vec3 cam_pos_{}, cam_target_{}, cam_fwd_{}, cam_right_{}, cam_up_{};
    double cam_fov_ = 0.0, half_w_ = 0.0, half_h_ = 0.0;
    std::vector<Vec3> primary_rd_;
    std::vector<float> primary_rd_x_, primary_rd_y_, primary_rd_z_;
    std::vector<std::uint32_t> cached_bg_bgra_;
    std::vector<std::uint32_t> cached_bg_shadow_full_;
    std::vector<float> cached_static_prop_t_;
    std::vector<std::uint8_t> has_floor_pix_;
    std::vector<Vec3f> floor_pos_full_;

    // Reusable per-frame scratch buffers (zero heap churn after frame 1!)
    std::vector<SceneObject> objs_;
    std::vector<StudioProp> props_;
    std::vector<int> prop_hit_idx_;
    std::vector<float> prop_hit_t_;
    std::vector<Vec3> prop_hit_n_;
    std::vector<std::size_t> prop_pixels_;
    PolyBatchSingle primary_batch_;
    PolyBatchSingle sec_batch_;
    std::vector<double> u_out_, oracle_u_;
    std::vector<std::uint8_t> hit_out_, oracle_hit_;
    std::vector<float> primary_t_, refl_t_;
    std::vector<double> oracle_t_;
    std::vector<int> primary_obj_, refl_obj_, oracle_obj_;
    std::vector<std::uint16_t> primary_cands_;
    std::vector<std::uint8_t> in_shadow_;
    std::vector<std::size_t> hit_pixels_, shadow_floor_hits_;
    std::vector<Vec3> hit_p_, hit_n_;
    std::vector<float> hit_ro_x_, hit_ro_y_, hit_ro_z_;
    std::vector<float> refl_rd_x_, refl_rd_y_, refl_rd_z_;
    std::vector<std::uint32_t> cand_idx_;
    // Crystal Glass Snell's-Law Refraction scratch buffers
    std::vector<std::size_t> glass_k_, glass_pix_;
    std::vector<int> hit_glass_idx_, refr_obj_;
    std::vector<float> glass_in_ro_x_, glass_in_ro_y_, glass_in_ro_z_;
    std::vector<float> glass_in_rd_x_, glass_in_rd_y_, glass_in_rd_z_;
    std::vector<float> glass_out_ro_x_, glass_out_ro_y_, glass_out_ro_z_;
    std::vector<float> glass_out_rd_x_, glass_out_rd_y_, glass_out_rd_z_;
    std::vector<float> glass_thick_, refr_t_;

    void ensure_camera_cache(int W, int H, ScenePreset preset, const Camera& cam, const std::vector<StudioProp>& props) {
        const bool same = (W == cached_W_ && H == cached_H_ && preset == cached_preset_ &&
                           std::fabs(cam.pos.x - cam_pos_.x) < 1e-9 &&
                           std::fabs(cam.pos.y - cam_pos_.y) < 1e-9 &&
                           std::fabs(cam.pos.z - cam_pos_.z) < 1e-9 &&
                           std::fabs(cam.target.x - cam_target_.x) < 1e-9 &&
                           std::fabs(cam.target.y - cam_target_.y) < 1e-9 &&
                           std::fabs(cam.target.z - cam_target_.z) < 1e-9 &&
                           std::fabs(cam.fov_deg - cam_fov_) < 1e-9);
        if (same) return;

        cached_W_ = W;
        cached_H_ = H;
        cached_preset_ = preset;
        cam_pos_ = cam.pos;
        cam_target_ = cam.target;
        cam_fov_ = cam.fov_deg;

        cam_fwd_ = normalize(cam.target - cam.pos);
        cam_right_ = normalize(cross(cam_fwd_, Vec3{0.0, 1.0, 0.0}));
        cam_up_ = cross(cam_right_, cam_fwd_);
        const double aspect = static_cast<double>(W) / static_cast<double>(H);
        half_h_ = std::tan(cam.fov_deg * 0.5 * 3.14159265358979323846 / 180.0);
        half_w_ = half_h_ * aspect;

        const std::size_t n_pix = static_cast<std::size_t>(W) * static_cast<std::size_t>(H);
        primary_rd_.resize(n_pix);
        primary_rd_x_.resize(n_pix);
        primary_rd_y_.resize(n_pix);
        primary_rd_z_.resize(n_pix);
        cached_bg_bgra_.resize(n_pix);
        cached_bg_shadow_full_.assign(n_pix, 0u);
        cached_static_prop_t_.assign(n_pix, 1e30f);
        has_floor_pix_.assign(n_pix, 0u);
        floor_pos_full_.assign(n_pix, Vec3f{0.0f, 0.0f, 0.0f});

        const auto& lut = global_tonemap_lut();
        const double floor_y = -1.35;
        const bool has_floor = (preset != ScenePreset::DEEP_SPACE_CAD);
        const Vec3 light_dir = normalize({0.55, 0.85, 0.45});

        for (int y = 0; y < H; ++y) {
            const double v = 1.0 - 2.0 * (static_cast<double>(y) + 0.5) / static_cast<double>(H);
            const std::size_t row = static_cast<std::size_t>(y) * static_cast<std::size_t>(W);
            for (int x = 0; x < W; ++x) {
                const double u = 2.0 * (static_cast<double>(x) + 0.5) / static_cast<double>(W) - 1.0;
                const std::size_t pi = row + static_cast<std::size_t>(x);
                const Vec3 rd = normalize(cam_fwd_ + cam_right_ * (u * half_w_) + cam_up_ * (v * half_h_));
                primary_rd_[pi] = rd;
                primary_rd_x_[pi] = static_cast<float>(rd.x);
                primary_rd_y_[pi] = static_cast<float>(rd.y);
                primary_rd_z_[pi] = static_cast<float>(rd.z);

                const Vec3 sky = studio_sky_color(rd);
                if (has_floor && rd.y < -1e-4) {
                    const double tf = (floor_y - cam.pos.y) / rd.y;
                    if (tf > 0.0 && tf < 45.0) {
                        const Vec3 pf = cam.pos + rd * tf;
                        const int cx = static_cast<int>(std::floor(pf.x * 0.85));
                        const int cz = static_cast<int>(std::floor(pf.z * 0.85));
                        const bool chk = ((cx + cz) & 1) == 0;
                        const Vec3 fcol = chk ? Vec3{0.20, 0.22, 0.27} : Vec3{0.10, 0.11, 0.15};
                        const double fade = std::exp(-tf * 0.055);
                        cached_bg_bgra_[pi] = lut.pack_hdr_bgra(fcol * fade + sky * (1.0 - fade));
                        if (tf < 40.0) {
                            has_floor_pix_[pi] = 1u;
                            floor_pos_full_[pi] = {static_cast<float>(pf.x), static_cast<float>(floor_y + 2e-3), static_cast<float>(pf.z)};
                            cached_bg_shadow_full_[pi] = lut.pack_hdr_bgra((fcol * 0.30) * fade + sky * (1.0 - fade));
                        }
                        continue;
                    }
                }
                cached_bg_bgra_[pi] = lut.pack_hdr_bgra(sky);
            }
        }

        // Bake ALL static studio props (gold pyramids, chrome spheres, silver pillars) + their floor shadows ONCE!
        if (!props.empty()) {
            std::vector<StudioProp> static_props;
            for (const auto& p : props) {
                if (p.is_static) static_props.push_back(p);
            }
            if (!static_props.empty()) {
                // 1) Bake static prop floor shadows directly into cached_bg_bgra_
                const double inv_ly = 1.0 / light_dir.y;
                for (const auto& pr : static_props) {
                    const double dy = pr.center.y - floor_y;
                    const double s = std::max(0.0, dy) * inv_ly;
                    const Vec3 sh_center = {pr.center.x - light_dir.x * s, floor_y, pr.center.z - light_dir.z * s};
                    const double sh_rad = pr.bound_radius * inv_ly + 0.35;
                    int x0 = 0, y0 = 0, x1 = W - 1, y1 = H - 1;
                    project_sphere_screen_box(
                        sh_center, sh_rad, cam.pos, cam_fwd_, cam_right_, cam_up_,
                        half_w_, half_h_, W, H, x0, y0, x1, y1);
                    for (int y = y0; y <= y1; ++y) {
                        const std::size_t row = static_cast<std::size_t>(y) * static_cast<std::size_t>(W);
                        for (int x = x0; x <= x1; ++x) {
                            const std::size_t pi = row + static_cast<std::size_t>(x);
                            if (!has_floor_pix_[pi]) continue;
                            const Vec3f pf = floor_pos_full_[pi];
                            double tp = 0.0; Vec3 np{};
                            if (intersect_prop_world(pr, {pf.x, pf.y, pf.z}, light_dir, 1e-4, 40.0, tp, np)) {
                                cached_bg_bgra_[pi] = cached_bg_shadow_full_[pi];
                                has_floor_pix_[pi] = 0u; // Already shadowed!
                            }
                        }
                    }
                }
                // 2) Bake static prop shaded pixels + depth into cached_bg_bgra_ & cached_static_prop_t_
                std::vector<int> s_idx(n_pix, -1);
                std::vector<Vec3> s_n(n_pix);
                for (std::size_t pri = 0; pri < static_props.size(); ++pri) {
                    const auto& pr = static_props[pri];
                    int x0 = 0, y0 = 0, x1 = W - 1, y1 = H - 1;
                    project_sphere_screen_box(
                        {pr.bcx, pr.bcy, pr.bcz}, std::sqrt(static_cast<double>(pr.brad2)),
                        cam.pos, cam_fwd_, cam_right_, cam_up_, half_w_, half_h_, W, H, x0, y0, x1, y1);
                    for (int y = y0; y <= y1; ++y) {
                        const std::size_t row = static_cast<std::size_t>(y) * static_cast<std::size_t>(W);
                        for (int x = x0; x <= x1; ++x) {
                            const std::size_t pi = row + static_cast<std::size_t>(x);
                            double tp = 0.0; Vec3 np{};
                            if (intersect_prop_world(pr, cam.pos, primary_rd_[pi], 1e-4, static_cast<double>(cached_static_prop_t_[pi]), tp, np)) {
                                cached_static_prop_t_[pi] = static_cast<float>(tp);
                                s_idx[pi] = static_cast<int>(pri);
                                s_n[pi] = np;
                            }
                        }
                    }
                }
                for (std::size_t pi = 0; pi < n_pix; ++pi) {
                    if (s_idx[pi] < 0) continue;
                    has_floor_pix_[pi] = 0u; // Occluded by static prop!
                    const auto& pr = static_props[static_cast<std::size_t>(s_idx[pi])];
                    const Vec3 hp = cam.pos + primary_rd_[pi] * static_cast<double>(cached_static_prop_t_[pi]);
                    Vec3 n = s_n[pi];
                    if (dot(n, primary_rd_[pi]) > 0.0) n = -n;
                    const bool sh = trace_studio_props_any(static_props, hp + n * 2e-3, light_dir, 1e-4, 40.0);
                    Vec3 col = shade_prop_surface(pr, hp, n, primary_rd_[pi], sh, light_dir);
                    if (pr.reflectivity > 0.2) {
                        const Vec3 rrd = normalize(reflect(primary_rd_[pi], n));
                        const Vec3 rro = hp + n * 2e-3;
                        const PropHit rph = trace_studio_props(static_props, rro, rrd, 1e-4, 40.0);
                        if (rph.idx >= 0) {
                            const Vec3 rcol = shade_prop_surface(
                                static_props[static_cast<std::size_t>(rph.idx)],
                                rro + rrd * static_cast<double>(rph.t), rph.normal, rrd, false, light_dir);
                            col = col * (1.0 - 0.30 * pr.reflectivity) + rcol * (0.50 * pr.reflectivity);
                        } else if (has_floor && rrd.y < -1e-4) {
                            const Vec3 fcol = evaluate_env_or_floor(rro, rrd, true);
                            col = col * (1.0 - 0.20 * pr.reflectivity) + fcol * (0.35 * pr.reflectivity);
                        }
                    }
                    cached_bg_bgra_[pi] = lut.pack_hdr_bgra(col);
                }
            }
        }
    }

    void build_primary_batch_projected(
        int W, int H, int D, const std::vector<SceneObject>& objs, const Camera& cam,
        bool want_soa, bool want_f64, bool need_f64_oracle, PolyBatchSingle& out) {
        out.clear_all(D);
        const bool fast_f32_torus = (!want_f64 && !need_f64_oracle && D == 4 &&
                                     !objs.empty() && objs[0].shape == SurfaceShape::TORUS && objs[0].shift_origin);
        const bool store_col_f32 = fast_f32_torus && want_soa;
        const bool store_col_f64 = (!fast_f32_torus) && (want_soa || need_f64_oracle);
        const bool store_aos_f32 = (!want_soa && !want_f64);
        const bool store_aos_f64 = (!want_soa && want_f64);

        if (fast_f32_torus) {
            const float* rdx_arr = primary_rd_x_.data();
            const float* rdy_arr = primary_rd_y_.data();
            const float* rdz_arr = primary_rd_z_.data();
            float c32[5];

            for (std::size_t oi = 0; oi < objs.size(); ++oi) {
                const auto& o = objs[oi];
                int x0 = 0, y0 = 0, x1 = W - 1, y1 = H - 1;
                project_sphere_screen_box(
                    o.center, o.bound_radius, cam.pos, cam_fwd_, cam_right_, cam_up_,
                    half_w_, half_h_, W, H, x0, y0, x1, y1);
                if (x0 > x1 || y0 > y1) continue;

                const float ocx = static_cast<float>(cam.pos.x - o.center.x);
                const float ocy = static_cast<float>(cam.pos.y - o.center.y);
                const float ocz = static_cast<float>(cam.pos.z - o.center.z);
                const float oc_len2 = ocx * ocx + ocy * ocy + ocz * ocz - static_cast<float>(o.bound_radius * o.bound_radius);

                // Stage 1: tight contiguous float sphere cull (zero sqrt, zero push_back on 10 arrays!)
                cand_idx_.clear();
                for (int y = y0; y <= y1; ++y) {
                    const std::size_t row = static_cast<std::size_t>(y) * static_cast<std::size_t>(W);
                    for (int x = x0; x <= x1; ++x) {
                        const std::size_t pi = row + static_cast<std::size_t>(x);
                        const float b = ocx * rdx_arr[pi] + ocy * rdy_arr[pi] + ocz * rdz_arr[pi];
                        if ((b <= 0.0f || oc_len2 <= 0.0f) && (b * b >= oc_len2)) {
                            cand_idx_.push_back(static_cast<std::uint32_t>(pi));
                        }
                    }
                }
                const std::size_t m = cand_idx_.size();
                if (m == 0) continue;

                // Stage 2: single reserve + raw-pointer sequential emit!
                const std::size_t base = out.pix_idx.size();
                const std::size_t new_sz = base + m;
                out.pix_idx.resize(new_sz);
                out.obj_idx.resize(new_sz);
                out.t_lo.resize(new_sz);
                out.t_hi.resize(new_sz);
                out.shift_origin.resize(new_sz);
                if (store_col_f32) {
                    for (int k = 0; k < 5; ++k) out.col_f32[k].resize(new_sz);
                } else {
                    out.aos_f32.resize(new_sz * 5);
                }

                const Vec3 o_loc_d = o.rot.mul_transpose(cam.pos - o.center);
                const float ox = static_cast<float>(o_loc_d.x);
                const float oy = static_cast<float>(o_loc_d.y);
                const float oz = static_cast<float>(o_loc_d.z);
                const float m00 = static_cast<float>(o.rot.m[0][0]), m10 = static_cast<float>(o.rot.m[1][0]), m20 = static_cast<float>(o.rot.m[2][0]);
                const float m01 = static_cast<float>(o.rot.m[0][1]), m11 = static_cast<float>(o.rot.m[1][1]), m21 = static_cast<float>(o.rot.m[2][1]);
                const float m02 = static_cast<float>(o.rot.m[0][2]), m12 = static_cast<float>(o.rot.m[1][2]), m22 = static_cast<float>(o.rot.m[2][2]);
                const float R2_minus_r2 = static_cast<float>(o.R * o.R - o.r * o.r);
                const float k4R2 = static_cast<float>(4.0 * o.R * o.R);

                std::size_t dst_i = base;
                std::size_t* p_pix = out.pix_idx.data();
                int* p_obj = out.obj_idx.data();
                float* p_lo = out.t_lo.data();
                float* p_hi = out.t_hi.data();
                std::uint8_t* p_sh = out.shift_origin.data();
                float* c0_p = store_col_f32 ? out.col_f32[0].data() : nullptr;
                float* c1_p = store_col_f32 ? out.col_f32[1].data() : nullptr;
                float* c2_p = store_col_f32 ? out.col_f32[2].data() : nullptr;
                float* c3_p = store_col_f32 ? out.col_f32[3].data() : nullptr;
                float* c4_p = store_col_f32 ? out.col_f32[4].data() : nullptr;
                float* aos_p = store_col_f32 ? nullptr : out.aos_f32.data();

                for (std::size_t ci = 0; ci < m; ++ci) {
                    const std::size_t pi = cand_idx_[ci];
                    const float rdx = rdx_arr[pi], rdy = rdy_arr[pi], rdz = rdz_arr[pi];
                    const float b = ocx * rdx + ocy * rdy + ocz * rdz;
                    const float sd = std::sqrt(std::max(0.0f, b * b - oc_len2));
                    const float t0 = -b - sd;
                    const float t1 = -b + sd;
                    if (t1 < 1e-4f || t0 > 1e5f) continue;
                    const float lo = (t0 > 1e-4f) ? t0 : 1e-4f;
                    const float hi = (t1 < 1e5f) ? t1 : 1e5f;
                    if (hi <= lo) continue;

                    const float dx = m00 * rdx + m10 * rdy + m20 * rdz;
                    const float dy = m01 * rdx + m11 * rdy + m21 * rdz;
                    const float dz = m02 * rdx + m12 * rdy + m22 * rdz;
                    build_torus_quartic_unit_f32(ox, oy, oz, dx, dy, dz, R2_minus_r2, k4R2, lo, hi, c32);

                    p_pix[dst_i] = pi;
                    p_obj[dst_i] = static_cast<int>(oi);
                    p_lo[dst_i] = lo;
                    p_hi[dst_i] = hi;
                    p_sh[dst_i] = 1u;
                    if (store_col_f32) {
                        c0_p[dst_i] = c32[0];
                        c1_p[dst_i] = c32[1];
                        c2_p[dst_i] = c32[2];
                        c3_p[dst_i] = c32[3];
                        c4_p[dst_i] = c32[4];
                    } else {
                        float* dst5 = aos_p + dst_i * 5;
                        dst5[0] = c32[0]; dst5[1] = c32[1]; dst5[2] = c32[2]; dst5[3] = c32[3]; dst5[4] = c32[4];
                    }
                    ++dst_i;
                }
                out.pix_idx.resize(dst_i);
                out.obj_idx.resize(dst_i);
                out.t_lo.resize(dst_i);
                out.t_hi.resize(dst_i);
                out.shift_origin.resize(dst_i);
                if (store_col_f32) {
                    for (int k = 0; k < 5; ++k) out.col_f32[k].resize(dst_i);
                } else {
                    out.aos_f32.resize(dst_i * 5);
                }
            }
            out.n = out.pix_idx.size();
            out.finalize_soa(D, store_col_f32, false, true);
            return;
        }

        double coeffs[7];
        for (std::size_t oi = 0; oi < objs.size(); ++oi) {
            const auto& o = objs[oi];
            int x0 = 0, y0 = 0, x1 = W - 1, y1 = H - 1;
            project_sphere_screen_box(
                o.center, o.bound_radius, cam.pos, cam_fwd_, cam_right_, cam_up_,
                half_w_, half_h_, W, H, x0, y0, x1, y1);
            if (x0 > x1 || y0 > y1) continue;

            const Vec3 o_loc = o.rot.mul_transpose(cam.pos - o.center);
            const Vec3 oc = cam.pos - o.center;
            const double oc_len2 = dot(oc, oc) - o.bound_radius * o.bound_radius;

            for (int y = y0; y <= y1; ++y) {
                const std::size_t row = static_cast<std::size_t>(y) * static_cast<std::size_t>(W);
                for (int x = x0; x <= x1; ++x) {
                    const std::size_t pi = row + static_cast<std::size_t>(x);
                    const Vec3& rd = primary_rd_[pi];
                    const double b = dot(oc, rd);
                    if (b > 0.0 && oc_len2 > 0.0) continue;
                    const double disc = b * b - oc_len2;
                    if (disc < 0.0) continue;
                    const double sd = std::sqrt(disc);
                    const double t0 = -b - sd;
                    const double t1 = -b + sd;
                    if (t1 < 1e-4 || t0 > 1e5) continue;
                    const double lo = (t0 > 1e-4) ? t0 : 1e-4;
                    const double hi = (t1 < 1e5) ? t1 : 1e5;
                    if (hi <= lo) continue;

                    const Vec3 d_loc = o.rot.mul_transpose(rd);
                    if (o.shape == SurfaceShape::TORUS) {
                        build_torus_quartic_unit(o_loc, d_loc, o.R, o.r, lo, hi, o.shift_origin, coeffs);
                    } else if (o.shape == SurfaceShape::SEXTIC_STAR) {
                        build_sextic_star_unit(o_loc, d_loc, lo, hi, coeffs);
                    } else {
                        build_taubin_heart_sextic_unit(o_loc, d_loc, lo, hi, coeffs);
                    }

                    out.pix_idx.push_back(pi);
                    out.obj_idx.push_back(static_cast<int>(oi));
                    out.t_lo.push_back(static_cast<float>(lo));
                    out.t_hi.push_back(static_cast<float>(hi));
                    out.shift_origin.push_back(o.shift_origin ? 1u : 0u);
                    if (store_col_f64) {
                        for (int k = 0; k <= D; ++k) out.col_f64[k].push_back(coeffs[k]);
                    }
                    if (store_aos_f32) {
                        for (int k = 0; k <= D; ++k) out.aos_f32.push_back(static_cast<float>(coeffs[k]));
                    } else if (store_aos_f64) {
                        for (int k = 0; k <= D; ++k) out.aos_f64.push_back(coeffs[k]);
                    }
                }
            }
        }
        out.n = out.pix_idx.size();
        out.finalize_soa(D, want_soa && !want_f64, (want_soa && want_f64) || need_f64_oracle, false);
    }

    // Ultra-fast per-object shadow batch builder (2-stage SoA float cull + single-reserve raw-pointer emit!):
    void build_shadow_batch_fast(
        int W, int H, int D, const std::vector<SceneObject>& objs, const Camera& cam,
        const Vec3& light_dir, bool want_soa, bool want_f64, PolyBatchSingle& out,
        bool include_surface_shadows = true) {
        out.clear_all(D);
        const bool fast_f32_torus = (!want_f64 && D == 4 && !objs.empty() && objs[0].shape == SurfaceShape::TORUS);
        const bool store_col_f32 = fast_f32_torus && want_soa;
        const bool store_col_f64 = (!fast_f32_torus) && want_soa;
        const bool store_aos_f32 = (!want_soa && !want_f64);
        const bool store_aos_f64 = (!want_soa && want_f64);

        const float lx = static_cast<float>(light_dir.x);
        const float ly = static_cast<float>(light_dir.y);
        const float lz = static_cast<float>(light_dir.z);
        const double floor_y = -1.35;
        const double inv_ly = 1.0 / light_dir.y;

        const std::size_t n_hits = hit_pixels_.size();
        const float* ro_x = hit_ro_x_.data();
        const float* ro_y = hit_ro_y_.data();
        const float* ro_z = hit_ro_z_.data();

        float c32[5];
        double coeffs[7];

        for (std::size_t oi = 0; oi < objs.size(); ++oi) {
            const auto& o = objs[oi];
            const Vec3 d_loc_d = o.rot.mul_transpose(light_dir);
            const float dlx = static_cast<float>(d_loc_d.x);
            const float dly = static_cast<float>(d_loc_d.y);
            const float dlz = static_cast<float>(d_loc_d.z);
            const float cx = static_cast<float>(o.center.x);
            const float cy = static_cast<float>(o.center.y);
            const float cz = static_cast<float>(o.center.z);
            const float rad = static_cast<float>(o.bound_radius);
            const float rad2 = rad * rad;
            const float m00 = static_cast<float>(o.rot.m[0][0]), m10 = static_cast<float>(o.rot.m[1][0]), m20 = static_cast<float>(o.rot.m[2][0]);
            const float m01 = static_cast<float>(o.rot.m[0][1]), m11 = static_cast<float>(o.rot.m[1][1]), m21 = static_cast<float>(o.rot.m[2][1]);
            const float m02 = static_cast<float>(o.rot.m[0][2]), m12 = static_cast<float>(o.rot.m[1][2]), m22 = static_cast<float>(o.rot.m[2][2]);
            const float R2_minus_r2 = static_cast<float>(o.R * o.R - o.r * o.r);
            const float k4R2 = static_cast<float>(4.0 * o.R * o.R);

            // 1) Floor shadow pixels inside THIS object's 2D screen-projected shadow disk (2-stage cull + raw-pointer emit!)
            const double dy = o.center.y - floor_y;
            if (dy + o.bound_radius > 0.0) {
                const double s = dy * inv_ly;
                const Vec3 sh_center = {o.center.x - light_dir.x * s, floor_y, o.center.z - light_dir.z * s};
                const double sh_rad = o.bound_radius * inv_ly + 0.15;
                int x0 = 0, y0 = 0, x1 = W - 1, y1 = H - 1;
                project_sphere_screen_box(
                    sh_center, sh_rad, cam.pos, cam_fwd_, cam_right_, cam_up_,
                    half_w_, half_h_, W, H, x0, y0, x1, y1);
                cand_idx_.clear();
                for (int y = y0; y <= y1; ++y) {
                    const std::size_t row = static_cast<std::size_t>(y) * static_cast<std::size_t>(W);
                    for (int x = x0; x <= x1; ++x) {
                        const std::size_t pi = row + static_cast<std::size_t>(x);
                        if (!has_floor_pix_[pi] || primary_obj_[pi] >= 0) continue;
                        const Vec3f pf = floor_pos_full_[pi];
                        const float rcx = pf.x - cx, rcy = pf.y - cy, rcz = pf.z - cz;
                        const float b = rcx * lx + rcy * ly + rcz * lz;
                        const float c = rcx * rcx + rcy * rcy + rcz * rcz - rad2;
                        if ((b <= 0.0f || c <= 0.0f) && (b * b >= c)) {
                            cand_idx_.push_back(static_cast<std::uint32_t>(pi));
                        }
                    }
                }
                const std::size_t m_fl = cand_idx_.size();
                if (m_fl > 0 && fast_f32_torus) {
                    const std::size_t base = out.pix_idx.size();
                    const std::size_t new_sz = base + m_fl;
                    out.pix_idx.resize(new_sz); out.obj_idx.resize(new_sz);
                    out.t_lo.resize(new_sz); out.t_hi.resize(new_sz); out.shift_origin.resize(new_sz);
                    if (store_col_f32) { for (int k = 0; k < 5; ++k) out.col_f32[k].resize(new_sz); }
                    else { out.aos_f32.resize(new_sz * 5); }

                    std::size_t dst_i = base;
                    std::size_t* p_pix = out.pix_idx.data();
                    int* p_obj = out.obj_idx.data();
                    float* p_lo = out.t_lo.data(); float* p_hi = out.t_hi.data();
                    std::uint8_t* p_sh = out.shift_origin.data();
                    float* c0_p = store_col_f32 ? out.col_f32[0].data() : nullptr;
                    float* c1_p = store_col_f32 ? out.col_f32[1].data() : nullptr;
                    float* c2_p = store_col_f32 ? out.col_f32[2].data() : nullptr;
                    float* c3_p = store_col_f32 ? out.col_f32[3].data() : nullptr;
                    float* c4_p = store_col_f32 ? out.col_f32[4].data() : nullptr;
                    float* aos_p = store_col_f32 ? nullptr : out.aos_f32.data();

                    for (std::size_t ci = 0; ci < m_fl; ++ci) {
                        const std::size_t pi = cand_idx_[ci];
                        const Vec3f pf = floor_pos_full_[pi];
                        const float rcx = pf.x - cx, rcy = pf.y - cy, rcz = pf.z - cz;
                        const float b = rcx * lx + rcy * ly + rcz * lz;
                        const float c = rcx * rcx + rcy * rcy + rcz * rcz - rad2;
                        const float sd = std::sqrt(std::max(0.0f, b * b - c));
                        const float t0 = -b - sd, t1 = -b + sd;
                        if (t1 < 1e-4f || t0 > 40.0f) continue;
                        const float lo = (t0 > 1e-4f) ? t0 : 1e-4f;
                        const float hi = (t1 < 40.0f) ? t1 : 40.0f;
                        if (hi <= lo) continue;
                        const float ox = m00 * rcx + m10 * rcy + m20 * rcz;
                        const float oy = m01 * rcx + m11 * rcy + m21 * rcz;
                        const float oz = m02 * rcx + m12 * rcy + m22 * rcz;
                        build_torus_quartic_unit_f32(ox, oy, oz, dlx, dly, dlz, R2_minus_r2, k4R2, lo, hi, c32);
                        p_pix[dst_i] = pi; p_obj[dst_i] = static_cast<int>(oi);
                        p_lo[dst_i] = lo; p_hi[dst_i] = hi; p_sh[dst_i] = 1u;
                        if (store_col_f32) {
                            c0_p[dst_i] = c32[0]; c1_p[dst_i] = c32[1]; c2_p[dst_i] = c32[2];
                            c3_p[dst_i] = c32[3]; c4_p[dst_i] = c32[4];
                        } else {
                            float* d5 = aos_p + dst_i * 5;
                            d5[0] = c32[0]; d5[1] = c32[1]; d5[2] = c32[2]; d5[3] = c32[3]; d5[4] = c32[4];
                        }
                        ++dst_i;
                    }
                    out.pix_idx.resize(dst_i); out.obj_idx.resize(dst_i);
                    out.t_lo.resize(dst_i); out.t_hi.resize(dst_i); out.shift_origin.resize(dst_i);
                    if (store_col_f32) { for (int k = 0; k < 5; ++k) out.col_f32[k].resize(dst_i); }
                    else { out.aos_f32.resize(dst_i * 5); }
                } else if (m_fl > 0) {
                    for (std::uint32_t pi : cand_idx_) {
                        const Vec3f pf = floor_pos_full_[pi];
                        float lo = 0.0f, hi = 0.0f;
                        if (!intersect_bounding_sphere_f32(pf.x, pf.y, pf.z, lx, ly, lz, cx, cy, cz, rad2, 1e-4f, 40.0f, lo, hi)) continue;
                        const Vec3 o_loc = o.rot.mul_transpose(Vec3{pf.x, pf.y, pf.z} - o.center);
                        if (o.shape == SurfaceShape::TORUS) build_torus_quartic_unit(o_loc, d_loc_d, o.R, o.r, lo, hi, true, coeffs);
                        else if (o.shape == SurfaceShape::SEXTIC_STAR) build_sextic_star_unit(o_loc, d_loc_d, lo, hi, coeffs);
                        else build_taubin_heart_sextic_unit(o_loc, d_loc_d, lo, hi, coeffs);
                        out.pix_idx.push_back(pi); out.obj_idx.push_back(static_cast<int>(oi));
                        out.t_lo.push_back(lo); out.t_hi.push_back(hi); out.shift_origin.push_back(1u);
                        if (store_col_f64) { for (int k = 0; k <= D; ++k) out.col_f64[k].push_back(coeffs[k]); }
                        if (store_aos_f32) { for (int k = 0; k <= D; ++k) out.aos_f32.push_back(static_cast<float>(coeffs[k])); }
                        else if (store_aos_f64) { for (int k = 0; k <= D; ++k) out.aos_f64.push_back(coeffs[k]); }
                    }
                }
            }

            // 2) Surface-to-surface shadows (FULL optics mode only!)
            if (!include_surface_shadows) continue;
            cand_idx_.clear();
            const float y_max = cy + rad;
            for (std::size_t k = 0; k < n_hits; ++k) {
                const float ry = ro_y[k];
                if (ry > y_max) continue;
                const float rcx = ro_x[k] - cx;
                const float rcy = ry - cy;
                const float rcz = ro_z[k] - cz;
                const float b = rcx * lx + rcy * ly + rcz * lz;
                const float c = rcx * rcx + rcy * rcy + rcz * rcz - rad2;
                if ((b <= 0.0f || c <= 0.0f) && (b * b >= c)) {
                    cand_idx_.push_back(static_cast<std::uint32_t>(k));
                }
            }
            const std::size_t m_sf = cand_idx_.size();
            if (m_sf > 0 && fast_f32_torus) {
                const std::size_t base = out.pix_idx.size();
                const std::size_t new_sz = base + m_sf;
                out.pix_idx.resize(new_sz); out.obj_idx.resize(new_sz);
                out.t_lo.resize(new_sz); out.t_hi.resize(new_sz); out.shift_origin.resize(new_sz);
                if (store_col_f32) { for (int k = 0; k < 5; ++k) out.col_f32[k].resize(new_sz); }
                else { out.aos_f32.resize(new_sz * 5); }

                std::size_t dst_i = base;
                std::size_t* p_pix = out.pix_idx.data();
                int* p_obj = out.obj_idx.data();
                float* p_lo = out.t_lo.data(); float* p_hi = out.t_hi.data();
                std::uint8_t* p_sh = out.shift_origin.data();
                float* c0_p = store_col_f32 ? out.col_f32[0].data() : nullptr;
                float* c1_p = store_col_f32 ? out.col_f32[1].data() : nullptr;
                float* c2_p = store_col_f32 ? out.col_f32[2].data() : nullptr;
                float* c3_p = store_col_f32 ? out.col_f32[3].data() : nullptr;
                float* c4_p = store_col_f32 ? out.col_f32[4].data() : nullptr;
                float* aos_p = store_col_f32 ? nullptr : out.aos_f32.data();

                for (std::size_t ci = 0; ci < m_sf; ++ci) {
                    const std::size_t k = cand_idx_[ci];
                    const float rcx = ro_x[k] - cx, rcy = ro_y[k] - cy, rcz = ro_z[k] - cz;
                    const float b = rcx * lx + rcy * ly + rcz * lz;
                    const float c = rcx * rcx + rcy * rcy + rcz * rcz - rad2;
                    const float sd = std::sqrt(std::max(0.0f, b * b - c));
                    const float t0 = -b - sd, t1 = -b + sd;
                    if (t1 < 1e-4f || t0 > 40.0f) continue;
                    const float lo = (t0 > 1e-4f) ? t0 : 1e-4f;
                    const float hi = (t1 < 40.0f) ? t1 : 40.0f;
                    if (hi <= lo) continue;
                    const float ox = m00 * rcx + m10 * rcy + m20 * rcz;
                    const float oy = m01 * rcx + m11 * rcy + m21 * rcz;
                    const float oz = m02 * rcx + m12 * rcy + m22 * rcz;
                    build_torus_quartic_unit_f32(ox, oy, oz, dlx, dly, dlz, R2_minus_r2, k4R2, lo, hi, c32);
                    p_pix[dst_i] = hit_pixels_[k]; p_obj[dst_i] = static_cast<int>(oi);
                    p_lo[dst_i] = lo; p_hi[dst_i] = hi; p_sh[dst_i] = 1u;
                    if (store_col_f32) {
                        c0_p[dst_i] = c32[0]; c1_p[dst_i] = c32[1]; c2_p[dst_i] = c32[2];
                        c3_p[dst_i] = c32[3]; c4_p[dst_i] = c32[4];
                    } else {
                        float* d5 = aos_p + dst_i * 5;
                        d5[0] = c32[0]; d5[1] = c32[1]; d5[2] = c32[2]; d5[3] = c32[3]; d5[4] = c32[4];
                    }
                    ++dst_i;
                }
                out.pix_idx.resize(dst_i); out.obj_idx.resize(dst_i);
                out.t_lo.resize(dst_i); out.t_hi.resize(dst_i); out.shift_origin.resize(dst_i);
                if (store_col_f32) { for (int k = 0; k < 5; ++k) out.col_f32[k].resize(dst_i); }
                else { out.aos_f32.resize(dst_i * 5); }
            } else if (m_sf > 0) {
                for (std::uint32_t k : cand_idx_) {
                    float lo = 0.0f, hi = 0.0f;
                    if (!intersect_bounding_sphere_f32(ro_x[k], ro_y[k], ro_z[k], lx, ly, lz, cx, cy, cz, rad2, 1e-4f, 40.0f, lo, hi)) continue;
                    const Vec3 o_loc = o.rot.mul_transpose(Vec3{ro_x[k], ro_y[k], ro_z[k]} - o.center);
                    if (o.shape == SurfaceShape::TORUS) build_torus_quartic_unit(o_loc, d_loc_d, o.R, o.r, lo, hi, true, coeffs);
                    else if (o.shape == SurfaceShape::SEXTIC_STAR) build_sextic_star_unit(o_loc, d_loc_d, lo, hi, coeffs);
                    else build_taubin_heart_sextic_unit(o_loc, d_loc_d, lo, hi, coeffs);
                    out.pix_idx.push_back(hit_pixels_[k]); out.obj_idx.push_back(static_cast<int>(oi));
                    out.t_lo.push_back(lo); out.t_hi.push_back(hi); out.shift_origin.push_back(1u);
                    if (store_col_f64) { for (int j = 0; j <= D; ++j) out.col_f64[j].push_back(coeffs[j]); }
                    if (store_aos_f32) { for (int j = 0; j <= D; ++j) out.aos_f32.push_back(static_cast<float>(coeffs[j])); }
                    else if (store_aos_f64) { for (int j = 0; j <= D; ++j) out.aos_f64.push_back(coeffs[j]); }
                }
            }
        }
        out.n = out.pix_idx.size();
        out.finalize_soa(D, want_soa && !want_f64, want_soa && want_f64, store_col_f32);
    }

    // Ultra-fast 2-stage SoA float AVX2 ray batch builder (raw-pointer emit; shared by reflections + glass transmission!)
    void build_ray_batch_fast(
        int D, const std::vector<SceneObject>& objs,
        const std::vector<float>& ro_xv, const std::vector<float>& ro_yv, const std::vector<float>& ro_zv,
        const std::vector<float>& rd_xv, const std::vector<float>& rd_yv, const std::vector<float>& rd_zv,
        const std::vector<std::size_t>& pix_map,
        float t_min, float t_max,
        bool want_soa, bool want_f64, PolyBatchSingle& out) {
        out.clear_all(D);
        const bool fast_f32_torus = (!want_f64 && D == 4 && !objs.empty() && objs[0].shape == SurfaceShape::TORUS);
        const bool store_col_f32 = fast_f32_torus && want_soa;
        const bool store_col_f64 = (!fast_f32_torus) && want_soa;
        const bool store_aos_f32 = (!want_soa && !want_f64);
        const bool store_aos_f64 = (!want_soa && want_f64);

        const std::size_t n_rays = pix_map.size();
        const float* ro_x = ro_xv.data();
        const float* ro_y = ro_yv.data();
        const float* ro_z = ro_zv.data();
        const float* rd_x = rd_xv.data();
        const float* rd_y = rd_yv.data();
        const float* rd_z = rd_zv.data();

        float c32[5];
        double coeffs[7];
        for (std::size_t oi = 0; oi < objs.size(); ++oi) {
            const auto& o = objs[oi];
            const float cx = static_cast<float>(o.center.x);
            const float cy = static_cast<float>(o.center.y);
            const float cz = static_cast<float>(o.center.z);
            const float rad2 = static_cast<float>(o.bound_radius * o.bound_radius);

            // Stage 1: pure contiguous float SoA sphere cull (zero sqrt!)
            cand_idx_.clear();
            for (std::size_t r = 0; r < n_rays; ++r) {
                const float rx = ro_x[r] - cx;
                const float ry = ro_y[r] - cy;
                const float rz = ro_z[r] - cz;
                const float b = rx * rd_x[r] + ry * rd_y[r] + rz * rd_z[r];
                const float c = rx * rx + ry * ry + rz * rz - rad2;
                if ((b <= 0.0f || c <= 0.0f) && (b * b >= c)) {
                    cand_idx_.push_back(static_cast<std::uint32_t>(r));
                }
            }
            const std::size_t m = cand_idx_.size();
            if (m == 0) continue;

            const float m00 = static_cast<float>(o.rot.m[0][0]), m10 = static_cast<float>(o.rot.m[1][0]), m20 = static_cast<float>(o.rot.m[2][0]);
            const float m01 = static_cast<float>(o.rot.m[0][1]), m11 = static_cast<float>(o.rot.m[1][1]), m21 = static_cast<float>(o.rot.m[2][1]);
            const float m02 = static_cast<float>(o.rot.m[0][2]), m12 = static_cast<float>(o.rot.m[1][2]), m22 = static_cast<float>(o.rot.m[2][2]);
            const float R2_minus_r2 = static_cast<float>(o.R * o.R - o.r * o.r);
            const float k4R2 = static_cast<float>(4.0 * o.R * o.R);

            // Stage 2: single-reserve raw-pointer sequential emit!
            if (fast_f32_torus) {
                const std::size_t base = out.pix_idx.size();
                const std::size_t new_sz = base + m;
                out.pix_idx.resize(new_sz); out.obj_idx.resize(new_sz);
                out.t_lo.resize(new_sz); out.t_hi.resize(new_sz); out.shift_origin.resize(new_sz);
                if (store_col_f32) { for (int k = 0; k < 5; ++k) out.col_f32[k].resize(new_sz); }
                else { out.aos_f32.resize(new_sz * 5); }

                std::size_t dst_i = base;
                std::size_t* p_pix = out.pix_idx.data();
                int* p_obj = out.obj_idx.data();
                float* p_lo = out.t_lo.data(); float* p_hi = out.t_hi.data();
                std::uint8_t* p_sh = out.shift_origin.data();
                float* c0_p = store_col_f32 ? out.col_f32[0].data() : nullptr;
                float* c1_p = store_col_f32 ? out.col_f32[1].data() : nullptr;
                float* c2_p = store_col_f32 ? out.col_f32[2].data() : nullptr;
                float* c3_p = store_col_f32 ? out.col_f32[3].data() : nullptr;
                float* c4_p = store_col_f32 ? out.col_f32[4].data() : nullptr;
                float* aos_p = store_col_f32 ? nullptr : out.aos_f32.data();

                for (std::size_t ci = 0; ci < m; ++ci) {
                    const std::size_t r = cand_idx_[ci];
                    const float rx = ro_x[r] - cx, ry = ro_y[r] - cy, rz = ro_z[r] - cz;
                    const float rdx = rd_x[r], rdy = rd_y[r], rdz = rd_z[r];
                    const float b = rx * rdx + ry * rdy + rz * rdz;
                    const float c = rx * rx + ry * ry + rz * rz - rad2;
                    const float sd = std::sqrt(std::max(0.0f, b * b - c));
                    const float t0 = -b - sd, t1 = -b + sd;
                    if (t1 < t_min || t0 > t_max) continue;
                    const float lo = (t0 > t_min) ? t0 : t_min;
                    const float hi = (t1 < t_max) ? t1 : t_max;
                    if (hi <= lo) continue;

                    const float ox = m00 * rx + m10 * ry + m20 * rz;
                    const float oy = m01 * rx + m11 * ry + m21 * rz;
                    const float oz = m02 * rx + m12 * ry + m22 * rz;
                    const float dx = m00 * rdx + m10 * rdy + m20 * rdz;
                    const float dy = m01 * rdx + m11 * rdy + m21 * rdz;
                    const float dz = m02 * rdx + m12 * rdy + m22 * rdz;
                    build_torus_quartic_unit_f32(ox, oy, oz, dx, dy, dz, R2_minus_r2, k4R2, lo, hi, c32);

                    p_pix[dst_i] = pix_map[r]; p_obj[dst_i] = static_cast<int>(oi);
                    p_lo[dst_i] = lo; p_hi[dst_i] = hi; p_sh[dst_i] = 1u;
                    if (store_col_f32) {
                        c0_p[dst_i] = c32[0]; c1_p[dst_i] = c32[1]; c2_p[dst_i] = c32[2];
                        c3_p[dst_i] = c32[3]; c4_p[dst_i] = c32[4];
                    } else {
                        float* d5 = aos_p + dst_i * 5;
                        d5[0] = c32[0]; d5[1] = c32[1]; d5[2] = c32[2]; d5[3] = c32[3]; d5[4] = c32[4];
                    }
                    ++dst_i;
                }
                out.pix_idx.resize(dst_i); out.obj_idx.resize(dst_i);
                out.t_lo.resize(dst_i); out.t_hi.resize(dst_i); out.shift_origin.resize(dst_i);
                if (store_col_f32) { for (int k = 0; k < 5; ++k) out.col_f32[k].resize(dst_i); }
                else { out.aos_f32.resize(dst_i * 5); }
            } else {
                for (std::size_t ci = 0; ci < m; ++ci) {
                    const std::size_t r = cand_idx_[ci];
                    const float rx = ro_x[r] - cx, ry = ro_y[r] - cy, rz = ro_z[r] - cz;
                    const float rdx = rd_x[r], rdy = rd_y[r], rdz = rd_z[r];
                    const float b = rx * rdx + ry * rdy + rz * rdz;
                    const float c = rx * rx + ry * ry + rz * rz - rad2;
                    const float sd = std::sqrt(std::max(0.0f, b * b - c));
                    const float t0 = -b - sd, t1 = -b + sd;
                    if (t1 < t_min || t0 > t_max) continue;
                    const float lo = (t0 > t_min) ? t0 : t_min;
                    const float hi = (t1 < t_max) ? t1 : t_max;
                    if (hi <= lo) continue;

                    const Vec3 o_loc = o.rot.mul_transpose(Vec3{rx, ry, rz});
                    const Vec3 d_loc = o.rot.mul_transpose(Vec3{rdx, rdy, rdz});
                    if (o.shape == SurfaceShape::TORUS) build_torus_quartic_unit(o_loc, d_loc, o.R, o.r, lo, hi, true, coeffs);
                    else if (o.shape == SurfaceShape::SEXTIC_STAR) build_sextic_star_unit(o_loc, d_loc, lo, hi, coeffs);
                    else build_taubin_heart_sextic_unit(o_loc, d_loc, lo, hi, coeffs);
                    out.pix_idx.push_back(pix_map[r]); out.obj_idx.push_back(static_cast<int>(oi));
                    out.t_lo.push_back(lo); out.t_hi.push_back(hi); out.shift_origin.push_back(1u);
                    if (store_col_f64) { for (int k = 0; k <= D; ++k) out.col_f64[k].push_back(coeffs[k]); }
                    if (store_aos_f32) { for (int k = 0; k <= D; ++k) out.aos_f32.push_back(static_cast<float>(coeffs[k])); }
                    else if (store_aos_f64) { for (int k = 0; k <= D; ++k) out.aos_f64.push_back(coeffs[k]); }
                }
            }
        }
        out.n = out.pix_idx.size();
        out.finalize_soa(D, want_soa && !want_f64, want_soa && want_f64, store_col_f32);
    }

    // Pass G1: Direct O(N_glass) internal-exit quartic builder (ZERO 15-object search -> <0.8ms build, 100% pure polynomial solve!)
    void build_glass_internal_exit_batch(
        int D, const std::vector<SceneObject>& objs,
        bool want_soa, bool want_f64, PolyBatchSingle& out) {
        out.clear_all(D);
        const std::size_t n_glass = glass_k_.size();
        if (n_glass == 0) return;

        const bool fast_f32_torus = (!want_f64 && D == 4);
        const bool store_col_f32 = fast_f32_torus && want_soa;
        const bool store_col_f64 = (!fast_f32_torus) && want_soa;
        const bool store_aos_f32 = (!want_soa && !want_f64);
        const bool store_aos_f64 = (!want_soa && want_f64);

        out.pix_idx.resize(n_glass);
        out.obj_idx.resize(n_glass);
        out.t_lo.resize(n_glass);
        out.t_hi.resize(n_glass);
        out.shift_origin.resize(n_glass);
        if (store_col_f32) { for (int k = 0; k < 5; ++k) out.col_f32[k].resize(n_glass); }
        else if (fast_f32_torus) { out.aos_f32.resize(n_glass * 5); }

        std::size_t dst_i = 0;
        float c32[5];
        double coeffs[7];

        for (std::size_t gi = 0; gi < n_glass; ++gi) {
            const std::size_t k = glass_k_[gi];
            const std::size_t pi = hit_pixels_[k];
            const int oi = primary_obj_[pi];
            const auto& o = objs[static_cast<std::size_t>(oi)];

            const float rdx = primary_rd_x_[pi], rdy = primary_rd_y_[pi], rdz = primary_rd_z_[pi];
            float nx = static_cast<float>(hit_n_[k].x);
            float ny = static_cast<float>(hit_n_[k].y);
            float nz = static_cast<float>(hit_n_[k].z);
            if (rdx * nx + rdy * ny + rdz * nz > 0.0f) { nx = -nx; ny = -ny; nz = -nz; }

            float ix, iy, iz;
            refract_f32(rdx, rdy, rdz, nx, ny, nz, static_cast<float>(1.0 / o.ior), ix, iy, iz);
            const float pinx = static_cast<float>(hit_p_[k].x) - nx * 3.5e-3f;
            const float piny = static_cast<float>(hit_p_[k].y) - ny * 3.5e-3f;
            const float pinz = static_cast<float>(hit_p_[k].z) - nz * 3.5e-3f;
            glass_in_ro_x_[gi] = pinx; glass_in_ro_y_[gi] = piny; glass_in_ro_z_[gi] = pinz;
            glass_in_rd_x_[gi] = ix;   glass_in_rd_y_[gi] = iy;   glass_in_rd_z_[gi] = iz;

            const float lo = 2e-3f;
            const float hi = static_cast<float>(2.0 * (o.R + o.r));
            const float rcx = pinx - static_cast<float>(o.center.x);
            const float rcy = piny - static_cast<float>(o.center.y);
            const float rcz = pinz - static_cast<float>(o.center.z);

            if (fast_f32_torus) {
                const float m00 = static_cast<float>(o.rot.m[0][0]), m10 = static_cast<float>(o.rot.m[1][0]), m20 = static_cast<float>(o.rot.m[2][0]);
                const float m01 = static_cast<float>(o.rot.m[0][1]), m11 = static_cast<float>(o.rot.m[1][1]), m21 = static_cast<float>(o.rot.m[2][1]);
                const float m02 = static_cast<float>(o.rot.m[0][2]), m12 = static_cast<float>(o.rot.m[1][2]), m22 = static_cast<float>(o.rot.m[2][2]);
                const float ox = m00 * rcx + m10 * rcy + m20 * rcz;
                const float oy = m01 * rcx + m11 * rcy + m21 * rcz;
                const float oz = m02 * rcx + m12 * rcy + m22 * rcz;
                const float dx = m00 * ix + m10 * iy + m20 * iz;
                const float dy = m01 * ix + m11 * iy + m21 * iz;
                const float dz = m02 * ix + m12 * iy + m22 * iz;
                build_torus_quartic_unit_f32(
                    ox, oy, oz, dx, dy, dz,
                    static_cast<float>(o.R * o.R - o.r * o.r),
                    static_cast<float>(4.0 * o.R * o.R),
                    lo, hi, c32);
                out.pix_idx[dst_i] = gi;
                out.obj_idx[dst_i] = oi;
                out.t_lo[dst_i] = lo;
                out.t_hi[dst_i] = hi;
                out.shift_origin[dst_i] = 1u;
                if (store_col_f32) {
                    out.col_f32[0][dst_i] = c32[0]; out.col_f32[1][dst_i] = c32[1];
                    out.col_f32[2][dst_i] = c32[2]; out.col_f32[3][dst_i] = c32[3];
                    out.col_f32[4][dst_i] = c32[4];
                } else {
                    float* d5 = out.aos_f32.data() + dst_i * 5;
                    d5[0] = c32[0]; d5[1] = c32[1]; d5[2] = c32[2]; d5[3] = c32[3]; d5[4] = c32[4];
                }
                ++dst_i;
            } else {
                const Vec3 o_loc = o.rot.mul_transpose(Vec3{rcx, rcy, rcz});
                const Vec3 d_loc = o.rot.mul_transpose(Vec3{ix, iy, iz});
                build_torus_quartic_unit(o_loc, d_loc, o.R, o.r, lo, hi, true, coeffs);
                out.pix_idx[dst_i] = gi;
                out.obj_idx[dst_i] = oi;
                out.t_lo[dst_i] = lo;
                out.t_hi[dst_i] = hi;
                out.shift_origin[dst_i] = 1u;
                if (store_col_f64) { for (int j = 0; j <= D; ++j) out.col_f64[j].push_back(coeffs[j]); }
                if (store_aos_f32) { for (int j = 0; j <= D; ++j) out.aos_f32.push_back(static_cast<float>(coeffs[j])); }
                else if (store_aos_f64) { for (int j = 0; j <= D; ++j) out.aos_f64.push_back(coeffs[j]); }
                ++dst_i;
            }
        }
        out.n = dst_i;
        out.finalize_soa(D, want_soa && !want_f64, want_soa && want_f64, store_col_f32);
    }
};

// ============================================================================
// Shared HUD Renderer (supports both headless sync mode and async pinned-core mode!)
// ============================================================================
inline void draw_cpu_bar(
    std::uint32_t* fb, int W, int H, int x, int y, int bw, int bh, double pct) {
    fill_rect_alpha(fb, W, H, x, y, bw, bh, 26, 32, 46, 230);
    draw_rect_border(fb, W, H, x, y, bw, bh, 80, 96, 125, 200);
    const double clamped = std::max(0.0, std::min(100.0, pct));
    const int fill_w = static_cast<int>((clamped / 100.0) * static_cast<double>(bw - 2) + 0.5);
    std::uint8_t cr = 65, cg = 235, cb = 145;
    if (clamped >= 90.0) { cr = 250; cg = 72; cb = 68; }
    else if (clamped >= 65.0) { cr = 250; cg = 195; cb = 55; }
    if (fill_w > 0) {
        fill_rect_alpha(fb, W, H, x + 1, y + 1, fill_w, bh - 2, cr, cg, cb, 235);
    }
}

inline void draw_showcase_hud(
    const ShowcaseConfig& cfg,
    const SolverFrameMetrics& left,
    const SolverFrameMetrics& right,
    bool async_pinned_mode,
    const std::deque<double>& left_hist,
    const std::deque<double>& right_hist,
    std::uint32_t* fb, int W, int H,
    const UiInteractionState* ui_state = nullptr) {
    char buf[256];

    // Top Title Bar
    fill_rect_alpha(fb, W, H, 0, 0, W, 34, 10, 14, 22, 220);
    std::snprintf(buf, sizeof(buf), "POLYPP RAY-TRACING SHOWCASE | %s", preset_name(cfg.preset));
    draw_text(fb, W, H, 12, 10, 2, buf, 235, 244, 255);

    if (async_pinned_mode && W >= 1100) {
        if (cfg.pace_mode == PaceMode::UNCAPPED) {
            std::snprintf(buf, sizeof(buf), "PACE: UNCAPPED RACE");
        } else {
            std::snprintf(buf, sizeof(buf), "PACE: %s (%4.1f FPS)", pace_mode_name(cfg.pace_mode), cfg.target_fps);
        }
        const int tw = static_cast<int>(std::strlen(buf)) * 6;
        draw_text(fb, W, H, W - tw - 14, 13, 1, buf, 110, 240, 190);
    }

    // Left & Right Solver Cards
    const int card_w = std::min(460, W / 2 - 150);
    const int card_h = (async_pinned_mode ? 104 : 78) + (cfg.diff_microscope ? 20 : 0);

    // LEFT CARD
    fill_rect_alpha(fb, W, H, 12, 42, card_w, card_h, 14, 14, 22, 224);
    draw_rect_border(fb, W, H, 12, 42, card_w, card_h, 240, 88, 72, 235);
    const bool l_cuda = solver_is_cuda(cfg.left_solver);
    if (async_pinned_mode && left.pinned_core >= 0 && !l_cuda) {
        std::snprintf(buf, sizeof(buf), "LEFT: %s  [CORE #%d]",
                      solver_name(cfg.left_solver, true), left.pinned_core);
    } else {
        std::snprintf(buf, sizeof(buf), "LEFT: %s", solver_name(cfg.left_solver, async_pinned_mode));
    }
    draw_text(fb, W, H, 22, 50, 1, buf, 255, 135, 115);

    const double l_ms = std::max(0.001, left.solver_kernel_ms);
    const double l_fps = async_pinned_mode
                             ? left.actual_fps
                             : (1000.0 / std::max(0.01, l_cuda ? left.solver_kernel_ms : left.solver_wall_ms));
    const double l_mrays = (static_cast<double>(left.rays_tested) / (l_ms * 1e-3)) / 1e6;
    if (l_cuda) {
        std::snprintf(buf, sizeof(buf), "FPS: %5.1f | CUDA: %4.2f MS", l_fps, left.solver_kernel_ms);
    } else {
        std::snprintf(buf, sizeof(buf), "FPS: %5.1f | SOLVE: %5.1f MS", l_fps, left.solver_wall_ms);
    }
    draw_text(fb, W, H, 22, 66, 2, buf, 245, 245, 250);

    if (l_cuda) {
        const double l_cpu_ms = std::max(0.0, left.total_frame_ms - left.solver_wall_ms);
        if (l_mrays >= 1000.0) {
            std::snprintf(buf, sizeof(buf), "CUDA %4.2fMS (E2E %4.1f) | CPU %4.1fMS | %4.2f B/S",
                          left.solver_kernel_ms, left.solver_wall_ms, l_cpu_ms, l_mrays / 1000.0);
        } else {
            std::snprintf(buf, sizeof(buf), "CUDA %4.2fMS (E2E %4.1f) | CPU %4.1fMS | %5.1f M/S",
                          left.solver_kernel_ms, left.solver_wall_ms, l_cpu_ms, l_mrays);
        }
    } else {
        std::snprintf(buf, sizeof(buf), "THROUGHPUT: %6.1f M RAYS/S (%zu RAYS | FRAME %4.1f MS)",
                      l_mrays, left.rays_tested, left.total_frame_ms);
    }
    draw_text(fb, W, H, 22, 90, 1, buf, 185, 200, 220);

    int l_next_y = 108;
    if (async_pinned_mode) {
        std::snprintf(buf, sizeof(buf), "CORE #%d CPU: %5.1f%%", std::max(0, left.pinned_core), left.thread_cpu_pct);
        draw_text(fb, W, H, 22, l_next_y + 2, 1, buf, 230, 236, 245);
        draw_cpu_bar(fb, W, H, 152, l_next_y, card_w - 150, 12, left.thread_cpu_pct);
        l_next_y += 20;
    }
    if (cfg.diff_microscope) {
        std::snprintf(buf, sizeof(buf), "HOLES: %zu  |  GHOSTS: %zu  |  BANDING: %zu",
                      left.false_miss_pixels, left.false_hit_pixels, left.high_err_pixels);
        draw_text(fb, W, H, 22, l_next_y, 1, buf, 255, 95, 105);
    }

    // RIGHT CARD
    const int rx = W - card_w - 12;
    fill_rect_alpha(fb, W, H, rx, 42, card_w, card_h, 12, 24, 22, 224);
    draw_rect_border(fb, W, H, rx, 42, card_w, card_h, 48, 225, 155, 235);
    const bool r_cuda = solver_is_cuda(cfg.right_solver);
    if (async_pinned_mode && right.pinned_core >= 0 && !r_cuda) {
        std::snprintf(buf, sizeof(buf), "RIGHT: %s  [CORE #%d]",
                      solver_name(cfg.right_solver, true), right.pinned_core);
    } else {
        std::snprintf(buf, sizeof(buf), "RIGHT: %s", solver_name(cfg.right_solver, async_pinned_mode));
    }
    draw_text(fb, W, H, rx + 10, 50, 1, buf, 80, 245, 185);

    const double r_ms = std::max(0.001, right.solver_kernel_ms);
    const double r_fps = async_pinned_mode
                             ? right.actual_fps
                             : (1000.0 / std::max(0.01, r_cuda ? right.solver_kernel_ms : right.solver_wall_ms));
    const double r_mrays = (static_cast<double>(right.rays_tested) / (r_ms * 1e-3)) / 1e6;
    if (r_cuda) {
        std::snprintf(buf, sizeof(buf), "FPS: %5.1f | CUDA: %4.2f MS", r_fps, right.solver_kernel_ms);
    } else {
        std::snprintf(buf, sizeof(buf), "FPS: %5.1f | SOLVE: %5.1f MS", r_fps, right.solver_kernel_ms);
    }
    draw_text(fb, W, H, rx + 10, 66, 2, buf, 245, 255, 250);

    if (r_cuda) {
        const double r_cpu_ms = std::max(0.0, right.total_frame_ms - right.solver_wall_ms);
        if (r_mrays >= 1000.0) {
            std::snprintf(buf, sizeof(buf), "CUDA %4.2fMS (E2E %4.1f) | CPU %4.1fMS | %4.2f B/S",
                          right.solver_kernel_ms, right.solver_wall_ms, r_cpu_ms, r_mrays / 1000.0);
        } else {
            std::snprintf(buf, sizeof(buf), "CUDA %4.2fMS (E2E %4.1f) | CPU %4.1fMS | %5.1f M/S",
                          right.solver_kernel_ms, right.solver_wall_ms, r_cpu_ms, r_mrays);
        }
    } else if (r_mrays >= 1000.0) {
        std::snprintf(buf, sizeof(buf), "THROUGHPUT: %5.2f B RAYS/S (%zu RAYS | FRAME %4.1f MS)",
                      r_mrays / 1000.0, right.rays_tested, right.total_frame_ms);
    } else {
        std::snprintf(buf, sizeof(buf), "THROUGHPUT: %6.1f M RAYS/S (%zu RAYS | FRAME %4.1f MS)",
                      r_mrays, right.rays_tested, right.total_frame_ms);
    }
    draw_text(fb, W, H, rx + 10, 90, 1, buf, 185, 225, 210);

    int r_next_y = 108;
    if (async_pinned_mode) {
        std::snprintf(buf, sizeof(buf), "CORE #%d CPU: %5.1f%%", std::max(0, right.pinned_core), right.thread_cpu_pct);
        draw_text(fb, W, H, rx + 10, r_next_y + 2, 1, buf, 210, 245, 232);
        draw_cpu_bar(fb, W, H, rx + 140, r_next_y, card_w - 150, 12, right.thread_cpu_pct);
        r_next_y += 20;
    }
    if (cfg.diff_microscope) {
        std::snprintf(buf, sizeof(buf), "HOLES: %zu  |  GHOSTS: %zu  |  BANDING: %zu",
                      right.false_miss_pixels, right.false_hit_pixels, right.high_err_pixels);
        draw_text(fb, W, H, rx + 10, r_next_y, 1, buf, 100, 255, 165);
    }

    // Center Speedup / Efficiency / Precision Pill (explicitly states RIGHT vs LEFT winner!)
    const bool right_faster = (r_ms <= l_ms);
    const double win_speedup = right_faster ? (l_ms / r_ms) : (r_ms / l_ms);
    const char* fast_side = right_faster ? "RIGHT" : "LEFT";
    const int pill_w = 280;
    const int pill_x = (W - pill_w) / 2;
    if (W >= 1040) {
        bool pill_right_win = right_faster;
        char head_buf[128];
        char sub_buf[128] = "";

        if (cfg.diff_microscope && left.false_miss_pixels != right.false_miss_pixels) {
            const bool r_fewer = (right.false_miss_pixels < left.false_miss_pixels);
            pill_right_win = r_fewer;
            const std::size_t lo_h = r_fewer ? right.false_miss_pixels : left.false_miss_pixels;
            const std::size_t hi_h = r_fewer ? left.false_miss_pixels : right.false_miss_pixels;
            const char* h_side = r_fewer ? "R" : "L";
            if (lo_h == 0) {
                std::snprintf(head_buf, sizeof(head_buf), "%s: 0 HOLES (VS %zu)", h_side, hi_h);
            } else {
                const double ratio = static_cast<double>(hi_h) / static_cast<double>(lo_h);
                std::snprintf(head_buf, sizeof(head_buf), "%s: %4.1fX FEWER HOLES", h_side, ratio);
            }
            std::snprintf(sub_buf, sizeof(sub_buf), "%s SOLVER: %4.1fX FASTER", fast_side, win_speedup);
        } else if (async_pinned_mode && cfg.pace_mode != PaceMode::UNCAPPED &&
                   std::min(left.thread_cpu_pct, right.thread_cpu_pct) > 1.0 &&
                   std::max(left.thread_cpu_pct, right.thread_cpu_pct) >
                       std::min(left.thread_cpu_pct, right.thread_cpu_pct) * 1.15) {
            const bool r_less_cpu = (right.thread_cpu_pct <= left.thread_cpu_pct);
            pill_right_win = r_less_cpu;
            const double lo_c = std::max(1.0, r_less_cpu ? right.thread_cpu_pct : left.thread_cpu_pct);
            const double hi_c = r_less_cpu ? left.thread_cpu_pct : right.thread_cpu_pct;
            std::snprintf(head_buf, sizeof(head_buf), "%s: %4.1fX LESS CPU",
                          r_less_cpu ? "RIGHT" : "LEFT", hi_c / lo_c);
            std::snprintf(sub_buf, sizeof(sub_buf), "L #%d %.0f%% VS R #%d %.0f%%",
                          std::max(0, left.pinned_core), left.thread_cpu_pct,
                          std::max(0, right.pinned_core), right.thread_cpu_pct);
        } else {
            pill_right_win = right_faster;
            std::snprintf(head_buf, sizeof(head_buf), "%s: %4.1fX FASTER", fast_side, win_speedup);
            if (async_pinned_mode) {
                std::snprintf(sub_buf, sizeof(sub_buf), "L %.1f FPS VS R %.1f FPS", l_fps, r_fps);
            } else {
                std::snprintf(sub_buf, sizeof(sub_buf), "L %.1f MS VS R %.1f MS", l_ms, r_ms);
            }
        }

        const std::uint8_t br = pill_right_win ? 70 : 240;
        const std::uint8_t bg = pill_right_win ? 245 : 96;
        const std::uint8_t bb = pill_right_win ? 175 : 80;
        const std::uint8_t fr = pill_right_win ? 12 : 38;
        const std::uint8_t fg = pill_right_win ? 36 : 16;
        const std::uint8_t fb_c = pill_right_win ? 28 : 18;
        fill_rect_alpha(fb, W, H, pill_x, 42, pill_w, 54, fr, fg, fb_c, 232);
        draw_rect_border(fb, W, H, pill_x, 42, pill_w, 54, br, bg, bb, 240);

        const int tw = static_cast<int>(std::strlen(head_buf)) * 12;
        draw_text(fb, W, H, pill_x + std::max(6, (pill_w - tw) / 2), 50, 2, head_buf,
                  pill_right_win ? 105 : 255, pill_right_win ? 255 : 145, pill_right_win ? 180 : 125);
        if (sub_buf[0] != '\0') {
            const int sw = static_cast<int>(std::strlen(sub_buf)) * 6;
            draw_text(fb, W, H, pill_x + std::max(6, (pill_w - sw) / 2), 76, 1, sub_buf,
                      pill_right_win ? 210 : 245, pill_right_win ? 245 : 215, pill_right_win ? 230 : 210);
        }
    }

    // Bottom Interactive Settings Panel (interactive mode) or compact status bar (headless mode)
    if (async_pinned_mode && W >= 1040) {
        const UiPanelLayout L = UiPanelLayout::compute(W, H);
        const UiControlId hov = ui_state ? ui_state->hover : UiControlId::NONE;
        const bool flash_save = (ui_state && ui_state->save_flash_frames > 0);

        fill_rect_alpha(fb, W, H, L.panel.x, L.panel.y, L.panel.w, L.panel.h, 11, 15, 24, 240);
        // Subtle top luminous separator line
        fill_rect_alpha(fb, W, H, 0, L.panel.y, W, 1, 74, 108, 150, 230);

        // Row 1: 5 Scene Preset Pills
        const char* p_labels[5] = {"1: GLASS", "2: GRAZE", "3: CAD22", "4: STAR6", "5: HEART"};
        for (int i = 0; i < 5; ++i) {
            const auto cid = static_cast<UiControlId>(static_cast<int>(UiControlId::PRESET_1) + i);
            draw_ui_button(fb, W, H, L.preset[i], p_labels[i],
                           static_cast<int>(cfg.preset) == i, hov == cid,
                           56, 225, 165);
        }

        // Row 1: Left & Right Solver Cycle Buttons
        std::snprintf(buf, sizeof(buf), "L: %s", solver_button_label(cfg.left_solver));
        draw_ui_button(fb, W, H, L.left_solver, buf, false, hov == UiControlId::LEFT_SOLVER, 240, 95, 80);
        draw_rect_border(fb, W, H, L.left_solver.x, L.left_solver.y, L.left_solver.w, L.left_solver.h,
                         230, 92, 76, hov == UiControlId::LEFT_SOLVER ? 255 : 190);

        std::snprintf(buf, sizeof(buf), "R: %s", solver_button_label(cfg.right_solver));
        draw_ui_button(fb, W, H, L.right_solver, buf, false, hov == UiControlId::RIGHT_SOLVER, 56, 225, 165);
        draw_rect_border(fb, W, H, L.right_solver.x, L.right_solver.y, L.right_solver.w, L.right_solver.h,
                         56, 225, 165, hov == UiControlId::RIGHT_SOLVER ? 255 : 190);

        // Row 1: Diff Microscope, Stage Heatmap, Resolution Scale, Split/Full View, Play/Pause
        draw_ui_button(fb, W, H, L.toggle_diff, "DIFF", cfg.diff_microscope, hov == UiControlId::TOGGLE_DIFF, 255, 72, 120);
        draw_ui_button(fb, W, H, L.toggle_heat, "HEAT", cfg.stage_heatmap, hov == UiControlId::TOGGLE_HEAT, 250, 185, 45);
        draw_ui_button(fb, W, H, L.cycle_res, render_scale_label(cfg.render_scale), cfg.render_scale > 0, hov == UiControlId::CYCLE_RES, 150, 130, 255);
        const char* view_lbl = cfg.split_mode ? "SPLIT" : (cfg.fullscreen_right ? "FULL-R" : "FULL-L");
        draw_ui_button(fb, W, H, L.cycle_view, view_lbl, !cfg.split_mode, hov == UiControlId::CYCLE_VIEW, 90, 185, 255);
        draw_ui_button(fb, W, H, L.toggle_pause, cfg.paused ? "PAUSED" : "PLAY", cfg.paused, hov == UiControlId::TOGGLE_PAUSE, 250, 175, 55);

        // Row 2: 3-Way Pace Mode Radio
        draw_ui_button(fb, W, H, L.pace_auto, "AUTO 80%", cfg.pace_mode == PaceMode::AUTO_80_PCT, hov == UiControlId::PACE_AUTO, 56, 225, 165);
        draw_ui_button(fb, W, H, L.pace_fixed, "FIXED", cfg.pace_mode == PaceMode::FIXED_FPS, hov == UiControlId::PACE_FIXED, 80, 195, 255);
        draw_ui_button(fb, W, H, L.pace_uncapped, "UNCAPPED", cfg.pace_mode == PaceMode::UNCAPPED, hov == UiControlId::PACE_UNCAPPED, 250, 145, 55);

        // Row 2: Draggable Target FPS Slider (5..60 FPS)
        const double shown_fps = (cfg.pace_mode == PaceMode::UNCAPPED) ? 60.0 : cfg.target_fps;
        const double fps_frac = (shown_fps - 5.0) / 55.0;
        if (cfg.pace_mode == PaceMode::UNCAPPED) {
            std::snprintf(buf, sizeof(buf), "FPS: MAX");
        } else {
            std::snprintf(buf, sizeof(buf), "FPS: %2.0f", shown_fps);
        }
        draw_ui_slider(fb, W, H, L.slider_fps, L.slider_fps_track, buf, fps_frac,
                       cfg.pace_mode == PaceMode::FIXED_FPS,
                       hov == UiControlId::SLIDER_FPS || (ui_state && ui_state->active_drag == UiControlId::SLIDER_FPS),
                       80, 210, 255);

        // Row 2: Draggable Polynomial Workload Slider (1X..6X)
        std::snprintf(buf, sizeof(buf), "LOAD: %dX", cfg.workload_mult);
        const double load_frac = static_cast<double>(cfg.workload_mult - 1) / 5.0;
        draw_ui_slider(fb, W, H, L.slider_load, L.slider_load_track, buf, load_frac,
                       cfg.workload_mult > 1,
                       hov == UiControlId::SLIDER_LOAD || (ui_state && ui_state->active_drag == UiControlId::SLIDER_LOAD),
                       245, 165, 55);

        // Row 2: Crystal Glass & Reflections/Shadows Toggles + Save PNG Button
        draw_ui_button(fb, W, H, L.toggle_glass, cfg.enable_glass ? "GLASS: ON" : "GLASS: OFF",
                       cfg.enable_glass, hov == UiControlId::TOGGLE_GLASS, 65, 215, 250);
        const char* opt_lbl = (!cfg.enable_reflections || cfg.optics_mode == 0)
                                  ? "OPTICS: OFF"
                                  : (cfg.optics_mode == 1 ? "OPTICS: FAST" : "OPTICS: FULL");
        draw_ui_button(fb, W, H, L.toggle_refl, opt_lbl,
                       cfg.enable_reflections && cfg.optics_mode > 0, hov == UiControlId::TOGGLE_REFL,
                       cfg.optics_mode == 2 ? 245 : 70, cfg.optics_mode == 2 ? 175 : 230, cfg.optics_mode == 2 ? 60 : 155);
        draw_ui_button(fb, W, H, L.btn_save_png, flash_save ? "SAVED!" : "SAVE PNG",
                       flash_save, hov == UiControlId::BTN_SAVE_PNG, 120, 235, 175);

        // Far-Right Live Dual-Trace CPU% Sparkline (0..100% scale with 80% reference line)
        const UiRect& sp = L.sparkline;
        fill_rect_alpha(fb, W, H, sp.x, sp.y, sp.w, sp.h, 16, 22, 34, 235);
        draw_rect_border(fb, W, H, sp.x, sp.y, sp.w, sp.h, 70, 90, 120, 210);
        draw_text(fb, W, H, sp.x + 5, sp.y + 4, 1, "CPU% L/R", 170, 188, 212);
        // 80% target horizontal reference line
        const int y80 = sp.y + sp.h - 4 - static_cast<int>(0.80 * (sp.h - 18));
        for (int gx = sp.x + 3; gx < sp.x + sp.w - 3; gx += 4) {
            blend_pixel(fb, W, H, gx, y80, 250, 200, 70, 140);
            blend_pixel(fb, W, H, gx + 1, y80, 250, 200, 70, 140);
        }
        const std::size_t n = std::min(left_hist.size(), right_hist.size());
        if (n >= 2) {
            for (std::size_t i = 1; i < n; ++i) {
                const int x0 = sp.x + 3 + static_cast<int>((i - 1) * (sp.w - 6) / 140);
                const int x1 = sp.x + 3 + static_cast<int>(i * (sp.w - 6) / 140);
                const double lv0 = std::max(0.0, std::min(100.0, left_hist[i - 1])) / 100.0;
                const double lv1 = std::max(0.0, std::min(100.0, left_hist[i])) / 100.0;
                const double rv0 = std::max(0.0, std::min(100.0, right_hist[i - 1])) / 100.0;
                const double rv1 = std::max(0.0, std::min(100.0, right_hist[i])) / 100.0;
                const int ly0 = sp.y + sp.h - 4 - static_cast<int>(lv0 * (sp.h - 18));
                const int ly1 = sp.y + sp.h - 4 - static_cast<int>(lv1 * (sp.h - 18));
                const int ry0 = sp.y + sp.h - 4 - static_cast<int>(rv0 * (sp.h - 18));
                const int ry1 = sp.y + sp.h - 4 - static_cast<int>(rv1 * (sp.h - 18));
                draw_line(fb, W, H, x0, ly0, x1, ly1, 250, 95, 85);
                draw_line(fb, W, H, x0, ry0, x1, ry1, 70, 245, 165);
            }
        }
    } else {
        fill_rect_alpha(fb, W, H, 0, H - 42, W, 42, 10, 14, 22, 224);
        std::string mode_tag = cfg.diff_microscope
                                   ? "[DIFF MICROSCOPE: RED=HOLE MAGENTA=GHOST YELLOW=ERR]"
                                   : (cfg.stage_heatmap
                                          ? "[STAGE HEATMAP: BLUE=STAGE1-MISS CYAN=HIT GOLD=MULTI]"
                                          : "[1-5] PRESETS  [L/R] SOLVERS  [M] DIFF MICROSCOPE  [H] HEATMAP  [TAB] FULL  [DRAG] WIPE  [S] PNG");
        draw_text(fb, W, H, 12, H - 28, 1, mode_tag, 200, 216, 236);
    }
}

// ============================================================================
// Fast SWAR Bilinear / Copy Region Blitter (keeps HUD & Split Line native 720p
// while internal ray-tracing resolution switches seamlessly 720P / 540P / 360P!)
// ============================================================================
inline std::uint32_t lerp_bgra_u8(std::uint32_t a, std::uint32_t b, std::uint32_t t) {
    const std::uint32_t rb_a = a & 0x00FF00FFu;
    const std::uint32_t rb_b = b & 0x00FF00FFu;
    const std::uint32_t g_a  = a & 0x0000FF00u;
    const std::uint32_t g_b  = b & 0x0000FF00u;
    const std::uint32_t inv  = 256u - t;
    const std::uint32_t rb   = ((rb_a * inv + rb_b * t + 0x00800080u) >> 8) & 0x00FF00FFu;
    const std::uint32_t g    = ((g_a * inv + g_b * t + 0x00008000u) >> 8) & 0x0000FF00u;
    return 0xFF000000u | rb | g;
}

inline void blit_region_scaled(
    const std::uint32_t* src, int sw, int sh,
    std::uint32_t* dst, int dw, int dh,
    int x0, int x1) {
    if (!src || !dst || sw <= 0 || sh <= 0 || dw <= 0 || dh <= 0) return;
    x0 = std::max(0, x0);
    x1 = std::min(dw, x1);
    if (x0 >= x1) return;

    if (sw == dw && sh == dh) {
        const std::size_t cnt = static_cast<std::size_t>(x1 - x0);
        if (x0 == 0 && x1 == dw) {
            std::memcpy(dst, src, static_cast<std::size_t>(dw) * static_cast<std::size_t>(dh) * sizeof(std::uint32_t));
        } else {
            for (int y = 0; y < dh; ++y) {
                const std::size_t off = static_cast<std::size_t>(y) * static_cast<std::size_t>(dw) + static_cast<std::size_t>(x0);
                std::memcpy(dst + off, src + off, cnt * sizeof(std::uint32_t));
            }
        }
        return;
    }

    const int span = x1 - x0;
    std::vector<int> sx0_lut(static_cast<std::size_t>(span));
    std::vector<int> sx1_lut(static_cast<std::size_t>(span));
    std::vector<std::uint32_t> wx_lut(static_cast<std::size_t>(span));
    const double scale_x = static_cast<double>(sw) / static_cast<double>(dw);
    const double scale_y = static_cast<double>(sh) / static_cast<double>(dh);
    for (int i = 0; i < span; ++i) {
        const double fx = std::max(0.0, std::min(static_cast<double>(sw - 1), (static_cast<double>(x0 + i) + 0.5) * scale_x - 0.5));
        const int ix0 = static_cast<int>(fx);
        const int ix1 = std::min(sw - 1, ix0 + 1);
        sx0_lut[static_cast<std::size_t>(i)] = ix0;
        sx1_lut[static_cast<std::size_t>(i)] = ix1;
        wx_lut[static_cast<std::size_t>(i)] = static_cast<std::uint32_t>((fx - static_cast<double>(ix0)) * 256.0 + 0.5);
    }

    const int* sx0p = sx0_lut.data();
    const int* sx1p = sx1_lut.data();
    const std::uint32_t* wxp = wx_lut.data();
    for (int y = 0; y < dh; ++y) {
        const double fy = std::max(0.0, std::min(static_cast<double>(sh - 1), (static_cast<double>(y) + 0.5) * scale_y - 0.5));
        const int iy0 = static_cast<int>(fy);
        const int iy1 = std::min(sh - 1, iy0 + 1);
        const std::uint32_t wy = static_cast<std::uint32_t>((fy - static_cast<double>(iy0)) * 256.0 + 0.5);
        const std::uint32_t* r0 = src + static_cast<std::size_t>(iy0) * static_cast<std::size_t>(sw);
        const std::uint32_t* r1 = src + static_cast<std::size_t>(iy1) * static_cast<std::size_t>(sw);
        std::uint32_t* drow = dst + static_cast<std::size_t>(y) * static_cast<std::size_t>(dw) + static_cast<std::size_t>(x0);
        for (int i = 0; i < span; ++i) {
            const int ix0 = sx0p[i];
            const int ix1 = sx1p[i];
            const std::uint32_t wx = wxp[i];
            const std::uint32_t top = lerp_bgra_u8(r0[ix0], r0[ix1], wx);
            const std::uint32_t bot = lerp_bgra_u8(r1[ix0], r1[ix1], wx);
            drow[i] = lerp_bgra_u8(top, bot, wy);
        }
    }
}

// ============================================================================
// ShowcaseRenderer — synchronous dual-side renderer (used by --headless --verify)
// ============================================================================
class ShowcaseRenderer {
public:
    RenderResult render_frame(
        const ShowcaseConfig& cfg,
        ShowcaseSolverContext& ctx,
        std::vector<std::uint32_t>& fb_bgra) {
        const int W = cfg.width;
        const int H = cfg.height;
        int rw = W, rh = H;
        get_render_dims(cfg, rw, rh);
        const std::size_t n_pix = static_cast<std::size_t>(W) * static_cast<std::size_t>(H);
        fb_bgra.resize(n_pix);

        RenderResult res{};
        int D = 4;
        Camera cam;
        std::vector<SceneObject> tmp_objs;
        build_scene_objects(cfg, tmp_objs, cam, D);
        res.degree = D;

        if (cfg.split_mode) {
            res.left = left_side_.render_single_side(cfg, cfg.left_solver, ctx, left_fb_);
            res.right = right_side_.render_single_side(cfg, cfg.right_solver, ctx, right_fb_);
        } else if (cfg.fullscreen_right) {
            res.right = right_side_.render_single_side(cfg, cfg.right_solver, ctx, right_fb_);
            left_fb_ = right_fb_;
            res.left = res.right;
        } else {
            res.left = left_side_.render_single_side(cfg, cfg.left_solver, ctx, left_fb_);
            right_fb_ = left_fb_;
            res.right = res.left;
        }
        res.total_rays_per_solver = std::max(res.left.rays_tested, res.right.rays_tested);

        const int split_x = cfg.split_mode
                                ? std::max(0, std::min(W, static_cast<int>(cfg.split_frac * W)))
                                : (cfg.fullscreen_right ? 0 : W);
        blit_region_scaled(left_fb_.data(), rw, rh, fb_bgra.data(), W, H, 0, split_x);
        blit_region_scaled(right_fb_.data(), rw, rh, fb_bgra.data(), W, H, split_x, W);
        if (cfg.split_mode && split_x > 1 && split_x < W - 2) {
            for (int y = 0; y < H; ++y) {
                blend_pixel(fb_bgra.data(), W, H, split_x - 1, y, 0, 0, 0, 180);
                blend_pixel(fb_bgra.data(), W, H, split_x, y, 255, 255, 255, 255);
                blend_pixel(fb_bgra.data(), W, H, split_x + 1, y, 0, 0, 0, 180);
            }
        }

        left_ms_hist_.push_back(res.left.solver_wall_ms);
        right_ms_hist_.push_back(res.right.solver_kernel_ms);
        if (left_ms_hist_.size() > 140) left_ms_hist_.pop_front();
        if (right_ms_hist_.size() > 140) right_ms_hist_.pop_front();

        draw_showcase_hud(cfg, res.left, res.right, false, left_ms_hist_, right_ms_hist_, fb_bgra.data(), W, H);
        return res;
    }

private:
    SingleSideRenderer left_side_;
    SingleSideRenderer right_side_;
    std::vector<std::uint32_t> left_fb_;
    std::vector<std::uint32_t> right_fb_;
    std::deque<double> left_ms_hist_;
    std::deque<double> right_ms_hist_;
};

} // namespace showcase
