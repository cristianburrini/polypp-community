// SPDX-License-Identifier: MIT
// Copyright (c) 2026 polypp contributors
#pragma once

#include "hud_font.hpp"
#include "math3d.hpp"
#include "solvers.hpp"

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
    SPEED_GALLERY = 0,   // [1] 16 reflective tori + shadows & reflections (D=4 speed showcase)
    GRAZING_RIM = 1,     // [2] Ultra-thin chrome tori macro silhouette (D=4 grazing tangent precision)
    DEEP_SPACE_CAD = 2,  // [3] Telephoto torus at d=22 unshifted world coords (D=4 dynamic range)
    SEXTIC_STAR = 3,     // [4] Smooth degree-6 octahedral star sculpture (D=6 speed + silhouette)
    SEXTIC_HEART = 4,    // [5] Iconic Taubin degree-6 heart (D=6 triple-root FP32 vs FP64 precision)
    COUNT
};

inline const char* preset_name(ScenePreset p) {
    switch (p) {
        case ScenePreset::SPEED_GALLERY:  return "1: SPEED GALLERY (16 TORI D=4 + REFLECTIONS)";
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
    int workload_mult = 1;          // [+/-] multiply ray-batch passes for FPS stress demo
    double cam_yaw = 0.0;
    double cam_pitch = 0.0;
    double anim_time = 0.0;
};

class ShowcaseRenderer {
public:
    void build_scene(const ShowcaseConfig& cfg, std::vector<SceneObject>& objs, Camera& cam, int& out_degree) const {
        objs.clear();
        const double t = cfg.anim_time;

        if (cfg.preset == ScenePreset::SPEED_GALLERY) {
            out_degree = 4;
            cam.pos = {0.0, 2.9, 9.2};
            cam.target = {0.0, 0.2, 0.0};
            cam.fov_deg = 45.0;

            const Vec3 palette[4] = {
                {0.92, 0.72, 0.28}, // gold
                {0.25, 0.75, 0.95}, // cyan chrome
                {0.90, 0.30, 0.42}, // anodized crimson
                {0.78, 0.84, 0.92}, // brushed silver
            };
            // Left-right symmetric 4x4 grid of 16 analytical tori -> apples-to-apples split-screen!
            for (int row = 0; row < 4; ++row) {
                for (int col = 0; col < 4; ++col) {
                    const int sym_col = (col < 2) ? col : (3 - col);
                    const double x = (static_cast<double>(col) - 1.5) * 2.15;
                    const double z = (static_cast<double>(row) - 1.5) * 2.15;
                    const double y = 0.35 + 0.35 * std::sin(t * 1.1 + row * 0.9 + sym_col * 0.7);
                    SceneObject o;
                    o.degree = 4;
                    o.shape = SurfaceShape::TORUS;
                    o.center = {x, y, z};
                    const double ax = 0.65 + 0.45 * std::sin(t * 0.7 + row + sym_col);
                    const double ay = (col < 2 ? 1.0 : -1.0) * (t * 0.6 + sym_col * 0.55);
                    const double az = (col < 2 ? 1.0 : -1.0) * 0.35 * std::cos(t * 0.8 + row * 1.2);
                    o.rot = Mat3::from_euler_xyz(ax, ay, az);
                    o.R = 0.74;
                    o.r = 0.22;
                    o.bound_radius = o.R + o.r + 1e-4;
                    o.albedo = palette[(row + sym_col) & 3];
                    o.reflectivity = 0.52;
                    o.shift_origin = true;
                    objs.push_back(o);
                }
            }
        } else if (cfg.preset == ScenePreset::GRAZING_RIM) {
            out_degree = 4;
            // Macro grazing-angle view of ultra-thin chrome rings: thousands of near-double roots!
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
                o.reflectivity = 0.65;
                o.shift_origin = true;
                objs.push_back(o);
            }
        } else if (cfg.preset == ScenePreset::DEEP_SPACE_CAD) {
            out_degree = 4;
            // Telephoto CAD / aerospace stress: torus at distance d=22 in unshifted world coords!
            // At d=22, FP32 still retains signal (d^4 ~ 2.3e5), exposing solver conditioning differences!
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
            o1.reflectivity = 0.58;
            o1.shift_origin = false; // Unshifted world coordinates -> high quartic dynamic range!
            objs.push_back(o1);

            SceneObject o2 = o1;
            o2.center = {0.88, 0.0, 0.0};
            o2.rot = Mat3::from_euler_xyz(0.75 + 0.2 * std::sin(t * 0.6), -t * 0.45, -0.25);
            o2.albedo = {0.22, 0.74, 0.96};
            objs.push_back(o2);
        } else if (cfg.preset == ScenePreset::SEXTIC_STAR) {
            out_degree = 6;
            // 6 smooth Degree-6 Octahedral Star sculptures (simple roots, zero degenerate equator!)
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
                    s.reflectivity = 0.58;
                    s.shift_origin = true;
                    objs.push_back(s);
                }
            }
        } else {
            out_degree = 6;
            // Iconic Degree-6 Taubin Algebraic Heart sculptures (triple-root equator FP32 vs FP64 showcase!)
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
            h1.albedo = {0.88, 0.10, 0.22}; // deep ruby glass
            h1.reflectivity = 0.55;
            h1.shift_origin = true;
            objs.push_back(h1);

            SceneObject h2 = h1;
            h2.center = {1.15, 0.15, 0.0};
            h2.rot = Mat3::from_euler_xyz(-1.57079632679 + 0.12 * std::sin(t * 0.7), -0.25 - t * 0.55, 0.0);
            h2.albedo = {0.94, 0.68, 0.18}; // liquid gold
            objs.push_back(h2);
        }

        // Apply interactive mouse orbit yaw/pitch around cam.target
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

    RenderResult render_frame(
        const ShowcaseConfig& cfg,
        ShowcaseSolverContext& ctx,
        std::vector<std::uint32_t>& fb_bgra) {
        const auto frame_t0 = std::chrono::steady_clock::now();
        const int W = cfg.width;
        const int H = cfg.height;
        const std::size_t n_pix = static_cast<std::size_t>(W) * static_cast<std::size_t>(H);
        fb_bgra.resize(n_pix);

        std::vector<SceneObject> objs;
        Camera cam;
        int D = 4;
        build_scene(cfg, objs, cam, D);

        // Camera basis
        const Vec3 fwd = normalize(cam.target - cam.pos);
        const Vec3 right = normalize(cross(fwd, Vec3{0.0, 1.0, 0.0}));
        const Vec3 up = cross(right, fwd);
        const double aspect = static_cast<double>(W) / static_cast<double>(H);
        const double half_h = std::tan(cam.fov_deg * 0.5 * 3.14159265358979323846 / 180.0);
        const double half_w = half_h * aspect;

        // Precompute camera rays (once per frame, shared identically by Left, Right & Oracle!)
        primary_ro_.resize(n_pix);
        primary_rd_.resize(n_pix);
#if defined(SHOWCASE_HAS_OPENMP) && defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
        for (int y = 0; y < H; ++y) {
            const double v = 1.0 - 2.0 * (static_cast<double>(y) + 0.5) / static_cast<double>(H);
            for (int x = 0; x < W; ++x) {
                const double u = 2.0 * (static_cast<double>(x) + 0.5) / static_cast<double>(W) - 1.0;
                const std::size_t pi = static_cast<std::size_t>(y) * static_cast<std::size_t>(W) + static_cast<std::size_t>(x);
                primary_ro_[pi] = cam.pos;
                primary_rd_[pi] = normalize(fwd + right * (u * half_w) + up * (v * half_h));
            }
        }

        // Build primary polynomial ray batch for the ENTIRE frame (100% identical rays for Left & Right!)
        PolyBatch primary_batch;
        build_poly_batch(D, objs, primary_ro_, primary_rd_, 1e-4, 1e5, primary_batch);

        RenderResult res{};
        res.degree = D;

        // Solve primary + reflection/shadow passes for Left & Right (or active fullscreen solver)
        struct HitBuffer {
            std::vector<double> t;
            std::vector<int> obj;
            std::vector<std::uint16_t> cand_count;
        };

        auto run_solver_pipeline = [&](SolverKind kind, HitBuffer& primary_hits,
                                       std::vector<std::uint32_t>& out_rgb,
                                       SolverFrameMetrics& m) {
            const auto st0 = std::chrono::steady_clock::now();
            primary_hits.t.assign(n_pix, 1e30);
            primary_hits.obj.assign(n_pix, -1);
            primary_hits.cand_count.assign(n_pix, 0);

            std::vector<double> u_out;
            std::vector<std::uint8_t> hit_out;
            const int reps = std::max(1, cfg.workload_mult);
            SolveBatchTiming pt{};
            for (int rep = 0; rep < reps; ++rep) {
                auto t_rep = ctx.solve_first_root_01(
                    kind, D, primary_batch.n,
                    primary_batch.soa_f32.data(), primary_batch.aos_f32.data(),
                    primary_batch.soa_f64.data(), primary_batch.aos_f64.data(),
                    u_out, hit_out);
                pt.wall_ms += t_rep.wall_ms;
                pt.kernel_ms += t_rep.kernel_ms;
                pt.rays += t_rep.rays;
            }
            m.rays_tested += pt.rays;
            m.solver_wall_ms += pt.wall_ms;
            m.solver_kernel_ms += pt.kernel_ms;

            for (std::size_t i = 0; i < primary_batch.n; ++i) {
                const std::size_t pi = primary_batch.pix_idx[i];
                ++primary_hits.cand_count[pi];
                if (hit_out[i]) {
                    const double t_world = primary_batch.shift_origin[i]
                                               ? (primary_batch.t_lo[i] + u_out[i] * (primary_batch.t_hi[i] - primary_batch.t_lo[i]))
                                               : (u_out[i] * primary_batch.t_hi[i]);
                    if (t_world > 1e-4 && t_world < primary_hits.t[pi]) {
                        primary_hits.t[pi] = t_world;
                        primary_hits.obj[pi] = primary_batch.obj_idx[i];
                    }
                }
            }

            // Optional reflection & shadow rays (batched through the EXACT same polynomial solver!)
            std::vector<std::uint8_t> in_shadow(n_pix, 0u);
            std::vector<double> refl_t(n_pix, 1e30);
            std::vector<int> refl_obj(n_pix, -1);
            std::vector<Vec3> refl_ro(n_pix), refl_rd(n_pix);
            const Vec3 light_dir = normalize({0.55, 0.85, 0.45});

            if (cfg.enable_reflections && cfg.preset != ScenePreset::DEEP_SPACE_CAD) {
                std::vector<std::size_t> hit_pixels;
                hit_pixels.reserve(n_pix / 3);
                for (std::size_t pi = 0; pi < n_pix; ++pi) {
                    if (primary_hits.obj[pi] >= 0) hit_pixels.push_back(pi);
                }

                // Shadow ray batch (including floor shadow rays!)
                std::vector<Vec3> sh_ro, sh_rd;
                std::vector<std::size_t> sh_pix;
                sh_ro.reserve(n_pix / 2);
                sh_rd.reserve(n_pix / 2);
                sh_pix.reserve(n_pix / 2);

                const double floor_y = -1.35;
                for (std::size_t pi = 0; pi < n_pix; ++pi) {
                    const int oi = primary_hits.obj[pi];
                    if (oi >= 0) {
                        const Vec3 p = primary_ro_[pi] + primary_rd_[pi] * primary_hits.t[pi];
                        const Vec3 n = compute_world_normal(objs[static_cast<std::size_t>(oi)], p);
                        sh_ro.push_back(p + n * 2e-3);
                        sh_rd.push_back(light_dir);
                        sh_pix.push_back(pi);
                        refl_ro[pi] = p + n * 2e-3;
                        refl_rd[pi] = normalize(reflect(primary_rd_[pi], n));
                    } else if (primary_rd_[pi].y < -1e-4) {
                        const double tf = (floor_y - primary_ro_[pi].y) / primary_rd_[pi].y;
                        if (tf > 0.0 && tf < 40.0) {
                            const Vec3 pf = primary_ro_[pi] + primary_rd_[pi] * tf;
                            sh_ro.push_back(pf + Vec3{0.0, 2e-3, 0.0});
                            sh_rd.push_back(light_dir);
                            sh_pix.push_back(pi);
                        }
                    }
                }

                PolyBatch shadow_batch;
                build_poly_batch_indexed(D, objs, sh_ro, sh_rd, sh_pix, 1e-4, 40.0, shadow_batch);
                if (shadow_batch.n > 0) {
                    auto st = ctx.solve_first_root_01(
                        kind, D, shadow_batch.n,
                        shadow_batch.soa_f32.data(), shadow_batch.aos_f32.data(),
                        shadow_batch.soa_f64.data(), shadow_batch.aos_f64.data(),
                        u_out, hit_out);
                    m.rays_tested += st.rays;
                    m.solver_wall_ms += st.wall_ms;
                    m.solver_kernel_ms += st.kernel_ms;
                    for (std::size_t i = 0; i < shadow_batch.n; ++i) {
                        if (hit_out[i]) in_shadow[shadow_batch.pix_idx[i]] = 1u;
                    }
                }

                // Reflection ray batch for hit pixels
                if (!hit_pixels.empty()) {
                    std::vector<Vec3> r_ro(hit_pixels.size()), r_rd(hit_pixels.size());
                    for (std::size_t k = 0; k < hit_pixels.size(); ++k) {
                        r_ro[k] = refl_ro[hit_pixels[k]];
                        r_rd[k] = refl_rd[hit_pixels[k]];
                    }
                    PolyBatch refl_batch;
                    build_poly_batch_indexed(D, objs, r_ro, r_rd, hit_pixels, 1e-4, 40.0, refl_batch);
                    if (refl_batch.n > 0) {
                        auto rt = ctx.solve_first_root_01(
                            kind, D, refl_batch.n,
                            refl_batch.soa_f32.data(), refl_batch.aos_f32.data(),
                            refl_batch.soa_f64.data(), refl_batch.aos_f64.data(),
                            u_out, hit_out);
                        m.rays_tested += rt.rays;
                        m.solver_wall_ms += rt.wall_ms;
                        m.solver_kernel_ms += rt.kernel_ms;
                        for (std::size_t i = 0; i < refl_batch.n; ++i) {
                            if (hit_out[i]) {
                                const std::size_t pi = refl_batch.pix_idx[i];
                                const double tw = refl_batch.t_lo[i] + u_out[i] * (refl_batch.t_hi[i] - refl_batch.t_lo[i]);
                                if (tw > 1e-4 && tw < refl_t[pi]) {
                                    refl_t[pi] = tw;
                                    refl_obj[pi] = refl_batch.obj_idx[i];
                                }
                            }
                        }
                    }
                }
            }

            // Shade pixels
            out_rgb.resize(n_pix);
            std::size_t hit_cnt = 0;
#if defined(SHOWCASE_HAS_OPENMP) && defined(_OPENMP)
#pragma omp parallel for reduction(+:hit_cnt) schedule(static)
#endif
            for (std::int64_t pi_i = 0; pi_i < static_cast<std::int64_t>(n_pix); ++pi_i) {
                const std::size_t pi = static_cast<std::size_t>(pi_i);
                if (primary_hits.obj[pi] >= 0) ++hit_cnt;
                Vec3 col = shade_pixel(
                    cfg, objs, primary_ro_[pi], primary_rd_[pi],
                    primary_hits.obj[pi], primary_hits.t[pi],
                    primary_hits.cand_count[pi],
                    in_shadow[pi] != 0u,
                    refl_ro[pi], refl_rd[pi], refl_obj[pi], refl_t[pi], light_dir);
                // Rich filmic ACES-inspired tone-mapping + gamma 2.2 (deep contrast, vibrant metals)
                auto tonemap = [](double x) {
                    const double v = (x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14);
                    return std::pow(clamp01(v), 1.0 / 2.2);
                };
                col.x = tonemap(col.x);
                col.y = tonemap(col.y);
                col.z = tonemap(col.z);
                out_rgb[pi] = pack_bgra(
                    static_cast<std::uint8_t>(col.x * 255.0 + 0.5),
                    static_cast<std::uint8_t>(col.y * 255.0 + 0.5),
                    static_cast<std::uint8_t>(col.z * 255.0 + 0.5));
            }
            m.hits = hit_cnt;
            const auto st1 = std::chrono::steady_clock::now();
            m.total_frame_ms = std::chrono::duration<double, std::milli>(st1 - st0).count();
        };

        HitBuffer left_hits, right_hits;
        std::vector<std::uint32_t> left_fb, right_fb;

        if (cfg.split_mode) {
            run_solver_pipeline(cfg.left_solver, left_hits, left_fb, res.left);
            run_solver_pipeline(cfg.right_solver, right_hits, right_fb, res.right);
        } else if (cfg.fullscreen_right) {
            run_solver_pipeline(cfg.right_solver, right_hits, right_fb, res.right);
            left_fb = right_fb;
            left_hits = right_hits;
            res.left = res.right;
        } else {
            run_solver_pipeline(cfg.left_solver, left_hits, left_fb, res.left);
            right_fb = left_fb;
            right_hits = left_hits;
            res.right = res.left;
        }

        res.total_rays_per_solver = std::max(res.left.rays_tested, res.right.rays_tested);

        // Optional Precision Diff Microscope against exact FP64 Oracle!
        if (cfg.diff_microscope) {
            std::vector<double> ref_u;
            std::vector<std::uint8_t> ref_hit;
            ctx.solve_first_root_01(
                SolverKind::POLYPP_CPU_FP64, D, primary_batch.n,
                primary_batch.soa_f32.data(), primary_batch.aos_f32.data(),
                primary_batch.soa_f64.data(), primary_batch.aos_f64.data(),
                ref_u, ref_hit);

            std::vector<double> oracle_t(n_pix, 1e30);
            std::vector<int> oracle_obj(n_pix, -1);
            for (std::size_t i = 0; i < primary_batch.n; ++i) {
                if (ref_hit[i]) {
                    const std::size_t pi = primary_batch.pix_idx[i];
                    const double tw = primary_batch.shift_origin[i]
                                          ? (primary_batch.t_lo[i] + ref_u[i] * (primary_batch.t_hi[i] - primary_batch.t_lo[i]))
                                          : (ref_u[i] * primary_batch.t_hi[i]);
                    if (tw > 1e-4 && tw < oracle_t[pi]) {
                        oracle_t[pi] = tw;
                        oracle_obj[pi] = primary_batch.obj_idx[i];
                    }
                }
            }

            auto apply_diff_overlay = [&](const HitBuffer& hb, std::vector<std::uint32_t>& fb, SolverFrameMetrics& m) {
                std::size_t fmiss = 0, fhit = 0, herr = 0;
                double max_e = 0.0;
                for (std::size_t pi = 0; pi < n_pix; ++pi) {
                    const bool o_hit = (oracle_obj[pi] >= 0);
                    const bool s_hit = (hb.obj[pi] >= 0);
                    // Dim underlying render slightly so precision errors POP vividly!
                    std::uint32_t p = fb[pi];
                    std::uint8_t r = static_cast<std::uint8_t>(((p >> 16) & 0xFFu) * 6 / 10);
                    std::uint8_t g = static_cast<std::uint8_t>(((p >> 8) & 0xFFu) * 6 / 10);
                    std::uint8_t b = static_cast<std::uint8_t>((p & 0xFFu) * 6 / 10);
                    if (o_hit && !s_hit) {
                        ++fmiss;
                        // Bright neon red = FALSE MISS (surface hole / silhouette acne!)
                        fb[pi] = pack_bgra(255, 28, 48);
                    } else if (!o_hit && s_hit) {
                        ++fhit;
                        // Bright magenta = FALSE HIT (ghost artifact!)
                        fb[pi] = pack_bgra(255, 30, 235);
                    } else if (o_hit && s_hit) {
                        const double rel = std::fabs(hb.t[pi] - oracle_t[pi]) / std::max(1.0, oracle_t[pi]);
                        if (rel > max_e) max_e = rel;
                        if (rel > 5e-4) {
                            ++herr;
                            // Bright amber/yellow = large depth error (shading/specular banding!)
                            fb[pi] = pack_bgra(255, 210, 25);
                        } else {
                            fb[pi] = pack_bgra(r, g, b);
                        }
                    } else {
                        fb[pi] = pack_bgra(r, g, b);
                    }
                }
                m.false_miss_pixels = fmiss;
                m.false_hit_pixels = fhit;
                m.high_err_pixels = herr;
                m.max_depth_err = max_e;
            };

            apply_diff_overlay(left_hits, left_fb, res.left);
            apply_diff_overlay(right_hits, right_fb, res.right);
        }

        // Composite split-screen framebuffer
        const int split_x = cfg.split_mode
                                ? std::max(0, std::min(W, static_cast<int>(cfg.split_frac * W)))
                                : (cfg.fullscreen_right ? 0 : W);
        for (int y = 0; y < H; ++y) {
            const std::size_t row = static_cast<std::size_t>(y) * static_cast<std::size_t>(W);
            for (int x = 0; x < W; ++x) {
                fb_bgra[row + static_cast<std::size_t>(x)] =
                    (x < split_x) ? left_fb[row + static_cast<std::size_t>(x)]
                                  : right_fb[row + static_cast<std::size_t>(x)];
            }
        }

        // Draw crisp split divider line
        if (cfg.split_mode && split_x > 1 && split_x < W - 2) {
            for (int y = 0; y < H; ++y) {
                blend_pixel(fb_bgra.data(), W, H, split_x - 1, y, 0, 0, 0, 180);
                blend_pixel(fb_bgra.data(), W, H, split_x, y, 255, 255, 255, 255);
                blend_pixel(fb_bgra.data(), W, H, split_x + 1, y, 0, 0, 0, 180);
            }
        }

        // Record sparkline history (solver ms)
        left_ms_hist_.push_back(res.left.solver_wall_ms);
        right_ms_hist_.push_back(res.right.solver_kernel_ms);
        if (left_ms_hist_.size() > 140) left_ms_hist_.pop_front();
        if (right_ms_hist_.size() > 140) right_ms_hist_.pop_front();

        // Draw clean, publication-grade HUD overlay
        draw_hud(cfg, res, fb_bgra.data(), W, H, split_x);

        (void)frame_t0;
        return res;
    }

private:
    struct PolyBatch {
        std::size_t n = 0;
        std::vector<std::size_t> pix_idx;
        std::vector<int> obj_idx;
        std::vector<double> t_lo;
        std::vector<double> t_hi;
        std::vector<std::uint8_t> shift_origin;
        std::vector<float> soa_f32;
        std::vector<float> aos_f32;
        std::vector<double> soa_f64;
        std::vector<double> aos_f64;
    };

    std::vector<Vec3> primary_ro_;
    std::vector<Vec3> primary_rd_;
    std::deque<double> left_ms_hist_;
    std::deque<double> right_ms_hist_;

    static Vec3 compute_world_normal(const SceneObject& o, const Vec3& p_world) {
        const Vec3 p_loc = o.rot.mul_transpose(p_world - o.center);
        Vec3 n_loc;
        if (o.shape == SurfaceShape::TORUS) n_loc = torus_normal_local(p_loc, o.R, o.r);
        else if (o.shape == SurfaceShape::SEXTIC_STAR) n_loc = sextic_star_normal_local(p_loc);
        else n_loc = taubin_heart_normal_local(p_loc);
        return normalize(o.rot.mul(n_loc));
    }

    static Vec3 sky_color(const Vec3& rd) {
        const double t = clamp01(0.5 * (rd.y + 1.0));
        // Sleek dark obsidian-navy studio gradient
        const Vec3 bot = {0.02, 0.03, 0.06};
        const Vec3 top = {0.06, 0.11, 0.22};
        const Vec3 base = bot * (1.0 - t) + top * t;
        const Vec3 sun = normalize({0.55, 0.85, 0.45});
        const double sp = std::pow(std::max(0.0, dot(rd, sun)), 64.0);
        return base + Vec3{1.0, 0.92, 0.78} * (1.1 * sp);
    }

    static Vec3 shade_surface(
        const SceneObject& o, const Vec3& p, const Vec3& view_rd,
        bool in_shadow, const Vec3& light_dir) {
        Vec3 n = compute_world_normal(o, p);
        if (dot(n, view_rd) > 0.0) n = -n;
        const Vec3 v = -view_rd;
        const double ndl = std::max(0.0, dot(n, light_dir));
        const Vec3 h = normalize(light_dir + v);
        const double ndh = std::max(0.0, dot(n, h));
        const double spec = std::pow(ndh, 72.0);
        const double fresnel = 0.08 + 0.92 * std::pow(1.0 - std::max(0.0, dot(n, v)), 4.0);

        // Secondary cool fill light
        const Vec3 fill_dir = normalize({-0.7, 0.4, -0.5});
        const double fill = std::max(0.0, dot(n, fill_dir)) * 0.28;

        const double sh = in_shadow ? 0.18 : 1.0;
        const Vec3 env = sky_color(reflect(view_rd, n));
        Vec3 col = o.albedo * (0.14 + 0.82 * ndl * sh + fill) +
                   Vec3{1.0, 0.97, 0.92} * (0.85 * spec * sh) +
                   env * (o.reflectivity * fresnel);
        return col;
    }

    static Vec3 shade_pixel(
        const ShowcaseConfig& cfg,
        const std::vector<SceneObject>& objs,
        const Vec3& ro, const Vec3& rd,
        int hit_obj, double hit_t, std::uint16_t cand_count,
        bool in_shadow,
        const Vec3& refl_ro, const Vec3& refl_rd, int refl_obj, double refl_t,
        const Vec3& light_dir) {
        if (cfg.stage_heatmap) {
            if (cand_count == 0) return {0.03, 0.05, 0.10};          // Bounding-sphere miss
            if (hit_obj < 0) return {0.08, 0.30, 0.72};              // Stage 1 Bernstein convex-hull miss!
            if (cand_count == 1) return {0.10, 0.80, 0.65};          // Single candidate hit (Stage 1B/2)
            return {0.98, 0.72, 0.12};                               // Multi-object overlap / heavy OQS
        }

        if (hit_obj >= 0) {
            const auto& o = objs[static_cast<std::size_t>(hit_obj)];
            const Vec3 p = ro + rd * hit_t;
            Vec3 base = shade_surface(o, p, rd, in_shadow, light_dir);
            if (refl_obj >= 0) {
                const auto& ro_obj = objs[static_cast<std::size_t>(refl_obj)];
                const Vec3 rp = refl_ro + refl_rd * refl_t;
                const Vec3 rcol = shade_surface(ro_obj, rp, refl_rd, false, light_dir);
                base = base * (1.0 - 0.35 * o.reflectivity) + rcol * (0.55 * o.reflectivity);
            }
            return base;
        }

        // Glossy checkerboard floor plane y = -1.35 (for gallery & sextic presets)
        if (cfg.preset != ScenePreset::DEEP_SPACE_CAD && rd.y < -1e-4) {
            const double floor_y = -1.35;
            const double tf = (floor_y - ro.y) / rd.y;
            if (tf > 0.0 && tf < 45.0) {
                const Vec3 pf = ro + rd * tf;
                const int cx = static_cast<int>(std::floor(pf.x * 0.85));
                const int cz = static_cast<int>(std::floor(pf.z * 0.85));
                const bool chk = ((cx + cz) & 1) == 0;
                Vec3 fcol = chk ? Vec3{0.20, 0.22, 0.27} : Vec3{0.10, 0.11, 0.15};
                if (in_shadow) fcol = fcol * 0.32;
                const double fade = std::exp(-tf * 0.055);
                return fcol * fade + sky_color(rd) * (1.0 - fade);
            }
        }

        return sky_color(rd);
    }

    static void pack_poly_batch_buffers(int D, PolyBatch& b, const std::vector<double>& coeffs_aos_raw) {
        const std::size_t N = b.n;
        const int stride = D + 1;
        b.aos_f64 = coeffs_aos_raw;
        b.aos_f32.resize(N * static_cast<std::size_t>(stride));
        b.soa_f64.resize(N * static_cast<std::size_t>(stride));
        b.soa_f32.resize(N * static_cast<std::size_t>(stride));
#if defined(SHOWCASE_HAS_OPENMP) && defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
        for (std::int64_t i = 0; i < static_cast<std::int64_t>(N); ++i) {
            const std::size_t ui = static_cast<std::size_t>(i);
            const std::size_t base = ui * static_cast<std::size_t>(stride);
            for (int k = 0; k <= D; ++k) {
                const double v = b.aos_f64[base + static_cast<std::size_t>(k)];
                b.aos_f32[base + static_cast<std::size_t>(k)] = static_cast<float>(v);
                b.soa_f64[static_cast<std::size_t>(k) * N + ui] = v;
                b.soa_f32[static_cast<std::size_t>(k) * N + ui] = static_cast<float>(v);
            }
        }
    }

    static void build_poly_batch(
        int D, const std::vector<SceneObject>& objs,
        const std::vector<Vec3>& ros, const std::vector<Vec3>& rds,
        double t_min, double t_max, PolyBatch& out) {
        std::vector<std::size_t> all_idx(ros.size());
        for (std::size_t i = 0; i < ros.size(); ++i) all_idx[i] = i;
        build_poly_batch_indexed(D, objs, ros, rds, all_idx, t_min, t_max, out);
    }

    static void build_poly_batch_indexed(
        int D, const std::vector<SceneObject>& objs,
        const std::vector<Vec3>& ros, const std::vector<Vec3>& rds,
        const std::vector<std::size_t>& pix_map,
        double t_min, double t_max, PolyBatch& out) {
        const int stride = D + 1;
        out.n = 0;
        out.pix_idx.clear();
        out.obj_idx.clear();
        out.t_lo.clear();
        out.t_hi.clear();
        out.shift_origin.clear();

        // Thread-local candidate gathering for fast multi-core ray-polynomial packing
        int n_thr = 1;
#if defined(SHOWCASE_HAS_OPENMP) && defined(_OPENMP)
        n_thr = omp_get_max_threads();
#endif
        struct LocalBuf {
            std::vector<std::size_t> pix;
            std::vector<int> obj;
            std::vector<double> lo, hi;
            std::vector<std::uint8_t> sh;
            std::vector<double> c;
        };
        std::vector<LocalBuf> tls(static_cast<std::size_t>(n_thr));
        const std::size_t n_rays = ros.size();

#if defined(SHOWCASE_HAS_OPENMP) && defined(_OPENMP)
#pragma omp parallel
#endif
        {
            int tid = 0;
#if defined(SHOWCASE_HAS_OPENMP) && defined(_OPENMP)
            tid = omp_get_thread_num();
#endif
            auto& lb = tls[static_cast<std::size_t>(tid)];
            double coeffs[7];
#if defined(SHOWCASE_HAS_OPENMP) && defined(_OPENMP)
#pragma omp for schedule(static)
#endif
            for (std::int64_t r_i = 0; r_i < static_cast<std::int64_t>(n_rays); ++r_i) {
                const std::size_t r = static_cast<std::size_t>(r_i);
                const Vec3& ro = ros[r];
                const Vec3& rd = rds[r];
                for (std::size_t oi = 0; oi < objs.size(); ++oi) {
                    const auto& o = objs[oi];
                    double lo = 0.0, hi = 0.0;
                    if (!intersect_bounding_sphere(ro, rd, o.center, o.bound_radius, t_min, t_max, lo, hi)) {
                        continue;
                    }
                    const Vec3 o_loc = o.rot.mul_transpose(ro - o.center);
                    const Vec3 d_loc = o.rot.mul_transpose(rd);
                    if (o.shape == SurfaceShape::TORUS) {
                        build_torus_quartic_unit(o_loc, d_loc, o.R, o.r, lo, hi, o.shift_origin, coeffs);
                    } else if (o.shape == SurfaceShape::SEXTIC_STAR) {
                        build_sextic_star_unit(o_loc, d_loc, lo, hi, coeffs);
                    } else {
                        build_taubin_heart_sextic_unit(o_loc, d_loc, lo, hi, coeffs);
                    }
                    lb.pix.push_back(pix_map[r]);
                    lb.obj.push_back(static_cast<int>(oi));
                    lb.lo.push_back(lo);
                    lb.hi.push_back(hi);
                    lb.sh.push_back(o.shift_origin ? 1u : 0u);
                    for (int k = 0; k < stride; ++k) lb.c.push_back(coeffs[k]);
                }
            }
        }

        std::size_t total = 0;
        for (const auto& lb : tls) total += lb.pix.size();
        out.n = total;
        out.pix_idx.reserve(total);
        out.obj_idx.reserve(total);
        out.t_lo.reserve(total);
        out.t_hi.reserve(total);
        out.shift_origin.reserve(total);
        std::vector<double> raw_aos;
        raw_aos.reserve(total * static_cast<std::size_t>(stride));

        for (const auto& lb : tls) {
            out.pix_idx.insert(out.pix_idx.end(), lb.pix.begin(), lb.pix.end());
            out.obj_idx.insert(out.obj_idx.end(), lb.obj.begin(), lb.obj.end());
            out.t_lo.insert(out.t_lo.end(), lb.lo.begin(), lb.lo.end());
            out.t_hi.insert(out.t_hi.end(), lb.hi.begin(), lb.hi.end());
            out.shift_origin.insert(out.shift_origin.end(), lb.sh.begin(), lb.sh.end());
            raw_aos.insert(raw_aos.end(), lb.c.begin(), lb.c.end());
        }

        if (total > 0) {
            pack_poly_batch_buffers(D, out, raw_aos);
        }
    }

    void draw_hud(
        const ShowcaseConfig& cfg,
        const RenderResult& res,
        std::uint32_t* fb, int W, int H, int split_x) const {
        char buf[256];

        // Top Title Bar
        fill_rect_alpha(fb, W, H, 0, 0, W, 34, 10, 14, 22, 215);
        std::snprintf(buf, sizeof(buf), "POLYPP REAL-TIME ANALYTICAL RAY-TRACING SHOWCASE  |  %s",
                      preset_name(cfg.preset));
        draw_text(fb, W, H, 14, 10, 2, buf, 235, 244, 255);

        // Left & Right Solver Cards (auto-sized cleanly with zero text overflow!)
        const int card_w = std::min(460, W / 2 - 150);
        const int card_h = cfg.diff_microscope ? 98 : 78;
        fill_rect_alpha(fb, W, H, 12, 42, card_w, card_h, 14, 14, 22, 220);
        draw_rect_border(fb, W, H, 12, 42, card_w, card_h, 240, 88, 72, 235);
        draw_text(fb, W, H, 22, 50, 1, std::string("LEFT: ") + solver_name(cfg.left_solver), 255, 130, 110);

        const double l_ms = std::max(0.001, res.left.solver_kernel_ms);
        const double l_fps = 1000.0 / std::max(0.01, res.left.solver_wall_ms);
        const double l_mrays = (static_cast<double>(res.left.rays_tested) / (l_ms * 1e-3)) / 1e6;
        std::snprintf(buf, sizeof(buf), "SOLVER: %5.2f MS | %6.1f FPS",
                      res.left.solver_wall_ms, l_fps);
        draw_text(fb, W, H, 22, 68, 2, buf, 245, 245, 250);
        std::snprintf(buf, sizeof(buf), "THROUGHPUT: %7.2f M RAYS/S (%zu RAYS)",
                      l_mrays, res.left.rays_tested);
        draw_text(fb, W, H, 22, 92, 1, buf, 185, 200, 220);

        if (cfg.diff_microscope) {
            std::snprintf(buf, sizeof(buf), "HOLES: %zu  |  GHOSTS: %zu  |  BANDING: %zu",
                          res.left.false_miss_pixels, res.left.false_hit_pixels, res.left.high_err_pixels);
            draw_text(fb, W, H, 22, 112, 1, buf, 255, 95, 105);
        }

        const int rx = W - card_w - 12;
        fill_rect_alpha(fb, W, H, rx, 42, card_w, card_h, 12, 24, 22, 220);
        draw_rect_border(fb, W, H, rx, 42, card_w, card_h, 48, 225, 155, 235);
        draw_text(fb, W, H, rx + 10, 50, 1, std::string("RIGHT: ") + solver_name(cfg.right_solver), 80, 245, 185);

        const double r_ms = std::max(0.001, res.right.solver_kernel_ms);
        const double r_fps = 1000.0 / std::max(0.01, res.right.solver_kernel_ms);
        const double r_mrays = (static_cast<double>(res.right.rays_tested) / (r_ms * 1e-3)) / 1e6;
        if (std::fabs(res.right.solver_wall_ms - res.right.solver_kernel_ms) > 0.25) {
            std::snprintf(buf, sizeof(buf), "GPU: %5.2f MS | E2E: %5.2f MS",
                          res.right.solver_kernel_ms, res.right.solver_wall_ms);
        } else {
            std::snprintf(buf, sizeof(buf), "SOLVER: %5.2f MS | %6.1f FPS",
                          res.right.solver_kernel_ms, r_fps);
        }
        draw_text(fb, W, H, rx + 10, 68, 2, buf, 245, 255, 250);
        if (r_mrays >= 1000.0) {
            std::snprintf(buf, sizeof(buf), "THROUGHPUT: %6.2f B RAYS/S (%zu RAYS)",
                          r_mrays / 1000.0, res.right.rays_tested);
        } else {
            std::snprintf(buf, sizeof(buf), "THROUGHPUT: %7.2f M RAYS/S (%zu RAYS)",
                          r_mrays, res.right.rays_tested);
        }
        draw_text(fb, W, H, rx + 10, 92, 1, buf, 185, 225, 210);

        if (cfg.diff_microscope) {
            std::snprintf(buf, sizeof(buf), "HOLES: %zu  |  GHOSTS: %zu  |  BANDING: %zu",
                          res.right.false_miss_pixels, res.right.false_hit_pixels, res.right.high_err_pixels);
            draw_text(fb, W, H, rx + 10, 112, 1, buf, 100, 255, 165);
        }

        // Center Speedup / Precision Winner Pill
        const double speedup = l_ms / r_ms;
        const int pill_w = 280;
        const int pill_x = (W - pill_w) / 2;
        if (W >= 1040) {
            fill_rect_alpha(fb, W, H, pill_x, 42, pill_w, 48, 12, 36, 28, 230);
            draw_rect_border(fb, W, H, pill_x, 42, pill_w, 48, 70, 245, 175, 240);
            if (cfg.diff_microscope && res.left.false_miss_pixels > res.right.false_miss_pixels) {
                if (res.right.false_miss_pixels == 0) {
                    std::snprintf(buf, sizeof(buf), "0 HOLES (VS %zu)", res.left.false_miss_pixels);
                } else {
                    const double ratio = static_cast<double>(res.left.false_miss_pixels) /
                                         static_cast<double>(res.right.false_miss_pixels);
                    std::snprintf(buf, sizeof(buf), "%4.1fX FEWER HOLES", ratio);
                }
                const int tw = static_cast<int>(std::strlen(buf)) * 12;
                draw_text(fb, W, H, pill_x + std::max(8, (pill_w - tw) / 2), 49, 2, buf, 110, 255, 180);
                std::snprintf(buf, sizeof(buf), "SPEED: %5.1fX FASTER", speedup);
                draw_text(fb, W, H, pill_x + 76, 72, 1, buf, 210, 245, 230);
            } else {
                std::snprintf(buf, sizeof(buf), "POLYPP: %5.1fX FASTER", speedup);
                const int tw = static_cast<int>(std::strlen(buf)) * 12;
                draw_text(fb, W, H, pill_x + std::max(8, (pill_w - tw) / 2), 59, 2, buf, 100, 255, 180);
            }
        }

        // Bottom Controls & Rolling Frame-Time Sparkline
        fill_rect_alpha(fb, W, H, 0, H - 42, W, 42, 10, 14, 22, 220);
        std::string mode_tag = cfg.diff_microscope ? "[DIFF MICROSCOPE: RED=HOLE MAGENTA=GHOST YELLOW=ERR]"
                                                   : (cfg.stage_heatmap ? "[STAGE HEATMAP: BLUE=STAGE1-MISS CYAN=HIT GOLD=MULTI]"
                                                                        : "[1-5] PRESETS  [L/R] SOLVERS  [M] DIFF MICROSCOPE  [H] HEATMAP  [TAB] FULL  [DRAG] WIPE  [S] PNG");
        draw_text(fb, W, H, 14, H - 28, 1, mode_tag, 200, 216, 236);

        // Mini sparkline on bottom-right (solver ms)
        if (left_ms_hist_.size() >= 2 && W >= 800) {
            const int gx = W - 160, gy = H - 36, gw = 148, gh = 30;
            fill_rect_alpha(fb, W, H, gx, gy, gw, gh, 20, 26, 38, 220);
            draw_rect_border(fb, W, H, gx, gy, gw, gh, 70, 86, 112, 180);
            double max_v = 1.0;
            for (double v : left_ms_hist_) max_v = std::max(max_v, v);
            for (double v : right_ms_hist_) max_v = std::max(max_v, v);
            for (std::size_t i = 1; i < left_ms_hist_.size(); ++i) {
                const int x0 = gx + 2 + static_cast<int>((i - 1) * (gw - 4) / 140);
                const int x1 = gx + 2 + static_cast<int>(i * (gw - 4) / 140);
                const int ly0 = gy + gh - 2 - static_cast<int>((left_ms_hist_[i - 1] / max_v) * (gh - 4));
                const int ly1 = gy + gh - 2 - static_cast<int>((left_ms_hist_[i] / max_v) * (gh - 4));
                const int ry0 = gy + gh - 2 - static_cast<int>((right_ms_hist_[i - 1] / max_v) * (gh - 4));
                const int ry1 = gy + gh - 2 - static_cast<int>((right_ms_hist_[i] / max_v) * (gh - 4));
                draw_line(fb, W, H, x0, ly0, x1, ly1, 250, 95, 85);
                draw_line(fb, W, H, x0, ry0, x1, ry1, 70, 245, 165);
            }
        }
        (void)split_x;
    }
};

} // namespace showcase
