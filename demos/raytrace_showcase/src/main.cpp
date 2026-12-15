// SPDX-License-Identifier: MIT
// Copyright (c) 2026 polypp contributors
//
// polypp Real-Time Analytical Ray-Tracing & Precision Microscope Showcase.
// Builds strictly against the public C11 Binary SDK (polypp_capi.h + optional polypp_cuda.h)
// and optional Yuksel cyPolynomial.h. Zero private source dependencies.
//
// Interactive Architecture:
//   - UI Presenter Thread pinned to physical Core #0 (locked 60 Hz, <3% CPU, zero-lag split wipe)
//   - Left Solver Worker pinned to dedicated physical Core #2 (full 1280x720 double-buffered, 1-core)
//   - Right Solver Worker pinned to dedicated physical Core #4 (full 1280x720 double-buffered, 1-core or CUDA)
//   - Live OS per-thread CPU% telemetry matching Windows Resource Monitor / Task Manager 1-to-1!

#include "png_writer.hpp"
#include "renderer.hpp"
#include "sys_affinity.hpp"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#if defined(SHOWCASE_GUI_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#elif defined(SHOWCASE_GUI_X11)
#include <X11/Xlib.h>
#include <X11/Xutil.h>
#include <X11/keysym.h>
#elif defined(SHOWCASE_GUI_COCOA)
#include "gui_cocoa.h"
#endif

namespace {

using namespace showcase;

// Discrete FPS steps for [Up]/[Down] manual target FPS control
constexpr double kFpsSteps[] = {10.0, 15.0, 20.0, 24.0, 30.0, 45.0, 60.0, 90.0, 120.0};
constexpr int kNumFpsSteps = static_cast<int>(sizeof(kFpsSteps) / sizeof(kFpsSteps[0]));

double step_target_fps(double cur, int dir) {
    int best = 0;
    double best_diff = 1e9;
    for (int i = 0; i < kNumFpsSteps; ++i) {
        const double d = std::fabs(kFpsSteps[i] - cur);
        if (d < best_diff) { best_diff = d; best = i; }
    }
    const int nxt = std::max(0, std::min(kNumFpsSteps - 1, best + dir));
    return kFpsSteps[nxt];
}

// ============================================================================
// DualPinnedShowcaseEngine
//   Runs Left & Right solvers asynchronously on dedicated pinned physical CPU cores,
//   each producing full 1280x720 frames into independent double buffers.
// ============================================================================
class DualPinnedShowcaseEngine {
public:
    explicit DualPinnedShowcaseEngine(const ShowcaseConfig& init_cfg)
        : cores_(select_core_plan()), shared_cfg_(init_cfg) {
        const std::size_t n_pix = static_cast<std::size_t>(init_cfg.width) * static_cast<std::size_t>(init_cfg.height);
        left_ch_.front_fb.assign(n_pix, pack_bgra(10, 14, 22));
        right_ch_.front_fb.assign(n_pix, pack_bgra(10, 14, 22));
        left_ch_.fb_w = init_cfg.width;
        left_ch_.fb_h = init_cfg.height;
        right_ch_.fb_w = init_cfg.width;
        right_ch_.fb_h = init_cfg.height;
        left_ch_.metrics.pinned_core = cores_.left_core;
        right_ch_.metrics.pinned_core = cores_.right_core;
        last_clock_ = std::chrono::steady_clock::now();
    }

    ~DualPinnedShowcaseEngine() {
        stop();
    }

    void start() {
        running_.store(true, std::memory_order_release);
        left_thread_ = std::thread([this]() { worker_loop(true, cores_.left_core); });
        right_thread_ = std::thread([this]() { worker_loop(false, cores_.right_core); });
    }

    void stop() {
        running_.store(false, std::memory_order_release);
        if (left_thread_.joinable()) left_thread_.join();
        if (right_thread_.joinable()) right_thread_.join();
    }

    CorePlan core_plan() const { return cores_; }

    // Thread-safe config mutation from UI thread
    template <typename Fn>
    void mutate_config(Fn&& fn) {
        std::lock_guard<std::mutex> lk(cfg_mtx_);
        fn(shared_cfg_);
    }

    ShowcaseConfig snapshot_config() const {
        std::lock_guard<std::mutex> lk(cfg_mtx_);
        return shared_cfg_;
    }

    // Advance global simulation clock & run Auto-80% Target FPS controller (called by 60 Hz UI loop)
    void tick_ui(bool reset_auto_ema) {
        const auto now = std::chrono::steady_clock::now();
        const double dt = std::chrono::duration<double>(now - last_clock_).count();
        last_clock_ = now;

        std::lock_guard<std::mutex> lk(cfg_mtx_);
        if (!shared_cfg_.paused) {
            shared_cfg_.anim_time += dt;
        }
        if (shared_cfg_.pace_mode == PaceMode::AUTO_80_PCT) {
            if (left_ch_.frames_done.load(std::memory_order_acquire) >= 1 &&
                right_ch_.frames_done.load(std::memory_order_acquire) >= 1) {
                const double lw = left_ch_.latest_work_ms.load(std::memory_order_relaxed);
                const double rw = right_ch_.latest_work_ms.load(std::memory_order_relaxed);
                const double slower_ms = std::max(lw, rw);
                if (slower_ms > 0.5) {
                    const double ideal_fps = std::max(4.0, std::min(60.0, 800.0 / slower_ms));
                    if (reset_auto_ema || !auto_seeded_) {
                        shared_cfg_.target_fps = ideal_fps;
                        auto_seeded_ = true;
                    } else {
                        const double alpha = std::min(1.0, dt * 3.0);
                        shared_cfg_.target_fps = (1.0 - alpha) * shared_cfg_.target_fps + alpha * ideal_fps;
                    }
                }
            }
        } else if (shared_cfg_.pace_mode == PaceMode::FIXED_FPS) {
            shared_cfg_.target_fps = shared_cfg_.manual_target_fps;
        }
    }

    // Composite latest complete Left & Right 1280x720 framebuffers at instant 60 Hz with ZERO lag!
    void composite_frame(
        std::vector<std::uint32_t>& out_fb,
        SolverFrameMetrics& out_left,
        SolverFrameMetrics& out_right,
        const UiInteractionState* ui_state = nullptr) {
        const ShowcaseConfig cfg = snapshot_config();
        const int W = cfg.width;
        const int H = cfg.height;
        const std::size_t n_pix = static_cast<std::size_t>(W) * static_cast<std::size_t>(H);
        out_fb.resize(n_pix);

        const int split_x = cfg.split_mode
                                ? std::max(0, std::min(W, static_cast<int>(cfg.split_frac * W)))
                                : (cfg.fullscreen_right ? 0 : W);

        {
            std::lock_guard<std::mutex> lk(left_ch_.fb_mtx);
            out_left = left_ch_.metrics;
            const std::size_t expected = static_cast<std::size_t>(left_ch_.fb_w) * static_cast<std::size_t>(left_ch_.fb_h);
            if (expected > 0 && left_ch_.front_fb.size() == expected && split_x > 0) {
                blit_region_scaled(left_ch_.front_fb.data(), left_ch_.fb_w, left_ch_.fb_h,
                                   out_fb.data(), W, H, 0, split_x);
            }
        }
        {
            std::lock_guard<std::mutex> lk(right_ch_.fb_mtx);
            out_right = right_ch_.metrics;
            const std::size_t expected = static_cast<std::size_t>(right_ch_.fb_w) * static_cast<std::size_t>(right_ch_.fb_h);
            if (expected > 0 && right_ch_.front_fb.size() == expected && split_x < W) {
                blit_region_scaled(right_ch_.front_fb.data(), right_ch_.fb_w, right_ch_.fb_h,
                                   out_fb.data(), W, H, split_x, W);
            }
        }

        // Crisp split divider line (stops cleanly at the top edge of the bottom Settings Panel!)
        const int div_h = (W >= 1040) ? (H - kSettingsPanelHeight) : H;
        if (cfg.split_mode && split_x > 1 && split_x < W - 2) {
            for (int y = 0; y < div_h; ++y) {
                blend_pixel(out_fb.data(), W, H, split_x - 1, y, 0, 0, 0, 185);
                blend_pixel(out_fb.data(), W, H, split_x, y, 255, 255, 255, 255);
                blend_pixel(out_fb.data(), W, H, split_x + 1, y, 0, 0, 0, 185);
            }
        }

        // Record CPU% sparkline history (throttled ~15 Hz so sparkline spans ~9 seconds)
        const auto now = std::chrono::steady_clock::now();
        if (std::chrono::duration<double, std::milli>(now - last_hist_push_).count() >= 65.0) {
            last_hist_push_ = now;
            left_hist_.push_back(out_left.thread_cpu_pct);
            right_hist_.push_back(out_right.thread_cpu_pct);
            if (left_hist_.size() > 140) left_hist_.pop_front();
            if (right_hist_.size() > 140) right_hist_.pop_front();
        }

        draw_showcase_hud(cfg, out_left, out_right, true, left_hist_, right_hist_, out_fb.data(), W, H, ui_state);
    }

    bool both_sides_ready() const {
        return left_ch_.frames_done.load(std::memory_order_acquire) >= 2 &&
               right_ch_.frames_done.load(std::memory_order_acquire) >= 2;
    }

private:
    struct SideChannel {
        std::mutex fb_mtx;
        std::vector<std::uint32_t> front_fb;
        int fb_w = 0;
        int fb_h = 0;
        SolverFrameMetrics metrics{};
        std::atomic<double> latest_work_ms{20.0};
        std::atomic<std::uint64_t> frames_done{0};
    };

    CorePlan cores_;
    mutable std::mutex cfg_mtx_;
    ShowcaseConfig shared_cfg_;
    std::atomic<bool> running_{false};
    bool auto_seeded_ = false;
    std::chrono::steady_clock::time_point last_clock_;
    std::chrono::steady_clock::time_point last_hist_push_{};
    std::deque<double> left_hist_;
    std::deque<double> right_hist_;

    SideChannel left_ch_;
    SideChannel right_ch_;
    std::thread left_thread_;
    std::thread right_thread_;

    void worker_loop(bool is_left, int core_id) {
        pin_current_thread_to_core(core_id);

        // Pin non-solver ray-building & shading helpers onto FREE cores strictly disjoint from
        // UI (#0) and Solver Cores (#2 / #4) so Resource Monitor CPU#2 vs CPU#4 measures
        // 100% PURE polynomial solver utilization with zero Amdahl's-Law dilution!
        std::vector<int> helper_cores;
        if (cores_.logical_cores >= 8) {
            helper_cores = is_left ? std::vector<int>{6, 1} : std::vector<int>{7, 5};
        } else if (cores_.logical_cores >= 6) {
            helper_cores = is_left ? std::vector<int>{3} : std::vector<int>{5};
        }
        OffloadExecutor offload(helper_cores);

        SingleSideRenderer renderer;
        // Strictly single-threaded on the dedicated pinned core -> 1-to-1 Resource Monitor visibility!
        ShowcaseSolverContext ctx(/*single_threaded=*/true);
        std::vector<std::uint32_t> back_fb;
        SideChannel& ch = is_left ? left_ch_ : right_ch_;

        double cpu_t0 = current_thread_cpu_seconds();
        auto win_t0 = std::chrono::steady_clock::now();
        int win_frames = 0;
        double fps_ema = 0.0;
        double cpu_ema = 0.0;
        bool has_os_sample = false;

        while (running_.load(std::memory_order_acquire)) {
            const auto iter_t0 = std::chrono::steady_clock::now();
            const ShowcaseConfig cfg = snapshot_config();
            const SolverKind solver = is_left ? cfg.left_solver : cfg.right_solver;

            int rw = cfg.width, rh = cfg.height;
            get_render_dims(cfg, rw, rh);
            SolverFrameMetrics m = renderer.render_single_side(
                cfg, solver, ctx, back_fb, helper_cores.empty() ? nullptr : &offload);
            // Pace AUTO-80% against total frame time (keeps both sides smooth & avoids 100% pegging)
            ch.latest_work_ms.store(m.total_frame_ms, std::memory_order_relaxed);
            ++win_frames;

            // Update true OS thread CPU% & achieved FPS over ~350ms window
            const auto now = std::chrono::steady_clock::now();
            const double win_dt = std::chrono::duration<double>(now - win_t0).count();
            if (win_dt >= 0.35) {
                const double cpu_t1 = current_thread_cpu_seconds();
                const double inst_cpu = std::max(0.0, std::min(100.0, 100.0 * (cpu_t1 - cpu_t0) / win_dt));
                const double inst_fps = static_cast<double>(win_frames) / win_dt;
                if (!has_os_sample) {
                    fps_ema = inst_fps;
                    cpu_ema = inst_cpu;
                    has_os_sample = true;
                } else {
                    fps_ema = 0.55 * fps_ema + 0.45 * inst_fps;
                    cpu_ema = 0.55 * cpu_ema + 0.45 * inst_cpu;
                }
                cpu_t0 = cpu_t1;
                win_t0 = now;
                win_frames = 0;
            } else if (!has_os_sample && m.total_frame_ms > 0.1) {
                fps_ema = 1000.0 / m.total_frame_ms;
                const double solve_ms = is_left ? m.solver_wall_ms : m.solver_kernel_ms;
                cpu_ema = std::min(100.0, 100.0 * solve_ms / std::max(1.0, m.total_frame_ms));
            }

            m.pinned_core = core_id;
            m.actual_fps = fps_ema;
            m.thread_cpu_pct = cpu_ema;

            {
                std::lock_guard<std::mutex> lk(ch.fb_mtx);
                ch.front_fb.swap(back_fb);
                ch.fb_w = rw;
                ch.fb_h = rh;
                ch.metrics = m;
            }
            ch.frames_done.fetch_add(1, std::memory_order_release);

            // Frame pacing: sleep cleanly so OS core utilization drops truthfully in Task Manager!
            if (cfg.pace_mode != PaceMode::UNCAPPED && cfg.target_fps > 0.5) {
                const auto period = std::chrono::microseconds(
                    static_cast<std::int64_t>(1000000.0 / cfg.target_fps));
                precise_sleep_until(iter_t0 + period);
            }
        }
    }
};

// ============================================================================
// Headless Batch Export & Automated Objective Verification (--headless --verify)
// ============================================================================
int run_headless(ShowcaseConfig cfg, const std::string& out_dir, bool verify) {
    ShowcaseSolverContext ctx(/*single_threaded=*/false);
    ShowcaseRenderer renderer;
    std::vector<std::uint32_t> fb;

    if (!out_dir.empty()) {
        std::filesystem::create_directories(out_dir);
    }

    struct PresetReport {
        std::string slug;
        int degree;
        SolverKind left;
        SolverKind right;
        RenderResult res;
    };
    std::vector<PresetReport> reports;

    const ScenePreset presets[5] = {
        ScenePreset::SPEED_GALLERY,
        ScenePreset::GRAZING_RIM,
        ScenePreset::DEEP_SPACE_CAD,
        ScenePreset::SEXTIC_STAR,
        ScenePreset::SEXTIC_HEART,
    };

    std::printf("=== polypp Real-Time Ray-Tracing Showcase (Headless %dx%d) ===\n", cfg.width, cfg.height);
    std::printf("Left  Solver: %s\n", solver_name(cfg.left_solver));
    std::printf("Right Solver: %s\n\n", solver_name(cfg.right_solver));

    // Warmup 1 frame
    {
        ShowcaseConfig wcfg = cfg;
        wcfg.preset = ScenePreset::SPEED_GALLERY;
        wcfg.diff_microscope = false;
        renderer.render_frame(wcfg, ctx, fb);
    }

    for (ScenePreset p : presets) {
        ShowcaseConfig pcfg = cfg;
        pcfg.preset = p;
        pcfg.anim_time = 0.65;
        pcfg.diff_microscope = false;
        RenderResult r_norm = renderer.render_frame(pcfg, ctx, fb);
        if (!out_dir.empty()) {
            write_png_rgb(out_dir + "/" + preset_slug(p) + ".png", pcfg.width, pcfg.height, fb.data());
        }

        pcfg.diff_microscope = true;
        RenderResult r_diff = renderer.render_frame(pcfg, ctx, fb);
        if (!out_dir.empty() && (p == ScenePreset::GRAZING_RIM || p == ScenePreset::DEEP_SPACE_CAD || p == ScenePreset::SEXTIC_HEART)) {
            write_png_rgb(out_dir + "/" + preset_slug(p) + "_diff.png", pcfg.width, pcfg.height, fb.data());
        }

        const double speedup = r_norm.left.solver_kernel_ms / std::max(1e-4, r_norm.right.solver_kernel_ms);
        const double l_mrays = (static_cast<double>(r_norm.left.rays_tested) / (std::max(1e-4, r_norm.left.solver_kernel_ms) * 1e-3)) / 1e6;
        const double r_mrays = (static_cast<double>(r_norm.right.rays_tested) / (std::max(1e-4, r_norm.right.solver_kernel_ms) * 1e-3)) / 1e6;

        std::printf("%-30s | D=%d | Rays=%7zu | Left: %6.2fms (%6.1f M/s) | Right: %6.2fms (%7.1f M/s) | Speedup: %6.2fx | Holes L=%4zu R=%4zu | Ghosts L=%4zu R=%4zu | Banding L=%5zu R=%5zu\n",
                    preset_slug(p), r_norm.degree, r_norm.total_rays_per_solver,
                    r_norm.left.solver_kernel_ms, l_mrays,
                    r_norm.right.solver_kernel_ms, r_mrays,
                    speedup,
                    r_diff.left.false_miss_pixels, r_diff.right.false_miss_pixels,
                    r_diff.left.false_hit_pixels, r_diff.right.false_hit_pixels,
                    r_diff.left.high_err_pixels, r_diff.right.high_err_pixels);

        reports.push_back({preset_slug(p), r_norm.degree, pcfg.left_solver, pcfg.right_solver, r_norm});
        reports.back().res.left.false_miss_pixels = r_diff.left.false_miss_pixels;
        reports.back().res.left.false_hit_pixels = r_diff.left.false_hit_pixels;
        reports.back().res.left.high_err_pixels = r_diff.left.high_err_pixels;
        reports.back().res.right.false_miss_pixels = r_diff.right.false_miss_pixels;
        reports.back().res.right.false_hit_pixels = r_diff.right.false_hit_pixels;
        reports.back().res.right.high_err_pixels = r_diff.right.high_err_pixels;
    }

    if (!out_dir.empty()) {
        ShowcaseConfig hcfg = cfg;
        hcfg.preset = ScenePreset::SPEED_GALLERY;
        hcfg.stage_heatmap = true;
        hcfg.diff_microscope = false;
        hcfg.anim_time = 0.65;
        renderer.render_frame(hcfg, ctx, fb);
        write_png_rgb(out_dir + "/01_speed_gallery_heatmap.png", hcfg.width, hcfg.height, fb.data());

        std::ofstream jf(out_dir + "/showcase_report.json");
        jf << "{\n";
        jf << "  \"width\": " << cfg.width << ",\n";
        jf << "  \"height\": " << cfg.height << ",\n";
        jf << "  \"left_solver\": \"" << solver_short_id(cfg.left_solver) << "\",\n";
        jf << "  \"right_solver\": \"" << solver_short_id(cfg.right_solver) << "\",\n";
        jf << "  \"presets\": [\n";
        for (std::size_t i = 0; i < reports.size(); ++i) {
            const auto& r = reports[i];
            const double sp = r.res.left.solver_kernel_ms / std::max(1e-4, r.res.right.solver_kernel_ms);
            jf << "    {\"preset\": \"" << r.slug << "\", \"degree\": " << r.degree
               << ", \"rays\": " << r.res.total_rays_per_solver
               << ", \"left_ms\": " << r.res.left.solver_kernel_ms
               << ", \"right_kernel_ms\": " << r.res.right.solver_kernel_ms
               << ", \"right_wall_ms\": " << r.res.right.solver_wall_ms
               << ", \"speedup\": " << sp
               << ", \"left_holes\": " << r.res.left.false_miss_pixels
               << ", \"right_holes\": " << r.res.right.false_miss_pixels
               << ", \"left_banding\": " << r.res.left.high_err_pixels
               << ", \"right_banding\": " << r.res.right.high_err_pixels
               << "}" << (i + 1 < reports.size() ? "," : "") << "\n";
        }
        jf << "  ]\n}\n";
    }

    if (verify) {
        for (const auto& r : reports) {
            if (r.res.total_rays_per_solver == 0 || r.res.right.hits == 0) {
                std::fprintf(stderr, "VERIFY FAILED: empty render on %s\n", r.slug.c_str());
                return 1;
            }
        }
        const auto& speed = reports[0];
        if (speed.res.right.solver_kernel_ms >= speed.res.left.solver_kernel_ms) {
            std::fprintf(stderr, "VERIFY FAILED: right solver (%.3fms) not faster than left (%.3fms) on Speed Gallery\n",
                         speed.res.right.solver_kernel_ms, speed.res.left.solver_kernel_ms);
            return 1;
        }
        const auto& grazing = reports[1];
        if (grazing.res.right.false_miss_pixels > grazing.res.left.false_miss_pixels) {
            std::fprintf(stderr, "VERIFY FAILED: right solver had more grazing holes (%zu > %zu)\n",
                         grazing.res.right.false_miss_pixels, grazing.res.left.false_miss_pixels);
            return 1;
        }
        const auto& heart = reports[4];
        if (heart.res.right.false_hit_pixels > heart.res.left.false_hit_pixels * 2 + 200) {
            std::fprintf(stderr, "VERIFY FAILED: right solver had excessive ghost hits on Taubin Heart (%zu vs left %zu)\n",
                         heart.res.right.false_hit_pixels, heart.res.left.false_hit_pixels);
            return 1;
        }

        // Also objectively verify the Async Pinned-Core Dual Worker Engine (Auto-80% pacing + OS CPU% telemetry)!
        ScopedHighResTimer timer_guard;
        ShowcaseConfig acfg = cfg;
        acfg.preset = ScenePreset::SPEED_GALLERY;
        acfg.pace_mode = PaceMode::AUTO_80_PCT;
        DualPinnedShowcaseEngine engine(acfg);
        engine.start();
        const auto t_start = std::chrono::steady_clock::now();
        std::vector<std::uint32_t> comp_fb;
        SolverFrameMetrics ml{}, mr{};
        while (std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count() < 2.2) {
            engine.tick_ui(false);
            engine.composite_frame(comp_fb, ml, mr);
            std::this_thread::sleep_for(std::chrono::milliseconds(16));
        }
        engine.stop();
        if (!out_dir.empty() && comp_fb.size() == static_cast<std::size_t>(cfg.width) * static_cast<std::size_t>(cfg.height)) {
            write_png_rgb(out_dir + "/00_interactive_panel_preview.png", cfg.width, cfg.height, comp_fb.data());
        }
        std::printf("\nPinned-Core Async Check (Cores L=#%d R=#%d | Auto-80%% Target=%.1f FPS):\n"
                    "  Left  (Core #%d): %5.1f FPS | Solve %5.2fms | PrimBld %4.1fms | SecBld %4.1fms | Shade %4.1fms | Frame %5.2fms | OS CPU %5.1f%%\n"
                    "  Right (Core #%d): %5.1f FPS | Solve %5.2fms | PrimBld %4.1fms | SecBld %4.1fms | Shade %4.1fms | Frame %5.2fms | OS CPU %5.1f%%\n",
                    engine.core_plan().left_core, engine.core_plan().right_core,
                    engine.snapshot_config().target_fps,
                    ml.pinned_core, ml.actual_fps, ml.solver_wall_ms, ml.prim_build_ms, ml.sec_build_ms, ml.shade_ms, ml.total_frame_ms, ml.thread_cpu_pct,
                    mr.pinned_core, mr.actual_fps, mr.solver_kernel_ms, mr.prim_build_ms, mr.sec_build_ms, mr.shade_ms, mr.total_frame_ms, mr.thread_cpu_pct);
        if (ml.hits == 0 || mr.hits == 0 || mr.solver_kernel_ms >= ml.solver_wall_ms) {
            std::fprintf(stderr, "VERIFY FAILED: pinned-core async engine check failed (L=%.2fms R=%.2fms)\n",
                         ml.solver_wall_ms, mr.solver_kernel_ms);
            return 1;
        }
        std::printf("\nVERIFY PASSED: All 5 presets + Pinned-Core Async Engine met speed & precision invariants!\n");
    }
    return 0;
}

// Shared interactive Settings Panel click & slider-drag handlers
void apply_ui_slider(
    DualPinnedShowcaseEngine& engine,
    const UiPanelLayout& L,
    UiControlId drag_id,
    int mx,
    bool& reset_auto_ema) {
    if (drag_id == UiControlId::SLIDER_FPS) {
        const double f = slider_frac_from_x(L.slider_fps_track, mx);
        const double fps = std::round(5.0 + f * 55.0);
        engine.mutate_config([fps](ShowcaseConfig& c) {
            c.pace_mode = PaceMode::FIXED_FPS;
            c.manual_target_fps = fps;
            c.target_fps = fps;
        });
    } else if (drag_id == UiControlId::SLIDER_LOAD) {
        const double f = slider_frac_from_x(L.slider_load_track, mx);
        const int mult = std::max(1, std::min(6, 1 + static_cast<int>(std::round(f * 5.0))));
        engine.mutate_config([mult](ShowcaseConfig& c) { c.workload_mult = mult; });
        reset_auto_ema = true;
    }
}

// Returns true if (mx, my) landed inside the bottom Settings Panel (consuming the click).
bool handle_ui_panel_mousedown(
    DualPinnedShowcaseEngine& engine,
    UiInteractionState& ui,
    int W, int H, int mx, int my,
    bool& save_png_req,
    bool& reset_auto_ema) {
    if (W < 1040) return false;
    const UiPanelLayout L = UiPanelLayout::compute(W, H);
    if (!L.panel.contains(mx, my)) return false;

    const UiControlId hit = L.hit_test(mx, my);
    ui.hover = hit;
    switch (hit) {
        case UiControlId::PRESET_1:
            engine.mutate_config([](ShowcaseConfig& c) { c.preset = ScenePreset::SPEED_GALLERY; c.diff_microscope = false; c.cam_yaw = c.cam_pitch = 0.0; });
            reset_auto_ema = true;
            break;
        case UiControlId::PRESET_2:
            engine.mutate_config([](ShowcaseConfig& c) { c.preset = ScenePreset::GRAZING_RIM; c.diff_microscope = true; c.cam_yaw = c.cam_pitch = 0.0; });
            reset_auto_ema = true;
            break;
        case UiControlId::PRESET_3:
            engine.mutate_config([](ShowcaseConfig& c) { c.preset = ScenePreset::DEEP_SPACE_CAD; c.diff_microscope = true; c.cam_yaw = c.cam_pitch = 0.0; });
            reset_auto_ema = true;
            break;
        case UiControlId::PRESET_4:
            engine.mutate_config([](ShowcaseConfig& c) { c.preset = ScenePreset::SEXTIC_STAR; c.diff_microscope = false; c.cam_yaw = c.cam_pitch = 0.0; });
            reset_auto_ema = true;
            break;
        case UiControlId::PRESET_5:
            engine.mutate_config([](ShowcaseConfig& c) { c.preset = ScenePreset::SEXTIC_HEART; c.diff_microscope = false; c.cam_yaw = c.cam_pitch = 0.0; });
            reset_auto_ema = true;
            break;
        case UiControlId::LEFT_SOLVER:
            engine.mutate_config([](ShowcaseConfig& c) { c.left_solver = next_available_solver(c.left_solver); });
            reset_auto_ema = true;
            break;
        case UiControlId::RIGHT_SOLVER:
            engine.mutate_config([](ShowcaseConfig& c) { c.right_solver = next_available_solver(c.right_solver); });
            reset_auto_ema = true;
            break;
        case UiControlId::TOGGLE_DIFF:
            engine.mutate_config([](ShowcaseConfig& c) { c.diff_microscope = !c.diff_microscope; });
            reset_auto_ema = true;
            break;
        case UiControlId::TOGGLE_HEAT:
            engine.mutate_config([](ShowcaseConfig& c) { c.stage_heatmap = !c.stage_heatmap; });
            break;
        case UiControlId::CYCLE_RES:
            engine.mutate_config([](ShowcaseConfig& c) { c.render_scale = (c.render_scale + 1) % 3; });
            reset_auto_ema = true;
            break;
        case UiControlId::CYCLE_VIEW:
            engine.mutate_config([](ShowcaseConfig& c) {
                if (c.split_mode) { c.split_mode = false; c.fullscreen_right = true; }
                else if (c.fullscreen_right) { c.fullscreen_right = false; }
                else { c.split_mode = true; }
            });
            break;
        case UiControlId::TOGGLE_PAUSE:
            engine.mutate_config([](ShowcaseConfig& c) { c.paused = !c.paused; });
            break;
        case UiControlId::PACE_AUTO:
            engine.mutate_config([](ShowcaseConfig& c) { c.pace_mode = PaceMode::AUTO_80_PCT; });
            reset_auto_ema = true;
            break;
        case UiControlId::PACE_FIXED:
            engine.mutate_config([](ShowcaseConfig& c) {
                c.pace_mode = PaceMode::FIXED_FPS;
                c.manual_target_fps = std::max(5.0, std::min(60.0, std::round(c.target_fps)));
                c.target_fps = c.manual_target_fps;
            });
            break;
        case UiControlId::PACE_UNCAPPED:
            engine.mutate_config([](ShowcaseConfig& c) { c.pace_mode = PaceMode::UNCAPPED; });
            break;
        case UiControlId::SLIDER_FPS:
        case UiControlId::SLIDER_LOAD:
            ui.active_drag = hit;
            apply_ui_slider(engine, L, hit, mx, reset_auto_ema);
            break;
        case UiControlId::TOGGLE_GLASS:
            engine.mutate_config([](ShowcaseConfig& c) { c.enable_glass = !c.enable_glass; });
            reset_auto_ema = true;
            break;
        case UiControlId::TOGGLE_REFL:
            engine.mutate_config([](ShowcaseConfig& c) {
                c.optics_mode = (c.optics_mode + 1) % 3;
                c.enable_reflections = (c.optics_mode > 0);
            });
            reset_auto_ema = true;
            break;
        case UiControlId::BTN_SAVE_PNG:
            save_png_req = true;
            ui.save_flash_frames = 24;
            break;
        default:
            break;
    }
    return true;
}

#if defined(SHOWCASE_GUI_WIN32)

struct Win32AppState {
    DualPinnedShowcaseEngine* engine = nullptr;
    int width = 1280;
    int height = 720;
    bool running = true;
    bool dragging_split = false;
    bool dragging_orbit = false;
    int last_mx = 0, last_my = 0;
    bool save_png_req = false;
    bool reset_auto_ema = false;
    UiInteractionState ui{};
};

inline void win32_map_mouse_to_fb(HWND hwnd, int fb_w, int fb_h, LPARAM lParam, int& out_x, int& out_y) {
    RECT rc{};
    GetClientRect(hwnd, &rc);
    const int cw = std::max(1, static_cast<int>(rc.right - rc.left));
    const int ch = std::max(1, static_cast<int>(rc.bottom - rc.top));
    const int raw_x = static_cast<int>(static_cast<short>(LOWORD(lParam)));
    const int raw_y = static_cast<int>(static_cast<short>(HIWORD(lParam)));
    out_x = raw_x * fb_w / cw;
    out_y = raw_y * fb_h / ch;
}

LRESULT CALLBACK showcase_wndproc(HWND hwnd, UINT msg, WPARAM wParam, LPARAM lParam) {
    auto* st = reinterpret_cast<Win32AppState*>(GetWindowLongPtrA(hwnd, GWLP_USERDATA));
    if (!st || !st->engine) return DefWindowProcA(hwnd, msg, wParam, lParam);

    switch (msg) {
        case WM_CLOSE:
        case WM_DESTROY:
            st->running = false;
            PostQuitMessage(0);
            return 0;
        case WM_LBUTTONDOWN: {
            int mx = 0, my = 0;
            win32_map_mouse_to_fb(hwnd, st->width, st->height, lParam, mx, my);
            if (handle_ui_panel_mousedown(
                    *st->engine, st->ui, st->width, st->height, mx, my,
                    st->save_png_req, st->reset_auto_ema)) {
                if (st->ui.active_drag != UiControlId::NONE) SetCapture(hwnd);
                return 0;
            }
            st->dragging_split = true;
            st->engine->mutate_config([&](ShowcaseConfig& c) {
                c.split_mode = true;
                c.split_frac = std::max(0.02, std::min(0.98, static_cast<double>(mx) / st->width));
            });
            SetCapture(hwnd);
            return 0;
        }
        case WM_LBUTTONUP:
            st->dragging_split = false;
            st->ui.active_drag = UiControlId::NONE;
            ReleaseCapture();
            return 0;
        case WM_RBUTTONDOWN: {
            int mx = 0, my = 0;
            win32_map_mouse_to_fb(hwnd, st->width, st->height, lParam, mx, my);
            if (my >= st->height - kSettingsPanelHeight) return 0;
            st->dragging_orbit = true;
            st->last_mx = mx;
            st->last_my = my;
            SetCapture(hwnd);
            return 0;
        }
        case WM_RBUTTONUP:
            st->dragging_orbit = false;
            ReleaseCapture();
            return 0;
        case WM_MOUSEMOVE: {
            int mx = 0, my = 0;
            win32_map_mouse_to_fb(hwnd, st->width, st->height, lParam, mx, my);
            st->ui.mouse_x = mx;
            st->ui.mouse_y = my;
            if (st->ui.active_drag != UiControlId::NONE) {
                const UiPanelLayout L = UiPanelLayout::compute(st->width, st->height);
                apply_ui_slider(*st->engine, L, st->ui.active_drag, mx, st->reset_auto_ema);
            } else if (st->dragging_split) {
                st->engine->mutate_config([&](ShowcaseConfig& c) {
                    c.split_frac = std::max(0.02, std::min(0.98, static_cast<double>(mx) / st->width));
                });
            } else if (st->dragging_orbit) {
                const double dyaw = static_cast<double>(mx - st->last_mx) * 0.006;
                const double dpitch = static_cast<double>(my - st->last_my) * 0.006;
                st->last_mx = mx;
                st->last_my = my;
                st->engine->mutate_config([&](ShowcaseConfig& c) {
                    c.cam_yaw += dyaw;
                    c.cam_pitch += dpitch;
                });
            } else if (st->width >= 1040) {
                const UiPanelLayout L = UiPanelLayout::compute(st->width, st->height);
                st->ui.hover = L.hit_test(mx, my);
            }
            return 0;
        }
        case WM_KEYDOWN:
            switch (wParam) {
                case VK_ESCAPE: case 'Q':
                    st->running = false;
                    PostQuitMessage(0);
                    break;
                case '1':
                    st->engine->mutate_config([](ShowcaseConfig& c) { c.preset = ScenePreset::SPEED_GALLERY; c.diff_microscope = false; c.cam_yaw = c.cam_pitch = 0.0; });
                    st->reset_auto_ema = true;
                    break;
                case '2':
                    st->engine->mutate_config([](ShowcaseConfig& c) { c.preset = ScenePreset::GRAZING_RIM; c.diff_microscope = true; c.cam_yaw = c.cam_pitch = 0.0; });
                    st->reset_auto_ema = true;
                    break;
                case '3':
                    st->engine->mutate_config([](ShowcaseConfig& c) { c.preset = ScenePreset::DEEP_SPACE_CAD; c.diff_microscope = true; c.cam_yaw = c.cam_pitch = 0.0; });
                    st->reset_auto_ema = true;
                    break;
                case '4':
                    st->engine->mutate_config([](ShowcaseConfig& c) { c.preset = ScenePreset::SEXTIC_STAR; c.diff_microscope = false; c.cam_yaw = c.cam_pitch = 0.0; });
                    st->reset_auto_ema = true;
                    break;
                case '5':
                    st->engine->mutate_config([](ShowcaseConfig& c) { c.preset = ScenePreset::SEXTIC_HEART; c.diff_microscope = false; c.cam_yaw = c.cam_pitch = 0.0; });
                    st->reset_auto_ema = true;
                    break;
                case 'L':
                    st->engine->mutate_config([](ShowcaseConfig& c) { c.left_solver = next_available_solver(c.left_solver); });
                    st->reset_auto_ema = true;
                    break;
                case 'R':
                    st->engine->mutate_config([](ShowcaseConfig& c) { c.right_solver = next_available_solver(c.right_solver); });
                    st->reset_auto_ema = true;
                    break;
                case 'F':
                    st->engine->mutate_config([](ShowcaseConfig& c) {
                        if (c.pace_mode == PaceMode::AUTO_80_PCT) {
                            c.pace_mode = PaceMode::FIXED_FPS;
                            c.manual_target_fps = step_target_fps(c.target_fps, 0);
                            c.target_fps = c.manual_target_fps;
                        } else if (c.pace_mode == PaceMode::FIXED_FPS) {
                            c.pace_mode = PaceMode::UNCAPPED;
                        } else {
                            c.pace_mode = PaceMode::AUTO_80_PCT;
                        }
                    });
                    st->reset_auto_ema = true;
                    break;
                case 'U':
                    st->engine->mutate_config([](ShowcaseConfig& c) {
                        c.pace_mode = (c.pace_mode == PaceMode::UNCAPPED) ? PaceMode::AUTO_80_PCT : PaceMode::UNCAPPED;
                    });
                    st->reset_auto_ema = true;
                    break;
                case VK_UP:
                    st->engine->mutate_config([](ShowcaseConfig& c) {
                        c.pace_mode = PaceMode::FIXED_FPS;
                        c.manual_target_fps = step_target_fps(c.target_fps, +1);
                        c.target_fps = c.manual_target_fps;
                    });
                    break;
                case VK_DOWN:
                    st->engine->mutate_config([](ShowcaseConfig& c) {
                        c.pace_mode = PaceMode::FIXED_FPS;
                        c.manual_target_fps = step_target_fps(c.target_fps, -1);
                        c.target_fps = c.manual_target_fps;
                    });
                    break;
                case 'M':
                    st->engine->mutate_config([](ShowcaseConfig& c) { c.diff_microscope = !c.diff_microscope; });
                    st->reset_auto_ema = true;
                    break;
                case 'H':
                    st->engine->mutate_config([](ShowcaseConfig& c) { c.stage_heatmap = !c.stage_heatmap; });
                    break;
                case 'B':
                    st->engine->mutate_config([](ShowcaseConfig& c) {
                        c.optics_mode = (c.optics_mode + 1) % 3;
                        c.enable_reflections = (c.optics_mode > 0);
                    });
                    st->reset_auto_ema = true;
                    break;
                case 'G':
                    st->engine->mutate_config([](ShowcaseConfig& c) { c.enable_glass = !c.enable_glass; });
                    st->reset_auto_ema = true;
                    break;
                case 'V':
                    st->engine->mutate_config([](ShowcaseConfig& c) { c.render_scale = (c.render_scale + 1) % 3; });
                    st->reset_auto_ema = true;
                    break;
                case VK_TAB:
                    st->engine->mutate_config([](ShowcaseConfig& c) {
                        if (c.split_mode) { c.split_mode = false; c.fullscreen_right = true; }
                        else if (c.fullscreen_right) { c.fullscreen_right = false; }
                        else { c.split_mode = true; }
                    });
                    break;
                case VK_SPACE: case 'P':
                    st->engine->mutate_config([](ShowcaseConfig& c) { c.paused = !c.paused; });
                    break;
                case VK_OEM_PLUS: case VK_ADD:
                    st->engine->mutate_config([](ShowcaseConfig& c) { c.workload_mult = std::min(8, c.workload_mult + 1); });
                    st->reset_auto_ema = true;
                    break;
                case VK_OEM_MINUS: case VK_SUBTRACT:
                    st->engine->mutate_config([](ShowcaseConfig& c) { c.workload_mult = std::max(1, c.workload_mult - 1); });
                    st->reset_auto_ema = true;
                    break;
                case 'S':
                    st->save_png_req = true;
                    break;
                default: break;
            }
            return 0;
        default:
            return DefWindowProcA(hwnd, msg, wParam, lParam);
    }
}

int run_gui_win32(const ShowcaseConfig& init_cfg) {
    ScopedHighResTimer timer_guard;
    DualPinnedShowcaseEngine engine(init_cfg);
    pin_current_thread_to_core(engine.core_plan().ui_core);

    Win32AppState st;
    st.engine = &engine;
    st.width = init_cfg.width;
    st.height = init_cfg.height;

    WNDCLASSA wc{};
    wc.lpfnWndProc = showcase_wndproc;
    wc.hInstance = GetModuleHandleA(nullptr);
    wc.lpszClassName = "PolyppRaytraceShowcase";
    wc.hCursor = LoadCursor(nullptr, IDC_ARROW);
    RegisterClassA(&wc);

    char title[256];
    std::snprintf(title, sizeof(title),
                  "polypp Ray-Tracing Showcase | Pinned Cores: UI=#%d  Left=#%d  Right=#%d (1280x720)",
                  engine.core_plan().ui_core, engine.core_plan().left_core, engine.core_plan().right_core);

    RECT wr{0, 0, init_cfg.width, init_cfg.height};
    AdjustWindowRect(&wr, WS_OVERLAPPEDWINDOW, FALSE);
    HWND hwnd = CreateWindowExA(
        0, wc.lpszClassName, title,
        WS_OVERLAPPEDWINDOW | WS_VISIBLE,
        CW_USEDEFAULT, CW_USEDEFAULT, wr.right - wr.left, wr.bottom - wr.top,
        nullptr, nullptr, wc.hInstance, nullptr);
    if (!hwnd) return 1;
    SetWindowLongPtrA(hwnd, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(&st));

    BITMAPINFO bmi{};
    bmi.bmiHeader.biSize = sizeof(BITMAPINFOHEADER);
    bmi.bmiHeader.biWidth = init_cfg.width;
    bmi.bmiHeader.biHeight = -init_cfg.height; // top-down DIB
    bmi.bmiHeader.biPlanes = 1;
    bmi.bmiHeader.biBitCount = 32;
    bmi.bmiHeader.biCompression = BI_RGB;

    engine.start();

    std::vector<std::uint32_t> composite_fb;
    SolverFrameMetrics ml{}, mr{};
    HDC hdc = GetDC(hwnd);
    int shot_idx = 0;

    // Locked 60 Hz UI presenter loop (Core #0 stays <3% CPU, split-screen drag is instant 60 Hz!)
    constexpr auto kUiPeriod = std::chrono::microseconds(16667);
    auto next_present = std::chrono::steady_clock::now();

    while (st.running) {
        MSG msg;
        while (PeekMessageA(&msg, nullptr, 0, 0, PM_REMOVE)) {
            if (msg.message == WM_QUIT) st.running = false;
            TranslateMessage(&msg);
            DispatchMessageA(&msg);
        }
        if (!st.running) break;

        engine.tick_ui(st.reset_auto_ema);
        st.reset_auto_ema = false;

        if (st.ui.save_flash_frames > 0) --st.ui.save_flash_frames;
        engine.composite_frame(composite_fb, ml, mr, &st.ui);
        RECT rc{};
        GetClientRect(hwnd, &rc);
        const int cw = std::max(1, static_cast<int>(rc.right - rc.left));
        const int ch = std::max(1, static_cast<int>(rc.bottom - rc.top));
        StretchDIBits(hdc, 0, 0, cw, ch, 0, 0, init_cfg.width, init_cfg.height,
                      composite_fb.data(), &bmi, DIB_RGB_COLORS, SRCCOPY);

        if (st.save_png_req) {
            st.save_png_req = false;
            char name[128];
            std::snprintf(name, sizeof(name), "polypp_showcase_%03d.png", ++shot_idx);
            write_png_rgb(name, init_cfg.width, init_cfg.height, composite_fb.data());
            std::printf("Saved screenshot: %s\n", name);
        }

        next_present += kUiPeriod;
        const auto now = std::chrono::steady_clock::now();
        if (next_present < now) next_present = now + kUiPeriod;
        precise_sleep_until(next_present);
    }

    engine.stop();
    ReleaseDC(hwnd, hdc);
    DestroyWindow(hwnd);
    return 0;
}

#elif defined(SHOWCASE_GUI_X11)

int run_gui_x11(const ShowcaseConfig& init_cfg) {
    Display* dpy = XOpenDisplay(nullptr);
    if (!dpy) {
        std::fprintf(stderr, "Cannot open X11 display (set DISPLAY=:0 on WSLg or pass --headless).\n");
        return 1;
    }

    DualPinnedShowcaseEngine engine(init_cfg);
    pin_current_thread_to_core(engine.core_plan().ui_core);

    const int scr = DefaultScreen(dpy);
    Visual* vis = DefaultVisual(dpy, scr);
    int depth = DefaultDepth(dpy, scr);
    XVisualInfo vinfo{};
    Colormap cmap = DefaultColormap(dpy, scr);
    bool custom_cmap = false;
    if (XMatchVisualInfo(dpy, scr, 24, TrueColor, &vinfo)) {
        vis = vinfo.visual;
        depth = vinfo.depth;
        cmap = XCreateColormap(dpy, RootWindow(dpy, scr), vis, AllocNone);
        custom_cmap = true;
    }

    XSetWindowAttributes swa{};
    swa.colormap = cmap;
    swa.background_pixel = 0xFF0A0E16u;
    swa.border_pixel = 0;
    swa.event_mask = StructureNotifyMask | ExposureMask | KeyPressMask |
                     ButtonPressMask | ButtonReleaseMask | PointerMotionMask;
    Window win = XCreateWindow(
        dpy, RootWindow(dpy, scr), 60, 60,
        static_cast<unsigned>(init_cfg.width), static_cast<unsigned>(init_cfg.height), 0,
        depth, InputOutput, vis,
        CWColormap | CWBackPixel | CWBorderPixel | CWEventMask, &swa);

    char title[256];
    std::snprintf(title, sizeof(title),
                  "polypp Ray-Tracing Showcase | Pinned Cores: UI=#%d  Left=#%d  Right=#%d",
                  engine.core_plan().ui_core, engine.core_plan().left_core, engine.core_plan().right_core);
    XStoreName(dpy, win, title);

    // Explicit WM_CLASS & WM_NORMAL_HINTS (critical for WSLg Weston/XWayland RAIL compositor!)
    XClassHint* ch = XAllocClassHint();
    if (ch) {
        ch->res_name = const_cast<char*>("polypp_showcase");
        ch->res_class = const_cast<char*>("PolyppShowcase");
        XSetClassHint(dpy, win, ch);
        XFree(ch);
    }
    XSizeHints* sh = XAllocSizeHints();
    if (sh) {
        sh->flags = PSize | PMinSize | PMaxSize;
        sh->width = sh->min_width = sh->max_width = init_cfg.width;
        sh->height = sh->min_height = sh->max_height = init_cfg.height;
        XSetWMNormalHints(dpy, win, sh);
        XFree(sh);
    }

    Atom wm_delete = XInternAtom(dpy, "WM_DELETE_WINDOW", False);
    XSetWMProtocols(dpy, win, &wm_delete, 1);
    XMapRaised(dpy, win);
    XSync(dpy, False);

    GC gc = XCreateGC(dpy, win, 0, nullptr);

    engine.start();

    std::vector<std::uint32_t> fb(
        static_cast<std::size_t>(init_cfg.width) * static_cast<std::size_t>(init_cfg.height),
        pack_bgra(10, 14, 22));
    XImage* ximg = XCreateImage(
        dpy, vis, static_cast<unsigned>(depth), ZPixmap, 0,
        reinterpret_cast<char*>(fb.data()),
        static_cast<unsigned>(init_cfg.width), static_cast<unsigned>(init_cfg.height),
        32, init_cfg.width * 4);
    SolverFrameMetrics ml{}, mr{};
    bool running = true;
    bool drag_split = false, drag_orbit = false;
    bool reset_auto_ema = false;
    bool save_png_req = false;
    UiInteractionState ui{};
    int last_mx = 0, last_my = 0;
    int shot_idx = 0;

    // 30 Hz X11 present cap prevents flooding XWayland Unix socket with 3.7 MB raw frames
    constexpr auto kUiPeriod = std::chrono::microseconds(33333);
    auto next_present = std::chrono::steady_clock::now();

    while (running) {
        while (XPending(dpy) > 0) {
            XEvent ev;
            XNextEvent(dpy, &ev);
            if (ev.type == ClientMessage && static_cast<Atom>(ev.xclient.data.l[0]) == wm_delete) {
                running = false;
            } else if (ev.type == ButtonPress) {
                const int mx = ev.xbutton.x;
                const int my = ev.xbutton.y;
                if (ev.xbutton.button == Button1) {
                    if (handle_ui_panel_mousedown(
                            engine, ui, init_cfg.width, init_cfg.height, mx, my,
                            save_png_req, reset_auto_ema)) {
                        // Handled by clickable Settings Panel (buttons / sliders)
                    } else {
                        drag_split = true;
                        engine.mutate_config([&](ShowcaseConfig& c) {
                            c.split_mode = true;
                            c.split_frac = std::max(0.02, std::min(0.98, static_cast<double>(mx) / init_cfg.width));
                        });
                    }
                } else if (ev.xbutton.button == Button3) {
                    if (my < init_cfg.height - kSettingsPanelHeight) {
                        drag_orbit = true;
                        last_mx = mx;
                        last_my = my;
                    }
                }
            } else if (ev.type == ButtonRelease) {
                drag_split = false;
                drag_orbit = false;
                ui.active_drag = UiControlId::NONE;
            } else if (ev.type == MotionNotify) {
                const int mx = ev.xmotion.x;
                const int my = ev.xmotion.y;
                ui.mouse_x = mx;
                ui.mouse_y = my;
                if (ui.active_drag != UiControlId::NONE) {
                    const UiPanelLayout L = UiPanelLayout::compute(init_cfg.width, init_cfg.height);
                    apply_ui_slider(engine, L, ui.active_drag, mx, reset_auto_ema);
                } else if (drag_split) {
                    engine.mutate_config([&](ShowcaseConfig& c) {
                        c.split_frac = std::max(0.02, std::min(0.98, static_cast<double>(mx) / init_cfg.width));
                    });
                } else if (drag_orbit) {
                    const double dyaw = static_cast<double>(mx - last_mx) * 0.006;
                    const double dpitch = static_cast<double>(my - last_my) * 0.006;
                    last_mx = mx;
                    last_my = my;
                    engine.mutate_config([&](ShowcaseConfig& c) { c.cam_yaw += dyaw; c.cam_pitch += dpitch; });
                } else if (init_cfg.width >= 1040) {
                    const UiPanelLayout L = UiPanelLayout::compute(init_cfg.width, init_cfg.height);
                    ui.hover = L.hit_test(mx, my);
                }
            } else if (ev.type == KeyPress) {
                const KeySym ks = XLookupKeysym(&ev.xkey, 0);
                if (ks == XK_Escape || ks == XK_q || ks == XK_Q) running = false;
                else if (ks == XK_1) { engine.mutate_config([](ShowcaseConfig& c) { c.preset = ScenePreset::SPEED_GALLERY; c.diff_microscope = false; c.cam_yaw = c.cam_pitch = 0.0; }); reset_auto_ema = true; }
                else if (ks == XK_2) { engine.mutate_config([](ShowcaseConfig& c) { c.preset = ScenePreset::GRAZING_RIM; c.diff_microscope = true; c.cam_yaw = c.cam_pitch = 0.0; }); reset_auto_ema = true; }
                else if (ks == XK_3) { engine.mutate_config([](ShowcaseConfig& c) { c.preset = ScenePreset::DEEP_SPACE_CAD; c.diff_microscope = true; c.cam_yaw = c.cam_pitch = 0.0; }); reset_auto_ema = true; }
                else if (ks == XK_4) { engine.mutate_config([](ShowcaseConfig& c) { c.preset = ScenePreset::SEXTIC_STAR; c.diff_microscope = false; c.cam_yaw = c.cam_pitch = 0.0; }); reset_auto_ema = true; }
                else if (ks == XK_5) { engine.mutate_config([](ShowcaseConfig& c) { c.preset = ScenePreset::SEXTIC_HEART; c.diff_microscope = false; c.cam_yaw = c.cam_pitch = 0.0; }); reset_auto_ema = true; }
                else if (ks == XK_l || ks == XK_L) { engine.mutate_config([](ShowcaseConfig& c) { c.left_solver = next_available_solver(c.left_solver); }); reset_auto_ema = true; }
                else if (ks == XK_r || ks == XK_R) { engine.mutate_config([](ShowcaseConfig& c) { c.right_solver = next_available_solver(c.right_solver); }); reset_auto_ema = true; }
                else if (ks == XK_f || ks == XK_F) {
                    engine.mutate_config([](ShowcaseConfig& c) {
                        if (c.pace_mode == PaceMode::AUTO_80_PCT) { c.pace_mode = PaceMode::FIXED_FPS; c.manual_target_fps = step_target_fps(c.target_fps, 0); c.target_fps = c.manual_target_fps; }
                        else if (c.pace_mode == PaceMode::FIXED_FPS) c.pace_mode = PaceMode::UNCAPPED;
                        else c.pace_mode = PaceMode::AUTO_80_PCT;
                    });
                    reset_auto_ema = true;
                }
                else if (ks == XK_u || ks == XK_U) {
                    engine.mutate_config([](ShowcaseConfig& c) {
                        c.pace_mode = (c.pace_mode == PaceMode::UNCAPPED) ? PaceMode::AUTO_80_PCT : PaceMode::UNCAPPED;
                    });
                    reset_auto_ema = true;
                }
                else if (ks == XK_Up) engine.mutate_config([](ShowcaseConfig& c) { c.pace_mode = PaceMode::FIXED_FPS; c.manual_target_fps = step_target_fps(c.target_fps, +1); c.target_fps = c.manual_target_fps; });
                else if (ks == XK_Down) engine.mutate_config([](ShowcaseConfig& c) { c.pace_mode = PaceMode::FIXED_FPS; c.manual_target_fps = step_target_fps(c.target_fps, -1); c.target_fps = c.manual_target_fps; });
                else if (ks == XK_m || ks == XK_M) { engine.mutate_config([](ShowcaseConfig& c) { c.diff_microscope = !c.diff_microscope; }); reset_auto_ema = true; }
                else if (ks == XK_h || ks == XK_H) engine.mutate_config([](ShowcaseConfig& c) { c.stage_heatmap = !c.stage_heatmap; });
                else if (ks == XK_b || ks == XK_B) {
                    engine.mutate_config([](ShowcaseConfig& c) {
                        c.optics_mode = (c.optics_mode + 1) % 3;
                        c.enable_reflections = (c.optics_mode > 0);
                    });
                    reset_auto_ema = true;
                }
                else if (ks == XK_g || ks == XK_G) { engine.mutate_config([](ShowcaseConfig& c) { c.enable_glass = !c.enable_glass; }); reset_auto_ema = true; }
                else if (ks == XK_v || ks == XK_V) { engine.mutate_config([](ShowcaseConfig& c) { c.render_scale = (c.render_scale + 1) % 3; }); reset_auto_ema = true; }
                else if (ks == XK_Tab) engine.mutate_config([](ShowcaseConfig& c) {
                    if (c.split_mode) { c.split_mode = false; c.fullscreen_right = true; }
                    else if (c.fullscreen_right) { c.fullscreen_right = false; }
                    else { c.split_mode = true; }
                });
                else if (ks == XK_space || ks == XK_p || ks == XK_P) engine.mutate_config([](ShowcaseConfig& c) { c.paused = !c.paused; });
                else if (ks == XK_plus || ks == XK_equal) { engine.mutate_config([](ShowcaseConfig& c) { c.workload_mult = std::min(8, c.workload_mult + 1); }); reset_auto_ema = true; }
                else if (ks == XK_minus) { engine.mutate_config([](ShowcaseConfig& c) { c.workload_mult = std::max(1, c.workload_mult - 1); }); reset_auto_ema = true; }
                else if (ks == XK_s || ks == XK_S) {
                    save_png_req = true;
                    ui.save_flash_frames = 24;
                }
            }
        }
        if (!running) break;

        engine.tick_ui(reset_auto_ema);
        reset_auto_ema = false;
        if (ui.save_flash_frames > 0) --ui.save_flash_frames;
        engine.composite_frame(fb, ml, mr, &ui);

        if (ximg) {
            ximg->data = reinterpret_cast<char*>(fb.data());
            XPutImage(dpy, win, gc, ximg, 0, 0, 0, 0,
                      static_cast<unsigned>(init_cfg.width), static_cast<unsigned>(init_cfg.height));
            XSync(dpy, False);
        }

        if (save_png_req) {
            save_png_req = false;
            char name[128];
            std::snprintf(name, sizeof(name), "polypp_showcase_%03d.png", ++shot_idx);
            std::string save_path = name;
            if (const char* home = std::getenv("HOME")) {
                const std::filesystem::path desktop = std::filesystem::path(home) / "Desktop";
                std::error_code ec;
                if (std::filesystem::is_directory(desktop, ec)) {
                    save_path = (desktop / name).string();
                }
            }
            write_png_rgb(save_path, init_cfg.width, init_cfg.height, fb.data());
            std::printf("Saved screenshot: %s\n", save_path.c_str());
        }

        next_present += kUiPeriod;
        const auto now = std::chrono::steady_clock::now();
        if (next_present < now) next_present = now + kUiPeriod;
        precise_sleep_until(next_present);
    }

    engine.stop();
    if (ximg) {
        ximg->data = nullptr;
        XDestroyImage(ximg);
    }
    XFreeGC(dpy, gc);
    XDestroyWindow(dpy, win);
    if (custom_cmap) XFreeColormap(dpy, cmap);
    XCloseDisplay(dpy);
    return 0;
}

#elif defined(SHOWCASE_GUI_COCOA)

int run_gui_cocoa(const ShowcaseConfig& init_cfg) {
    DualPinnedShowcaseEngine engine(init_cfg);
    pin_current_thread_to_core(engine.core_plan().ui_core);
    engine.start();

    char title[256];
    std::snprintf(title, sizeof(title),
                  "polypp Ray-Tracing Showcase | Pinned Cores: UI=#%d  Left=#%d  Right=#%d (%dx%d)",
                  engine.core_plan().ui_core, engine.core_plan().left_core,
                  engine.core_plan().right_core, init_cfg.width, init_cfg.height);

    bool running = true;
    bool drag_split = false;
    bool drag_orbit = false;
    bool reset_auto_ema = false;
    bool save_png_req = false;
    int last_mx = 0, last_my = 0;
    int shot_idx = 0;
    UiInteractionState ui{};
    SolverFrameMetrics ml{}, mr{};

    CocoaHostCallbacks cb;
    cb.on_frame = [&](std::vector<std::uint32_t>& fb) -> bool {
        if (!running) return false;
        engine.tick_ui(reset_auto_ema);
        reset_auto_ema = false;
        if (ui.save_flash_frames > 0) --ui.save_flash_frames;
        engine.composite_frame(fb, ml, mr, &ui);
        if (save_png_req) {
            save_png_req = false;
            char name[128];
            std::snprintf(name, sizeof(name), "polypp_showcase_%03d.png", ++shot_idx);
            std::string save_path = name;
            if (const char* home = std::getenv("HOME")) {
                const std::filesystem::path desktop = std::filesystem::path(home) / "Desktop";
                std::error_code ec;
                if (std::filesystem::is_directory(desktop, ec)) {
                    save_path = (desktop / name).string();
                }
            }
            write_png_rgb(save_path, init_cfg.width, init_cfg.height, fb.data());
            std::printf("Saved screenshot: %s\n", save_path.c_str());
        }
        return true;
    };
    cb.on_mouse_down = [&](int button, int mx, int my) {
        ui.mouse_x = mx;
        ui.mouse_y = my;
        if (button == 0) {
            if (!handle_ui_panel_mousedown(
                    engine, ui, init_cfg.width, init_cfg.height, mx, my,
                    save_png_req, reset_auto_ema)) {
                drag_split = true;
                engine.mutate_config([&](ShowcaseConfig& c) {
                    c.split_mode = true;
                    c.split_frac = std::max(0.02, std::min(0.98, static_cast<double>(mx) / init_cfg.width));
                });
            }
        } else if (button == 1 && my < init_cfg.height - kSettingsPanelHeight) {
            drag_orbit = true;
            last_mx = mx;
            last_my = my;
        }
    };
    cb.on_mouse_drag = [&](int button, int mx, int my) {
        ui.mouse_x = mx;
        ui.mouse_y = my;
        if (button == 0) {
            if (ui.active_drag != UiControlId::NONE) {
                const UiPanelLayout L = UiPanelLayout::compute(init_cfg.width, init_cfg.height);
                apply_ui_slider(engine, L, ui.active_drag, mx, reset_auto_ema);
            } else if (drag_split) {
                engine.mutate_config([&](ShowcaseConfig& c) {
                    c.split_frac = std::max(0.02, std::min(0.98, static_cast<double>(mx) / init_cfg.width));
                });
            }
        } else if (button == 1 && drag_orbit) {
            const double dyaw = static_cast<double>(mx - last_mx) * 0.006;
            const double dpitch = static_cast<double>(my - last_my) * 0.006;
            last_mx = mx;
            last_my = my;
            engine.mutate_config([&](ShowcaseConfig& c) { c.cam_yaw += dyaw; c.cam_pitch += dpitch; });
        }
    };
    cb.on_mouse_up = [&](int button) {
        if (button == 0) {
            drag_split = false;
            ui.active_drag = UiControlId::NONE;
        } else if (button == 1) {
            drag_orbit = false;
        }
    };
    cb.on_mouse_move = [&](int mx, int my) {
        ui.mouse_x = mx;
        ui.mouse_y = my;
        if (init_cfg.width >= 1040) {
            const UiPanelLayout L = UiPanelLayout::compute(init_cfg.width, init_cfg.height);
            ui.hover = L.hit_test(mx, my);
        }
    };
    cb.on_key_down = [&](char ch, CocoaSpecialKey sp) {
        if (sp == CocoaSpecialKey::ESCAPE || ch == 'Q') { running = false; return; }
        if (sp == CocoaSpecialKey::TAB) {
            engine.mutate_config([](ShowcaseConfig& c) {
                if (c.split_mode) { c.split_mode = false; c.fullscreen_right = true; }
                else if (c.fullscreen_right) { c.fullscreen_right = false; }
                else { c.split_mode = true; }
            });
            return;
        }
        if (sp == CocoaSpecialKey::SPACE || ch == 'P') { engine.mutate_config([](ShowcaseConfig& c) { c.paused = !c.paused; }); return; }
        if (sp == CocoaSpecialKey::UP) { engine.mutate_config([](ShowcaseConfig& c) { c.pace_mode = PaceMode::FIXED_FPS; c.manual_target_fps = step_target_fps(c.target_fps, +1); c.target_fps = c.manual_target_fps; }); return; }
        if (sp == CocoaSpecialKey::DOWN) { engine.mutate_config([](ShowcaseConfig& c) { c.pace_mode = PaceMode::FIXED_FPS; c.manual_target_fps = step_target_fps(c.target_fps, -1); c.target_fps = c.manual_target_fps; }); return; }
        switch (ch) {
            case '1': engine.mutate_config([](ShowcaseConfig& c) { c.preset = ScenePreset::SPEED_GALLERY; c.diff_microscope = false; c.cam_yaw = c.cam_pitch = 0.0; }); reset_auto_ema = true; break;
            case '2': engine.mutate_config([](ShowcaseConfig& c) { c.preset = ScenePreset::GRAZING_RIM; c.diff_microscope = true; c.cam_yaw = c.cam_pitch = 0.0; }); reset_auto_ema = true; break;
            case '3': engine.mutate_config([](ShowcaseConfig& c) { c.preset = ScenePreset::DEEP_SPACE_CAD; c.diff_microscope = true; c.cam_yaw = c.cam_pitch = 0.0; }); reset_auto_ema = true; break;
            case '4': engine.mutate_config([](ShowcaseConfig& c) { c.preset = ScenePreset::SEXTIC_STAR; c.diff_microscope = false; c.cam_yaw = c.cam_pitch = 0.0; }); reset_auto_ema = true; break;
            case '5': engine.mutate_config([](ShowcaseConfig& c) { c.preset = ScenePreset::SEXTIC_HEART; c.diff_microscope = false; c.cam_yaw = c.cam_pitch = 0.0; }); reset_auto_ema = true; break;
            case 'L': engine.mutate_config([](ShowcaseConfig& c) { c.left_solver = next_available_solver(c.left_solver); }); reset_auto_ema = true; break;
            case 'R': engine.mutate_config([](ShowcaseConfig& c) { c.right_solver = next_available_solver(c.right_solver); }); reset_auto_ema = true; break;
            case 'F': engine.mutate_config([](ShowcaseConfig& c) {
                if (c.pace_mode == PaceMode::AUTO_80_PCT) { c.pace_mode = PaceMode::FIXED_FPS; c.manual_target_fps = step_target_fps(c.target_fps, 0); c.target_fps = c.manual_target_fps; }
                else if (c.pace_mode == PaceMode::FIXED_FPS) c.pace_mode = PaceMode::UNCAPPED;
                else c.pace_mode = PaceMode::AUTO_80_PCT;
            }); reset_auto_ema = true; break;
            case 'U': engine.mutate_config([](ShowcaseConfig& c) { c.pace_mode = (c.pace_mode == PaceMode::UNCAPPED) ? PaceMode::AUTO_80_PCT : PaceMode::UNCAPPED; }); reset_auto_ema = true; break;
            case 'M': engine.mutate_config([](ShowcaseConfig& c) { c.diff_microscope = !c.diff_microscope; }); reset_auto_ema = true; break;
            case 'H': engine.mutate_config([](ShowcaseConfig& c) { c.stage_heatmap = !c.stage_heatmap; }); break;
            case 'B': engine.mutate_config([](ShowcaseConfig& c) { c.optics_mode = (c.optics_mode + 1) % 3; c.enable_reflections = (c.optics_mode > 0); }); reset_auto_ema = true; break;
            case 'G': engine.mutate_config([](ShowcaseConfig& c) { c.enable_glass = !c.enable_glass; }); reset_auto_ema = true; break;
            case 'V': engine.mutate_config([](ShowcaseConfig& c) { c.render_scale = (c.render_scale + 1) % 3; }); reset_auto_ema = true; break;
            case '+': case '=': engine.mutate_config([](ShowcaseConfig& c) { c.workload_mult = std::min(8, c.workload_mult + 1); }); reset_auto_ema = true; break;
            case '-': engine.mutate_config([](ShowcaseConfig& c) { c.workload_mult = std::max(1, c.workload_mult - 1); }); reset_auto_ema = true; break;
            case 'S': save_png_req = true; ui.save_flash_frames = 24; break;
            default: break;
        }
    };

    const int rc = run_cocoa_window(init_cfg.width, init_cfg.height, title, std::move(cb));
    engine.stop();
    return rc;
}
#endif

SolverKind parse_solver_arg(const std::string& s, SolverKind fallback) {
    for (int i = 0; i < static_cast<int>(SolverKind::COUNT); ++i) {
        const auto k = static_cast<SolverKind>(i);
        if (s == solver_short_id(k) && solver_is_available(k)) return k;
    }
    return fallback;
}

} // namespace

int main(int argc, char** argv) {
    ShowcaseConfig cfg;
    bool headless = false;
    bool verify = false;
    std::string out_dir;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--headless") headless = true;
        else if (a == "--verify") verify = true;
        else if (a == "--out-dir" && i + 1 < argc) out_dir = argv[++i];
        else if (a == "--width" && i + 1 < argc) cfg.width = std::max(160, std::atoi(argv[++i]));
        else if (a == "--height" && i + 1 < argc) cfg.height = std::max(120, std::atoi(argv[++i]));
        else if (a == "--left" && i + 1 < argc) cfg.left_solver = parse_solver_arg(argv[++i], cfg.left_solver);
        else if (a == "--right" && i + 1 < argc) cfg.right_solver = parse_solver_arg(argv[++i], cfg.right_solver);
        else if (a == "--mult" && i + 1 < argc) cfg.workload_mult = std::max(1, std::atoi(argv[++i]));
        else if (a == "--scale" && i + 1 < argc) cfg.render_scale = std::max(0, std::min(2, std::atoi(argv[++i])));
        else if (a == "--fps" && i + 1 < argc) {
            cfg.pace_mode = PaceMode::FIXED_FPS;
            cfg.manual_target_fps = std::max(5.0, std::min(120.0, std::atof(argv[++i])));
            cfg.target_fps = cfg.manual_target_fps;
        }
        else if (a == "--uncapped") cfg.pace_mode = PaceMode::UNCAPPED;
        else if (a == "--help" || a == "-h") {
            std::printf(
                "polypp Real-Time Analytical Ray-Tracing & Precision Showcase\n"
                "Usage: polypp_raytrace_showcase [options]\n"
                "  --headless          Run without GUI window and print/export benchmark frames\n"
                "  --verify            Assert speed, precision & pinned-core invariants\n"
                "  --out-dir <dir>     Export PNG comparison frames & showcase_report.json\n"
                "  --width <px>        Framebuffer width (default 1280)\n"
                "  --height <px>       Framebuffer height (default 720)\n"
                "  --left <solver>     Left solver id (yuksel_cpu_f32, ferrari_cpu_f32, polypp_cpu_f32, ...)\n"
                "  --right <solver>    Right solver id (polypp_cuda_f32, polypp_cpu_f32, polypp_cpu_f64, ...)\n"
                "  --fps <N>           Start in fixed target-FPS pacing mode (default: AUTO-80%%)\n"
                "  --uncapped          Start in uncapped independent-FPS race mode\n"
                "  --scale <0|1|2>     Internal ray-trace resolution: 0=720P, 1=540P, 2=360P (default 0)\n"
                "  --mult <k>          Multiply ray-solve passes per frame (stress workload)\n");
            return 0;
        }
    }

    if (headless) {
        return run_headless(cfg, out_dir, verify);
    }

#if defined(SHOWCASE_GUI_WIN32)
    return run_gui_win32(cfg);
#elif defined(SHOWCASE_GUI_X11)
    return run_gui_x11(cfg);
#elif defined(SHOWCASE_GUI_COCOA)
    return run_gui_cocoa(cfg);
#else
    std::printf("No GUI backend compiled; falling back to --headless.\n");
    return run_headless(cfg, out_dir, verify);
#endif
}
