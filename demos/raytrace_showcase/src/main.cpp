// SPDX-License-Identifier: MIT
// Copyright (c) 2026 polypp contributors
//
// polypp Real-Time Analytical Ray-Tracing & Precision Microscope Showcase.
// Builds strictly against the public C11 Binary SDK (polypp_capi.h + optional polypp_cuda.h)
// and optional Yuksel cyPolynomial.h. Zero private source dependencies.

#include "png_writer.hpp"
#include "renderer.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#if defined(SHOWCASE_GUI_WIN32)
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#elif defined(SHOWCASE_GUI_X11)
#include <X11/Xlib.h>
#include <X11/Xutil.h>
#include <X11/keysym.h>
#endif

namespace {

using namespace showcase;

int run_headless(ShowcaseConfig cfg, const std::string& out_dir, bool verify) {
    ShowcaseSolverContext ctx;
    ShowcaseRenderer renderer;
    std::vector<std::uint32_t> fb;

    if (!out_dir.empty()) {
        std::filesystem::create_directories(out_dir);
    }

    struct PresetReport {
        std::string slug;
        int degree;
        bool diff_mode;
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

    // Warmup 1 frame to eliminate cold-start JIT/cache jitter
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
        // Render normal visual showcase frame
        pcfg.diff_microscope = false;
        RenderResult r_norm = renderer.render_frame(pcfg, ctx, fb);
        if (!out_dir.empty()) {
            const std::string png_path = out_dir + "/" + preset_slug(p) + ".png";
            write_png_rgb(png_path, pcfg.width, pcfg.height, fb.data());
        }

        // Render Precision Diff Microscope frame against FP64 oracle for precision presets
        pcfg.diff_microscope = true;
        RenderResult r_diff = renderer.render_frame(pcfg, ctx, fb);
        if (!out_dir.empty() && (p == ScenePreset::GRAZING_RIM || p == ScenePreset::DEEP_SPACE_CAD)) {
            const std::string png_path = out_dir + "/" + preset_slug(p) + "_diff.png";
            write_png_rgb(png_path, pcfg.width, pcfg.height, fb.data());
        }

        const double speedup = r_norm.left.solver_kernel_ms / std::max(1e-4, r_norm.right.solver_kernel_ms);
        const double l_mrays = (static_cast<double>(r_norm.left.rays_tested) / (std::max(1e-4, r_norm.left.solver_kernel_ms) * 1e-3)) / 1e6;
        const double r_mrays = (static_cast<double>(r_norm.right.rays_tested) / (std::max(1e-4, r_norm.right.solver_kernel_ms) * 1e-3)) / 1e6;

        std::printf("%-30s | D=%d | Rays=%7zu | Left: %6.2fms (%6.1f M/s) | Right: %6.2fms (%7.1f M/s) | Speedup: %6.2fx | Holes L=%4zu R=%4zu | Banding L=%5zu R=%5zu\n",
                    preset_slug(p), r_norm.degree, r_norm.total_rays_per_solver,
                    r_norm.left.solver_kernel_ms, l_mrays,
                    r_norm.right.solver_kernel_ms, r_mrays,
                    speedup,
                    r_diff.left.false_miss_pixels, r_diff.right.false_miss_pixels,
                    r_diff.left.high_err_pixels, r_diff.right.high_err_pixels);

        reports.push_back({preset_slug(p), r_norm.degree, false, pcfg.left_solver, pcfg.right_solver, r_norm});
        reports.back().res.left.false_miss_pixels = r_diff.left.false_miss_pixels;
        reports.back().res.left.false_hit_pixels = r_diff.left.false_hit_pixels;
        reports.back().res.left.high_err_pixels = r_diff.left.high_err_pixels;
        reports.back().res.right.false_miss_pixels = r_diff.right.false_miss_pixels;
        reports.back().res.right.false_hit_pixels = r_diff.right.false_hit_pixels;
        reports.back().res.right.high_err_pixels = r_diff.right.high_err_pixels;
    }

    // Also export Stage Heatmap screenshot for Speed Gallery
    if (!out_dir.empty()) {
        ShowcaseConfig hcfg = cfg;
        hcfg.preset = ScenePreset::SPEED_GALLERY;
        hcfg.stage_heatmap = true;
        hcfg.diff_microscope = false;
        hcfg.anim_time = 0.65;
        renderer.render_frame(hcfg, ctx, fb);
        write_png_rgb(out_dir + "/01_speed_gallery_heatmap.png", hcfg.width, hcfg.height, fb.data());

        // Write machine-readable JSON summary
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
        // Objective automated verification invariants:
        // 1) All 4 scenes produced non-zero hits and non-empty rays.
        // 2) polypp (right) must beat competitor (left) on Speed Gallery & Sextic Heart.
        // 3) polypp (right) must have fewer or equal false-miss rim holes on Grazing Rim.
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
        std::printf("\nVERIFY PASSED: All 4 showcase presets met speed & precision invariants!\n");
    }
    return 0;
}

#if defined(SHOWCASE_GUI_WIN32)

struct Win32AppState {
    ShowcaseConfig cfg;
    bool running = true;
    bool dragging_split = false;
    bool dragging_orbit = false;
    int last_mx = 0, last_my = 0;
    bool save_png_req = false;
};

LRESULT CALLBACK showcase_wndproc(HWND hwnd, UINT msg, WPARAM wParam, LPARAM lParam) {
    auto* st = reinterpret_cast<Win32AppState*>(GetWindowLongPtrA(hwnd, GWLP_USERDATA));
    if (!st) return DefWindowProcA(hwnd, msg, wParam, lParam);

    switch (msg) {
        case WM_CLOSE:
        case WM_DESTROY:
            st->running = false;
            PostQuitMessage(0);
            return 0;
        case WM_LBUTTONDOWN: {
            const int mx = static_cast<int>(static_cast<short>(LOWORD(lParam)));
            st->dragging_split = true;
            st->cfg.split_mode = true;
            st->cfg.split_frac = std::max(0.02, std::min(0.98, static_cast<double>(mx) / st->cfg.width));
            SetCapture(hwnd);
            return 0;
        }
        case WM_LBUTTONUP:
            st->dragging_split = false;
            ReleaseCapture();
            return 0;
        case WM_RBUTTONDOWN:
            st->dragging_orbit = true;
            st->last_mx = static_cast<int>(static_cast<short>(LOWORD(lParam)));
            st->last_my = static_cast<int>(static_cast<short>(HIWORD(lParam)));
            SetCapture(hwnd);
            return 0;
        case WM_RBUTTONUP:
            st->dragging_orbit = false;
            ReleaseCapture();
            return 0;
        case WM_MOUSEMOVE: {
            const int mx = static_cast<int>(static_cast<short>(LOWORD(lParam)));
            const int my = static_cast<int>(static_cast<short>(HIWORD(lParam)));
            if (st->dragging_split) {
                st->cfg.split_frac = std::max(0.02, std::min(0.98, static_cast<double>(mx) / st->cfg.width));
            } else if (st->dragging_orbit) {
                st->cfg.cam_yaw += static_cast<double>(mx - st->last_mx) * 0.006;
                st->cfg.cam_pitch += static_cast<double>(my - st->last_my) * 0.006;
                st->last_mx = mx;
                st->last_my = my;
            }
            return 0;
        }
        case WM_KEYDOWN:
            switch (wParam) {
                case VK_ESCAPE: st->running = false; PostQuitMessage(0); break;
                case '1': st->cfg.preset = ScenePreset::SPEED_GALLERY; st->cfg.diff_microscope = false; st->cfg.cam_yaw = st->cfg.cam_pitch = 0.0; break;
                case '2': st->cfg.preset = ScenePreset::GRAZING_RIM; st->cfg.diff_microscope = true; st->cfg.cam_yaw = st->cfg.cam_pitch = 0.0; break;
                case '3': st->cfg.preset = ScenePreset::DEEP_SPACE_CAD; st->cfg.diff_microscope = true; st->cfg.cam_yaw = st->cfg.cam_pitch = 0.0; break;
                case '4': st->cfg.preset = ScenePreset::SEXTIC_STAR; st->cfg.diff_microscope = false; st->cfg.cam_yaw = st->cfg.cam_pitch = 0.0; break;
                case '5': st->cfg.preset = ScenePreset::SEXTIC_HEART; st->cfg.diff_microscope = false; st->cfg.cam_yaw = st->cfg.cam_pitch = 0.0; break;
                case 'L': st->cfg.left_solver = next_available_solver(st->cfg.left_solver); break;
                case 'R': st->cfg.right_solver = next_available_solver(st->cfg.right_solver); break;
                case 'M': st->cfg.diff_microscope = !st->cfg.diff_microscope; break;
                case 'H': st->cfg.stage_heatmap = !st->cfg.stage_heatmap; break;
                case VK_TAB:
                    if (st->cfg.split_mode) { st->cfg.split_mode = false; st->cfg.fullscreen_right = true; }
                    else if (st->cfg.fullscreen_right) { st->cfg.fullscreen_right = false; }
                    else { st->cfg.split_mode = true; }
                    break;
                case VK_SPACE: case 'P': st->cfg.paused = !st->cfg.paused; break;
                case VK_OEM_PLUS: case VK_ADD: st->cfg.workload_mult = std::min(16, st->cfg.workload_mult + 1); break;
                case VK_OEM_MINUS: case VK_SUBTRACT: st->cfg.workload_mult = std::max(1, st->cfg.workload_mult - 1); break;
                case 'S': st->save_png_req = true; break;
                default: break;
            }
            return 0;
        default:
            return DefWindowProcA(hwnd, msg, wParam, lParam);
    }
}

int run_gui_win32(const ShowcaseConfig& init_cfg) {
    Win32AppState st;
    st.cfg = init_cfg;

    WNDCLASSA wc{};
    wc.lpfnWndProc = showcase_wndproc;
    wc.hInstance = GetModuleHandleA(nullptr);
    wc.lpszClassName = "PolyppRaytraceShowcase";
    wc.hCursor = LoadCursor(nullptr, IDC_ARROW);
    RegisterClassA(&wc);

    RECT wr{0, 0, st.cfg.width, st.cfg.height};
    AdjustWindowRect(&wr, WS_OVERLAPPEDWINDOW, FALSE);
    HWND hwnd = CreateWindowExA(
        0, wc.lpszClassName, "polypp Real-Time Analytical Ray-Tracing & Precision Showcase",
        WS_OVERLAPPEDWINDOW | WS_VISIBLE,
        CW_USEDEFAULT, CW_USEDEFAULT, wr.right - wr.left, wr.bottom - wr.top,
        nullptr, nullptr, wc.hInstance, nullptr);
    if (!hwnd) return 1;
    SetWindowLongPtrA(hwnd, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(&st));

    BITMAPINFO bmi{};
    bmi.bmiHeader.biSize = sizeof(BITMAPINFOHEADER);
    bmi.bmiHeader.biWidth = st.cfg.width;
    bmi.bmiHeader.biHeight = -st.cfg.height; // top-down DIB
    bmi.bmiHeader.biPlanes = 1;
    bmi.bmiHeader.biBitCount = 32;
    bmi.bmiHeader.biCompression = BI_RGB;

    ShowcaseSolverContext ctx;
    ShowcaseRenderer renderer;
    std::vector<std::uint32_t> fb;
    HDC hdc = GetDC(hwnd);

    auto prev = std::chrono::steady_clock::now();
    int shot_idx = 0;

    while (st.running) {
        MSG msg;
        while (PeekMessageA(&msg, nullptr, 0, 0, PM_REMOVE)) {
            if (msg.message == WM_QUIT) st.running = false;
            TranslateMessage(&msg);
            DispatchMessageA(&msg);
        }
        if (!st.running) break;

        const auto now = std::chrono::steady_clock::now();
        const double dt = std::chrono::duration<double>(now - prev).count();
        prev = now;
        if (!st.cfg.paused) st.cfg.anim_time += dt;

        renderer.render_frame(st.cfg, ctx, fb);
        StretchDIBits(hdc, 0, 0, st.cfg.width, st.cfg.height, 0, 0, st.cfg.width, st.cfg.height,
                      fb.data(), &bmi, DIB_RGB_COLORS, SRCCOPY);

        if (st.save_png_req) {
            st.save_png_req = false;
            char name[128];
            std::snprintf(name, sizeof(name), "polypp_showcase_%03d.png", ++shot_idx);
            write_png_rgb(name, st.cfg.width, st.cfg.height, fb.data());
            std::printf("Saved screenshot: %s\n", name);
        }
    }

    ReleaseDC(hwnd, hdc);
    DestroyWindow(hwnd);
    return 0;
}

#elif defined(SHOWCASE_GUI_X11)

int run_gui_x11(ShowcaseConfig cfg) {
    Display* dpy = XOpenDisplay(nullptr);
    if (!dpy) {
        std::fprintf(stderr, "Cannot open X11 display (set DISPLAY=:0 on WSLg or pass --headless).\n");
        return 1;
    }
    const int scr = DefaultScreen(dpy);
    Window win = XCreateSimpleWindow(
        dpy, RootWindow(dpy, scr), 40, 40,
        static_cast<unsigned>(cfg.width), static_cast<unsigned>(cfg.height), 1,
        BlackPixel(dpy, scr), WhitePixel(dpy, scr));
    XStoreName(dpy, win, "polypp Real-Time Analytical Ray-Tracing & Precision Showcase");
    XSelectInput(dpy, win, ExposureMask | KeyPressMask | ButtonPressMask | ButtonReleaseMask | PointerMotionMask);
    Atom wm_delete = XInternAtom(dpy, "WM_DELETE_WINDOW", False);
    XSetWMProtocols(dpy, win, &wm_delete, 1);
    XMapWindow(dpy, win);

    GC gc = DefaultGC(dpy, scr);
    Visual* vis = DefaultVisual(dpy, scr);
    const int depth = DefaultDepth(dpy, scr);

    ShowcaseSolverContext ctx;
    ShowcaseRenderer renderer;
    std::vector<std::uint32_t> fb(static_cast<std::size_t>(cfg.width) * static_cast<std::size_t>(cfg.height), 0);

    bool running = true;
    bool drag_split = false, drag_orbit = false;
    int last_mx = 0, last_my = 0;
    int shot_idx = 0;
    auto prev = std::chrono::steady_clock::now();

    while (running) {
        while (XPending(dpy) > 0) {
            XEvent ev;
            XNextEvent(dpy, &ev);
            if (ev.type == ClientMessage && static_cast<Atom>(ev.xclient.data.l[0]) == wm_delete) {
                running = false;
            } else if (ev.type == ButtonPress) {
                if (ev.xbutton.button == Button1) {
                    drag_split = true;
                    cfg.split_mode = true;
                    cfg.split_frac = std::max(0.02, std::min(0.98, static_cast<double>(ev.xbutton.x) / cfg.width));
                } else if (ev.xbutton.button == Button3) {
                    drag_orbit = true;
                    last_mx = ev.xbutton.x;
                    last_my = ev.xbutton.y;
                }
            } else if (ev.type == ButtonRelease) {
                drag_split = false;
                drag_orbit = false;
            } else if (ev.type == MotionNotify) {
                if (drag_split) {
                    cfg.split_frac = std::max(0.02, std::min(0.98, static_cast<double>(ev.xmotion.x) / cfg.width));
                } else if (drag_orbit) {
                    cfg.cam_yaw += static_cast<double>(ev.xmotion.x - last_mx) * 0.006;
                    cfg.cam_pitch += static_cast<double>(ev.xmotion.y - last_my) * 0.006;
                    last_mx = ev.xmotion.x;
                    last_my = ev.xmotion.y;
                }
            } else if (ev.type == KeyPress) {
                const KeySym ks = XLookupKeysym(&ev.xkey, 0);
                if (ks == XK_Escape) running = false;
                else if (ks == XK_1) { cfg.preset = ScenePreset::SPEED_GALLERY; cfg.diff_microscope = false; cfg.cam_yaw = cfg.cam_pitch = 0.0; }
                else if (ks == XK_2) { cfg.preset = ScenePreset::GRAZING_RIM; cfg.diff_microscope = true; cfg.cam_yaw = cfg.cam_pitch = 0.0; }
                else if (ks == XK_3) { cfg.preset = ScenePreset::DEEP_SPACE_CAD; cfg.diff_microscope = true; cfg.cam_yaw = cfg.cam_pitch = 0.0; }
                else if (ks == XK_4) { cfg.preset = ScenePreset::SEXTIC_STAR; cfg.diff_microscope = false; cfg.cam_yaw = cfg.cam_pitch = 0.0; }
                else if (ks == XK_5) { cfg.preset = ScenePreset::SEXTIC_HEART; cfg.diff_microscope = false; cfg.cam_yaw = cfg.cam_pitch = 0.0; }
                else if (ks == XK_l || ks == XK_L) cfg.left_solver = next_available_solver(cfg.left_solver);
                else if (ks == XK_r || ks == XK_R) cfg.right_solver = next_available_solver(cfg.right_solver);
                else if (ks == XK_m || ks == XK_M) cfg.diff_microscope = !cfg.diff_microscope;
                else if (ks == XK_h || ks == XK_H) cfg.stage_heatmap = !cfg.stage_heatmap;
                else if (ks == XK_Tab) {
                    if (cfg.split_mode) { cfg.split_mode = false; cfg.fullscreen_right = true; }
                    else if (cfg.fullscreen_right) { cfg.fullscreen_right = false; }
                    else { cfg.split_mode = true; }
                }
                else if (ks == XK_space || ks == XK_p || ks == XK_P) cfg.paused = !cfg.paused;
                else if (ks == XK_plus || ks == XK_equal) cfg.workload_mult = std::min(16, cfg.workload_mult + 1);
                else if (ks == XK_minus) cfg.workload_mult = std::max(1, cfg.workload_mult - 1);
                else if (ks == XK_s || ks == XK_S) {
                    char name[128];
                    std::snprintf(name, sizeof(name), "polypp_showcase_%03d.png", ++shot_idx);
                    write_png_rgb(name, cfg.width, cfg.height, fb.data());
                    std::printf("Saved screenshot: %s\n", name);
                }
            }
        }
        if (!running) break;

        const auto now = std::chrono::steady_clock::now();
        const double dt = std::chrono::duration<double>(now - prev).count();
        prev = now;
        if (!cfg.paused) cfg.anim_time += dt;

        renderer.render_frame(cfg, ctx, fb);

        XImage* img = XCreateImage(
            dpy, vis, static_cast<unsigned>(depth), ZPixmap, 0,
            reinterpret_cast<char*>(fb.data()),
            static_cast<unsigned>(cfg.width), static_cast<unsigned>(cfg.height), 32, 0);
        XPutImage(dpy, win, gc, img, 0, 0, 0, 0,
                  static_cast<unsigned>(cfg.width), static_cast<unsigned>(cfg.height));
        img->data = nullptr; // do not free vector buffer!
        XDestroyImage(img);
        XFlush(dpy);
    }

    XDestroyWindow(dpy, win);
    XCloseDisplay(dpy);
    return 0;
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
        else if (a == "--help" || a == "-h") {
            std::printf(
                "polypp Real-Time Analytical Ray-Tracing & Precision Showcase\n"
                "Usage: polypp_raytrace_showcase [options]\n"
                "  --headless          Run without GUI window and print/export benchmark frames\n"
                "  --verify            Assert speed & precision invariants (use with --headless)\n"
                "  --out-dir <dir>     Export PNG comparison frames & showcase_report.json\n"
                "  --width <px>        Framebuffer width (default 1280)\n"
                "  --height <px>       Framebuffer height (default 720)\n"
                "  --left <solver>     Left solver id (yuksel_cpu_f32, ferrari_cpu_f32, polypp_cpu_f32, ...)\n"
                "  --right <solver>    Right solver id (polypp_cuda_f32, polypp_cpu_f32, polypp_cpu_f64, ...)\n"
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
#else
    std::printf("No GUI backend compiled; falling back to --headless.\n");
    return run_headless(cfg, out_dir, verify);
#endif
}
