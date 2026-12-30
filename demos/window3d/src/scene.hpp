// SPDX-License-Identifier: MIT
// Copyright (c) 2026 polypp contributors
//
// Ray tracer for a room seen through the screen, as if the screen were a window.
// All lengths are in millimetres. The origin is the centre of the window, x points
// right, y points up and z points towards the viewer. The room is at z < 0.
// Curved surfaces are polynomials along each ray; polypp finds the first root.
#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

#include "polypp/polypp_capi.h"

namespace window3d {

struct V3 {
    float x = 0, y = 0, z = 0;
};
inline V3 operator+(V3 a, V3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline V3 operator-(V3 a, V3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline V3 operator*(V3 a, float s) { return {a.x * s, a.y * s, a.z * s}; }
inline V3 operator*(V3 a, V3 b) { return {a.x * b.x, a.y * b.y, a.z * b.z}; }
inline float dot(V3 a, V3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline V3 cross(V3 a, V3 b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
inline V3 unit(V3 a) { return a * (1.0f / std::sqrt(std::max(dot(a, a), 1e-30f))); }

// Persistent worker threads; run(n, f) calls f(task, worker) for task = 0..n-1.
class Workers {
public:
    explicit Workers(unsigned n) {
        for (unsigned i = 0; i < n; ++i) threads_.emplace_back([this, i] { loop(i); });
    }
    ~Workers() {
        {
            std::lock_guard<std::mutex> g(m_);
            quit_ = true;
        }
        wake_.notify_all();
        for (auto& t : threads_) t.join();
    }
    unsigned size() const { return static_cast<unsigned>(threads_.size()); }
    void run(int tasks, const std::function<void(int, unsigned)>& f) {
        std::unique_lock<std::mutex> g(m_);
        job_ = &f;
        tasks_ = tasks;
        next_ = 0;
        busy_ = size();
        ++round_;
        wake_.notify_all();
        done_.wait(g, [this] { return busy_ == 0; });
    }

private:
    void loop(unsigned id) {
        std::uint64_t seen = 0;
        for (;;) {
            const std::function<void(int, unsigned)>* job;
            int tasks;
            {
                std::unique_lock<std::mutex> g(m_);
                wake_.wait(g, [&] { return quit_ || round_ != seen; });
                if (quit_) return;
                seen = round_;
                job = job_;
                tasks = tasks_;
            }
            for (int k; (k = next_.fetch_add(1)) < tasks;) (*job)(k, id);
            {
                std::lock_guard<std::mutex> g(m_);
                if (--busy_ == 0) done_.notify_one();
            }
        }
    }
    std::vector<std::thread> threads_;
    std::mutex m_;
    std::condition_variable wake_, done_;
    const std::function<void(int, unsigned)>* job_ = nullptr;
    std::atomic<int> next_{0};
    int tasks_ = 0;
    unsigned busy_ = 0;
    std::uint64_t round_ = 0;
    bool quit_ = false;
};

// A torus (degree 4) or a heart surface (degree 6), inside a bounding sphere.
struct Surface {
    enum Kind { TORUS, HEART } kind = TORUS;
    V3 center;
    V3 ax, ay, az;           // local frame; az is the axis of the torus
    float major = 0, minor = 0;  // torus radii
    float size = 0;          // scale of the heart
    float bound = 0;         // radius of the bounding sphere
    V3 color;
    float mirror = 0;        // reflectivity at normal incidence
};

struct Frame {
    int width = 0, height = 0;
    std::vector<std::uint32_t> bgra;
    std::size_t polynomials = 0;  // number of polynomials solved for this image
    double total_ms = 0;          // wall time of the image
    double solver_share = 0;      // fraction of the thread time spent in polypp
};

struct Room {
    float half_w = 300, half_h = 170, depth = 420;
};

inline std::vector<Surface> make_scene(const Room& room, float time) {
    std::vector<Surface> s;
    const float u = std::min(room.half_w * 0.56f, room.half_h);  // unit that follows the window size
    auto torus = [&](V3 c, V3 axis, float R, float r, V3 color, float mirror) {
        Surface t;
        t.kind = Surface::TORUS;
        t.center = c;
        t.az = unit(axis);
        t.ax = unit(cross(std::fabs(t.az.x) < 0.8f ? V3{1, 0, 0} : V3{0, 1, 0}, t.az));
        t.ay = cross(t.az, t.ax);
        t.major = R;
        t.minor = r;
        t.bound = (R + r) * 1.001f;
        t.color = color;
        t.mirror = mirror;
        s.push_back(t);
    };
    const float a = 0.55f * time, b = 0.37f * time;
    // Three nested rings that turn, across the plane of the window.
    const V3 g{0, 0.02f * u, -0.15f * room.depth};
    torus(g, {std::cos(a), 0.25f, std::sin(a)}, 0.60f * u, 0.050f * u, {0.95f, 0.70f, 0.28f}, 0.45f);
    torus(g, {std::sin(b), std::cos(b), 0.35f}, 0.46f * u, 0.045f * u, {0.75f, 0.78f, 0.84f}, 0.55f);
    torus(g, {0.3f, std::sin(a + 1), std::cos(a + 1)}, 0.33f * u, 0.040f * u, {0.90f, 0.42f, 0.30f}, 0.35f);
    // A chain of three links on the left, one ring lying on the floor on the right.
    const V3 l{-0.68f * room.half_w, 0.30f * u, -0.55f * room.depth};
    torus(l, {0, 0, 1}, 0.21f * u, 0.055f * u, {0.25f, 0.55f, 0.90f}, 0.20f);
    torus(l + V3{0, -0.32f * u, 0}, {1, 0, 0.15f}, 0.21f * u, 0.055f * u, {0.30f, 0.75f, 0.62f}, 0.20f);
    torus(l + V3{0, -0.64f * u, 0}, {0, 0.1f, 1}, 0.21f * u, 0.055f * u, {0.25f, 0.55f, 0.90f}, 0.20f);
    torus({0.60f * room.half_w, -room.half_h + 0.13f * u, -0.62f * room.depth}, {0, 1, 0}, 0.36f * u, 0.13f * u,
          {0.55f, 0.42f, 0.80f}, 0.12f);
    // Heart surface (degree 6) above the ring on the floor.
    Surface h;
    h.kind = Surface::HEART;
    h.center = {0.60f * room.half_w, 0.02f * u + 0.03f * u * std::sin(1.3f * time), -0.62f * room.depth};
    const float c = std::cos(0.8f * time), d = std::sin(0.8f * time);
    h.ax = {c, 0, -d};
    h.ay = {d, 0, c};
    h.az = {0, 1, 0};
    h.size = 0.24f * u;
    h.bound = 1.42f * h.size;
    h.color = {0.88f, 0.12f, 0.18f};
    h.mirror = 0.10f;
    s.push_back(h);
    return s;
}

class Renderer {
public:
    explicit Renderer(unsigned threads = 0)
        : workers_(threads ? threads : default_threads()), local_(workers_.size()) {
        for (int i = 0; i < kGamma; ++i) {
            const float v = static_cast<float>(i) / (kGamma - 1);
            gamma_[i] = static_cast<std::uint8_t>(255.0f * std::pow(v, 1.0f / 2.2f) + 0.5f);
        }
    }

    unsigned threads() const { return workers_.size(); }

    // Draws the room for an eye at the given position in front of the window.
    void render(const Room& room, const std::vector<Surface>& scene, V3 eye, int width, int height, Frame& out) {
        const auto t0 = std::chrono::steady_clock::now();
        out.width = width;
        out.height = height;
        out.bgra.resize(static_cast<std::size_t>(width) * height);
        room_ = room;
        scene_ = &scene;
        light_ = {-0.35f * room.half_w, room.half_h * 0.86f, -0.10f * room.depth};
        for (auto& l : local_) l.solved = 0, l.solver_s = 0, l.busy_s = 0;
        const int rows = std::max(1, kRays / width);
        const std::function<void(int, unsigned)> f = [&](int k, unsigned id) {
            const int y0 = k * rows, y1 = std::min(height, y0 + rows);
            tile(local_[id], eye, width, height, y0, y1, out.bgra.data());
        };
        workers_.run((height + rows - 1) / rows, f);
        double busy = 0, solver = 0;
        out.polynomials = 0;
        for (auto& l : local_) {
            out.polynomials += l.solved;
            busy += l.busy_s;
            solver += l.solver_s;
        }
        out.solver_share = busy > 0 ? solver / busy : 0;
        out.total_ms = 1e3 * std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    }

private:
    static constexpr int kRays = 4096;  // rays traced together by one thread
    static constexpr int kGamma = 4096;
    static constexpr float kFar = 1e9f;

    struct Rays {
        std::vector<V3> o, d;
        std::vector<float> tmax;
        std::vector<float> t;        // distance of the first hit
        std::vector<int> hit;        // surface index, or -1
        std::vector<std::uint32_t> tag;
        void clear() { o.clear(), d.clear(), tmax.clear(), tag.clear(); }
        std::size_t size() const { return o.size(); }
        void add(V3 oo, V3 dd, float m, std::uint32_t g) { o.push_back(oo), d.push_back(dd), tmax.push_back(m), tag.push_back(g); }
    };
    template <int D, class T>
    struct Batch {
        std::size_t n = 0, cap = 0;
        std::vector<T> c, len, root;
        std::vector<float> near;
        std::vector<std::uint8_t> ok;
        std::vector<std::uint32_t> ray;
        std::vector<int> obj;
        void reserve(std::size_t m) {
            n = 0;
            if (m <= cap) return;
            cap = m;
            c.resize(cap * (D + 1)), len.resize(cap), root.resize(cap), near.resize(cap), ok.resize(cap), ray.resize(cap), obj.resize(cap);
        }
    };
    struct Local {
        Rays primary, bounce, shadow;
        Batch<4, float> quartic;
        Batch<6, double> sextic;  // the heart has a triple root at mid height
        std::vector<V3> color, point, normal, base;
        std::vector<float> lit;
        std::size_t solved = 0;
        double solver_s = 0, busy_s = 0;
    };

    static unsigned default_threads() {
        const unsigned n = std::thread::hardware_concurrency();
        return n > 8 ? n - 4 : std::max(1u, n);
    }

    static void first_root(std::size_t n, Batch<4, float>& b, const polypp_options_t& o) {
        polypp_solve_batch_first_root_float(4, n, b.c.data(), nullptr, b.len.data(), b.root.data(), b.ok.data(), &o);
    }
    static void first_root(std::size_t n, Batch<6, double>& b, const polypp_options_t& o) {
        polypp_solve_batch_first_root_double(6, n, b.c.data(), nullptr, b.len.data(), b.root.data(), b.ok.data(), &o);
    }

    template <class B>
    void solve(Local& l, B& b, Rays& r) {
        if (!b.n) return;
        polypp_options_t opt;
        polypp_options_init(&opt);
        opt.row_stride = b.cap;
        const auto t0 = std::chrono::steady_clock::now();
        first_root(b.n, b, opt);
        l.solver_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        l.solved += b.n;
        for (std::size_t k = 0; k < b.n; ++k) {
            if (!b.ok[k]) continue;
            const std::uint32_t i = b.ray[k];
            const float t = b.near[k] + static_cast<float>(b.root[k]) * (*scene_)[b.obj[k]].bound;
            if (t < r.t[i]) r.t[i] = t, r.hit[i] = b.obj[k];
        }
    }

    // First hit of every ray with the curved surfaces.
    void trace(Local& l, Rays& r) {
        const std::size_t n = r.size();
        r.t.assign(r.tmax.begin(), r.tmax.end());
        r.hit.assign(n, -1);
        l.quartic.reserve(n * scene_->size());
        l.sextic.reserve(n * scene_->size());
        for (int s = 0; s < static_cast<int>(scene_->size()); ++s) {
            const Surface& f = (*scene_)[s];
            const float inv = 1.0f / f.bound, bb = f.bound * f.bound;
            for (std::size_t i = 0; i < n; ++i) {
                const V3 oc = r.o[i] - f.center;
                const V3 d = r.d[i];
                const float h = dot(oc, d);
                // Distance of the line from the centre, without subtracting large squares.
                const V3 q = oc - d * h;
                const float disc = bb - dot(q, q);
                if (disc <= 0) continue;
                const float w = std::sqrt(disc);
                const float a = std::max(0.0f, -h - w), e = std::min(r.tmax[i], w - h);
                if (e <= a) continue;
                // The ray starts where it enters the sphere, in units of the radius of the sphere.
                const V3 o = (q + d * (h + a)) * inv;
                if (f.kind == Surface::TORUS) {
                    push_torus(l.quartic, f, o, d, inv);
                    finish(l.quartic, i, s, a, (e - a) * inv);
                } else {
                    push_heart(l.sextic, f, o, d);
                    finish(l.sextic, i, s, a, (e - a) * inv);
                }
            }
        }
        solve(l, l.quartic, r);
        solve(l, l.sextic, r);
    }
    template <class B>
    static void finish(B& b, std::size_t ray, int obj, float near, float len) {
        b.ray[b.n] = static_cast<std::uint32_t>(ray);
        b.obj[b.n] = obj;
        b.near[b.n] = near;
        b.len[b.n] = len;
        ++b.n;
    }
    static void push_torus(Batch<4, float>& b, const Surface& f, V3 o, V3 d, float inv) {
        const float R = f.major * inv, r = f.minor * inv;
        const float oa = dot(o, f.az), da = dot(d, f.az), od = dot(o, d), oo = dot(o, o);
        const float k = oo + (R - r) * (R + r), m = 4 * R * R;
        float* c = b.c.data() + b.n;
        const std::size_t st = b.cap;
        c[0] = k * k - m * (oo - oa * oa);
        c[st] = 4 * od * k - 2 * m * (od - oa * da);
        c[2 * st] = 2 * k + 4 * od * od - m * (1 - da * da);
        c[3 * st] = 4 * od;
        c[4 * st] = 1;
    }
    static void push_heart(Batch<6, double>& b, const Surface& f, V3 o, V3 d) {
        const double s = f.bound / f.size;
        const double x0 = dot(o, f.ax) * s, y0 = dot(o, f.ay) * s, z0 = dot(o, f.az) * s;
        const double x1 = dot(d, f.ax) * s, y1 = dot(d, f.ay) * s, z1 = dot(d, f.az) * s;
        // u = x^2 + 9/4 y^2 + z^2 - 1 and w = x^2 + 9/80 y^2, along the ray.
        const double u[3] = {x0 * x0 + 2.25f * y0 * y0 + z0 * z0 - 1, 2 * (x0 * x1 + 2.25f * y0 * y1 + z0 * z1),
                            x1 * x1 + 2.25f * y1 * y1 + z1 * z1};
        const double w[3] = {x0 * x0 + 0.1125f * y0 * y0, 2 * (x0 * x1 + 0.1125f * y0 * y1), x1 * x1 + 0.1125f * y1 * y1};
        const double z3[4] = {z0 * z0 * z0, 3 * z0 * z0 * z1, 3 * z0 * z1 * z1, z1 * z1 * z1};
        double u2[5] = {}, p[7] = {};
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j) u2[i + j] += u[i] * u[j];
        for (int i = 0; i < 5; ++i)
            for (int j = 0; j < 3; ++j) p[i + j] += u2[i] * u[j];
        for (int i = 0; i < 4; ++i)
            for (int j = 0; j < 3; ++j) p[i + j] -= z3[i] * w[j];
        for (int k = 0; k <= 6; ++k) b.c[b.n + k * b.cap] = p[k];
    }

    static V3 normal_at(const Surface& f, V3 p) {
        const V3 q = p - f.center;
        if (f.kind == Surface::TORUS) {
            const V3 in = q - f.az * dot(q, f.az);
            return unit(q - unit(in) * f.major);
        }
        const float i = 1.0f / f.size;
        const float x = dot(q, f.ax) * i, y = dot(q, f.ay) * i, z = dot(q, f.az) * i;
        const float u = x * x + 2.25f * y * y + z * z - 1, u2 = 6 * u * u, z2 = z * z;
        return unit(f.ax * (x * (u2 - 2 * z * z2)) + f.ay * (y * (2.25f * u2 - 0.225f * z * z2)) +
                    f.az * (z * u2 - 3 * z2 * (x * x + 0.1125f * y * y)));
    }

    // Distance to the walls of the room for a ray that starts at o; n and base describe the wall.
    float wall(V3 o, V3 d, V3& n, V3& base) const {
        float t = kFar;
        int side = 0;
        auto plane = [&](float oo, float dd, float at, int id) {
            const float s = (at - oo) / dd;
            if (s > 0 && s < t) t = s, side = id;
        };
        if (d.x > 0) plane(o.x, d.x, room_.half_w, 1);
        if (d.x < 0) plane(o.x, d.x, -room_.half_w, 2);
        if (d.y > 0) plane(o.y, d.y, room_.half_h, 3);
        if (d.y < 0) plane(o.y, d.y, -room_.half_h, 4);
        if (d.z < 0) plane(o.z, d.z, -room_.depth, 5);
        if (!side || t >= kFar) {  // the ray leaves through the window, towards the viewer
            n = {0, 0, -1};
            base = {0.10f, 0.11f, 0.13f};
            return kFar;
        }
        const V3 p = o + d * t;
        const float cell = room_.half_h / 4;
        float a, b;
        if (side == 4) {  // floor: tiles
            n = {0, 1, 0};
            const int k = static_cast<int>(std::floor(p.x / cell)) + static_cast<int>(std::floor(p.z / cell));
            base = (k & 1) ? V3{0.80f, 0.78f, 0.74f} : V3{0.24f, 0.27f, 0.32f};
        } else {
            if (side == 1 || side == 2) {
                n = {side == 1 ? -1.0f : 1.0f, 0, 0};
                base = side == 1 ? V3{0.36f, 0.52f, 0.62f} : V3{0.72f, 0.46f, 0.36f};
                a = p.z, b = p.y;
            } else if (side == 3) {
                n = {0, -1, 0};
                base = {0.82f, 0.82f, 0.80f};
                a = p.x, b = p.z;
            } else {
                n = {0, 0, 1};
                base = {0.76f, 0.75f, 0.70f};
                a = p.x, b = p.y;
            }
            // Thin lines every cell: they make the perspective easy to read.
            auto line = [&](float v) {
                const float w = v / cell;
                return std::fabs(w - std::round(w)) * cell;
            };
            if (std::min(line(a), line(b)) < 0.012f * cell) base = base * 0.62f;
        }
        // Corners are darker, as in a real room.
        auto corner = [&](float dist) { return 1 - 0.42f * std::exp(-dist / (0.22f * room_.half_h)); };
        float shade = 1;
        if (side != 1 && side != 2) shade *= corner(room_.half_w - std::fabs(p.x));
        if (side != 3 && side != 4) shade *= corner(room_.half_h - std::fabs(p.y));
        if (side != 5) shade *= corner(room_.depth + p.z);
        base = base * shade;
        return t;
    }

    V3 light_at(V3 p, V3 n, V3 base, V3 view, float lit, float gloss) const {
        const V3 v = light_ - p;
        const float d2 = dot(v, v);
        const V3 w = v * (1.0f / std::sqrt(d2));
        const float fall = 1.0f / (0.45f + d2 / (2.2f * room_.half_w * room_.half_w));
        const float diffuse = std::max(0.0f, dot(n, w)) * lit * fall;
        const float fill = 0.16f + 0.10f * std::max(0.0f, n.z) + 0.05f * n.y;
        V3 c = base * (fill + 1.05f * diffuse);
        if (gloss > 0 && lit > 0) {
            const float s = std::max(0.0f, dot(n, unit(w - view)));
            const float s2 = s * s, s4 = s2 * s2, s8 = s4 * s4, s16 = s8 * s8, s32 = s16 * s16;
            const float g = gloss * s32 * s16 * lit * fall;
            c = c + V3{g, g, g};
        }
        return c;
    }

    void tile(Local& l, V3 eye, int W, int H, int y0, int y1, std::uint32_t* fb) {
        const auto start = std::chrono::steady_clock::now();
        const std::size_t n = static_cast<std::size_t>(y1 - y0) * W;
        const float px = 2 * room_.half_w / W, py = 2 * room_.half_h / H;
        Rays& pr = l.primary;
        pr.clear();
        l.color.assign(n, V3{});
        l.point.resize(n), l.normal.resize(n), l.base.resize(n), l.lit.assign(n, 1.0f);
        std::uint32_t k = 0;
        for (int y = y0; y < y1; ++y)
            for (int x = 0; x < W; ++x, ++k) {
                // The ray goes from the eye through the point of the window under this pixel.
                const V3 p{(x + 0.5f) * px - room_.half_w, room_.half_h - (y + 0.5f) * py, 0};
                const V3 d = unit(p - eye);
                pr.add(eye, d, 0, k);
                // Walls start behind the window: outside it the room does not exist.
                const float in = std::sqrt(dot(p - eye, p - eye));
                pr.tmax[k] = in + wall(p, d, l.normal[k], l.base[k]);
            }
        trace(l, pr);

        // Reflections, then shadows of what is seen directly.
        Rays &br = l.bounce, &sh = l.shadow;
        br.clear(), sh.clear();
        for (k = 0; k < n; ++k) {
            const V3 p = eye + pr.d[k] * pr.t[k];
            l.point[k] = p;
            if (pr.hit[k] >= 0) {
                const Surface& f = (*scene_)[pr.hit[k]];
                V3 nn = normal_at(f, p);
                if (dot(nn, pr.d[k]) > 0) nn = nn * -1.0f;
                l.normal[k] = nn;
                l.base[k] = f.color;
                const V3 r = pr.d[k] - nn * (2 * dot(nn, pr.d[k]));
                br.add(p + nn * 0.05f, r, kFar, k);
            }
            const V3 nn = l.normal[k];
            const V3 o = p + nn * 0.05f, v = light_ - o;
            if (dot(v, nn) <= 0) {
                l.lit[k] = 0;
                continue;
            }
            const float len = std::sqrt(dot(v, v));
            sh.add(o, v * (1.0f / len), len, k);
        }
        trace(l, sh);
        for (std::size_t i = 0; i < sh.size(); ++i)
            if (sh.hit[i] >= 0) l.lit[sh.tag[i]] = 0;
        for (k = 0; k < n; ++k)
            l.color[k] = light_at(l.point[k], l.normal[k], l.base[k], pr.d[k], l.lit[k], pr.hit[k] >= 0 ? 0.9f : 0.0f);

        for (std::size_t i = 0; i < br.size(); ++i) {
            V3 wn, wb;
            br.tmax[i] = wall(br.o[i], br.d[i], wn, wb);
        }
        trace(l, br);
        for (std::size_t i = 0; i < br.size(); ++i) {
            const std::uint32_t q = br.tag[i];
            const V3 p = br.o[i] + br.d[i] * std::min(br.t[i], 1e5f);
            V3 c;
            if (br.hit[i] >= 0) {
                const Surface& f = (*scene_)[br.hit[i]];
                V3 nn = normal_at(f, p);
                if (dot(nn, br.d[i]) > 0) nn = nn * -1.0f;
                c = light_at(p, nn, f.color, br.d[i], 1, 0.5f);
            } else {
                V3 wn, wb;
                c = wall(br.o[i], br.d[i], wn, wb) < kFar ? light_at(p, wn, wb, br.d[i], 1, 0) : wb;
            }
            const Surface& f = (*scene_)[pr.hit[q]];
            const float g = 1 - std::min(1.0f, std::fabs(dot(l.normal[q], pr.d[q])));
            const float g2 = g * g, m = f.mirror + (1 - f.mirror) * g2 * g2 * g;
            l.color[q] = l.color[q] * (1 - m) + c * (f.color * f.mirror + V3{1, 1, 1} * (m - f.mirror));
        }
        for (k = 0; k < n; ++k) fb[static_cast<std::size_t>(y0) * W + k] = pack(l.color[k]);
        l.busy_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    }

    std::uint32_t pack(V3 c) const {
        auto t = [&](float v) {
            const float m = 1 - std::exp(-1.55f * std::max(0.0f, v));
            return static_cast<std::uint32_t>(gamma_[static_cast<int>(m * (kGamma - 1))]);
        };
        return 0xFF000000u | (t(c.x) << 16) | (t(c.y) << 8) | t(c.z);
    }

    Workers workers_;
    std::vector<Local> local_;
    const std::vector<Surface>* scene_ = nullptr;
    Room room_;
    V3 light_;
    std::uint8_t gamma_[kGamma];
};

}  // namespace window3d
