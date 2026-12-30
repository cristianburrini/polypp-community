// SPDX-License-Identifier: MIT
// Copyright (c) 2026 polypp contributors
//
// Position of the eyes from a few points of the face in one camera image.
// Every set of three points gives a quartic (Grunert's form of the
// perspective-three-point problem); polypp solves all of them in one batch.
// The best candidate is then refined on all the points.
// Camera frame: x right, y up, z towards the scene is negative, millimetres.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

#include "polypp/polypp_capi.h"

namespace window3d {

using D3 = std::array<double, 3>;
inline D3 sub(const D3& a, const D3& b) { return {a[0] - b[0], a[1] - b[1], a[2] - b[2]}; }
inline D3 add(const D3& a, const D3& b) { return {a[0] + b[0], a[1] + b[1], a[2] + b[2]}; }
inline D3 mul(const D3& a, double s) { return {a[0] * s, a[1] * s, a[2] * s}; }
inline double dot(const D3& a, const D3& b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
inline D3 cross(const D3& a, const D3& b) {
    return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
}
inline double norm(const D3& a) { return std::sqrt(dot(a, a)); }
inline D3 unit(const D3& a) { return mul(a, 1.0 / std::max(norm(a), 1e-300)); }

struct Pose {
    std::array<D3, 3> r{{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}};  // rows of the rotation
    D3 t{0, 0, 0};
    D3 apply(const D3& x) const { return {dot(r[0], x) + t[0], dot(r[1], x) + t[1], dot(r[2], x) + t[2]}; }
};

// Average adult face, millimetres. Origin: tip of the nose; x right in the image,
// y up, z towards the camera.
struct FaceModel {
    enum { NOSE, CHIN, EYE_L, EYE_R, MOUTH_L, MOUTH_R, COUNT };
    std::array<D3, COUNT> p{{{0, 0, 0},
                             {0, -66, -13},
                             {-45, 34, -27},
                             {45, 34, -27},
                             {-30, -25, -25},
                             {30, -25, -25}}};
    D3 eyes{0, 34, -24};  // point between the two eyes
};

struct PoseResult {
    bool ok = false;
    Pose pose;
    double error = 0;      // root mean square distance in the image, in units of the focal length
    int candidates = 0;    // number of quartics solved
};

class PoseSolver {
public:
    // img holds the image points divided by the focal length: x right, y up.
    PoseResult solve(const std::array<D3, FaceModel::COUNT>& model, const std::array<std::array<double, 2>, FaceModel::COUNT>& img) {
        constexpr int N = FaceModel::COUNT;
        std::array<D3, N> f;
        for (int i = 0; i < N; ++i) f[i] = unit(D3{img[i][0], img[i][1], -1.0});
        struct Triple {
            int i, j, k;
            double a2, b2, c2, ca, cb, cg;
        };
        std::vector<Triple> tr;
        for (int i = 0; i < N; ++i)
            for (int j = i + 1; j < N; ++j)
                for (int k = j + 1; k < N; ++k) {
                    const D3 e1 = sub(model[j], model[i]), e2 = sub(model[k], model[i]);
                    if (norm(cross(e1, e2)) < 200) continue;  // almost on one line
                    const D3 e3 = sub(model[k], model[j]);
                    tr.push_back({i, j, k, dot(e3, e3), dot(e2, e2), dot(e1, e1), dot(f[j], f[k]), dot(f[i], f[k]), dot(f[i], f[j])});
                }
        const std::size_t n = tr.size();
        coeff_.assign(5 * n, 0), roots_.assign(4 * n, 0), nreal_.assign(n, 0);
        for (std::size_t q = 0; q < n; ++q) {
            const Triple& s = tr[q];
            const double m = (s.a2 - s.c2) / s.b2, p = (s.a2 + s.c2) / s.b2, c = s.c2 / s.b2, a = s.a2 / s.b2;
            const double A = s.ca, B = s.cb, G = s.cg;
            coeff_[q + 4 * n] = (m - 1) * (m - 1) - 4 * c * A * A;
            coeff_[q + 3 * n] = 4 * (m * (1 - m) * B - (1 - p) * A * G + 2 * c * A * A * B);
            coeff_[q + 2 * n] = 2 * (m * m - 1 + 2 * m * m * B * B + 2 * (1 - c) * A * A - 4 * p * A * B * G + 2 * (1 - a) * G * G);
            coeff_[q + 1 * n] = 4 * (-m * (1 + m) * B + 2 * a * G * G * B - (1 - p) * A * G);
            coeff_[q] = (1 + m) * (1 + m) - 4 * a * G * G;
        }
        polypp_solve_batch_real_double(4, n, coeff_.data(), roots_.data(), nreal_.data());
        PoseResult best;
        best.candidates = static_cast<int>(n);
        best.error = 1e300;
        for (std::size_t q = 0; q < n; ++q) {
            const Triple& s = tr[q];
            const double m = (s.a2 - s.c2) / s.b2;
            for (int r = 0; r < nreal_[q]; ++r) {
                const double v = roots_[q + r * n];
                const double den = 2 * (s.cg - v * s.ca);
                if (!(v > 0) || std::fabs(den) < 1e-9) continue;
                const double u = ((m - 1) * v * v - 2 * m * s.cb * v + 1 + m) / den;
                const double w = 1 + v * v - 2 * v * s.cb;
                if (!(u > 0) || !(w > 0)) continue;
                const double s1 = std::sqrt(s.b2 / w);
                const Pose p = align(model[s.i], model[s.j], model[s.k], mul(f[s.i], s1), mul(f[s.j], u * s1), mul(f[s.k], v * s1));
                const double e = error(p, model, img);
                if (e < best.error) best.error = e, best.pose = p, best.ok = true;
            }
        }
        if (best.ok) refine(best, model, img);
        return best;
    }

private:
    static std::array<D3, 3> frame(const D3& a, const D3& b, const D3& c) {
        const D3 x = unit(sub(b, a)), z = unit(cross(x, sub(c, a)));
        return {x, cross(z, x), z};
    }
    // Rigid motion that takes the first triangle onto the second one.
    static Pose align(const D3& a, const D3& b, const D3& c, const D3& A, const D3& B, const D3& C) {
        const auto m = frame(a, b, c), M = frame(A, B, C);
        Pose p;
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j) p.r[i][j] = M[0][i] * m[0][j] + M[1][i] * m[1][j] + M[2][i] * m[2][j];
        const D3 g = mul(add(add(a, b), c), 1.0 / 3), Gc = mul(add(add(A, B), C), 1.0 / 3);
        p.t = sub(Gc, p.apply(g));
        return p;
    }
    template <class M, class I>
    static double error(const Pose& p, const M& model, const I& img) {
        double s = 0;
        for (std::size_t i = 0; i < model.size(); ++i) {
            const D3 q = p.apply(model[i]);
            if (q[2] > -1) return 1e300;  // behind the camera
            const double dx = -q[0] / q[2] - img[i][0], dy = -q[1] / q[2] - img[i][1];
            s += dx * dx + dy * dy;
        }
        return std::sqrt(s / model.size());
    }
    // Least squares on all the points: a few damped Gauss-Newton steps.
    template <class M, class I>
    static void refine(PoseResult& b, const M& model, const I& img) {
        double damp = 1e-6;
        for (int it = 0; it < 12; ++it) {
            double H[6][7] = {};
            for (std::size_t i = 0; i < model.size(); ++i) {
                const D3 q = b.pose.apply(model[i]), l = sub(q, b.pose.t);
                const double z = -q[2], x = q[0] / z, y = q[1] / z;
                // Derivatives with respect to a small rotation (left) and to the translation.
                const double J[2][6] = {{(l[1] * x) / z, (l[2] - l[0] * x) / z, -l[1] / z, 1 / z, 0, x / z},
                                        {(-l[2] + l[1] * y) / z, (-l[0] * y) / z, l[0] / z, 0, 1 / z, y / z}};
                const double e[2] = {img[i][0] - x, img[i][1] - y};
                for (int r = 0; r < 2; ++r)
                    for (int a = 0; a < 6; ++a) {
                        for (int c = 0; c < 6; ++c) H[a][c] += J[r][a] * J[r][c];
                        H[a][6] += J[r][a] * e[r];
                    }
            }
            for (int a = 0; a < 6; ++a) H[a][a] *= 1 + damp;
            for (int c = 0; c < 6; ++c) {
                int pv = c;
                for (int r = c + 1; r < 6; ++r)
                    if (std::fabs(H[r][c]) > std::fabs(H[pv][c])) pv = r;
                if (std::fabs(H[pv][c]) < 1e-300) return;
                std::swap(H[c], H[pv]);
                for (int r = 0; r < 6; ++r) {
                    if (r == c) continue;
                    const double k = H[r][c] / H[c][c];
                    for (int j = c; j < 7; ++j) H[r][j] -= k * H[c][j];
                }
            }
            double d[6];
            for (int a = 0; a < 6; ++a) d[a] = H[a][6] / H[a][a];
            Pose p = b.pose;
            const D3 w{d[0], d[1], d[2]};
            const double an = norm(w);
            if (an > 0) {
                const D3 k = mul(w, 1 / an);
                const double c = std::cos(an), s = std::sin(an);
                for (int j = 0; j < 3; ++j) {
                    const D3 v{b.pose.r[0][j], b.pose.r[1][j], b.pose.r[2][j]};
                    const D3 g = add(add(mul(v, c), mul(cross(k, v), s)), mul(k, dot(k, v) * (1 - c)));
                    for (int i = 0; i < 3; ++i) p.r[i][j] = g[i];
                }
            }
            p.t = add(p.t, D3{d[3], d[4], d[5]});
            const double e = error(p, model, img);
            if (e < b.error) {
                const bool still = b.error - e < 1e-12;
                b.error = e, b.pose = p, damp = std::max(1e-9, damp * 0.2);
                if (still) return;
            } else {
                damp *= 20;
                if (damp > 1e6) return;
            }
        }
    }
    std::vector<double> coeff_, roots_;
    std::vector<int> nreal_;
};

// Where the camera is, and how it is turned, with respect to the window.
struct CameraMount {
    double x = 0, y = 200;       // position in the plane of the window, millimetres
    double tilt = 0, turn = 0;   // radians
    // c: position in the camera frame, with the distance (positive) as third value.
    // The camera looks at the viewer, so the sign of x changes.
    D3 to_window(const D3& c) const {
        const double x1 = c[0] * std::cos(turn) - c[2] * std::sin(turn), z1 = c[0] * std::sin(turn) + c[2] * std::cos(turn);
        return {x - x1, y + c[1] * std::cos(tilt) - z1 * std::sin(tilt), c[1] * std::sin(tilt) + z1 * std::cos(tilt)};
    }
    // Sets the two angles so that c is straight in front of the centre of the window.
    void centre(const D3& c) {
        auto arc = [](double v) { return std::asin(std::max(-1.0, std::min(1.0, v))); };
        turn = std::atan2(c[0], c[2]) - arc(x / std::hypot(c[0], c[2]));
        const double z1 = c[0] * std::sin(turn) + c[2] * std::cos(turn);
        tilt = std::atan2(c[1], z1) + arc(y / std::hypot(c[1], z1));
    }
};

// One Euro filter (Casiez, Roussel, Vogel, 2012): strong smoothing when the head
// is still, little delay when it moves. It also predicts a short time ahead.
class SmoothPoint {
public:
    D3 cutoff{1.2, 1.2, 0.7};  // Hz when still
    D3 speed{0.012, 0.012, 0.006};  // how fast the cutoff grows with the speed, Hz per (mm/s)
    void reset() { started_ = false; }
    bool started() const { return started_; }
    void update(const D3& x, double time) {
        if (!started_) {
            x_ = x, v_ = {0, 0, 0}, time_ = time, started_ = true;
            return;
        }
        const double dt = std::max(1e-3, time - time_);
        time_ = time;
        for (int i = 0; i < 3; ++i) {
            const double v = (x[i] - x_[i]) / dt;
            v_[i] += alpha(3.0, dt) * (v - v_[i]);
            x_[i] += alpha(cutoff[i] + speed[i] * std::fabs(v_[i]), dt) * (x[i] - x_[i]);
        }
    }
    // Position at the given time, at most 120 ms after the last measurement.
    D3 at(double time) const {
        const double dt = std::min(0.12, std::max(0.0, time - time_));
        return add(x_, mul(v_, dt));
    }
    double last_time() const { return time_; }

private:
    static double alpha(double hz, double dt) {
        const double w = 6.283185307179586 * hz * dt;
        return w / (1 + w);
    }
    D3 x_{0, 0, 0}, v_{0, 0, 0};
    double time_ = 0;
    bool started_ = false;
};

}  // namespace window3d
