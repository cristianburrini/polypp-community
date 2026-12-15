// SPDX-License-Identifier: MIT
// Copyright (c) 2026 polypp contributors
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace showcase {

struct Vec3 {
    double x = 0.0, y = 0.0, z = 0.0;
    Vec3() = default;
    Vec3(double x_, double y_, double z_) : x(x_), y(y_), z(z_) {}
};

inline Vec3 operator+(const Vec3& a, const Vec3& b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline Vec3 operator-(const Vec3& a, const Vec3& b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline Vec3 operator-(const Vec3& a) { return {-a.x, -a.y, -a.z}; }
inline Vec3 operator*(const Vec3& a, double s) { return {a.x * s, a.y * s, a.z * s}; }
inline Vec3 operator*(double s, const Vec3& a) { return {a.x * s, a.y * s, a.z * s}; }
inline Vec3 operator*(const Vec3& a, const Vec3& b) { return {a.x * b.x, a.y * b.y, a.z * b.z}; }
inline double dot(const Vec3& a, const Vec3& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline Vec3 cross(const Vec3& a, const Vec3& b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline double length(const Vec3& a) { return std::sqrt(dot(a, a)); }
inline Vec3 normalize(const Vec3& a) {
    const double l = length(a);
    return (l > 1e-30) ? (a * (1.0 / l)) : Vec3{0.0, 1.0, 0.0};
}
inline Vec3 reflect(const Vec3& v, const Vec3& n) { return v - n * (2.0 * dot(v, n)); }
inline double clamp01(double v) { return v < 0.0 ? 0.0 : (v > 1.0 ? 1.0 : v); }

struct Mat3 {
    double m[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};

    Vec3 mul(const Vec3& v) const {
        return {
            m[0][0] * v.x + m[0][1] * v.y + m[0][2] * v.z,
            m[1][0] * v.x + m[1][1] * v.y + m[1][2] * v.z,
            m[2][0] * v.x + m[2][1] * v.y + m[2][2] * v.z,
        };
    }

    Vec3 mul_transpose(const Vec3& v) const {
        return {
            m[0][0] * v.x + m[1][0] * v.y + m[2][0] * v.z,
            m[0][1] * v.x + m[1][1] * v.y + m[2][1] * v.z,
            m[0][2] * v.x + m[1][2] * v.y + m[2][2] * v.z,
        };
    }

    static Mat3 from_euler_xyz(double rx, double ry, double rz) {
        const double cx = std::cos(rx), sx = std::sin(rx);
        const double cy = std::cos(ry), sy = std::sin(ry);
        const double cz = std::cos(rz), sz = std::sin(rz);
        Mat3 r;
        r.m[0][0] = cy * cz;
        r.m[0][1] = sx * sy * cz - cx * sz;
        r.m[0][2] = cx * sy * cz + sx * sz;
        r.m[1][0] = cy * sz;
        r.m[1][1] = sx * sy * sz + cx * cz;
        r.m[1][2] = cx * sy * sz - sx * cz;
        r.m[2][0] = -sy;
        r.m[2][1] = sx * cy;
        r.m[2][2] = cx * cy;
        return r;
    }
};

// Analytic ray-sphere intersection for tight bounding-volume culling.
// Returns true iff ray intersects sphere within [t_min_in, t_max_in], writing clamped [t_lo, t_hi].
inline bool intersect_bounding_sphere(
    const Vec3& ro, const Vec3& rd, const Vec3& center, double radius,
    double t_min_in, double t_max_in, double& t_lo, double& t_hi) {
    const Vec3 oc = ro - center;
    const double b = dot(oc, rd);
    const double c = dot(oc, oc) - radius * radius;
    const double disc = b * b - c;
    if (disc < 0.0) return false;
    const double sd = std::sqrt(disc);
    double t0 = -b - sd;
    double t1 = -b + sd;
    if (t1 < t_min_in || t0 > t_max_in) return false;
    t_lo = std::max(t0, t_min_in);
    t_hi = std::min(t1, t_max_in);
    return t_hi > t_lo;
}

// Build exact ascending quartic coefficients c[0..4] for ray o_loc + (t_lo + u*h)*d_loc (u in [0, 1])
// intersecting torus (x^2 + y^2 + z^2 + R^2 - r^2)^2 - 4*R^2*(x^2 + z^2) = 0.
// If shift_origin == true, shifts origin to o_loc + t_lo*d_loc (well-conditioned local coordinates).
// If shift_origin == false, evaluates directly in camera coordinates over [0, t_hi] (CAD large-world stress!).
inline void build_torus_quartic_unit(
    const Vec3& o_loc, const Vec3& d_loc, double R, double r,
    double t_lo, double t_hi, bool shift_origin, double c_out[5]) {
    const Vec3 o = shift_origin ? (o_loc + d_loc * t_lo) : o_loc;
    const double h = shift_origin ? (t_hi - t_lo) : t_hi;
    const double alpha = dot(o, d_loc);
    const double beta = dot(o, o) + R * R - r * r;
    const double k = 4.0 * R * R;

    const double e0 = o.x * o.x + o.z * o.z;
    const double e1 = 2.0 * (o.x * d_loc.x + o.z * d_loc.z);
    const double e2 = d_loc.x * d_loc.x + d_loc.z * d_loc.z;

    const double a0 = beta * beta - k * e0;
    const double a1 = 4.0 * alpha * beta - k * e1;
    const double a2 = 4.0 * alpha * alpha + 2.0 * beta - k * e2;
    const double a3 = 4.0 * alpha;
    const double a4 = 1.0;

    // Scale s = u * h -> c_k = a_k * h^k, then normalize by max(|c_k|) to prevent FP32 overflow on huge d!
    const double h2 = h * h;
    const double h3 = h2 * h;
    const double h4 = h2 * h2;
    double c0 = a0;
    double c1 = a1 * h;
    double c2 = a2 * h2;
    double c3 = a3 * h3;
    double c4 = a4 * h4;

    const double scale = std::max({std::fabs(c0), std::fabs(c1), std::fabs(c2), std::fabs(c3), std::fabs(c4), 1e-30});
    const double inv = 1.0 / scale;
    c_out[0] = c0 * inv;
    c_out[1] = c1 * inv;
    c_out[2] = c2 * inv;
    c_out[3] = c3 * inv;
    c_out[4] = c4 * inv;
}

// Fast native FP32 ray-sphere test with early rejection BEFORE sqrt (skips ~70% of rays!).
inline bool intersect_bounding_sphere_f32(
    float ox, float oy, float oz,
    float dx, float dy, float dz,
    float cx, float cy, float cz, float rad2,
    float t_min_in, float t_max_in, float& t_lo, float& t_hi) noexcept {
    const float rx = ox - cx;
    const float ry = oy - cy;
    const float rz = oz - cz;
    const float b = rx * dx + ry * dy + rz * dz;
    const float c = rx * rx + ry * ry + rz * rz - rad2;
    if (b > 0.0f && c > 0.0f) return false; // ray points away from sphere!
    const float disc = b * b - c;
    if (disc < 0.0f) return false;
    const float sd = std::sqrt(disc);
    const float t0 = -b - sd;
    const float t1 = -b + sd;
    if (t1 < t_min_in || t0 > t_max_in) return false;
    t_lo = (t0 > t_min_in) ? t0 : t_min_in;
    t_hi = (t1 < t_max_in) ? t1 : t_max_in;
    return t_hi > t_lo;
}

// Fast native FP32 torus quartic builder for well-conditioned shifted-origin intervals [t_lo, t_hi].
inline void build_torus_quartic_unit_f32(
    float ox, float oy, float oz,
    float dx, float dy, float dz,
    float R2_minus_r2, float k4R2,
    float t_lo, float t_hi, float c_out[5]) noexcept {
    const float sx = ox + dx * t_lo;
    const float sy = oy + dy * t_lo;
    const float sz = oz + dz * t_lo;
    const float h = t_hi - t_lo;

    const float alpha = sx * dx + sy * dy + sz * dz;
    const float beta = (sx * sx + sy * sy + sz * sz) + R2_minus_r2;

    const float e0 = sx * sx + sz * sz;
    const float e1 = 2.0f * (sx * dx + sz * dz);
    const float e2 = dx * dx + dz * dz;

    const float a0 = beta * beta - k4R2 * e0;
    const float a1 = 4.0f * alpha * beta - k4R2 * e1;
    const float a2 = 4.0f * alpha * alpha + 2.0f * beta - k4R2 * e2;
    const float a3 = 4.0f * alpha;

    const float h2 = h * h;
    const float h3 = h2 * h;
    const float h4 = h2 * h2;
    const float c0 = a0;
    const float c1 = a1 * h;
    const float c2 = a2 * h2;
    const float c3 = a3 * h3;
    const float c4 = h4;

    float m = std::fabs(c4);
    float t = std::fabs(c3); if (t > m) m = t;
    t = std::fabs(c2); if (t > m) m = t;
    t = std::fabs(c1); if (t > m) m = t;
    t = std::fabs(c0); if (t > m) m = t;
    const float inv_m = (m > 1e-30f) ? (1.0f / m) : 1.0f;
    c_out[0] = c0 * inv_m;
    c_out[1] = c1 * inv_m;
    c_out[2] = c2 * inv_m;
    c_out[3] = c3 * inv_m;
    c_out[4] = c4 * inv_m;
}

inline Vec3 torus_normal_local(const Vec3& p, double R, double r) {
    const double s = dot(p, p) + R * R - r * r;
    const double k = 2.0 * R * R;
    return normalize({p.x * (s - k), p.y * s, p.z * (s - k)});
}

inline void torus_normal_local_f32(
    float px, float py, float pz, float R2_minus_r2, float two_R2,
    float& nx, float& ny, float& nz) noexcept {
    const float s = px * px + py * py + pz * pz + R2_minus_r2;
    const float sk = s - two_R2;
    const float gx = px * sk;
    const float gy = py * s;
    const float gz = pz * sk;
    const float inv_l = 1.0f / std::max(1e-20f, std::sqrt(gx * gx + gy * gy + gz * gz));
    nx = gx * inv_l;
    ny = gy * inv_l;
    nz = gz * inv_l;
}

// Snell's Law refraction in FP32 (incident unit vector I, unit normal N opposing I, eta = n1/n2).
// Returns false on Total Internal Reflection (TIR), setting out to the reflected direction.
inline bool refract_f32(
    float ix, float iy, float iz,
    float nx, float ny, float nz,
    float eta,
    float& ox, float& oy, float& oz) noexcept {
    const float cosi = -(ix * nx + iy * ny + iz * nz);
    const float k = 1.0f - eta * eta * (1.0f - cosi * cosi);
    if (k < 0.0f) {
        // Total Internal Reflection
        const float d2 = 2.0f * (ix * nx + iy * ny + iz * nz);
        ox = ix - d2 * nx;
        oy = iy - d2 * ny;
        oz = iz - d2 * nz;
        const float inv = 1.0f / std::max(1e-20f, std::sqrt(ox * ox + oy * oy + oz * oz));
        ox *= inv; oy *= inv; oz *= inv;
        return false;
    }
    const float factor = eta * cosi - std::sqrt(k);
    ox = eta * ix + factor * nx;
    oy = eta * iy + factor * ny;
    oz = eta * iz + factor * nz;
    const float inv = 1.0f / std::max(1e-20f, std::sqrt(ox * ox + oy * oy + oz * oz));
    ox *= inv; oy *= inv; oz *= inv;
    return true;
}

// Build exact ascending degree-6 coefficients c[0..6] for ray intersecting the iconic Taubin Sextic Heart:
//   F(x, y, z) = (x^2 + (9/4)*y^2 + z^2 - 1)^3 - x^2 * z^3 - (9/80)*y^2 * z^3 = 0
// Evaluates P(u) = F(o_shift + u * d_scaled) for u in [0, 1].
inline void build_taubin_heart_sextic_unit(
    const Vec3& o_loc, const Vec3& d_loc,
    double t_lo, double t_hi, double c_out[7]) {
    const Vec3 o = o_loc + d_loc * t_lo;
    const Vec3 d = d_loc * (t_hi - t_lo);

    // A(u) = q0 + q1*u + q2*u^2 = x^2 + 2.25*y^2 + z^2 - 1
    const double q0 = o.x * o.x + 2.25 * o.y * o.y + o.z * o.z - 1.0;
    const double q1 = 2.0 * (o.x * d.x + 2.25 * o.y * d.y + o.z * d.z);
    const double q2 = d.x * d.x + 2.25 * d.y * d.y + d.z * d.z;

    // A^2 (degree 4)
    const double a2[5] = {
        q0 * q0,
        2.0 * q0 * q1,
        q1 * q1 + 2.0 * q0 * q2,
        2.0 * q1 * q2,
        q2 * q2,
    };

    // A^3 (degree 6)
    double p[7] = {0, 0, 0, 0, 0, 0, 0};
    for (int i = 0; i < 5; ++i) {
        p[i] += a2[i] * q0;
        p[i + 1] += a2[i] * q1;
        p[i + 2] += a2[i] * q2;
    }

    // B(u) = b0 + b1*u + b2*u^2 = x^2 + (9/80)*y^2
    constexpr double kY = 9.0 / 80.0;
    const double b[3] = {
        o.x * o.x + kY * o.y * o.y,
        2.0 * (o.x * d.x + kY * o.y * d.y),
        d.x * d.x + kY * d.y * d.y,
    };

    // Z^3(u) = (o.z + d.z*u)^3 (degree 3)
    const double oz = o.z, dz = d.z;
    const double z3[4] = {
        oz * oz * oz,
        3.0 * oz * oz * dz,
        3.0 * oz * dz * dz,
        dz * dz * dz,
    };

    // Subtract B(u) * Z^3(u) (degree 5)
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 4; ++j) {
            p[i + j] -= b[i] * z3[j];
        }
    }

    double scale = 1e-30;
    for (int k = 0; k <= 6; ++k) scale = std::max(scale, std::fabs(p[k]));
    const double inv = 1.0 / scale;
    for (int k = 0; k <= 6; ++k) c_out[k] = p[k] * inv;
}

inline Vec3 taubin_heart_normal_local(const Vec3& p) {
    const double a = p.x * p.x + 2.25 * p.y * p.y + p.z * p.z - 1.0;
    const double a2 = a * a;
    const double z2 = p.z * p.z;
    const double z3 = z2 * p.z;
    const double gx = 6.0 * a2 * p.x - 2.0 * p.x * z3;
    const double gy = 13.5 * a2 * p.y - (9.0 / 40.0) * p.y * z3;
    const double gz = 6.0 * a2 * p.z - 3.0 * z2 * (p.x * p.x + (9.0 / 80.0) * p.y * p.y);
    return normalize({gx, gy, gz});
}

// Smooth Degree-6 Octahedral Star Sculpture (simple roots, zero degenerate equator):
//   F(x, y, z) = (x^2 + y^2 + z^2)^3 - 1.45*(x^4 + y^4 + z^4) + 0.24 = 0
inline void build_sextic_star_unit(
    const Vec3& o_loc, const Vec3& d_loc,
    double t_lo, double t_hi, double c_out[7]) {
    const Vec3 o = o_loc + d_loc * t_lo;
    const Vec3 d = d_loc * (t_hi - t_lo);

    // R2(u) = q0 + q1*u + q2*u^2 = x^2 + y^2 + z^2
    const double q0 = dot(o, o);
    const double q1 = 2.0 * dot(o, d);
    const double q2 = dot(d, d);

    const double r4[5] = {
        q0 * q0,
        2.0 * q0 * q1,
        q1 * q1 + 2.0 * q0 * q2,
        2.0 * q1 * q2,
        q2 * q2,
    };
    double p[7] = {0.24, 0, 0, 0, 0, 0, 0};
    for (int i = 0; i < 5; ++i) {
        p[i] += r4[i] * q0;
        p[i + 1] += r4[i] * q1;
        p[i + 2] += r4[i] * q2;
    }

    auto sub_pow4 = [&](double a, double b) {
        const double a2 = a * a, b2 = b * b;
        constexpr double k = 1.45;
        p[0] -= k * (a2 * a2);
        p[1] -= k * (4.0 * a2 * a * b);
        p[2] -= k * (6.0 * a2 * b2);
        p[3] -= k * (4.0 * a * b2 * b);
        p[4] -= k * (b2 * b2);
    };
    sub_pow4(o.x, d.x);
    sub_pow4(o.y, d.y);
    sub_pow4(o.z, d.z);

    double scale = 1e-30;
    for (int k = 0; k <= 6; ++k) scale = std::max(scale, std::fabs(p[k]));
    const double inv = 1.0 / scale;
    for (int k = 0; k <= 6; ++k) c_out[k] = p[k] * inv;
}

inline Vec3 sextic_star_normal_local(const Vec3& p) {
    const double r2 = dot(p, p);
    const double r4 = r2 * r2;
    const double gx = 6.0 * r4 * p.x - 5.8 * p.x * p.x * p.x;
    const double gy = 6.0 * r4 * p.y - 5.8 * p.y * p.y * p.y;
    const double gz = 6.0 * r4 * p.z - 5.8 * p.z * p.z * p.z;
    return normalize({gx, gy, gz});
}

} // namespace showcase
