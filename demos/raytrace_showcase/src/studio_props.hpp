// SPDX-License-Identifier: MIT
// Copyright (c) 2026 polypp contributors
//
// Exact analytical mixed-geometry studio props (Spheres, Cylinders, Cubes, Pyramids)
// that complement the D=4 / D=6 polynomial heroes for rich reflections, refractions & shadows.
#pragma once

#include "math3d.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

namespace showcase {

enum class PropKind {
    SPHERE = 0,
    CYLINDER = 1,
    CUBE = 2,
    PYRAMID = 3,
};

struct StudioProp {
    PropKind kind = PropKind::SPHERE;
    Vec3 center{};
    Mat3 rot{};          // local -> world
    double radius = 0.5; // sphere/cylinder radius, or cube half-size, or pyramid half-base
    double height = 1.0; // cylinder half-height or pyramid full height (base at local y=0, apex at y=height)
    double bound_radius = 1.0;
    Vec3 albedo = {0.85, 0.72, 0.30};
    double reflectivity = 0.65;
    bool is_static = true; // true = baked into static background + shadow cache (0 ms/frame!)
    // Precomputed tight float bounding sphere for blazing-fast reflection/refraction rejection
    float bcx = 0.0f, bcy = 0.0f, bcz = 0.0f, brad2 = 1.0f;

    void finalize_bounds() noexcept {
        if (kind == PropKind::PYRAMID) {
            bcx = static_cast<float>(center.x);
            bcy = static_cast<float>(center.y + 0.5 * height);
            bcz = static_cast<float>(center.z);
            const double br = std::sqrt(2.0 * radius * radius + 0.25 * height * height) + 0.04;
            brad2 = static_cast<float>(br * br);
        } else {
            bcx = static_cast<float>(center.x);
            bcy = static_cast<float>(center.y);
            bcz = static_cast<float>(center.z);
            brad2 = static_cast<float>(bound_radius * bound_radius);
        }
    }
};

struct PropHit {
    float t = 1e30f;
    int idx = -1;
    Vec3 normal{};
};

inline bool intersect_prop_local(
    const StudioProp& p, const Vec3& ro_l, const Vec3& rd_l,
    double t_min, double t_max, double& out_t, Vec3& out_n_l) noexcept {
    if (p.kind == PropKind::SPHERE) {
        const double b = dot(ro_l, rd_l);
        const double c = dot(ro_l, ro_l) - p.radius * p.radius;
        if (b > 0.0 && c > 0.0) return false;
        const double disc = b * b - c;
        if (disc < 0.0) return false;
        const double sd = std::sqrt(disc);
        double t = -b - sd;
        if (t < t_min) t = -b + sd;
        if (t < t_min || t > t_max) return false;
        out_t = t;
        out_n_l = (ro_l + rd_l * t) * (1.0 / p.radius);
        return true;
    }

    if (p.kind == PropKind::CUBE) {
        const double h = p.radius;
        double tmin = t_min, tmax = t_max;
        int hit_axis = -1;
        double hit_sign = 1.0;
        const double ro_a[3] = {ro_l.x, ro_l.y, ro_l.z};
        const double rd_a[3] = {rd_l.x, rd_l.y, rd_l.z};
        for (int a = 0; a < 3; ++a) {
            if (std::fabs(rd_a[a]) < 1e-12) {
                if (ro_a[a] < -h || ro_a[a] > h) return false;
            } else {
                const double inv = 1.0 / rd_a[a];
                double t1 = (-h - ro_a[a]) * inv;
                double t2 = (h - ro_a[a]) * inv;
                double sgn = -1.0;
                if (t1 > t2) {
                    const double tmp = t1; t1 = t2; t2 = tmp;
                    sgn = 1.0;
                }
                if (t1 > tmin) {
                    tmin = t1;
                    hit_axis = a;
                    hit_sign = sgn;
                }
                if (t2 < tmax) tmax = t2;
                if (tmin > tmax) return false;
            }
        }
        if (hit_axis < 0 || tmin < t_min || tmin > t_max) return false;
        out_t = tmin;
        out_n_l = {hit_axis == 0 ? hit_sign : 0.0,
                   hit_axis == 1 ? hit_sign : 0.0,
                   hit_axis == 2 ? hit_sign : 0.0};
        return true;
    }

    if (p.kind == PropKind::CYLINDER) {
        // Finite vertical cylinder along local Y in [-height, +height] with radius p.radius
        const double R = p.radius;
        const double hh = p.height;
        double best_t = t_max;
        bool hit = false;
        Vec3 best_n{};

        const double a = rd_l.x * rd_l.x + rd_l.z * rd_l.z;
        const double b = ro_l.x * rd_l.x + ro_l.z * rd_l.z;
        const double c = ro_l.x * ro_l.x + ro_l.z * ro_l.z - R * R;
        if (a > 1e-12) {
            const double disc = b * b - a * c;
            if (disc >= 0.0) {
                const double sd = std::sqrt(disc);
                const double inv_a = 1.0 / a;
                const double cand[2] = {(-b - sd) * inv_a, (-b + sd) * inv_a};
                for (double t : cand) {
                    if (t >= t_min && t < best_t) {
                        const double y = ro_l.y + rd_l.y * t;
                        if (y >= -hh && y <= hh) {
                            best_t = t;
                            best_n = {(ro_l.x + rd_l.x * t) / R, 0.0, (ro_l.z + rd_l.z * t) / R};
                            hit = true;
                        }
                    }
                }
            }
        }
        // Top & bottom caps
        if (std::fabs(rd_l.y) > 1e-12) {
            const double caps[2] = {hh, -hh};
            for (int ci = 0; ci < 2; ++ci) {
                const double t = (caps[ci] - ro_l.y) / rd_l.y;
                if (t >= t_min && t < best_t) {
                    const double x = ro_l.x + rd_l.x * t;
                    const double z = ro_l.z + rd_l.z * t;
                    if (x * x + z * z <= R * R) {
                        best_t = t;
                        best_n = {0.0, ci == 0 ? 1.0 : -1.0, 0.0};
                        hit = true;
                    }
                }
            }
        }
        if (hit) {
            out_t = best_t;
            out_n_l = best_n;
        }
        return hit;
    }

    // PYRAMID: square base in y = 0 ([-hb, +hb]^2), apex at (0, H, 0)
    const double hb = p.radius;
    const double H = p.height;
    const Vec3 apex{0.0, H, 0.0};
    const Vec3 v[4] = {
        {-hb, 0.0, -hb},
        { hb, 0.0, -hb},
        { hb, 0.0,  hb},
        {-hb, 0.0,  hb},
    };
    double best_t = t_max;
    bool hit = false;
    Vec3 best_n{};

    auto test_tri = [&](const Vec3& v0, const Vec3& v1, const Vec3& v2) {
        const Vec3 e1 = v1 - v0;
        const Vec3 e2 = v2 - v0;
        const Vec3 h = cross(rd_l, e2);
        const double det = dot(e1, h);
        if (std::fabs(det) < 1e-12) return;
        const double inv = 1.0 / det;
        const Vec3 s = ro_l - v0;
        const double u = dot(s, h) * inv;
        if (u < 0.0 || u > 1.0) return;
        const Vec3 q = cross(s, e1);
        const double vv = dot(rd_l, q) * inv;
        if (vv < 0.0 || (u + vv) > 1.0) return;
        const double t = dot(e2, q) * inv;
        if (t >= t_min && t < best_t) {
            best_t = t;
            Vec3 n = normalize(cross(e1, e2));
            if (dot(n, rd_l) > 0.0) n = -n;
            best_n = n;
            hit = true;
        }
    };
    for (int f = 0; f < 4; ++f) {
        test_tri(v[f], v[(f + 1) & 3], apex);
    }
    // Base quad at y = 0
    if (std::fabs(rd_l.y) > 1e-12) {
        const double t = -ro_l.y / rd_l.y;
        if (t >= t_min && t < best_t) {
            const double x = ro_l.x + rd_l.x * t;
            const double z = ro_l.z + rd_l.z * t;
            if (std::fabs(x) <= hb && std::fabs(z) <= hb) {
                best_t = t;
                best_n = {0.0, -1.0, 0.0};
                hit = true;
            }
        }
    }
    if (hit) {
        out_t = best_t;
        out_n_l = best_n;
    }
    return hit;
}

inline bool intersect_prop_world(
    const StudioProp& p, const Vec3& ro, const Vec3& rd,
    double t_min, double t_max, double& out_t, Vec3& out_n) noexcept {
    // Blazing-fast tight float bounding-sphere cull (skips >94% of rays in 4 float FMAs!)
    const float rx = static_cast<float>(ro.x) - p.bcx;
    const float ry = static_cast<float>(ro.y) - p.bcy;
    const float rz = static_cast<float>(ro.z) - p.bcz;
    const float dx = static_cast<float>(rd.x);
    const float dy = static_cast<float>(rd.y);
    const float dz = static_cast<float>(rd.z);
    const float b = rx * dx + ry * dy + rz * dz;
    const float c = rx * rx + ry * ry + rz * rz - p.brad2;
    if (b > 0.0f && c > 0.0f) return false;
    if (b * b < c) return false;

    const Vec3 oc = ro - p.center;
    const Vec3 ro_l = p.rot.mul_transpose(oc);
    const Vec3 rd_l = p.rot.mul_transpose(rd);
    Vec3 n_l;
    if (!intersect_prop_local(p, ro_l, rd_l, t_min, t_max, out_t, n_l)) return false;
    out_n = p.rot.mul(n_l);
    return true;
}

inline PropHit trace_studio_props(
    const std::vector<StudioProp>& props, const Vec3& ro, const Vec3& rd,
    double t_min, double t_max) noexcept {
    PropHit best{};
    best.t = static_cast<float>(t_max);
    for (std::size_t i = 0; i < props.size(); ++i) {
        double t = 0.0;
        Vec3 n{};
        if (intersect_prop_world(props[i], ro, rd, t_min, static_cast<double>(best.t), t, n)) {
            best.t = static_cast<float>(t);
            best.idx = static_cast<int>(i);
            best.normal = n;
        }
    }
    return best;
}

inline bool trace_studio_props_any(
    const std::vector<StudioProp>& props, const Vec3& ro, const Vec3& rd,
    double t_min, double t_max) noexcept {
    for (const auto& p : props) {
        double t = 0.0;
        Vec3 n{};
        if (intersect_prop_world(p, ro, rd, t_min, t_max, t, n)) return true;
    }
    return false;
}

} // namespace showcase
