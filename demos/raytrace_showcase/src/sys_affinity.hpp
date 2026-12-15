// SPDX-License-Identifier: MIT
// Copyright (c) 2026 polypp contributors
#pragma once

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <thread>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <timeapi.h>
#elif defined(__linux__)
#include <pthread.h>
#include <sched.h>
#include <time.h>
#elif defined(__APPLE__)
#include <time.h>
#endif

namespace showcase {

struct CorePlan {
    int ui_core = 0;
    int left_core = 0;
    int right_core = 1;
    int logical_cores = 1;
};

// Choose distinct physical CPU cores (avoiding SMT sibling pairs 0/1, 2/3, 4/5 when >= 6 logical CPUs exist)
// so Windows Resource Monitor / Task Manager ("Logical processors" view) and Linux htop show
// crystal-clear, contention-free per-core utilization for Left vs. Right solvers.
inline CorePlan select_core_plan() {
    const int n = std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
    CorePlan plan;
    plan.logical_cores = n;
    if (n >= 6) {
        plan.ui_core = 0;
        plan.left_core = 2;
        plan.right_core = 4;
    } else if (n >= 4) {
        plan.ui_core = 0;
        plan.left_core = 1;
        plan.right_core = 2;
    } else if (n >= 2) {
        plan.ui_core = 0;
        plan.left_core = 0;
        plan.right_core = 1;
    } else {
        plan.ui_core = 0;
        plan.left_core = 0;
        plan.right_core = 0;
    }
    return plan;
}

inline bool pin_current_thread_to_core(int core_id) {
    if (core_id < 0) return false;
#if defined(_WIN32)
    if (core_id >= static_cast<int>(sizeof(DWORD_PTR) * 8)) return false;
    const DWORD_PTR mask = (DWORD_PTR{1} << core_id);
    return SetThreadAffinityMask(GetCurrentThread(), mask) != 0;
#elif defined(__linux__)
    if (core_id >= CPU_SETSIZE) return false;
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(core_id, &set);
    return pthread_setaffinity_np(pthread_self(), sizeof(set), &set) == 0;
#else
    (void)core_id;
    return false;
#endif
}

// Query true OS-accounted CPU time consumed by the calling thread (user + kernel), in seconds.
// Directly matches what Windows Task Manager / Resource Monitor and Linux htop report for the pinned core.
inline double current_thread_cpu_seconds() {
#if defined(_WIN32)
    FILETIME ct{}, et{}, kt{}, ut{};
    if (!GetThreadTimes(GetCurrentThread(), &ct, &et, &kt, &ut)) return 0.0;
    const auto to_u64 = [](const FILETIME& ft) -> std::uint64_t {
        return (static_cast<std::uint64_t>(ft.dwHighDateTime) << 32) |
               static_cast<std::uint64_t>(ft.dwLowDateTime);
    };
    return static_cast<double>(to_u64(kt) + to_u64(ut)) * 1e-7;
#elif defined(__linux__) || defined(__APPLE__)
    struct timespec ts {};
    if (clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts) != 0) return 0.0;
    return static_cast<double>(ts.tv_sec) + static_cast<double>(ts.tv_nsec) * 1e-9;
#else
    return 0.0;
#endif
}

struct ScopedHighResTimer {
    ScopedHighResTimer() {
#if defined(_WIN32)
        timeBeginPeriod(1);
#endif
    }
    ~ScopedHighResTimer() {
#if defined(_WIN32)
        timeEndPeriod(1);
#endif
    }
    ScopedHighResTimer(const ScopedHighResTimer&) = delete;
    ScopedHighResTimer& operator=(const ScopedHighResTimer&) = delete;
};

// Sleep efficiently (yielding CPU so OS core utilization drops truthfully) until ~1.2ms before deadline,
// then do a brief yield tail for sub-millisecond frame pacing accuracy.
inline void precise_sleep_until(std::chrono::steady_clock::time_point deadline) {
    const auto now = std::chrono::steady_clock::now();
    if (now >= deadline) return;
    const auto sleep_target = deadline - std::chrono::microseconds(1200);
    if (now < sleep_target) {
        std::this_thread::sleep_until(sleep_target);
    }
    while (std::chrono::steady_clock::now() < deadline) {
        std::this_thread::yield();
    }
}

} // namespace showcase
