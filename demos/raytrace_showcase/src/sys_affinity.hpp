// SPDX-License-Identifier: MIT
// Copyright (c) 2026 polypp contributors
#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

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
#include <mach/mach.h>
#include <mach/thread_policy.h>
#include <pthread.h>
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
#elif defined(__APPLE__)
    // Request a distinct Mach scheduler affinity tag per core_id so macOS places UI, Left,
    // and Right solver threads onto separate physical cores / L2 clusters.
    thread_affinity_policy_data_t policy = {core_id + 1};
    const kern_return_t kr = thread_policy_set(
        pthread_mach_thread_np(pthread_self()),
        THREAD_AFFINITY_POLICY,
        reinterpret_cast<thread_policy_t>(&policy),
        THREAD_AFFINITY_POLICY_COUNT);
    return kr == KERN_SUCCESS;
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

// ============================================================================
// OffloadExecutor — runs non-solver rendering work (ray-batch assembly & shading)
// on dedicated FREE CPU cores (strictly disjoint from UI #0 and Solver Cores #2/#4!)
// so the pinned solver threads measure 100% PURE polynomial solver CPU% in
// Windows Resource Monitor / Task Manager with zero Amdahl's-Law dilution!
// ============================================================================
class OffloadExecutor {
public:
    explicit OffloadExecutor(std::vector<int> helper_cores) : cores_(std::move(helper_cores)) {
        if (cores_.empty()) return;
        running_ = true;
        workers_.reserve(cores_.size());
        for (std::size_t i = 0; i < cores_.size(); ++i) {
            const int cid = cores_[i];
            workers_.emplace_back([this, i, cid]() {
                pin_current_thread_to_core(cid);
                std::size_t local_gen = 0;
                for (;;) {
                    std::function<void(std::size_t, std::size_t)> task;
                    std::size_t n_threads = 1;
                    {
                        std::unique_lock<std::mutex> lk(mtx_);
                        cv_work_.wait(lk, [&]() { return !running_ || gen_ != local_gen; });
                        if (!running_) return;
                        local_gen = gen_;
                        task = cur_task_;
                        n_threads = active_threads_;
                    }
                    if (i < n_threads && task) {
                        task(i, n_threads);
                    }
                    {
                        std::lock_guard<std::mutex> lk(mtx_);
                        if (++done_count_ == workers_.size()) {
                            cv_done_.notify_one();
                        }
                    }
                }
            });
        }
    }

    ~OffloadExecutor() {
        if (!workers_.empty()) {
            {
                std::lock_guard<std::mutex> lk(mtx_);
                running_ = false;
            }
            cv_work_.notify_all();
            for (auto& t : workers_) {
                if (t.joinable()) t.join();
            }
        }
    }

    OffloadExecutor(const OffloadExecutor&) = delete;
    OffloadExecutor& operator=(const OffloadExecutor&) = delete;

    // Run a single task completely on helper core 0 while the caller (solver core) sleeps at 0% CPU!
    void run_single(std::function<void()> fn) {
        if (workers_.empty()) {
            fn();
            return;
        }
        run_parallel(1, [&fn](std::size_t, std::size_t) { fn(); });
    }

    // Run a data-parallel task across all helper cores while the caller (solver core) sleeps at 0% CPU!
    void run_parallel(std::size_t max_threads, std::function<void(std::size_t, std::size_t)> fn) {
        if (workers_.empty()) {
            fn(0, 1);
            return;
        }
        const std::size_t nt = std::max<std::size_t>(1, std::min(max_threads, workers_.size()));
        {
            std::lock_guard<std::mutex> lk(mtx_);
            cur_task_ = std::move(fn);
            active_threads_ = nt;
            done_count_ = 0;
            ++gen_;
        }
        cv_work_.notify_all();
        std::unique_lock<std::mutex> lk(mtx_);
        cv_done_.wait(lk, [&]() { return done_count_ == workers_.size(); });
        cur_task_ = nullptr;
    }

private:
    std::vector<int> cores_;
    std::vector<std::thread> workers_;
    std::mutex mtx_;
    std::condition_variable cv_work_;
    std::condition_variable cv_done_;
    std::function<void(std::size_t, std::size_t)> cur_task_;
    std::size_t active_threads_ = 1;
    std::size_t done_count_ = 0;
    std::size_t gen_ = 0;
    bool running_ = false;
};

} // namespace showcase
