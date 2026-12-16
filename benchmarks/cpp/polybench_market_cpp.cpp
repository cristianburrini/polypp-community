// SPDX-License-Identifier: MIT
// Copyright (c) 2026 polypp contributors
//
// Head-to-head C++ Market Comparison runner built on the MIT `polybench` framework.
// Consumes strictly the released polypp C11 Binary SDK (<polypp/polypp_capi.h>)
// alongside Eigen3, GSL, and MPSolve 3.2 (libmps) over federated `.pbench` shards.

#include <polybench/polybench.hpp>

#include <polypp_sdk_adapter.hpp>
#include <eigen_adapter.hpp>
#include <gsl_adapter.hpp>
#include <mpsolve_pb_adapter.hpp>
#include <yuksel_adapter.hpp>

#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

using namespace polybench;

int main(int argc, char** argv) {
    std::vector<std::string> manifests;
    std::string cache_dir;
    std::string report_json;
    std::string report_md;
    std::vector<std::string> filter_ids;
    std::vector<std::string> filter_tags;
    std::vector<std::string> exclude_tags;
    std::string recommended_for;
    bool include_mpsolve = true;
    bool include_omp = true;
    bool graphics_mode = false;

    RunConfig cfg;
    cfg.sampling.mode = SamplingMode::STRATIFIED;
    cfg.sampling.seed = 0x20261214ULL;
    cfg.sampling.per_dataset = 128;
    cfg.bench_warmup = 1;
    cfg.bench_repeats = 15;
    cfg.min_bench_ms = 5000.0; // Default 5-second sustained timed window per dataset
    cfg.default_gate.max_non_finite = 0.0;
    cfg.default_gate.max_false_certifications = 0.0;
    cfg.default_gate.max_rouche_failures = 0.0;
    cfg.default_gate.max_bwd_err = 1e-4;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto need = [&](const char* opt) -> std::string {
            if (i + 1 >= argc) {
                std::cerr << "Missing value for " << opt << "\n";
                std::exit(2);
            }
            return argv[++i];
        };
        if (arg == "--manifest") manifests.push_back(need("--manifest"));
        else if (arg == "--cache-dir") cache_dir = need("--cache-dir");
        else if (arg == "--mode") cfg.sampling.mode = (need("--mode") == "full") ? SamplingMode::FULL : SamplingMode::STRATIFIED;
        else if (arg == "--seed") cfg.sampling.seed = std::strtoull(need("--seed").c_str(), nullptr, 0);
        else if (arg == "--per-dataset") cfg.sampling.per_dataset = static_cast<std::size_t>(std::strtoull(need("--per-dataset").c_str(), nullptr, 10));
        else if (arg == "--repeats") cfg.bench_repeats = std::atoi(need("--repeats").c_str());
        else if (arg == "--min-bench-ms") cfg.min_bench_ms = std::stod(need("--min-bench-ms"));
        else if (arg == "--no-mpsolve") include_mpsolve = false;
        else if (arg == "--no-omp") include_omp = false;
        else if (arg == "--graphics") graphics_mode = true;
        else if (arg == "--report-json") report_json = need("--report-json");
        else if (arg == "--report-md") report_md = need("--report-md");
        else if (arg == "--dataset") filter_ids.push_back(need("--dataset"));
        else if (arg == "--tag") filter_tags.push_back(need("--tag"));
        else if (arg == "--exclude-tag") exclude_tags.push_back(need("--exclude-tag"));
        else if (arg == "--recommended-for") recommended_for = need("--recommended-for");
        else if (arg == "--help" || arg == "-h") {
            std::cout << "Usage: polybench_market_cpp --manifest <path> --cache-dir <dir>\n"
                      << "       [--mode sample|full] [--seed 0x...] [--per-dataset 128] [--repeats 3]\n"
                      << "       [--no-mpsolve] [--no-omp] [--dataset <id>] [--tag <tag>]\n"
                      << "       [--exclude-tag <tag>] [--recommended-for <tier>]\n"
                      << "       [--report-json <path>] [--report-md <path>]\n";
            return 0;
        } else {
            std::cerr << "Unknown option: " << arg << "\n";
            return 2;
        }
    }

    if (manifests.empty() || cache_dir.empty()) {
        std::cerr << "Error: --manifest and --cache-dir are required.\n";
        return 2;
    }

    DatasetStore store(cache_dir);
    for (const auto& mp : manifests) store.add_manifest_file(mp);
    CatalogQuery q;
    q.ids = filter_ids;
    q.tags = filter_tags;
    q.exclude_tags = exclude_tags;
    q.recommended_for = recommended_for;
    auto entries = store.query(q);
    if (entries.empty()) {
        std::cerr << "Error: no matching datasets found.\n";
        return 2;
    }

    if (graphics_mode) {
        BenchmarkReport br;
        br.seed = cfg.sampling.seed;
        br.mode = (cfg.sampling.mode == SamplingMode::FULL) ? "full" : "sample";

        // 1. First-Root [0, 1] Head-to-Head (FP32 & FP64, 1T & OMP): polypp vs Yuksel cy::PolynomialFirstRoot
        {
            Runner fr_runner;
            fr_runner.clear_evaluators();
            fr_runner.add_evaluator(std::make_shared<FirstRootEvaluator>());
            fr_runner.add_evaluator(std::make_shared<PerformanceEvaluator>());
            RunConfig gcfg = cfg;
            gcfg.eval_mode = EvalMode::FIRST_ROOT;
            gcfg.eval_options.interval_min = 0.0;
            gcfg.eval_options.interval_max = 1.0;
            gcfg.allow_coeff_downcast = true; // Allow FP32 comparison on R64 graphics shards (identical float cast for all)
            gcfg.default_gate.max_bwd_err = -1.0;

            std::vector<std::unique_ptr<ISolverAdapter>> fr_owned;
#if !defined(POLYPP_SDK_NO_INTERVAL_API)
            fr_owned.push_back(std::make_unique<polypp_market::PolyppSdkFirstRootAdapter<float>>(false));
            fr_owned.push_back(std::make_unique<polypp_market::PolyppSdkFirstRootAdapter<double>>(false));
            if (include_omp) {
                fr_owned.push_back(std::make_unique<polypp_market::PolyppSdkFirstRootAdapter<float>>(true));
                fr_owned.push_back(std::make_unique<polypp_market::PolyppSdkFirstRootAdapter<double>>(true));
            }
#endif
#ifdef POLYPP_BENCH_HAS_YUKSEL
            fr_owned.push_back(std::make_unique<polypp_market::YukselFirstRootAdapter<float>>(false, cy::PolynomialDefaultError<float>(), "default"));
            fr_owned.push_back(std::make_unique<polypp_market::YukselFirstRootAdapter<double>>(false, cy::PolynomialDefaultError<double>(), "default"));
            fr_owned.push_back(std::make_unique<polypp_market::YukselFirstRootAdapter<double>>(false, 1e-12, "1e12"));
            if (include_omp) {
                fr_owned.push_back(std::make_unique<polypp_market::YukselFirstRootAdapter<float>>(true, cy::PolynomialDefaultError<float>(), "default"));
                fr_owned.push_back(std::make_unique<polypp_market::YukselFirstRootAdapter<double>>(true, cy::PolynomialDefaultError<double>(), "default"));
                fr_owned.push_back(std::make_unique<polypp_market::YukselFirstRootAdapter<double>>(true, 1e-12, "1e12"));
            }
#endif
            std::vector<ISolverAdapter*> fr_ptrs;
            for (auto& a : fr_owned) fr_ptrs.push_back(a.get());
            BenchmarkReport fr_br = fr_runner.compare_streaming(store, entries, fr_ptrs, gcfg);
            for (auto& rep : fr_br.solvers) {
                for (auto& dm : rep.datasets) {
                    if (dm.skipped) continue;
                    auto fm = dm.scalars.find("false_miss_well_cond_count");
                    auto fh = dm.scalars.find("false_hit_well_cond_count");
                    if ((fm != dm.scalars.end() && fm->second > 0.0) ||
                        (fh != dm.scalars.end() && fh->second > 0.0)) {
                        dm.passed = false;
                        rep.passed = false;
                    }
                }
                br.solvers.push_back(std::move(rep));
            }
        }

        // 2. All-Interval-Roots [0, 1] Head-to-Head (FP32 & FP64, OMP): polypp vs Yuksel cy::PolynomialRoots(0, 1)
        {
            Runner iv_runner;
            iv_runner.clear_evaluators();
            iv_runner.add_evaluator(std::make_shared<IntervalRealRootEvaluator>());
            iv_runner.add_evaluator(std::make_shared<PerformanceEvaluator>());
            RunConfig icfg = cfg;
            icfg.eval_mode = EvalMode::REAL_INTERVAL;
            icfg.eval_options.interval_min = 0.0;
            icfg.eval_options.interval_max = 1.0;
            icfg.allow_coeff_downcast = true;
            icfg.default_gate.max_bwd_err = -1.0;

            std::vector<std::unique_ptr<ISolverAdapter>> iv_owned;
#if !defined(POLYPP_SDK_NO_INTERVAL_API)
            iv_owned.push_back(std::make_unique<polypp_market::PolyppSdkIntervalAdapter<float>>(include_omp));
            iv_owned.push_back(std::make_unique<polypp_market::PolyppSdkIntervalAdapter<double>>(include_omp));
#endif
#ifdef POLYPP_BENCH_HAS_YUKSEL
            iv_owned.push_back(std::make_unique<polypp_market::YukselIntervalAdapter<float>>(include_omp, cy::PolynomialDefaultError<float>(), "default"));
            iv_owned.push_back(std::make_unique<polypp_market::YukselIntervalAdapter<double>>(include_omp, cy::PolynomialDefaultError<double>(), "default"));
            iv_owned.push_back(std::make_unique<polypp_market::YukselIntervalAdapter<double>>(include_omp, 1e-12, "1e12"));
#endif
            std::vector<ISolverAdapter*> iv_ptrs;
            for (auto& a : iv_owned) iv_ptrs.push_back(a.get());
            BenchmarkReport iv_br = iv_runner.compare_streaming(store, entries, iv_ptrs, icfg);
            for (auto& rep : iv_br.solvers) {
                for (auto& dm : rep.datasets) {
                    if (dm.skipped) continue;
                    auto wc = dm.scalars.find("interval_nreal_well_cond_mismatches");
                    if (wc != dm.scalars.end() && wc->second > 0.0) {
                        dm.passed = false;
                        rep.passed = false;
                    }
                }
                br.solvers.push_back(std::move(rep));
            }
        }

        std::cout << Reporter::to_markdown(br);
        if (!report_json.empty()) {
            Reporter::write_json_file(report_json, br);
            std::cerr << "[market-cpp] Wrote Graphics JSON report: " << report_json << "\n";
        }
        if (!report_md.empty()) {
            Reporter::write_markdown_file(report_md, br);
            std::cerr << "[market-cpp] Wrote Graphics Markdown report: " << report_md << "\n";
        }
        polypp_set_active_isa(POLYPP_ISA_AUTO);
        return 0;
    }

    // Build all C++ market comparison adapters (strictly released SDK + installed competitors)
    std::vector<std::unique_ptr<ISolverAdapter>> owned;
    std::vector<ISolverAdapter*> adapters;
    auto add_adapter = [&](std::unique_ptr<ISolverAdapter> a) {
        adapters.push_back(a.get());
        owned.push_back(std::move(a));
    };

    add_adapter(std::make_unique<polypp_market::PolyppSdkAdapter>(
        POLYPP_ISA_AUTO, 53, polypp_market::SdkMode::STANDARD, false));
    if (include_omp) {
        add_adapter(std::make_unique<polypp_market::PolyppSdkAdapter>(
            POLYPP_ISA_AUTO, 53, polypp_market::SdkMode::STANDARD, true));
        add_adapter(std::make_unique<polypp_market::PolyppSdkAdapter>(
            POLYPP_ISA_AUTO, 24, polypp_market::SdkMode::STANDARD, true));
        add_adapter(std::make_unique<polypp_market::PolyppSdkAdapter>(
            POLYPP_ISA_AUTO, 53, polypp_market::SdkMode::CERTIFIED, true));
        add_adapter(std::make_unique<polypp_market::PolyppSdkAdapter>(
            POLYPP_ISA_AUTO, 53, polypp_market::SdkMode::DIAGNOSED, true));
    } else {
        add_adapter(std::make_unique<polypp_market::PolyppSdkAdapter>(
            POLYPP_ISA_AUTO, 24, polypp_market::SdkMode::STANDARD, false));
        add_adapter(std::make_unique<polypp_market::PolyppSdkAdapter>(
            POLYPP_ISA_AUTO, 53, polypp_market::SdkMode::CERTIFIED, false));
    }

#ifdef POLYPP_BENCH_HAS_EIGEN
    add_adapter(std::make_unique<polypp_market::EigenMarketAdapter>(false));
    if (include_omp) {
        add_adapter(std::make_unique<polypp_market::EigenMarketAdapter>(true));
    }
#endif

#ifdef POLYPP_BENCH_HAS_GSL
    add_adapter(std::make_unique<polypp_market::GslMarketAdapter>(false));
    if (include_omp) {
        add_adapter(std::make_unique<polypp_market::GslMarketAdapter>(true));
    }
#endif

#ifdef POLYPP_BENCH_HAS_MPSOLVE
    if (include_mpsolve) {
        add_adapter(std::make_unique<polypp_market::MpsolveMarketAdapter>(
            bench::MpsGoal::Approximate, 53, false));
        add_adapter(std::make_unique<polypp_market::MpsolveMarketAdapter>(
            bench::MpsGoal::Isolate, 53, true));
    }
#endif

    Runner runner;
    BenchmarkReport br = runner.compare_streaming(store, entries, adapters, cfg);

    // Apply uniform FP64 backward-error audit flag across all solvers for the Market Leaderboard
    for (auto& sr : br.solvers) {
        if (sr.metadata.precision_bits >= 53) {
            for (auto& dm : sr.datasets) {
                if (dm.skipped) continue;
                auto it = dm.scalars.find("bwd_max");
                const bool is_extreme = (dm.dataset_id == "poly_wilkinson_mignotte_ortho" ||
                                         dm.dataset_id == "poly_exact_multiplicity" ||
                                         dm.dataset_id == "poly_tight_clusters" ||
                                         dm.dataset_id == "poly_jenkins_traub_493" ||
                                         dm.dataset_id == "poly_mpsolve_poltests");
                const double lim = is_extreme ? 1e-6 : 1e-10;
                if (it != dm.scalars.end() && it->second > lim) {
                    dm.passed = false;
                    sr.passed = false;
                }
            }
        }
    }

    // Real-roots-only head-to-head comparison: polypp C11 SDK (1T & OMP) vs Yuksel cyPolynomial (1T & OMP)
    {
        Runner real_runner;
        real_runner.clear_evaluators();
        real_runner.add_evaluator(std::make_shared<RealRootEvaluator>());
        real_runner.add_evaluator(std::make_shared<PerformanceEvaluator>());
        RunConfig rcfg = cfg;
        rcfg.eval_mode = EvalMode::REAL_ONLY;
        rcfg.default_gate.max_bwd_err = -1.0;

        std::vector<std::unique_ptr<ISolverAdapter>> real_owned;
        real_owned.push_back(std::make_unique<polypp_market::PolyppSdkRealOnlyAdapter>(false));
        if (include_omp) {
            real_owned.push_back(std::make_unique<polypp_market::PolyppSdkRealOnlyAdapter>(true));
        }
#ifdef POLYPP_BENCH_HAS_YUKSEL
        real_owned.push_back(std::make_unique<polypp_market::YukselMarketAdapter>(false, 1e-12, "f64"));
        if (include_omp) {
            real_owned.push_back(std::make_unique<polypp_market::YukselMarketAdapter>(true, 1e-12, "f64"));
            real_owned.push_back(std::make_unique<polypp_market::YukselMarketAdapter>(true, 6e-7, "default"));
        }
#endif
        std::vector<ISolverAdapter*> real_ptrs;
        for (auto& ra : real_owned) real_ptrs.push_back(ra.get());
        BenchmarkReport real_br = real_runner.compare_streaming(store, entries, real_ptrs, rcfg);
        for (auto& rrep : real_br.solvers) {
            for (auto& dm : rrep.datasets) {
                if (dm.skipped) continue;
                auto wc = dm.scalars.find("nreal_well_cond_mismatches");
                if (wc != dm.scalars.end() && wc->second > 0.0) {
                    dm.passed = false;
                    rrep.passed = false;
                }
            }
            br.solvers.push_back(std::move(rrep));
        }
    }

    std::cout << Reporter::to_markdown(br);
    if (!report_json.empty()) {
        Reporter::write_json_file(report_json, br);
        std::cerr << "[market-cpp] Wrote JSON report: " << report_json << "\n";
    }
    if (!report_md.empty()) {
        Reporter::write_markdown_file(report_md, br);
        std::cerr << "[market-cpp] Wrote Markdown report: " << report_md << "\n";
    }
    polypp_set_active_isa(POLYPP_ISA_AUTO);
    return 0;
}
