cmake_minimum_required(VERSION 3.16)

project(polypp_benchmarks
    VERSION 2.0.0
    DESCRIPTION "Head-to-head C++ benchmark suite: polypp Binary SDK vs Eigen3, GSL, MPSolve, and optional NAG"
    LANGUAGES C CXX
)

# Strictly consume the released binary SDK from https://github.com/cristianburrini/polypp-releases
# Pass -DCMAKE_PREFIX_PATH=/path/to/unpacked/polypp-sdk-<ver>-<platform>
# Note: Linux manylinux_2_28 SDK archives install under lib64/, while Debian/Ubuntu CMake
# defaults FIND_LIBRARY_USE_LIB64_PATHS to OFF; enable lib64 lookup explicitly.
set_property(GLOBAL PROPERTY FIND_LIBRARY_USE_LIB64_PATHS TRUE)
find_package(polypp CONFIG QUIET PATH_SUFFIXES lib/cmake/polypp lib64/cmake/polypp)
if(NOT polypp_FOUND)
    message(FATAL_ERROR
        "Could not find the released polypp C11 Binary SDK (polyppConfig.cmake).\n"
        "Download the SDK archive for your platform from:\n"
        "  https://github.com/cristianburrini/polypp-releases/releases\n"
        "Unpack it and re-run CMake with:\n"
        "  cmake -S benchmarks -B build_bench -DCMAKE_PREFIX_PATH=/path/to/polypp-sdk-<ver>-<platform>"
    )
endif()

find_package(Threads REQUIRED)
find_package(OpenMP COMPONENTS CXX QUIET)

# Auto-detect competitor libraries (all optional; gracefully skipped if absent)
find_package(Eigen3 3.3 QUIET NO_MODULE)
if(NOT Eigen3_FOUND)
    find_path(EIGEN3_INCLUDE_DIR NAMES Eigen/Dense PATH_SUFFIXES eigen3)
endif()

find_path(MPS_INCLUDE_DIR NAMES mps/mps.h)
find_library(MPS_LIBRARY NAMES mps)
find_library(GMP_LIBRARY NAMES gmp)

find_path(GSL_INCLUDE_DIR NAMES gsl/gsl_poly.h)
find_library(GSL_LIBRARY NAMES gsl)
find_library(GSL_CBLAS_LIBRARY NAMES gslcblas)

# Optional commercial NAG C Library (pass -DNAG_INCLUDE_DIR=... -DNAG_LIBRARY=...)
set(NAG_INCLUDE_DIR "" CACHE PATH "Optional path to NAG C Library headers (nag.h)")
set(NAG_LIBRARY "" CACHE FILEPATH "Optional path to NAG C Library (libnagc_nag)")

add_executable(polypp_bench_cpp cpp/bench_cpp.cpp cpp/mpsolve_adapter.cpp)
set_target_properties(polypp_bench_cpp PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON
    CXX_EXTENSIONS OFF
)

target_link_libraries(polypp_bench_cpp PRIVATE polypp::polypp Threads::Threads)

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang|AppleClang")
    target_compile_options(polypp_bench_cpp PRIVATE -O3 -march=native -Wall -Wextra)
elseif(MSVC)
    target_compile_options(polypp_bench_cpp PRIVATE /O2 /arch:AVX2 /W4 /utf-8 /permissive-)
endif()

if(OpenMP_CXX_FOUND)
    target_link_libraries(polypp_bench_cpp PRIVATE OpenMP::OpenMP_CXX)
    target_compile_definitions(polypp_bench_cpp PRIVATE POLYPP_BENCH_HAS_OMP=1)
endif()

if(Eigen3_FOUND)
    target_link_libraries(polypp_bench_cpp PRIVATE Eigen3::Eigen)
    target_compile_definitions(polypp_bench_cpp PRIVATE POLYPP_BENCH_HAS_EIGEN=1)
    message(STATUS "[polypp_bench] Eigen3 found: ${Eigen3_VERSION}")
elseif(EIGEN3_INCLUDE_DIR)
    target_include_directories(polypp_bench_cpp PRIVATE "${EIGEN3_INCLUDE_DIR}")
    target_compile_definitions(polypp_bench_cpp PRIVATE POLYPP_BENCH_HAS_EIGEN=1)
    message(STATUS "[polypp_bench] Eigen3 headers found: ${EIGEN3_INCLUDE_DIR}")
else()
    message(STATUS "[polypp_bench] Eigen3 NOT found (Eigen benchmarks disabled)")
endif()

if(MPS_INCLUDE_DIR AND MPS_LIBRARY)
    target_include_directories(polypp_bench_cpp PRIVATE "${MPS_INCLUDE_DIR}")
    target_link_libraries(polypp_bench_cpp PRIVATE "${MPS_LIBRARY}")
    if(GMP_LIBRARY)
        target_link_libraries(polypp_bench_cpp PRIVATE "${GMP_LIBRARY}")
        target_compile_definitions(polypp_bench_cpp PRIVATE POLYPP_BENCH_HAS_GMP=1)
    endif()
    target_compile_definitions(polypp_bench_cpp PRIVATE POLYPP_BENCH_HAS_MPSOLVE=1)
    message(STATUS "[polypp_bench] MPSolve (libmps) found: ${MPS_LIBRARY}")
else()
    message(STATUS "[polypp_bench] MPSolve (libmps) NOT found (MPSolve benchmarks disabled)")
endif()

if(GSL_INCLUDE_DIR AND GSL_LIBRARY)
    target_include_directories(polypp_bench_cpp PRIVATE "${GSL_INCLUDE_DIR}")
    target_link_libraries(polypp_bench_cpp PRIVATE "${GSL_LIBRARY}")
    if(GSL_CBLAS_LIBRARY)
        target_link_libraries(polypp_bench_cpp PRIVATE "${GSL_CBLAS_LIBRARY}")
    endif()
    target_compile_definitions(polypp_bench_cpp PRIVATE POLYPP_BENCH_HAS_GSL=1)
    message(STATUS "[polypp_bench] GSL found: ${GSL_LIBRARY}")
else()
    message(STATUS "[polypp_bench] GSL NOT found (GSL benchmarks disabled)")
endif()

if(NAG_INCLUDE_DIR AND NAG_LIBRARY)
    target_include_directories(polypp_bench_cpp PRIVATE "${NAG_INCLUDE_DIR}")
    target_link_libraries(polypp_bench_cpp PRIVATE "${NAG_LIBRARY}")
    target_compile_definitions(polypp_bench_cpp PRIVATE POLYPP_BENCH_HAS_NAG=1)
    message(STATUS "[polypp_bench] NAG C Library found: ${NAG_LIBRARY}")
else()
    message(STATUS "[polypp_bench] NAG C Library not configured (pass -DNAG_INCLUDE_DIR=... -DNAG_LIBRARY=... to enable)")
endif()

# Optional Cem Yuksel cyPolynomial (MIT, cemyuksel/cyCodeBase) real-roots-only competitor
set(YUKSEL_INCLUDE_DIR "" CACHE PATH "Optional path to Cem Yuksel cyCodeBase headers (cyPolynomial.h)")
if(NOT YUKSEL_INCLUDE_DIR)
    find_path(YUKSEL_INCLUDE_DIR NAMES cyPolynomial.h)
endif()

# Optional polybench MIT Market Comparison C++ runner
# Pass -DPOLYBENCH_INCLUDE_DIR=/path/to/polybench/include to enable
set(POLYBENCH_INCLUDE_DIR "" CACHE PATH "Optional path to MIT polybench include/ directory")
if(NOT POLYBENCH_INCLUDE_DIR)
    find_path(POLYBENCH_INCLUDE_DIR NAMES polybench/polybench.hpp)
endif()

if(POLYBENCH_INCLUDE_DIR)
    get_filename_component(POLYBENCH_ROOT "${POLYBENCH_INCLUDE_DIR}" DIRECTORY)
    set(POLYBENCH_ADAPTERS_CPP "${POLYBENCH_ROOT}/adapters/cpp")
    if(EXISTS "${POLYBENCH_ADAPTERS_CPP}/mpsolve_adapter.cpp")
        set(_MARKET_MPSOLVE_SRC "${POLYBENCH_ADAPTERS_CPP}/mpsolve_adapter.cpp")
    else()
        set(_MARKET_MPSOLVE_SRC "cpp/mpsolve_adapter.cpp")
    endif()
    add_executable(polybench_market_cpp cpp/polybench_market_cpp.cpp "${_MARKET_MPSOLVE_SRC}")
    set_target_properties(polybench_market_cpp PROPERTIES
        CXX_STANDARD 17
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF
    )
    target_include_directories(polybench_market_cpp PRIVATE "${POLYBENCH_INCLUDE_DIR}" "${POLYBENCH_ADAPTERS_CPP}")
    target_link_libraries(polybench_market_cpp PRIVATE polypp::polypp Threads::Threads)
    include(CheckSymbolExists)
    get_target_property(_POLYPP_INC polypp::polypp INTERFACE_INCLUDE_DIRECTORIES)
    set(CMAKE_REQUIRED_INCLUDES "${_POLYPP_INC}")
    check_symbol_exists(polypp_solve_batch_interval_double "polypp/polypp_capi.h" POLYPP_SDK_HAS_INTERVAL_API)
    unset(CMAKE_REQUIRED_INCLUDES)
    if(NOT POLYPP_SDK_HAS_INTERVAL_API)
        target_compile_definitions(polybench_market_cpp PRIVATE POLYPP_SDK_NO_INTERVAL_API=1)
        message(STATUS "[polypp_bench] polypp SDK interval/first-root API not present; disabling PolyppSdkInterval/FirstRoot adapters")
    endif()
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang|AppleClang")
        target_compile_options(polybench_market_cpp PRIVATE -O3 -march=native -Wall -Wextra)
    elseif(MSVC)
        target_compile_options(polybench_market_cpp PRIVATE /O2 /arch:AVX2 /W4 /utf-8 /permissive-)
    endif()
    if(OpenMP_CXX_FOUND)
        target_link_libraries(polybench_market_cpp PRIVATE OpenMP::OpenMP_CXX)
        target_compile_definitions(polybench_market_cpp PRIVATE POLYPP_BENCH_HAS_OMP=1)
    endif()
    if(Eigen3_FOUND)
        target_link_libraries(polybench_market_cpp PRIVATE Eigen3::Eigen)
        target_compile_definitions(polybench_market_cpp PRIVATE POLYPP_BENCH_HAS_EIGEN=1)
    elseif(EIGEN3_INCLUDE_DIR)
        target_include_directories(polybench_market_cpp PRIVATE "${EIGEN3_INCLUDE_DIR}")
        target_compile_definitions(polybench_market_cpp PRIVATE POLYPP_BENCH_HAS_EIGEN=1)
    endif()
    if(MPS_INCLUDE_DIR AND MPS_LIBRARY)
        target_include_directories(polybench_market_cpp PRIVATE "${MPS_INCLUDE_DIR}")
        target_link_libraries(polybench_market_cpp PRIVATE "${MPS_LIBRARY}")
        if(GMP_LIBRARY)
            target_link_libraries(polybench_market_cpp PRIVATE "${GMP_LIBRARY}")
            target_compile_definitions(polybench_market_cpp PRIVATE POLYPP_BENCH_HAS_GMP=1)
        endif()
        target_compile_definitions(polybench_market_cpp PRIVATE POLYPP_BENCH_HAS_MPSOLVE=1)
    endif()
    if(GSL_INCLUDE_DIR AND GSL_LIBRARY)
        target_include_directories(polybench_market_cpp PRIVATE "${GSL_INCLUDE_DIR}")
        target_link_libraries(polybench_market_cpp PRIVATE "${GSL_LIBRARY}")
        if(GSL_CBLAS_LIBRARY)
            target_link_libraries(polybench_market_cpp PRIVATE "${GSL_CBLAS_LIBRARY}")
        endif()
        target_compile_definitions(polybench_market_cpp PRIVATE POLYPP_BENCH_HAS_GSL=1)
    endif()
    if(YUKSEL_INCLUDE_DIR)
        target_include_directories(polybench_market_cpp PRIVATE "${YUKSEL_INCLUDE_DIR}")
        target_compile_definitions(polybench_market_cpp PRIVATE POLYPP_BENCH_HAS_YUKSEL=1)
        message(STATUS "[polypp_bench] Yuksel cyPolynomial found: ${YUKSEL_INCLUDE_DIR}")
    else()
        message(STATUS "[polypp_bench] Yuksel cyPolynomial NOT configured (pass -DYUKSEL_INCLUDE_DIR=... to enable)")
    endif()
    message(STATUS "[polypp_bench] polybench_market_cpp enabled (${POLYBENCH_INCLUDE_DIR})")
else()
    message(STATUS "[polypp_bench] polybench_market_cpp disabled (pass -DPOLYBENCH_INCLUDE_DIR=... to enable)")
endif()
