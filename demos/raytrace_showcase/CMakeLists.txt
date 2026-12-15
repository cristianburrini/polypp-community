cmake_minimum_required(VERSION 3.16)
project(polypp_raytrace_showcase LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Strictly builds against the public prebuilt C11 Binary SDK (Zero-Source Guarantee).
set(POLYPP_SDK_PREFIX "" CACHE PATH "Path to unpacked polypp C11 Binary SDK prefix")
set(POLYPP_CUDA_INCLUDE_DIR "" CACHE PATH "Optional path to public polypp_cuda.h include directory")
set(POLYPP_CUDA_LIBRARY "" CACHE FILEPATH "Optional path to libpolypp_cuda shared library")
set(YUKSEL_INCLUDE_DIR "" CACHE PATH "Optional path to Yuksel cyCodeBase directory containing cyPolynomial.h & cyCore.h")
set(EIGEN3_INCLUDE_DIR "" CACHE PATH "Optional path to header-only Eigen3 directory containing Eigen/Eigenvalues")
option(SHOWCASE_ENABLE_CUDA "Link optional libpolypp_cuda GPU solver backend" OFF)
option(SHOWCASE_ENABLE_GUI "Enable native interactive desktop window (Win32 on Windows, X11 on Linux/WSLg)" ON)

if(NOT POLYPP_SDK_PREFIX)
    message(FATAL_ERROR "Set -DPOLYPP_SDK_PREFIX=<path> pointing to the unpacked polypp C11 SDK.")
endif()

find_path(POLYPP_INCLUDE_DIR
    NAMES polypp/polypp_capi.h
    PATHS "${POLYPP_SDK_PREFIX}/include"
    NO_DEFAULT_PATH
)
find_library(POLYPP_LIBRARY
    NAMES polypp libpolypp
    PATHS "${POLYPP_SDK_PREFIX}/lib" "${POLYPP_SDK_PREFIX}/bin" "${POLYPP_SDK_PREFIX}/Release"
    NO_DEFAULT_PATH
)
if(NOT POLYPP_INCLUDE_DIR OR NOT POLYPP_LIBRARY)
    message(FATAL_ERROR "Could not locate polypp/polypp_capi.h or libpolypp under POLYPP_SDK_PREFIX=${POLYPP_SDK_PREFIX}")
endif()

find_package(OpenMP COMPONENTS CXX QUIET)
find_package(Threads REQUIRED)

add_executable(polypp_raytrace_showcase
    src/main.cpp
)

target_include_directories(polypp_raytrace_showcase PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
    "${POLYPP_INCLUDE_DIR}"
)
target_link_libraries(polypp_raytrace_showcase PRIVATE "${POLYPP_LIBRARY}" Threads::Threads)

if(OpenMP_CXX_FOUND)
    target_link_libraries(polypp_raytrace_showcase PRIVATE OpenMP::OpenMP_CXX)
    target_compile_definitions(polypp_raytrace_showcase PRIVATE SHOWCASE_HAS_OPENMP=1)
endif()

if(YUKSEL_INCLUDE_DIR AND EXISTS "${YUKSEL_INCLUDE_DIR}/cyPolynomial.h")
    target_include_directories(polypp_raytrace_showcase PRIVATE "${YUKSEL_INCLUDE_DIR}")
    target_compile_definitions(polypp_raytrace_showcase PRIVATE SHOWCASE_HAS_YUKSEL=1)
    message(STATUS "Yuksel cyPolynomial.h enabled from: ${YUKSEL_INCLUDE_DIR}")
else()
    message(STATUS "Yuksel cyPolynomial.h not configured (pass -DYUKSEL_INCLUDE_DIR=<dir> to enable head-to-head vs Yuksel)")
endif()

if(EIGEN3_INCLUDE_DIR AND EXISTS "${EIGEN3_INCLUDE_DIR}/Eigen/Eigenvalues")
    target_include_directories(polypp_raytrace_showcase PRIVATE "${EIGEN3_INCLUDE_DIR}")
    target_compile_definitions(polypp_raytrace_showcase PRIVATE SHOWCASE_HAS_EIGEN=1)
    message(STATUS "Eigen3 companion-matrix baseline enabled from: ${EIGEN3_INCLUDE_DIR}")
endif()

if(SHOWCASE_ENABLE_CUDA)
    find_package(CUDAToolkit REQUIRED)
    if(NOT POLYPP_CUDA_INCLUDE_DIR)
        set(POLYPP_CUDA_INCLUDE_DIR "${POLYPP_INCLUDE_DIR}")
    endif()
    if(NOT POLYPP_CUDA_LIBRARY)
        find_library(POLYPP_CUDA_LIBRARY
            NAMES polypp_cuda libpolypp_cuda
            PATHS "${POLYPP_SDK_PREFIX}/lib"
        )
    endif()
    if(NOT POLYPP_CUDA_LIBRARY)
        message(FATAL_ERROR "SHOWCASE_ENABLE_CUDA=ON requires -DPOLYPP_CUDA_LIBRARY=<path/to/libpolypp_cuda.so>")
    endif()
    target_include_directories(polypp_raytrace_showcase PRIVATE "${POLYPP_CUDA_INCLUDE_DIR}")
    target_link_libraries(polypp_raytrace_showcase PRIVATE "${POLYPP_CUDA_LIBRARY}" CUDA::cudart)
    target_compile_definitions(polypp_raytrace_showcase PRIVATE SHOWCASE_HAS_CUDA=1)
    message(STATUS "polypp CUDA GPU backend enabled: ${POLYPP_CUDA_LIBRARY}")
endif()

if(SHOWCASE_ENABLE_GUI)
    if(WIN32)
        target_link_libraries(polypp_raytrace_showcase PRIVATE user32 gdi32 winmm)
        target_compile_definitions(polypp_raytrace_showcase PRIVATE SHOWCASE_GUI_WIN32=1)
    elseif(APPLE)
        enable_language(OBJCXX)
        target_sources(polypp_raytrace_showcase PRIVATE src/gui_cocoa.mm)
        target_link_libraries(polypp_raytrace_showcase PRIVATE "-framework Cocoa")
        target_compile_definitions(polypp_raytrace_showcase PRIVATE SHOWCASE_GUI_COCOA=1)
        message(STATUS "Native macOS Cocoa interactive window enabled")
    else()
        find_package(X11 QUIET)
        if(X11_FOUND)
            target_include_directories(polypp_raytrace_showcase PRIVATE ${X11_INCLUDE_DIR})
            target_link_libraries(polypp_raytrace_showcase PRIVATE ${X11_LIBRARIES})
            target_compile_definitions(polypp_raytrace_showcase PRIVATE SHOWCASE_GUI_X11=1)
            message(STATUS "Native Linux/WSLg X11 interactive window enabled")
        else()
            message(STATUS "X11 not found; building headless-only showcase")
        endif()
    endif()
endif()

if(MSVC)
    target_compile_options(polypp_raytrace_showcase PRIVATE /O2 /arch:AVX2 /W4 /utf-8 /wd4100 /wd4244 /wd4305)
else()
    target_compile_options(polypp_raytrace_showcase PRIVATE -O3 -Wall -Wextra -Wno-unused-parameter)
    get_filename_component(POLYPP_LIB_DIR "${POLYPP_LIBRARY}" DIRECTORY)
    set_target_properties(polypp_raytrace_showcase PROPERTIES
        BUILD_RPATH "${POLYPP_LIB_DIR}"
        INSTALL_RPATH "${POLYPP_LIB_DIR}"
    )
    if(SHOWCASE_ENABLE_CUDA AND POLYPP_CUDA_LIBRARY)
        get_filename_component(POLYPP_CUDA_LIB_DIR "${POLYPP_CUDA_LIBRARY}" DIRECTORY)
        set_property(TARGET polypp_raytrace_showcase APPEND PROPERTY BUILD_RPATH "${POLYPP_CUDA_LIB_DIR}")
    endif()
endif()

include(CTest)
if(BUILD_TESTING)
    add_test(NAME test_raytrace_showcase_verify
             COMMAND polypp_raytrace_showcase --headless --verify --width 640 --height 360)
endif()
