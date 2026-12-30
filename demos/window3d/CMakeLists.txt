cmake_minimum_required(VERSION 3.16)
project(polypp_window3d LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release)
endif()

# Builds against the public C11 Binary SDK only.
set(POLYPP_SDK_PREFIX "" CACHE PATH "Path to unpacked polypp C11 Binary SDK prefix")
if(NOT POLYPP_SDK_PREFIX)
    message(FATAL_ERROR "Set -DPOLYPP_SDK_PREFIX=<path> pointing to the unpacked polypp C11 SDK.")
endif()
find_path(POLYPP_INCLUDE_DIR NAMES polypp/polypp_capi.h PATHS "${POLYPP_SDK_PREFIX}/include" NO_DEFAULT_PATH)
find_library(POLYPP_LIBRARY NAMES polypp libpolypp
    PATHS "${POLYPP_SDK_PREFIX}/lib" "${POLYPP_SDK_PREFIX}/bin" NO_DEFAULT_PATH)
if(NOT POLYPP_INCLUDE_DIR OR NOT POLYPP_LIBRARY)
    message(FATAL_ERROR "Could not locate polypp/polypp_capi.h or libpolypp under POLYPP_SDK_PREFIX=${POLYPP_SDK_PREFIX}")
endif()
find_package(Threads REQUIRED)

# Checks without a camera: images, times and accuracy of the eye position.
add_executable(window3d_check src/check.cpp)
target_include_directories(window3d_check PRIVATE src "${POLYPP_INCLUDE_DIR}")
target_link_libraries(window3d_check PRIVATE "${POLYPP_LIBRARY}" Threads::Threads)
enable_testing()
add_test(NAME window3d_check COMMAND window3d_check "${CMAKE_CURRENT_BINARY_DIR}")

# The application with the camera: macOS 14 or later.
if(APPLE)
    enable_language(OBJCXX)
    add_executable(window3d MACOSX_BUNDLE src/main.mm)
    target_include_directories(window3d PRIVATE src "${POLYPP_INCLUDE_DIR}")
    target_compile_options(window3d PRIVATE -fobjc-arc)
    target_link_libraries(window3d PRIVATE "${POLYPP_LIBRARY}" Threads::Threads
        "-framework Cocoa" "-framework AVFoundation" "-framework CoreMedia" "-framework CoreVideo"
        "-framework QuartzCore" "-framework Vision")
    set_target_properties(window3d PROPERTIES
        OBJCXX_STANDARD 17
        OSX_DEPLOYMENT_TARGET 14.0
        MACOSX_BUNDLE_INFO_PLIST "${CMAKE_CURRENT_SOURCE_DIR}/src/Info.plist")
    # An ad-hoc signature of the whole bundle: macOS needs it to remember the camera permission.
    add_custom_command(TARGET window3d POST_BUILD
        COMMAND codesign --force --sign - "$<TARGET_BUNDLE_DIR:window3d>" VERBATIM)
endif()
