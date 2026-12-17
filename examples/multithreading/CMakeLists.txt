cmake_minimum_required(VERSION 3.16)
project(polypp_multithreading_examples LANGUAGES C CXX)

set_property(GLOBAL PROPERTY FIND_LIBRARY_USE_LIB64_PATHS TRUE)
find_package(polypp CONFIG REQUIRED PATH_SUFFIXES lib/cmake/polypp lib64/cmake/polypp)
find_package(Threads REQUIRED)
find_package(OpenMP COMPONENTS CXX QUIET)

# 1. Pure C++17 std::thread zero-copy strided example (zero OpenMP dependency)
add_executable(cpp_std_thread_strided cpp_std_thread_strided.cpp)
set_target_properties(cpp_std_thread_strided PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON
    CXX_EXTENSIONS OFF
)
target_link_libraries(cpp_std_thread_strided PRIVATE polypp::polypp Threads::Threads)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang|AppleClang")
    target_compile_options(cpp_std_thread_strided PRIVATE -O3 -Wall -Wextra -Werror)
elseif(MSVC)
    target_compile_options(cpp_std_thread_strided PRIVATE /O2 /W4 /WX /utf-8 /permissive-)
endif()

# 2. Optional client-side OpenMP example driving zero-OpenMP libpolypp
if(OpenMP_CXX_FOUND)
    add_executable(cpp_openmp_client_strided cpp_openmp_client_strided.cpp)
    set_target_properties(cpp_openmp_client_strided PROPERTIES
        CXX_STANDARD 17
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF
    )
    target_link_libraries(cpp_openmp_client_strided PRIVATE polypp::polypp OpenMP::OpenMP_CXX)
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang|AppleClang")
        target_compile_options(cpp_openmp_client_strided PRIVATE -O3 -Wall -Wextra -Werror)
    elseif(MSVC)
        target_compile_options(cpp_openmp_client_strided PRIVATE /O2 /W4 /WX /utf-8 /permissive-)
    endif()
    message(STATUS "[polypp_mt_examples] Building cpp_openmp_client_strided (client OpenMP found)")
else()
    message(STATUS "[polypp_mt_examples] OpenMP not found; skipping optional cpp_openmp_client_strided")
endif()
