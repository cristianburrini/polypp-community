cmake_minimum_required(VERSION 3.16)
project(polypp_batch_threads LANGUAGES CXX)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release)
endif()
set_property(GLOBAL PROPERTY FIND_LIBRARY_USE_LIB64_PATHS TRUE)
find_package(polypp CONFIG REQUIRED PATH_SUFFIXES lib/cmake/polypp lib64/cmake/polypp)
find_package(Threads REQUIRED)

enable_testing()
foreach(name example test)
    add_executable(batch_threads_${name} ${name}.cpp)
    set_target_properties(batch_threads_${name} PROPERTIES
        CXX_STANDARD 11
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF
    )
    target_link_libraries(batch_threads_${name} PRIVATE polypp::polypp Threads::Threads)
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang|AppleClang")
        target_compile_options(batch_threads_${name} PRIVATE -Wall -Wextra -Werror)
    elseif(MSVC)
        target_compile_options(batch_threads_${name} PRIVATE /W4 /WX /utf-8 /permissive-)
    endif()
    add_test(NAME batch_threads_${name} COMMAND batch_threads_${name})
endforeach()
