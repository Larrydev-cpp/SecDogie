cmake_minimum_required(VERSION 3.16)
project(secdogie_cortex_simd C)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)

add_library(secdogie_cortex_simd SHARED cortex_simd.c)
target_include_directories(secdogie_cortex_simd PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})

# Strict IEEE-754 NaN/Inf preservation: NEVER enable -ffast-math or -ffinite-math-only.
if(MSVC)
    target_compile_options(secdogie_cortex_simd PRIVATE /O2 /W4 /fp:precise)
else()
    target_compile_options(secdogie_cortex_simd PRIVATE
        -O3
        -march=native
        -fno-math-errno
        -fno-trapping-math
        -fPIC
        -Wall
        -Wextra
        -Werror
    )
    target_link_libraries(secdogie_cortex_simd PRIVATE m)
endif()

set_target_properties(secdogie_cortex_simd PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
)
