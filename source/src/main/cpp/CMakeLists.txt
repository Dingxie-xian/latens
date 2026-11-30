cmake_minimum_required(VERSION 3.22.1)
project(rawpipeline LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

option(RAWPIPELINE_OPENMP "Use the existing OpenMP worker team" ON)
set(RAWPIPELINE_MAX_WORKERS 4 CACHE STRING "Maximum worker team for single-frame development (1-6)")
if(NOT RAWPIPELINE_MAX_WORKERS MATCHES "^[1-6]$")
    message(FATAL_ERROR "RAWPIPELINE_MAX_WORKERS must be an integer from 1 to 6")
endif()

add_library(rawpipeline_parallel INTERFACE)
target_compile_definitions(rawpipeline_parallel INTERFACE RAWPIPELINE_MAX_WORKERS=${RAWPIPELINE_MAX_WORKERS})
if(RAWPIPELINE_OPENMP)
    target_compile_options(rawpipeline_parallel INTERFACE -fopenmp)
    target_link_options(rawpipeline_parallel INTERFACE -fopenmp -static-openmp)
endif()
add_subdirectory(burstmerge)
add_subdirectory(amaze)
add_subdirectory(../../../vendor/rawr-amaze rawr-amaze)

add_library(rawpipeline SHARED
    raw_pipeline_jni.cpp
    raw_develop.cpp
    fil_highlights.cpp
    single_frame.cpp
    chroma_denoise.cpp
    hdr/hdr_alignment.cpp
    hdr/hdr_merge.cpp
)
target_link_libraries(rawpipeline PRIVATE burstmerge_core rawpipeline_amaze rawpipeline_parallel rawr_amaze android)
target_compile_options(rawpipeline PRIVATE -O3 -Wall -Wextra)
target_link_options(rawpipeline PRIVATE -Wl,--exclude-libs,ALL)
set_target_properties(rawpipeline PROPERTIES CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN YES)
include(vulkan/shaders.cmake)
