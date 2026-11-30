set(upstream ${CMAKE_CURRENT_SOURCE_DIR}/../../../../vendor/burstmerge/libburstmerge)
add_library(burstmerge_core STATIC
    raw_input.cpp
    memory_merge.cpp
    ${upstream}/src/core/float_image.cpp
    ${upstream}/src/core/pipeline_frame.cpp
    ${upstream}/src/core/profiler.cpp
    ${upstream}/src/core/task_executor.cpp
    ${upstream}/src/align/align.cpp
    ${upstream}/src/align/align_common.cpp
    ${upstream}/src/align/align_dense.cpp
    ${upstream}/src/align/align_pyramid.cpp
    ${upstream}/src/align/align_standard.cpp
    ${upstream}/src/align/align_warp.cpp
    ${upstream}/src/merge/spatial.cpp
)
target_compile_features(burstmerge_core PUBLIC cxx_std_17)
target_compile_definitions(burstmerge_core PRIVATE BURSTMERGE_NO_FREQUENCY)
set_target_properties(burstmerge_core PROPERTIES
    POSITION_INDEPENDENT_CODE YES
    CXX_EXTENSIONS OFF
    CXX_VISIBILITY_PRESET hidden
)
target_include_directories(burstmerge_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_include_directories(burstmerge_core PRIVATE ${upstream}/include)
if(TARGET rawpipeline_parallel)
    target_link_libraries(burstmerge_core PRIVATE rawpipeline_parallel)
    target_compile_options(burstmerge_core PRIVATE -O3)
else()
    find_package(OpenMP REQUIRED COMPONENTS CXX)
    target_link_libraries(burstmerge_core PRIVATE OpenMP::OpenMP_CXX)
endif()
