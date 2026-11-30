set(RTPROCESS "${CMAKE_CURRENT_SOURCE_DIR}/../../../../vendor/librtprocess")

add_library(rawpipeline_rcd STATIC
    demosaic.cpp
    "${RTPROCESS}/src/demosaic/rcd.cc"
)
set_target_properties(rawpipeline_rcd PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_compile_features(rawpipeline_rcd PRIVATE cxx_std_17)
target_compile_definitions(rawpipeline_rcd PRIVATE LIBRTPROCESS_STATIC)
target_include_directories(rawpipeline_rcd PRIVATE ".." "${RTPROCESS}/src/include")
target_link_libraries(rawpipeline_rcd PRIVATE rawpipeline_parallel)

if(ANDROID)
    target_compile_options(rawpipeline_rcd PRIVATE -O3)
endif()
