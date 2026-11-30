set(RTPROCESS "${CMAKE_CURRENT_SOURCE_DIR}/../../../../vendor/librtprocess")

add_library(rawpipeline_amaze STATIC
    demosaic.cpp
    "${RTPROCESS}/src/demosaic/amaze.cc"
    "${RTPROCESS}/src/demosaic/rcd.cc"
    "${RTPROCESS}/src/demosaic/border.cc"
)
set_target_properties(rawpipeline_amaze PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_compile_features(rawpipeline_amaze PRIVATE cxx_std_17)
target_compile_definitions(rawpipeline_amaze PRIVATE LIBRTPROCESS_STATIC)
target_include_directories(rawpipeline_amaze PRIVATE ".." "${RTPROCESS}/src/include")
target_link_libraries(rawpipeline_amaze PRIVATE rawpipeline_parallel)

if(ANDROID)
    target_compile_options(rawpipeline_amaze PRIVATE -O3)
endif()
