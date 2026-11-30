set(rawr_shaders "${CMAKE_CURRENT_SOURCE_DIR}/../../../vendor/rawr-amaze/shaders")
set(shader_dir "${CMAKE_CURRENT_SOURCE_DIR}/vulkan/shaders")
set(shader_build_dir "${CMAKE_CURRENT_BINARY_DIR}/raw-vulkan")
file(MAKE_DIRECTORY "${shader_build_dir}")

file(GLOB ndk_shader_tools LIST_DIRECTORIES true "${CMAKE_ANDROID_NDK}/shader-tools/*")
find_program(RAW_GLSLC glslc HINTS ${ndk_shader_tools} REQUIRED)
file(GLOB amaze_spirv CONFIGURE_DEPENDS "${rawr_shaders}/spv/*.spv")
set(shader_inputs ${amaze_spirv})
foreach(source IN ITEMS
    "${rawr_shaders}/amaze_import.comp"
    "${rawr_shaders}/amaze_export.comp"
    "${shader_dir}/raw16_prepare.comp"
    "${shader_dir}/raw16_expand_peak.comp"
    "${shader_dir}/rcd.comp"
)
    get_filename_component(shader_name "${source}" NAME)
    set(binary "${shader_build_dir}/${shader_name}.spv")
    add_custom_command(
        OUTPUT "${binary}"
        COMMAND "${RAW_GLSLC}" --target-env=vulkan1.1 -O "-I${rawr_shaders}" "${source}" -o "${binary}"
        DEPENDS "${source}" "${rawr_shaders}/amaze_tile.glsl"
        VERBATIM
    )
    list(APPEND shader_inputs "${binary}")
endforeach()

set(fil_vendor_dir "${CMAKE_CURRENT_SOURCE_DIR}/../../../vendor/filcamera")
foreach(pass IN ITEMS 0 6 12 7 8 9 10 13)
    set(source "${shader_dir}/fil_single.comp")
    set(binary "${shader_build_dir}/fil_single_${pass}.comp.spv")
    add_custom_command(
        OUTPUT "${binary}"
        COMMAND "${RAW_GLSLC}" --target-env=vulkan1.1 -O "-I${fil_vendor_dir}"
                "-DFIL_FIXED_PASS=${pass}" "${source}" -o "${binary}"
        DEPENDS "${source}" "${fil_vendor_dir}/highlights.glsl"
        VERBATIM
    )
    list(APPEND shader_inputs "${binary}")
endforeach()

set(fil_rcd "${shader_build_dir}/rcd_fil.comp.spv")
add_custom_command(
    OUTPUT "${fil_rcd}"
    COMMAND "${RAW_GLSLC}" --target-env=vulkan1.1 -O -DRCD_FIL_HEADROOM
            "${shader_dir}/rcd.comp" -o "${fil_rcd}"
    DEPENDS "${shader_dir}/rcd.comp"
    VERBATIM
)
list(APPEND shader_inputs "${fil_rcd}")

set(shader_header "${shader_build_dir}/raw_shaders.h")
set(embed_script "${CMAKE_CURRENT_SOURCE_DIR}/vulkan/embed_spirv.cmake")
add_custom_command(
    OUTPUT "${shader_header}"
    COMMAND "${CMAKE_COMMAND}" "-DINPUTS=${shader_inputs}" "-DOUTPUT=${shader_header}" -P "${embed_script}"
    DEPENDS ${shader_inputs} "${embed_script}"
    VERBATIM
)
target_sources(rawpipeline PRIVATE vulkan/raw_vulkan.cpp vulkan/fil_pipeline.cpp
               vulkan/vulkan_compute.cpp "${shader_header}")
target_include_directories(rawpipeline PRIVATE "${shader_build_dir}")
