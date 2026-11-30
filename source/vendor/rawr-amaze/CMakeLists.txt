# Shader embedding is configured by the Android module.
add_library(rawr_amaze STATIC src/Pipeline.cpp)
target_include_directories(rawr_amaze PUBLIC include)
target_compile_options(rawr_amaze PRIVATE -O3 -Wall -Wextra)
target_link_libraries(rawr_amaze PUBLIC vulkan)
