add_library(flash_attention INTERFACE)

target_include_directories(flash_attention INTERFACE
  ${CMAKE_CURRENT_SOURCE_DIR}
  ${CMAKE_SOURCE_DIR}/common/include
)

target_link_libraries(flash_attention INTERFACE
  CUDA::cudart
)

function(add_flash_attention_kernel target_name source_file)
  add_library(${target_name} STATIC ${source_file})

  target_link_libraries(${target_name} PUBLIC
    flash_attention
  )

  set_target_properties(${target_name} PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
  )
endfunction()

add_flash_attention_kernel(flash_attention_v0 kernels/v0_unfused.cu)
add_flash_attention_kernel(flash_attention_v1 kernels/v1_fused_row.cu)
# Keep the original V2 target and launcher for existing callers and profilers.
add_flash_attention_kernel(flash_attention_v2 kernels/v2a_tiled_pipelined.cu)
add_flash_attention_kernel(flash_attention_v2b kernels/v2b_tiled_pipelined.cu)
add_flash_attention_kernel(flash_attention_v3 kernels/v3_tensorcore.cu)
add_flash_attention_kernel(flash_attention_v3b kernels/v3b_tensorcore.cu)

option(FA_V3_DEBUG_DUMP "Dump the first V3 score and probability fragments" OFF)
if(FA_V3_DEBUG_DUMP)
  target_compile_definitions(flash_attention_v3 PRIVATE V3_DEBUG_DUMP)
endif()

foreach(bench IN ITEMS bench_flash_attention bench_flash_attention_lite)
  add_executable(${bench} benchmark/${bench}.cu)
  target_link_libraries(${bench} PRIVATE
    flash_attention_v0 flash_attention_v1 flash_attention_v2
    flash_attention_v2b flash_attention_v3
  )
endforeach()
target_link_libraries(bench_flash_attention_lite PRIVATE flash_attention_v3b)

# Keep the 60-case timing grid and its CSV output out of routine regression runs.
add_test(NAME flash_attention_bench COMMAND bench_flash_attention_lite)

add_flash_attention_kernel(flash_attention_v0_profile kernels/v0_unfused_profile.cu)
add_executable(profile_flash_attention_v0 benchmark/profile_v0.cu)
target_link_libraries(profile_flash_attention_v0 PRIVATE
  flash_attention_v0_profile flash_attention_v0
)
add_test(NAME flash_attention_v0_profile COMMAND profile_flash_attention_v0 --check)

add_executable(profile_flash_attention_v2 benchmark/profile_v2.cu)
target_link_libraries(profile_flash_attention_v2 PRIVATE flash_attention_v2)

add_subdirectory(ablation EXCLUDE_FROM_ALL)
