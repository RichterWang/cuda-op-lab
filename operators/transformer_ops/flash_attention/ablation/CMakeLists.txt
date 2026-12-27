# Compile the experimental controls only when this target is requested.
add_executable(ablation_experiments
  experiments.cu
  b_v_access/b01.cu
  b_v_access/b10.cu
  c_v2a_pipeline/c1_sync.cu
  c_v2a_pipeline/c1_async.cu
  d_v2b_pipeline/v2b_single.cu
)
target_link_libraries(ablation_experiments PRIVATE
  flash_attention_v0 flash_attention_v2 flash_attention_v2b
)
set_target_properties(ablation_experiments PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
