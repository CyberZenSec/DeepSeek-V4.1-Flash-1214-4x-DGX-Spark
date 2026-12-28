add_library(dsmodel STATIC model.cu ops.cu fused.cu sample.cu prefill.cu state.cu spec.cu wave_probe.cu spill.cpp loop.cu attic.cpp vmm.cpp)
target_include_directories(dsmodel PUBLIC ${CMAKE_SOURCE_DIR})
target_link_libraries(dsmodel PUBLIC dsattn dsk_kernels dsgb10_comm engram dsw_loader dspark)

add_executable(coll_tests tests/coll_tests.cu)
target_include_directories(coll_tests PRIVATE ${CMAKE_SOURCE_DIR}/attn/tests)
target_link_libraries(coll_tests dsmodel)

# B3: the batch spec step's layout and verdicts (spec_batch.h) against a host reference; host only, no GPU
add_executable(spec_batch_test tests/spec_batch_test.cu)
target_include_directories(spec_batch_test PRIVATE ${CMAKE_SOURCE_DIR})

# Wave 12 formal property & invariant tests (Gumbel finiteness/parity, CERT=2 Cauchy-Schwarz soundness, wide bounds)
add_executable(wave12_invariants_test tests/wave12_invariants_test.cu)
target_include_directories(wave12_invariants_test PRIVATE ${CMAKE_SOURCE_DIR})

add_executable(loop_parity_test tests/loop_parity_test.cu)
target_include_directories(loop_parity_test PRIVATE ${CMAKE_SOURCE_DIR})
target_link_libraries(loop_parity_test dsmodel)

# Profiling builds (-DDSGB10_NVTX=ON): NVTX ranges per turn, chunk, layer and part for nsys (model/nvtx.h),
# and DSGB10_ROUTE_DUMP (model/prefill.cu). The ranges cost nothing without a profiler attached.
option(DSGB10_NVTX "NVTX ranges in the model and the server, for nsys" OFF)
if(DSGB10_NVTX)
  target_compile_definitions(dsmodel PUBLIC DSGB10_NVTX)
endif()
add_executable(scratch_arena_test tests/scratch_arena_test.cpp)
target_include_directories(scratch_arena_test PRIVATE ${CMAKE_SOURCE_DIR})
