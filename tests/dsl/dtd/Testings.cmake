# Copyright (c) 2026 NVIDIA Corporation.  All rights reserved.

#
# Shared Memory Testings
#
parsec_addtest_cmd(dsl/dtd/empty ${SHM_TEST_CMD_LIST} dsl/dtd/dtd_test_empty)
parsec_addtest_cmd(dsl/dtd/task_generation ${SHM_TEST_CMD_LIST} dsl/dtd/dtd_test_task_generation)
parsec_addtest_cmd(dsl/dtd/task_inserting_task ${SHM_TEST_CMD_LIST} dsl/dtd/dtd_test_task_inserting_task)
parsec_addtest_cmd(dsl/dtd/task_insertion ${SHM_TEST_CMD_LIST} dsl/dtd/dtd_test_task_insertion)
parsec_addtest_cmd(dsl/dtd/war ${SHM_TEST_CMD_LIST} dsl/dtd/dtd_test_war)
parsec_addtest_cmd(dsl/dtd/reader_release ${SHM_TEST_CMD_LIST} dsl/dtd/dtd_test_reader_release)
parsec_addtest_cmd(dsl/dtd/interleave_actions ${SHM_TEST_CMD_LIST} dsl/dtd/dtd_test_interleave_actions)
parsec_addtest_cmd(dsl/dtd/allreduce ${SHM_TEST_CMD_LIST} dsl/dtd/dtd_test_allreduce)
parsec_addtest_cmd(dsl/dtd/broadcast ${SHM_TEST_CMD_LIST} dsl/dtd/dtd_test_broadcast)
parsec_addtest_cmd(dsl/dtd/data_flush ${SHM_TEST_CMD_LIST} dsl/dtd/dtd_test_data_flush)
parsec_addtest_cmd(dsl/dtd/global_id_for_dc_assumed ${SHM_TEST_CMD_LIST} dsl/dtd/dtd_test_global_id_for_dc_assumed)
parsec_addtest_cmd(dsl/dtd/hierarchy ${SHM_TEST_CMD_LIST} dsl/dtd/dtd_test_hierarchy)
parsec_addtest_cmd(dsl/dtd/insert_task_interface ${SHM_TEST_CMD_LIST} dsl/dtd/dtd_test_insert_task_interface)
parsec_addtest_cmd(dsl/dtd/flag_dont_track ${SHM_TEST_CMD_LIST} dsl/dtd/dtd_test_flag_dont_track)
parsec_addtest_cmd(dsl/dtd/atomic_write ${SHM_TEST_CMD_LIST} dsl/dtd/dtd_test_atomic_write)

# Misuses of ATOMIC_WRITE must be rejected with an explicit message
parsec_addtest_cmd(dsl/dtd/atomic_write_misuse_combined_access ${SHM_TEST_CMD_LIST} dsl/dtd/dtd_test_atomic_write --misuse combined_access)
set_tests_properties(dsl/dtd/atomic_write_misuse_combined_access PROPERTIES PASS_REGULAR_EXPRESSION "which is not valid")
parsec_addtest_cmd(dsl/dtd/atomic_write_misuse_two_atomic_flows ${SHM_TEST_CMD_LIST} dsl/dtd/dtd_test_atomic_write --misuse two_atomic_flows)
set_tests_properties(dsl/dtd/atomic_write_misuse_two_atomic_flows PROPERTIES PASS_REGULAR_EXPRESSION "a task can have only one")
parsec_addtest_cmd(dsl/dtd/atomic_write_misuse_atomic_pushout ${SHM_TEST_CMD_LIST} dsl/dtd/dtd_test_atomic_write --misuse atomic_pushout)
set_tests_properties(dsl/dtd/atomic_write_misuse_atomic_pushout PROPERTIES PASS_REGULAR_EXPRESSION "PARSEC_PUSHOUT on its PARSEC_ATOMIC_WRITE flow")
parsec_addtest_cmd(dsl/dtd/atomic_write_misuse_atomic_and_other_flow ${SHM_TEST_CMD_LIST} dsl/dtd/dtd_test_atomic_write --misuse atomic_and_other_flow)
set_tests_properties(dsl/dtd/atomic_write_misuse_atomic_and_other_flow PROPERTIES PASS_REGULAR_EXPRESSION "cannot be used by another flow")

parsec_addtest_cmd(dsl/dtd/multiple_handle_wait ${SHM_TEST_CMD_LIST} dsl/dtd/dtd_test_multiple_handle_wait)
parsec_addtest_cmd(dsl/dtd/null_as_tile ${SHM_TEST_CMD_LIST} dsl/dtd/dtd_test_null_as_tile)
parsec_addtest_cmd(dsl/dtd/reduce ${SHM_TEST_CMD_LIST} dsl/dtd/dtd_test_reduce)
parsec_addtest_cmd(dsl/dtd/explicit_task_creation ${SHM_TEST_CMD_LIST} dsl/dtd/dtd_test_explicit_task_creation)
parsec_addtest_cmd(dsl/dtd/task_class_release ${SHM_TEST_CMD_LIST} dsl/dtd/dtd_test_task_class_release)
parsec_addtest_cmd(dsl/dtd/template_counter ${SHM_TEST_CMD_LIST} dsl/dtd/dtd_test_template_counter)
parsec_addtest_cmd(dsl/dtd/untie ${SHM_TEST_CMD_LIST} dsl/dtd/dtd_test_untie)
parsec_addtest_cmd(dsl/dtd/new_tile:cpu ${SHM_TEST_CMD_LIST} dsl/dtd/dtd_test_new_tile --mca device_cuda_enabled 0)
parsec_addtest_cmd(dsl/dtd/new_copy:cpu ${SHM_TEST_CMD_LIST} dsl/dtd/dtd_test_new_copy --mca device_cuda_enabled 0)
if(PARSEC_HAVE_CUDA AND CMAKE_CUDA_COMPILER)
  # Tiles written on a GPU. The drain of the devices warns about every buffer
  # a device still holds when the tiles are gone.
  parsec_addtest_cmd(dsl/dtd/new_copy:gpu ${SHM_TEST_CMD_LIST} ${CTEST_CUDA_LAUNCHER_OPTIONS} dsl/dtd/dtd_test_new_copy --require-gpu --gpu-writer --mca device_cuda_enabled 1 --mca device cuda --mca device_show_statistics 1)
  # Memory for the buffers of about two rounds: a device that keeps them runs
  # out of memory and stops making progress.
  parsec_addtest_cmd(dsl/dtd/new_copy:gpu:keep ${SHM_TEST_CMD_LIST} ${CTEST_CUDA_LAUNCHER_OPTIONS} dsl/dtd/dtd_test_new_copy --require-gpu --gpu-writer --tiles 64 --rounds 8 --mca device_cuda_enabled 1 --mca device cuda --mca device_cuda_memory_number_of_blocks 160 --mca device_show_statistics 1)
  set_tests_properties(dsl/dtd/new_copy:gpu dsl/dtd/new_copy:gpu:keep PROPERTIES FIXTURES_REQUIRED parsec_cuda_kernels_run
                                                                                 FAIL_REGULAR_EXPRESSION "still OWNS")
  set_tests_properties(dsl/dtd/new_copy:gpu:keep PROPERTIES TIMEOUT 120)
  parsec_addtest_cmd(dsl/dtd/new_tile:gpu ${SHM_TEST_CMD_LIST} ${CTEST_CUDA_LAUNCHER_OPTIONS} dsl/dtd/dtd_test_new_tile --require-gpu --mca device_cuda_enabled 1 --mca device cuda)
  set_tests_properties(dsl/dtd/new_tile:gpu PROPERTIES FIXTURES_REQUIRED parsec_cuda_kernels_run)
  parsec_addtest_cmd(dsl/dtd/atomic_write:gpu ${SHM_TEST_CMD_LIST} ${CTEST_CUDA_LAUNCHER_OPTIONS} dsl/dtd/dtd_test_atomic_write_cuda --require-gpu --mca device_cuda_enabled 1 --mca device cuda)
  set_tests_properties(dsl/dtd/atomic_write:gpu PROPERTIES FIXTURES_REQUIRED parsec_cuda_kernels_run)
  parsec_addtest_cmd(dsl/dtd/cuda_batch_status:gpu ${SHM_TEST_CMD_LIST}
                    ${CTEST_CUDA_LAUNCHER_OPTIONS}
                    dsl/dtd/dtd_test_cuda_again_async
                    --mca device_cuda_enabled 1
                    --mca device_cuda_mask 1
                    --mca device_enable_batching 1
                    --mca device cuda
                    # A batched hook here waits for a peer task that only
                    # another thread can submit, so one core livelocks.
                    --mca runtime_num_cores 2)
  # Only built when cuBLAS is available, hence the target test.
  if(TARGET dtd_test_simple_gemm)
    parsec_addtest_cmd(dsl/dtd/simple_gemm:gpu ${SHM_TEST_CMD_LIST}
                       ${CTEST_CUDA_LAUNCHER_OPTIONS}
                       dsl/dtd/dtd_test_simple_gemm
                       -M 2048 -N 2048 -K 2048 -m 512 -n 512 -k 512 -t 2
                       -- --mca device_cuda_enabled 1 --mca device cuda)
  endif(TARGET dtd_test_simple_gemm)
  # A single execution stream, where a hook returning AGAIN until a peer task
  # gets submitted must not hold back that peer, with and without delaying
  # batch-capable tasks behind work in flight.
  foreach(delay 0 1)
    parsec_addtest_cmd(dsl/dtd/cuda_batch_status:1stream:delay${delay}:gpu ${SHM_TEST_CMD_LIST}
                       ${CTEST_CUDA_LAUNCHER_OPTIONS}
                       dsl/dtd/dtd_test_cuda_again_async
                       --mca device_cuda_enabled 1
                       --mca device_cuda_mask 1
                       --mca device_enable_batching 1
                       --mca device_cuda_max_streams 3
                       --mca device_cuda_exec_delay_batch ${delay}
                       --mca device cuda
                       --mca runtime_num_cores 2)
  endforeach()
endif(PARSEC_HAVE_CUDA AND CMAKE_CUDA_COMPILER)
if(PARSEC_HAVE_DEV_CAPABILITY_BATCH)
  parsec_addtest_cmd(dsl/dtd/batch_cpu ${SHM_TEST_CMD_LIST} dsl/dtd/dtd_test_batch_cpu)
  parsec_addtest_cmd(dsl/dtd/batch_cpu:disabled ${SHM_TEST_CMD_LIST} dsl/dtd/dtd_test_batch_cpu --mca device_enable_batching 0)
endif(PARSEC_HAVE_DEV_CAPABILITY_BATCH)

#
# Distributed Memory Testings
#
if( MPI_C_FOUND )
  parsec_addtest_cmd(dsl/dtd/empty:mp ${MPI_TEST_CMD_LIST} 2 dsl/dtd/dtd_test_empty)
  parsec_addtest_cmd(dsl/dtd/atomic_write:mp:2 ${MPI_TEST_CMD_LIST} 2 dsl/dtd/dtd_test_atomic_write)
  parsec_addtest_cmd(dsl/dtd/atomic_write:mp:3 ${MPI_TEST_CMD_LIST} 3 dsl/dtd/dtd_test_atomic_write)
  parsec_addtest_cmd(dsl/dtd/atomic_write_ranks:mp:2 ${MPI_TEST_CMD_LIST} 2 dsl/dtd/dtd_test_atomic_write_ranks)
  parsec_addtest_cmd(dsl/dtd/atomic_write_ranks:mp:3 ${MPI_TEST_CMD_LIST} 3 dsl/dtd/dtd_test_atomic_write_ranks)
  parsec_addtest_cmd(dsl/dtd/pingpong:mp ${MPI_TEST_CMD_LIST} 2 dsl/dtd/dtd_test_pingpong)
  parsec_addtest_cmd(dsl/dtd/task_inserting_task:mp ${MPI_TEST_CMD_LIST} 4 dsl/dtd/dtd_test_task_inserting_task)
  parsec_addtest_cmd(dsl/dtd/task_insertion:mp ${MPI_TEST_CMD_LIST} 4 dsl/dtd/dtd_test_task_insertion)
  parsec_addtest_cmd(dsl/dtd/war:mp ${MPI_TEST_CMD_LIST} 4 dsl/dtd/dtd_test_war)
  parsec_addtest_cmd(dsl/dtd/interleave_actions:mp ${MPI_TEST_CMD_LIST} 4 dsl/dtd/dtd_test_interleave_actions)
  parsec_addtest_cmd(dsl/dtd/allreduce:mp ${MPI_TEST_CMD_LIST} 4 dsl/dtd/dtd_test_allreduce)
  parsec_addtest_cmd(dsl/dtd/broadcast:mp ${MPI_TEST_CMD_LIST} 4 dsl/dtd/dtd_test_broadcast)
  parsec_addtest_cmd(dsl/dtd/data_flush:mp:2 ${MPI_TEST_CMD_LIST} 2 dsl/dtd/dtd_test_data_flush)
  parsec_addtest_cmd(dsl/dtd/data_flush:mp:3 ${MPI_TEST_CMD_LIST} 3 dsl/dtd/dtd_test_data_flush)
  parsec_addtest_cmd(dsl/dtd/global_id_for_dc_assumed:mp ${MPI_TEST_CMD_LIST} 2 dsl/dtd/dtd_test_global_id_for_dc_assumed)
  parsec_addtest_cmd(dsl/dtd/hierarchy:mp ${MPI_TEST_CMD_LIST} 2 dsl/dtd/dtd_test_hierarchy)
  parsec_addtest_cmd(dsl/dtd/multiple_handle_wait:mp ${MPI_TEST_CMD_LIST} 2 dsl/dtd/dtd_test_multiple_handle_wait)
  parsec_addtest_cmd(dsl/dtd/null_as_tile:mp ${MPI_TEST_CMD_LIST} 2 dsl/dtd/dtd_test_null_as_tile)
  parsec_addtest_cmd(dsl/dtd/reduce:mp ${MPI_TEST_CMD_LIST} 4 dsl/dtd/dtd_test_reduce)
  parsec_addtest_cmd(dsl/dtd/task_placement:mp ${MPI_TEST_CMD_LIST} 2 dsl/dtd/dtd_test_task_placement)
  parsec_addtest_cmd(dsl/dtd/template_counter:mp ${MPI_TEST_CMD_LIST} 2 dsl/dtd/dtd_test_template_counter)
  parsec_addtest_cmd(dsl/dtd/new_tile:mp:cpu ${MPI_TEST_CMD_LIST} 2 dsl/dtd/dtd_test_new_tile --mca device_cuda_enabled 0)
  parsec_addtest_cmd(dsl/dtd/new_copy:mp:cpu ${MPI_TEST_CMD_LIST} 2 dsl/dtd/dtd_test_new_copy --mca device_cuda_enabled 0)
  if(PARSEC_HAVE_CUDA AND CMAKE_CUDA_COMPILER)
    # The tiles cross processes, so the readers receive them.
    parsec_addtest_cmd(dsl/dtd/new_copy:mp:gpu ${MPI_TEST_CMD_LIST} 2 ${CTEST_CUDA_LAUNCHER_OPTIONS} dsl/dtd/dtd_test_new_copy --require-gpu --gpu-writer --mca device_cuda_enabled 1 --mca device cuda --mca device_show_statistics 1)
    set_tests_properties(dsl/dtd/new_copy:mp:gpu PROPERTIES FIXTURES_REQUIRED parsec_cuda_kernels_run
                                                            FAIL_REGULAR_EXPRESSION "still OWNS")
    parsec_addtest_cmd(dsl/dtd/new_tile:mp:gpu ${MPI_TEST_CMD_LIST} 2 ${CTEST_CUDA_LAUNCHER_OPTIONS} dsl/dtd/dtd_test_new_tile --require-gpu --mca device_cuda_enabled 1 --mca device cuda)
    set_tests_properties(dsl/dtd/new_tile:mp:gpu PROPERTIES FIXTURES_REQUIRED parsec_cuda_kernels_run)
    parsec_addtest_cmd(dsl/dtd/atomic_write:mp:gpu ${MPI_TEST_CMD_LIST} 2 ${CTEST_CUDA_LAUNCHER_OPTIONS} dsl/dtd/dtd_test_atomic_write_cuda --require-gpu --mca device_cuda_enabled 1 --mca device cuda)
    set_tests_properties(dsl/dtd/atomic_write:mp:gpu PROPERTIES FIXTURES_REQUIRED parsec_cuda_kernels_run)
    parsec_addtest_cmd(dsl/dtd/atomic_write_matrix:mp:gpu ${MPI_TEST_CMD_LIST} 2 ${CTEST_CUDA_LAUNCHER_OPTIONS} dsl/dtd/dtd_test_atomic_write_matrix --mca device_cuda_enabled 1 --mca device cuda)
    set_tests_properties(dsl/dtd/atomic_write_matrix:mp:gpu PROPERTIES FIXTURES_REQUIRED parsec_cuda_kernels_run)
  endif(PARSEC_HAVE_CUDA AND CMAKE_CUDA_COMPILER)
endif( MPI_C_FOUND )
