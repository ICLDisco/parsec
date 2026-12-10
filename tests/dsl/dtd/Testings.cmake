# Copyright (c) 2026 NVIDIA Corporation.  All rights reserved.

#
# Shared Memory Testings
#
parsec_addtest_cmd(dsl/dtd/empty ${SHM_TEST_CMD_LIST} dsl/dtd/dtd_test_empty)
parsec_addtest_cmd(dsl/dtd/config ${SHM_TEST_CMD_LIST} dsl/dtd/dtd_test_config)
parsec_addtest_cmd(dsl/dtd/config:context ${SHM_TEST_CMD_LIST} dsl/dtd/dtd_test_config context)
parsec_addtest_cmd(dsl/dtd/task_generation ${SHM_TEST_CMD_LIST} dsl/dtd/dtd_test_task_generation)
parsec_addtest_cmd(dsl/dtd/task_inserting_task ${SHM_TEST_CMD_LIST} dsl/dtd/dtd_test_task_inserting_task)
# several workers inserting under a window of 4 and a threshold of 16
parsec_addtest_cmd(dsl/dtd/insert_window_stress ${SHM_TEST_CMD_LIST} dsl/dtd/dtd_test_insert_window_stress --mca runtime_num_cores 4)
set_tests_properties(dsl/dtd/insert_window_stress PROPERTIES TIMEOUT 60)
# one thread inserting into two taskpools in turn: each window must still grow
parsec_addtest_cmd(dsl/dtd/insert_window_two_taskpools ${SHM_TEST_CMD_LIST} dsl/dtd/dtd_test_insert_window_two_taskpools --mca runtime_num_cores 2)
set_tests_properties(dsl/dtd/insert_window_two_taskpools PROPERTIES TIMEOUT 60)
# one stream inserting into one taskpool: it must stop at every multiple of the window
parsec_addtest_cmd(dsl/dtd/insert_window_one_thread ${SHM_TEST_CMD_LIST} dsl/dtd/dtd_test_insert_window_one_thread)
set_tests_properties(dsl/dtd/insert_window_one_thread PROPERTIES TIMEOUT 60)
parsec_addtest_cmd(dsl/dtd/task_insertion ${SHM_TEST_CMD_LIST} dsl/dtd/dtd_test_task_insertion)
parsec_addtest_cmd(dsl/dtd/war ${SHM_TEST_CMD_LIST} dsl/dtd/dtd_test_war)
parsec_addtest_cmd(dsl/dtd/reader_release ${SHM_TEST_CMD_LIST} dsl/dtd/dtd_test_reader_release)
parsec_addtest_cmd(dsl/dtd/war_loop:cpu ${SHM_TEST_CMD_LIST} dsl/dtd/dtd_test_war_loop --mca device_cuda_enabled 0)
parsec_addtest_cmd(dsl/dtd/graph_replay ${SHM_TEST_CMD_LIST} dsl/dtd/dtd_test_graph_replay)
parsec_addtest_cmd(dsl/dtd/graph_replay:one_stream ${SHM_TEST_CMD_LIST} dsl/dtd/dtd_test_graph_replay 1)
parsec_addtest_cmd(dsl/dtd/interleave_actions ${SHM_TEST_CMD_LIST} dsl/dtd/dtd_test_interleave_actions)
# Few tasks and one rep: as a test this checks that every way of reading a
# task's arguments returns the values that were inserted. Give it a realistic
# task count and more reps to use it as the benchmark it also is.
parsec_addtest_cmd(dsl/dtd/bench_arg_passing ${SHM_TEST_CMD_LIST} dsl/dtd/dtd_bench_arg_passing 500 1)
parsec_addtest_cmd(dsl/dtd/task_class_decl ${SHM_TEST_CMD_LIST} dsl/dtd/dtd_test_task_class_decl)
parsec_addtest_cmd(dsl/dtd/allreduce ${SHM_TEST_CMD_LIST} dsl/dtd/dtd_test_allreduce)
parsec_addtest_cmd(dsl/dtd/broadcast ${SHM_TEST_CMD_LIST} dsl/dtd/dtd_test_broadcast)
parsec_addtest_cmd(dsl/dtd/data_flush ${SHM_TEST_CMD_LIST} dsl/dtd/dtd_test_data_flush)
# a tile flushed while the tasks that use it are still to run
parsec_addtest_cmd(dsl/dtd/flush_late_users ${SHM_TEST_CMD_LIST} dsl/dtd/dtd_test_flush_late_users)
parsec_addtest_cmd(dsl/dtd/tile_version ${SHM_TEST_CMD_LIST} dsl/dtd/dtd_test_tile_version)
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
parsec_addtest_cmd(dsl/dtd/tp_enqueue_dequeue ${SHM_TEST_CMD_LIST} dsl/dtd/dtd_test_tp_enqueue_dequeue)
# A regression leaves parsec_context_wait() spinning forever: fail rather than hang
set_tests_properties(dsl/dtd/tp_enqueue_dequeue PROPERTIES TIMEOUT 120)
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
  parsec_addtest_cmd(dsl/dtd/user_copy_coherence:gpu ${SHM_TEST_CMD_LIST} ${CTEST_CUDA_LAUNCHER_OPTIONS} dsl/dtd/dtd_test_user_copy_coherence --mca device_cuda_enabled 2 --mca device cuda)
  set_tests_properties(dsl/dtd/user_copy_coherence:gpu PROPERTIES FIXTURES_REQUIRED parsec_cuda_kernels_run TIMEOUT 60)
  # The application frees its CUDA copy right after the write-back a CPU reader asked for
  parsec_addtest_cmd(dsl/dtd/user_copy_detach:gpu ${SHM_TEST_CMD_LIST} ${CTEST_CUDA_LAUNCHER_OPTIONS} dsl/dtd/dtd_test_user_copy_detach --iterations 500 --mca device_cuda_enabled 2 --mca device cuda --mca runtime_num_cores 4)
  set_tests_properties(dsl/dtd/user_copy_detach:gpu PROPERTIES TIMEOUT 120)
  # CPU writers between GPU writers of the same tiles, inserted with parsec_dtd_insert_task() or (:chore) with a task class.
  parsec_addtest_cmd(dsl/dtd/cpu_writer_after_gpu ${SHM_TEST_CMD_LIST} ${CTEST_CUDA_LAUNCHER_OPTIONS} dsl/dtd/dtd_test_cpu_writer_after_gpu --require-gpu --mca device_cuda_enabled 1 --mca device cuda)
  parsec_addtest_cmd(dsl/dtd/cpu_writer_after_gpu:atomic ${SHM_TEST_CMD_LIST} ${CTEST_CUDA_LAUNCHER_OPTIONS} dsl/dtd/dtd_test_cpu_writer_after_gpu --require-gpu --atomic --mca device_cuda_enabled 1 --mca device cuda)
  parsec_addtest_cmd(dsl/dtd/cpu_writer_after_gpu:atomic:chore ${SHM_TEST_CMD_LIST} ${CTEST_CUDA_LAUNCHER_OPTIONS} dsl/dtd/dtd_test_cpu_writer_after_gpu --require-gpu --atomic --chore --mca device_cuda_enabled 1 --mca device cuda)
  set_tests_properties(dsl/dtd/cpu_writer_after_gpu dsl/dtd/cpu_writer_after_gpu:atomic dsl/dtd/cpu_writer_after_gpu:atomic:chore PROPERTIES FIXTURES_REQUIRED parsec_cuda_kernels_run)
  # Data is loaded on a GPU once per value, however many tasks of the runtime order its users.
  parsec_addtest_cmd(dsl/dtd/tile_version:gpu ${SHM_TEST_CMD_LIST} ${CTEST_CUDA_LAUNCHER_OPTIONS} dsl/dtd/dtd_test_tile_version --gpu --mca device_cuda_enabled 1 --mca device cuda)
  set_tests_properties(dsl/dtd/tile_version:gpu PROPERTIES FIXTURES_REQUIRED parsec_cuda_kernels_run)
  # The readers and the writers of an array spread over the host and two GPUs.
  foreach(where cpu gpu mix)
    parsec_addtest_cmd(dsl/dtd/war_loop:${where}:gpu ${SHM_TEST_CMD_LIST} ${CTEST_CUDA_LAUNCHER_OPTIONS}
                       dsl/dtd/dtd_test_war_loop --mca device_cuda_enabled 2 --mca device_cuda_memory_use 10
                       -- -w ${where} -d ${where})
    set_tests_properties(dsl/dtd/war_loop:${where}:gpu PROPERTIES FIXTURES_REQUIRED parsec_cuda_kernels_run)
  endforeach()
  # Far more data than the two GPUs may hold (a few blocks each): the copies
  # staged for readers on another device, and the ones a device wrote, are
  # reclaimed all the time while the tasks that were handed them still run.
  parsec_addtest_cmd(dsl/dtd/gpu_memory_pressure:gpu ${SHM_TEST_CMD_LIST} ${CTEST_CUDA_LAUNCHER_OPTIONS}
                     dsl/dtd/dtd_test_gpu_memory_pressure --mca device_cuda_enabled 2 --mca device_cuda_memory_number_of_blocks 32)
  set_tests_properties(dsl/dtd/gpu_memory_pressure:gpu PROPERTIES FIXTURES_REQUIRED parsec_cuda_kernels_run
                                                                  TIMEOUT 120)
  # Tiles of one device block, and memory for about two tasks in flight: tasks wait
  # for memory all the time. A stalled device is reported and aborts the run.
  parsec_addtest_cmd(dsl/dtd/memory_pressure:gpu ${SHM_TEST_CMD_LIST} ${CTEST_CUDA_LAUNCHER_OPTIONS} dsl/dtd/dtd_test_cuda_memory_pressure --require-gpu --tile-ints 131072 --mca device_cuda_enabled 1 --mca device cuda --mca device_cuda_memory_number_of_blocks 6 --mca device_cuda_stall_abort_time 30)
  parsec_addtest_cmd(dsl/dtd/memory_pressure:gpu:short ${SHM_TEST_CMD_LIST} ${CTEST_CUDA_LAUNCHER_OPTIONS} dsl/dtd/dtd_test_cuda_memory_pressure --require-gpu --tile-ints 131072 --tasks 12 --mca device_cuda_enabled 1 --mca device cuda --mca device_cuda_memory_number_of_blocks 6 --mca device_cuda_stall_abort_time 30)
  set_tests_properties(dsl/dtd/memory_pressure:gpu dsl/dtd/memory_pressure:gpu:short PROPERTIES FIXTURES_REQUIRED parsec_cuda_kernels_run
                                                                                              TIMEOUT 120)
  parsec_addtest_cmd(dsl/dtd/graph_replay:gpu ${SHM_TEST_CMD_LIST} ${CTEST_CUDA_LAUNCHER_OPTIONS} dsl/dtd/dtd_test_graph_replay_cuda --require-gpu --mca device_cuda_enabled 1 --mca device cuda)
  # Needs two devices: it skips on a node with one
  parsec_addtest_cmd(dsl/dtd/graph_gpu_placement:gpu ${SHM_TEST_CMD_LIST} ${CTEST_CUDA_LAUNCHER_OPTIONS} dsl/dtd/dtd_test_graph_gpu_placement --require-gpu --mca device_cuda_enabled 2 --mca device cuda)
  set_tests_properties(dsl/dtd/graph_gpu_placement:gpu PROPERTIES FIXTURES_REQUIRED parsec_cuda_kernels_run)
  # Tiles of a device block each, and less device memory than they take: the device keeps
  # evicting while the recorded graph runs.
  parsec_addtest_cmd(dsl/dtd/graph_replay:gpu:evict ${SHM_TEST_CMD_LIST} ${CTEST_CUDA_LAUNCHER_OPTIONS} dsl/dtd/dtd_test_graph_replay_cuda --require-gpu --tile-ints 131072 --always-pushout --mca device_cuda_enabled 1 --mca device cuda --mca device_cuda_memory_number_of_blocks 30 --mca device_cuda_memory_block_size 524288)
  set_tests_properties(dsl/dtd/graph_replay:gpu dsl/dtd/graph_replay:gpu:evict PROPERTIES FIXTURES_REQUIRED parsec_cuda_kernels_run)
  set_tests_properties(dsl/dtd/graph_replay:gpu:evict PROPERTIES TIMEOUT 300)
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
if(TARGET dtd_test_simple_gemm_lz)
  parsec_addtest_cmd(dsl/dtd/simple_gemm:level_zero ${SHM_TEST_CMD_LIST}
                     ${CTEST_LEVEL_ZERO_LAUNCHER_OPTIONS}
                     dsl/dtd/dtd_test_simple_gemm_lz
                     -M 2048 -N 2048 -K 2048 -m 512 -n 512 -k 512 -t 2
                     -- --mca device_level_zero_enabled 1)
endif(TARGET dtd_test_simple_gemm_lz)
if(PARSEC_HAVE_DEV_CAPABILITY_BATCH)
  parsec_addtest_cmd(dsl/dtd/batch_cpu ${SHM_TEST_CMD_LIST} dsl/dtd/dtd_test_batch_cpu)
  parsec_addtest_cmd(dsl/dtd/batch_cpu:disabled ${SHM_TEST_CMD_LIST} dsl/dtd/dtd_test_batch_cpu --mca device_enable_batching 0)
endif(PARSEC_HAVE_DEV_CAPABILITY_BATCH)

#
# Distributed Memory Testings
#
if( MPI_C_FOUND )
  parsec_addtest_cmd(dsl/dtd/empty:mp ${MPI_TEST_CMD_LIST} 2 dsl/dtd/dtd_test_empty)
  parsec_addtest_cmd(dsl/dtd/graph_replay:mp:2 ${MPI_TEST_CMD_LIST} 2 dsl/dtd/dtd_test_graph_replay_mp)
  parsec_addtest_cmd(dsl/dtd/graph_replay:mp:3 ${MPI_TEST_CMD_LIST} 3 dsl/dtd/dtd_test_graph_replay_mp)
  parsec_addtest_cmd(dsl/dtd/graph_replay:mp:4:large ${MPI_TEST_CMD_LIST} 4 dsl/dtd/dtd_test_graph_replay_mp -- --tile-ints 16384)
  # the same data to every rank: with a chain or a tree, a peer forwards what it received to the ones below
  foreach(topology 1:chain 2:binomial)
    string(REPLACE ":" ";" topology_parts ${topology})
    list(GET topology_parts 0 topology_id)
    list(GET topology_parts 1 topology_name)
    parsec_addtest_cmd(dsl/dtd/graph_replay:mp:6:${topology_name} ${MPI_TEST_CMD_LIST} 6 dsl/dtd/dtd_test_graph_replay_mp
                       --mca runtime_comm_coll_bcast ${topology_id} -- --scenario broadcast --tile-ints 8192)
  endforeach()
  parsec_addtest_cmd(dsl/dtd/atomic_write:mp:2 ${MPI_TEST_CMD_LIST} 2 dsl/dtd/dtd_test_atomic_write)
  parsec_addtest_cmd(dsl/dtd/atomic_write:mp:3 ${MPI_TEST_CMD_LIST} 3 dsl/dtd/dtd_test_atomic_write)
  parsec_addtest_cmd(dsl/dtd/atomic_write_ranks:mp:2 ${MPI_TEST_CMD_LIST} 2 dsl/dtd/dtd_test_atomic_write_ranks)
  parsec_addtest_cmd(dsl/dtd/atomic_write_ranks:mp:3 ${MPI_TEST_CMD_LIST} 3 dsl/dtd/dtd_test_atomic_write_ranks)
  parsec_addtest_cmd(dsl/dtd/atomic_write_ranks:graph:mp:2 ${MPI_TEST_CMD_LIST} 2 dsl/dtd/dtd_test_atomic_write_ranks --graph 4)
  parsec_addtest_cmd(dsl/dtd/atomic_write_ranks:graph:mp:3 ${MPI_TEST_CMD_LIST} 3 dsl/dtd/dtd_test_atomic_write_ranks --graph 4)
  parsec_addtest_cmd(dsl/dtd/pingpong:mp ${MPI_TEST_CMD_LIST} 2 dsl/dtd/dtd_test_pingpong)
  parsec_addtest_cmd(dsl/dtd/task_inserting_task:mp ${MPI_TEST_CMD_LIST} 4 dsl/dtd/dtd_test_task_inserting_task)
  parsec_addtest_cmd(dsl/dtd/task_insertion:mp ${MPI_TEST_CMD_LIST} 4 dsl/dtd/dtd_test_task_insertion)
  parsec_addtest_cmd(dsl/dtd/war:mp ${MPI_TEST_CMD_LIST} 4 dsl/dtd/dtd_test_war)
  parsec_addtest_cmd(dsl/dtd/war_loop:mp:cpu ${MPI_TEST_CMD_LIST} 3 dsl/dtd/dtd_test_war_loop --mca device_cuda_enabled 0)
  parsec_addtest_cmd(dsl/dtd/interleave_actions:mp ${MPI_TEST_CMD_LIST} 4 dsl/dtd/dtd_test_interleave_actions)
  parsec_addtest_cmd(dsl/dtd/allreduce:mp ${MPI_TEST_CMD_LIST} 4 dsl/dtd/dtd_test_allreduce)
  # A chain and a binomial tree only differ from a star once a peer has to
  # forward what it received, which takes more than two destinations. The
  # scenarios are what such a peer has to cope with, see the test itself. The
  # options of the test come after the -- that ends the ones of PaRSEC: the
  # command line parsing of PaRSEC stops at the first one it does not know.
  foreach(topology 0:star 1:chain 2:binomial)
    string(REPLACE ":" ";" topology_parts ${topology})
    list(GET topology_parts 0 topology_id)
    list(GET topology_parts 1 topology_name)
    foreach(scenario plain late writer multi multiset multisingle)
      parsec_addtest_cmd(dsl/dtd/broadcast:mp:${topology_name}:${scenario} ${MPI_TEST_CMD_LIST} 4 dsl/dtd/dtd_test_broadcast --mca runtime_comm_coll_bcast ${topology_id} -- --scenario ${scenario})
    endforeach()
    # the tree is laid out relative to the root, which is not rank 0 here
    parsec_addtest_cmd(dsl/dtd/broadcast:mp:${topology_name}:root3 ${MPI_TEST_CMD_LIST} 6 dsl/dtd/dtd_test_broadcast --mca runtime_comm_coll_bcast ${topology_id} -- --root 3)
    # a broadcast to more destinations than the limit is split in groups, each with its own tree
    if( NOT topology_id EQUAL 0 )
      parsec_addtest_cmd(dsl/dtd/broadcast:mp:${topology_name}:groups ${MPI_TEST_CMD_LIST} 6 dsl/dtd/dtd_test_broadcast --mca runtime_comm_coll_bcast ${topology_id} --mca runtime_comm_coll_bcast_group 2 -- --root 3)
      parsec_addtest_cmd(dsl/dtd/broadcast:mp:${topology_name}:groups:multiset ${MPI_TEST_CMD_LIST} 6 dsl/dtd/dtd_test_broadcast --mca runtime_comm_coll_bcast ${topology_id} --mca runtime_comm_coll_bcast_group 2 -- --root 3 --scenario multiset)
    endif()
  endforeach()
  # The topology can also be selected for a taskpool, whatever the default is.
  foreach(topology star binomial)
    parsec_addtest_cmd(dsl/dtd/broadcast:mp:taskpool:${topology} ${MPI_TEST_CMD_LIST} 6 dsl/dtd/dtd_test_broadcast --mca runtime_comm_coll_bcast 1 -- --topology ${topology} --root 3)
  endforeach()
  # The destinations of a broadcast travel as a list of ranks rather than as a
  # bitmask when there are fewer of them than words in the bitmask, which takes
  # more than 64 ranks for the smallest groups.
  parsec_addtest_cmd(dsl/dtd/broadcast:mp:chain:list ${MPI_TEST_CMD_LIST} 70 dsl/dtd/dtd_test_broadcast 1 --mca runtime_comm_coll_bcast 1 --mca runtime_comm_coll_bcast_group 2)
  parsec_addtest_cmd(dsl/dtd/data_flush:mp:2 ${MPI_TEST_CMD_LIST} 2 dsl/dtd/dtd_test_data_flush)
  parsec_addtest_cmd(dsl/dtd/data_flush:mp:3 ${MPI_TEST_CMD_LIST} 3 dsl/dtd/dtd_test_data_flush)
  parsec_addtest_cmd(dsl/dtd/flush_late_users:mp:2 ${MPI_TEST_CMD_LIST} 2 dsl/dtd/dtd_test_flush_late_users)
  parsec_addtest_cmd(dsl/dtd/flush_late_users:mp:3 ${MPI_TEST_CMD_LIST} 3 dsl/dtd/dtd_test_flush_late_users)
  parsec_addtest_cmd(dsl/dtd/flush_late_users:mp:4 ${MPI_TEST_CMD_LIST} 4 dsl/dtd/dtd_test_flush_late_users)
  parsec_addtest_cmd(dsl/dtd/tile_version:mp:2 ${MPI_TEST_CMD_LIST} 2 dsl/dtd/dtd_test_tile_version)
  # Force the returned tile through a temporary copy and a write-back to its owner.
  parsec_addtest_cmd(dsl/dtd/tile_version:mp:2:inline ${MPI_TEST_CMD_LIST} 2 dsl/dtd/dtd_test_tile_version --mca dtd_recv_inplace 0 --mca runtime_comm_thread_multiple 1)
  parsec_addtest_cmd(dsl/dtd/tile_version:mp:2:queued ${MPI_TEST_CMD_LIST} 2 dsl/dtd/dtd_test_tile_version --mca dtd_recv_inplace 0 --mca runtime_comm_thread_multiple 0)
  # the owner of a tile receives its new versions in the memory of the matrix
  parsec_addtest_cmd(dsl/dtd/recv_inplace:mp:2:mode0:eager ${MPI_TEST_CMD_LIST} 2 dsl/dtd/dtd_test_recv_inplace 2 8 0 64)
  parsec_addtest_cmd(dsl/dtd/recv_inplace:mp:2:mode0:fetch ${MPI_TEST_CMD_LIST} 2 dsl/dtd/dtd_test_recv_inplace 2 16384 0 64)
  parsec_addtest_cmd(dsl/dtd/recv_inplace:mp:3:mode0:eager ${MPI_TEST_CMD_LIST} 3 dsl/dtd/dtd_test_recv_inplace 2 8 0 64)
  parsec_addtest_cmd(dsl/dtd/recv_inplace:mp:3:mode0:fetch ${MPI_TEST_CMD_LIST} 3 dsl/dtd/dtd_test_recv_inplace 2 16384 0 64)
  parsec_addtest_cmd(dsl/dtd/recv_inplace:mp:4:mode0:eager ${MPI_TEST_CMD_LIST} 4 dsl/dtd/dtd_test_recv_inplace 2 8 0 64)
  parsec_addtest_cmd(dsl/dtd/recv_inplace:mp:4:mode0:fetch ${MPI_TEST_CMD_LIST} 4 dsl/dtd/dtd_test_recv_inplace 2 16384 0 64)
  parsec_addtest_cmd(dsl/dtd/recv_inplace:mp:4:mode0:fetch:even ${MPI_TEST_CMD_LIST} 4 dsl/dtd/dtd_test_recv_inplace 2 16384 0 65)
  parsec_addtest_cmd(dsl/dtd/recv_inplace:mp:4:mode1:eager ${MPI_TEST_CMD_LIST} 4 dsl/dtd/dtd_test_recv_inplace 2 8 1 64)
  parsec_addtest_cmd(dsl/dtd/recv_inplace:mp:4:mode1:fetch:even ${MPI_TEST_CMD_LIST} 4 dsl/dtd/dtd_test_recv_inplace 2 16384 1 65)
  parsec_addtest_cmd(dsl/dtd/recv_inplace:mp:3:mode2:eager ${MPI_TEST_CMD_LIST} 3 dsl/dtd/dtd_test_recv_inplace 2 8 2 64)
  parsec_addtest_cmd(dsl/dtd/recv_inplace:mp:3:mode2:fetch ${MPI_TEST_CMD_LIST} 3 dsl/dtd/dtd_test_recv_inplace 2 16384 2 64)
  parsec_addtest_cmd(dsl/dtd/recv_inplace:mp:4:mode2:eager ${MPI_TEST_CMD_LIST} 4 dsl/dtd/dtd_test_recv_inplace 2 8 2 64)
  parsec_addtest_cmd(dsl/dtd/recv_inplace:mp:4:mode2:fetch ${MPI_TEST_CMD_LIST} 4 dsl/dtd/dtd_test_recv_inplace 2 16384 2 64)
  parsec_addtest_cmd(dsl/dtd/recv_inplace:mp:3:mode2:fetch:even ${MPI_TEST_CMD_LIST} 3 dsl/dtd/dtd_test_recv_inplace 2 16384 2 65)
  parsec_addtest_cmd(dsl/dtd/recv_inplace:mp:3:mode0:off ${MPI_TEST_CMD_LIST} 3 dsl/dtd/dtd_test_recv_inplace 2 16384 0 64 --mca dtd_recv_inplace 0)
  parsec_addtest_cmd(dsl/dtd/recv_inplace:mp:4:mode2:off ${MPI_TEST_CMD_LIST} 4 dsl/dtd/dtd_test_recv_inplace 2 8 2 64 --mca dtd_recv_inplace 0)
  parsec_addtest_cmd(dsl/dtd/global_id_for_dc_assumed:mp ${MPI_TEST_CMD_LIST} 2 dsl/dtd/dtd_test_global_id_for_dc_assumed)
  parsec_addtest_cmd(dsl/dtd/hierarchy:mp ${MPI_TEST_CMD_LIST} 2 dsl/dtd/dtd_test_hierarchy)
  parsec_addtest_cmd(dsl/dtd/multiple_handle_wait:mp ${MPI_TEST_CMD_LIST} 2 dsl/dtd/dtd_test_multiple_handle_wait)
  parsec_addtest_cmd(dsl/dtd/null_as_tile:mp ${MPI_TEST_CMD_LIST} 2 dsl/dtd/dtd_test_null_as_tile)
  parsec_addtest_cmd(dsl/dtd/reduce:mp ${MPI_TEST_CMD_LIST} 4 dsl/dtd/dtd_test_reduce)
  parsec_addtest_cmd(dsl/dtd/task_placement:mp ${MPI_TEST_CMD_LIST} 2 dsl/dtd/dtd_test_task_placement)
  parsec_addtest_cmd(dsl/dtd/template_counter:mp ${MPI_TEST_CMD_LIST} 2 dsl/dtd/dtd_test_template_counter)
  parsec_addtest_cmd(dsl/dtd/new_tile:mp:cpu ${MPI_TEST_CMD_LIST} 2 dsl/dtd/dtd_test_new_tile --mca device_cuda_enabled 0)
  parsec_addtest_cmd(dsl/dtd/new_copy:mp:cpu ${MPI_TEST_CMD_LIST} 2 dsl/dtd/dtd_test_new_copy --mca device_cuda_enabled 0)
  # a tile written in turn by its owner and by another rank
  parsec_addtest_cmd(dsl/dtd/tile_remote_writer:mp:2 ${MPI_TEST_CMD_LIST} 2 dsl/dtd/dtd_test_tile_remote_writer --mca device_cuda_enabled 0)
  if(PARSEC_HAVE_CUDA AND CMAKE_CUDA_COMPILER)
    # The tiles cross processes, so the readers receive them.
    parsec_addtest_cmd(dsl/dtd/new_copy:mp:gpu ${MPI_TEST_CMD_LIST} 2 ${CTEST_CUDA_LAUNCHER_OPTIONS} dsl/dtd/dtd_test_new_copy --require-gpu --gpu-writer --mca device_cuda_enabled 1 --mca device cuda --mca device_show_statistics 1)
    set_tests_properties(dsl/dtd/new_copy:mp:gpu PROPERTIES FIXTURES_REQUIRED parsec_cuda_kernels_run
                                                            FAIL_REGULAR_EXPRESSION "still OWNS")
    parsec_addtest_cmd(dsl/dtd/new_tile:mp:gpu ${MPI_TEST_CMD_LIST} 2 ${CTEST_CUDA_LAUNCHER_OPTIONS} dsl/dtd/dtd_test_new_tile --require-gpu --mca device_cuda_enabled 1 --mca device cuda)
    set_tests_properties(dsl/dtd/new_tile:mp:gpu PROPERTIES FIXTURES_REQUIRED parsec_cuda_kernels_run)
    parsec_addtest_cmd(dsl/dtd/atomic_write:mp:gpu ${MPI_TEST_CMD_LIST} 2 ${CTEST_CUDA_LAUNCHER_OPTIONS} dsl/dtd/dtd_test_atomic_write_cuda --require-gpu --mca device_cuda_enabled 1 --mca device cuda)
    set_tests_properties(dsl/dtd/atomic_write:mp:gpu PROPERTIES FIXTURES_REQUIRED parsec_cuda_kernels_run)
    parsec_addtest_cmd(dsl/dtd/memory_pressure:mp:gpu ${MPI_TEST_CMD_LIST} 2 ${CTEST_CUDA_LAUNCHER_OPTIONS} dsl/dtd/dtd_test_cuda_memory_pressure --require-gpu --tile-ints 131072 --mca device_cuda_enabled 1 --mca device cuda --mca device_cuda_memory_number_of_blocks 6 --mca device_cuda_stall_abort_time 30 --mca device_shift_completion 0)
    set_tests_properties(dsl/dtd/memory_pressure:mp:gpu PROPERTIES FIXTURES_REQUIRED parsec_cuda_kernels_run
                                                                   TIMEOUT 120)
    # The same with the completion of the GPU tasks run by a worker, which is later than the epilog of the device:
    # the memory of an output can be reclaimed in between, and the message is then sent from the host mirror.
    parsec_addtest_cmd(dsl/dtd/memory_pressure:mp:gpu:shift ${MPI_TEST_CMD_LIST} 2 ${CTEST_CUDA_LAUNCHER_OPTIONS} dsl/dtd/dtd_test_cuda_memory_pressure --require-gpu --tile-ints 131072 --mca device_cuda_enabled 1 --mca device cuda --mca device_cuda_memory_number_of_blocks 6 --mca device_cuda_stall_abort_time 30 --mca device_shift_completion 1)
    set_tests_properties(dsl/dtd/memory_pressure:mp:gpu:shift PROPERTIES FIXTURES_REQUIRED parsec_cuda_kernels_run
                                                                         TIMEOUT 120)
    # A late read and a flush after a GPU writer that worked on a version received from another rank
    parsec_addtest_cmd(dsl/dtd/late_recv_gpu:mp:gpu ${MPI_TEST_CMD_LIST} 2 ${CTEST_CUDA_LAUNCHER_OPTIONS} dsl/dtd/dtd_test_late_recv_gpu --require-gpu --mca device_cuda_enabled 1 --mca device cuda)
    parsec_addtest_cmd(dsl/dtd/late_recv_gpu:mp:gpu:off ${MPI_TEST_CMD_LIST} 2 ${CTEST_CUDA_LAUNCHER_OPTIONS} dsl/dtd/dtd_test_late_recv_gpu --require-gpu --mca device_cuda_enabled 1 --mca device cuda --mca dtd_recv_inplace 0)
    set_tests_properties(dsl/dtd/late_recv_gpu:mp:gpu dsl/dtd/late_recv_gpu:mp:gpu:off PROPERTIES FIXTURES_REQUIRED parsec_cuda_kernels_run
                                                                                          TIMEOUT 120)
    # The owner has a copy on its GPU when a value written on another rank comes home.
    parsec_addtest_cmd(dsl/dtd/tile_remote_writer:mp:gpu ${MPI_TEST_CMD_LIST} 2 ${CTEST_CUDA_LAUNCHER_OPTIONS} dsl/dtd/dtd_test_tile_remote_writer --gpu --mca device_cuda_enabled 1 --mca device cuda)
    set_tests_properties(dsl/dtd/tile_remote_writer:mp:gpu PROPERTIES FIXTURES_REQUIRED parsec_cuda_kernels_run)
    # Queue the remote result's copy into the owner's matrix instead of receiving in place.
    parsec_addtest_cmd(dsl/dtd/user_copy_coherence:mp:gpu:queued ${MPI_TEST_CMD_LIST} 2 ${CTEST_CUDA_LAUNCHER_OPTIONS} dsl/dtd/dtd_test_user_copy_coherence --mca device_cuda_enabled 1 --mca device cuda --mca dtd_recv_inplace 0 --mca runtime_comm_thread_multiple 0)
    set_tests_properties(dsl/dtd/user_copy_coherence:mp:gpu:queued PROPERTIES FIXTURES_REQUIRED parsec_cuda_kernels_run TIMEOUT 60)
    # A GPU writer placed off the tile's home rank, then a local reader, a remote reader and a flush
    # inserted after it completed. The device is given a handful of blocks so the copies written in
    # between take the writer's copy back before those late tasks are inserted.
    parsec_addtest_cmd(dsl/dtd/late_offhome_gpu:mp:gpu ${MPI_TEST_CMD_LIST} 2 ${CTEST_CUDA_LAUNCHER_OPTIONS} dsl/dtd/dtd_test_late_offhome_gpu --require-gpu --mca device_cuda_enabled 1 --mca device cuda --mca device_cuda_memory_number_of_blocks 4)
    set_tests_properties(dsl/dtd/late_offhome_gpu:mp:gpu PROPERTIES FIXTURES_REQUIRED parsec_cuda_kernels_run
                                                                    TIMEOUT 180)
    # The same, recorded and launched four times
    parsec_addtest_cmd(dsl/dtd/atomic_write:mp:gpu:graph:2 ${MPI_TEST_CMD_LIST} 2 ${CTEST_CUDA_LAUNCHER_OPTIONS} dsl/dtd/dtd_test_atomic_write_cuda --require-gpu --graph 4 --mca device_cuda_enabled 1 --mca device cuda)
    set_tests_properties(dsl/dtd/atomic_write:mp:gpu:graph:2 PROPERTIES FIXTURES_REQUIRED parsec_cuda_kernels_run)
    parsec_addtest_cmd(dsl/dtd/atomic_write:mp:gpu:graph:3 ${MPI_TEST_CMD_LIST} 3 ${CTEST_CUDA_LAUNCHER_OPTIONS} dsl/dtd/dtd_test_atomic_write_cuda --require-gpu --graph 4 --mca device_cuda_enabled 1 --mca device cuda)
    set_tests_properties(dsl/dtd/atomic_write:mp:gpu:graph:3 PROPERTIES FIXTURES_REQUIRED parsec_cuda_kernels_run)
    parsec_addtest_cmd(dsl/dtd/atomic_write_matrix:mp:gpu ${MPI_TEST_CMD_LIST} 2 ${CTEST_CUDA_LAUNCHER_OPTIONS} dsl/dtd/dtd_test_atomic_write_matrix --mca device_cuda_enabled 1 --mca device cuda)
    set_tests_properties(dsl/dtd/atomic_write_matrix:mp:gpu PROPERTIES FIXTURES_REQUIRED parsec_cuda_kernels_run)
    # The CPU writers of cpu_writer_after_gpu on the rank after the owner of the tile, which works on a received copy.
    parsec_addtest_cmd(dsl/dtd/cpu_writer_after_gpu:mp:atomic:remote ${MPI_TEST_CMD_LIST} 2 ${CTEST_CUDA_LAUNCHER_OPTIONS} dsl/dtd/dtd_test_cpu_writer_after_gpu --require-gpu --atomic --remote --mca device_cuda_enabled 1 --mca device cuda)
    parsec_addtest_cmd(dsl/dtd/cpu_writer_after_gpu:mp:atomic:chore:remote ${MPI_TEST_CMD_LIST} 2 ${CTEST_CUDA_LAUNCHER_OPTIONS} dsl/dtd/dtd_test_cpu_writer_after_gpu --require-gpu --atomic --chore --remote --mca device_cuda_enabled 1 --mca device cuda)
    set_tests_properties(dsl/dtd/cpu_writer_after_gpu:mp:atomic:remote dsl/dtd/cpu_writer_after_gpu:mp:atomic:chore:remote
                         PROPERTIES FIXTURES_REQUIRED parsec_cuda_kernels_run TIMEOUT 60)
    parsec_addtest_cmd(dsl/dtd/war_loop:mp:gpu ${MPI_TEST_CMD_LIST} 2 ${CTEST_CUDA_LAUNCHER_OPTIONS}
                       dsl/dtd/dtd_test_war_loop --mca device_cuda_enabled 1 --mca device_cuda_memory_use 10
                       -- -w mix -d mix)
    set_tests_properties(dsl/dtd/war_loop:mp:gpu PROPERTIES FIXTURES_REQUIRED parsec_cuda_kernels_run)
    # Recorded graphs of tasks placed on GPUs and on CPUs, over several ranks. Every rank sees
    # the devices, and a tile that another rank reads goes through the host.
    parsec_addtest_cmd(dsl/dtd/graph_replay:mp:gpu:2 ${MPI_TEST_CMD_LIST} 2 ${CTEST_CUDA_LAUNCHER_OPTIONS} dsl/dtd/dtd_test_graph_replay_cuda --require-gpu --mca device_cuda_enabled 1 --mca device cuda)
    parsec_addtest_cmd(dsl/dtd/graph_replay:mp:gpu:3:relaxed ${MPI_TEST_CMD_LIST} 3 ${CTEST_CUDA_LAUNCHER_OPTIONS} dsl/dtd/dtd_test_graph_replay_cuda --require-gpu --no-forced-pushout --mca device_cuda_enabled 1 --mca device cuda)
    parsec_addtest_cmd(dsl/dtd/graph_replay:mp:gpu:4:large ${MPI_TEST_CMD_LIST} 4 ${CTEST_CUDA_LAUNCHER_OPTIONS} dsl/dtd/dtd_test_graph_replay_cuda --require-gpu --tile-ints 16384 --mca device_cuda_enabled 2 --mca device cuda)
    # Less device memory than the tiles take, while messages come and go.
    parsec_addtest_cmd(dsl/dtd/graph_replay:mp:gpu:3:evict ${MPI_TEST_CMD_LIST} 3 ${CTEST_CUDA_LAUNCHER_OPTIONS} dsl/dtd/dtd_test_graph_replay_cuda --require-gpu --tile-ints 131072 --always-pushout --mca device_cuda_enabled 1 --mca device cuda --mca device_cuda_memory_number_of_blocks 20 --mca device_cuda_memory_block_size 524288)
    set_tests_properties(dsl/dtd/graph_replay:mp:gpu:2 dsl/dtd/graph_replay:mp:gpu:3:relaxed dsl/dtd/graph_replay:mp:gpu:4:large
                         dsl/dtd/graph_replay:mp:gpu:3:evict PROPERTIES FIXTURES_REQUIRED parsec_cuda_kernels_run)
    set_tests_properties(dsl/dtd/graph_replay:mp:gpu:3:evict PROPERTIES TIMEOUT 300)
    # The same with a GPU of its own for every process of the node (the others share the first ones).
    # The GPUs wrap around when the node has fewer than the processes need.
    set(CUDA_BIND_LOCAL_RANK ${CMAKE_CURRENT_SOURCE_DIR}/cuda_bind_local_rank.sh)
    parsec_addtest_cmd(dsl/dtd/atomic_write:mp:gpu:bound ${MPI_TEST_CMD_LIST} 2 ${CTEST_CUDA_LAUNCHER_OPTIONS} ${CUDA_BIND_LOCAL_RANK} 1 dsl/dtd/dtd_test_atomic_write_cuda --require-gpu --mca device_cuda_enabled 1 --mca device cuda)
    parsec_addtest_cmd(dsl/dtd/atomic_write:mp:gpu:graph:2:bound ${MPI_TEST_CMD_LIST} 2 ${CTEST_CUDA_LAUNCHER_OPTIONS} ${CUDA_BIND_LOCAL_RANK} 1 dsl/dtd/dtd_test_atomic_write_cuda --require-gpu --graph 4 --mca device_cuda_enabled 1 --mca device cuda)
    parsec_addtest_cmd(dsl/dtd/atomic_write:mp:gpu:graph:3:bound ${MPI_TEST_CMD_LIST} 3 ${CTEST_CUDA_LAUNCHER_OPTIONS} ${CUDA_BIND_LOCAL_RANK} 1 dsl/dtd/dtd_test_atomic_write_cuda --require-gpu --graph 4 --mca device_cuda_enabled 1 --mca device cuda)
    parsec_addtest_cmd(dsl/dtd/graph_replay:mp:gpu:2:bound ${MPI_TEST_CMD_LIST} 2 ${CTEST_CUDA_LAUNCHER_OPTIONS} ${CUDA_BIND_LOCAL_RANK} 1 dsl/dtd/dtd_test_graph_replay_cuda --require-gpu --mca device_cuda_enabled 1 --mca device cuda)
    parsec_addtest_cmd(dsl/dtd/graph_replay:mp:gpu:4:large:bound ${MPI_TEST_CMD_LIST} 4 ${CTEST_CUDA_LAUNCHER_OPTIONS} ${CUDA_BIND_LOCAL_RANK} 2 dsl/dtd/dtd_test_graph_replay_cuda --require-gpu --tile-ints 16384 --mca device_cuda_enabled 2 --mca device cuda)
    parsec_addtest_cmd(dsl/dtd/graph_replay:mp:gpu:3:evict:bound ${MPI_TEST_CMD_LIST} 3 ${CTEST_CUDA_LAUNCHER_OPTIONS} ${CUDA_BIND_LOCAL_RANK} 1 dsl/dtd/dtd_test_graph_replay_cuda --require-gpu --tile-ints 131072 --always-pushout --mca device_cuda_enabled 1 --mca device cuda --mca device_cuda_memory_number_of_blocks 20 --mca device_cuda_memory_block_size 524288)
    set_tests_properties(dsl/dtd/atomic_write:mp:gpu:bound dsl/dtd/atomic_write:mp:gpu:graph:2:bound dsl/dtd/atomic_write:mp:gpu:graph:3:bound
                         dsl/dtd/graph_replay:mp:gpu:2:bound dsl/dtd/graph_replay:mp:gpu:4:large:bound
                         dsl/dtd/graph_replay:mp:gpu:3:evict:bound PROPERTIES FIXTURES_REQUIRED parsec_cuda_kernels_run)
    set_tests_properties(dsl/dtd/graph_replay:mp:gpu:3:evict:bound PROPERTIES TIMEOUT 300)
  endif(PARSEC_HAVE_CUDA AND CMAKE_CUDA_COMPILER)
endif( MPI_C_FOUND )
