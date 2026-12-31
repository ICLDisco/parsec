if(PARSEC_HAVE_CUDA)
  # Every CUDA test below assumes the kernels this build produced can run on
  # the device it finds. When they cannot, none of them says so: the launches
  # fail, the kernels write nothing, and the tests report wrong results or
  # deadlock instead. Ask the question once, up front, and let the tests that
  # depend on the answer not run at all when it is no.
  if(TARGET cuda_arch_probe)
    parsec_addtest_cmd(runtime/cuda/arch_probe:gpu ${SHM_TEST_CMD_LIST} ${CTEST_CUDA_LAUNCHER_OPTIONS} runtime/cuda/cuda_arch_probe)
    set_tests_properties(runtime/cuda/arch_probe:gpu PROPERTIES FIXTURES_SETUP parsec_cuda_kernels_run)
  endif()
  parsec_addtest_cmd(runtime/cuda/get_best_device:gpu ${SHM_TEST_CMD_LIST} ${CTEST_CUDA_LAUNCHER_OPTIONS} runtime/cuda/testing_get_best_device -N 400 -t 20 -g 4 -- --mca device_show_statistics 1)
  # Self-checking: the result is the exit code, so do not add a PASS_REGULAR_EXPRESSION.
  # -b selects the backend, which matters when HIP is compiled in as well.
  parsec_addtest_cmd(runtime/cuda/device_statistics:gpu ${SHM_TEST_CMD_LIST} ${CTEST_CUDA_LAUNCHER_OPTIONS} runtime/cuda/device_statistics -b cuda)
  if(TARGET nvlink)
    parsec_addtest_cmd(runtime/cuda/nvlink:gpu ${SHM_TEST_CMD_LIST} ${CTEST_CUDA_LAUNCHER_OPTIONS} runtime/cuda/nvlink --mca device_cuda_enabled 2 --mca device_show_statistics 1)
  endif()
  if(TARGET stress)
    parsec_addtest_cmd(runtime/cuda/stress:gpu ${SHM_TEST_CMD_LIST} ${CTEST_CUDA_LAUNCHER_OPTIONS} runtime/cuda/stress -- --mca device_cuda_enabled 2 --mca device_show_statistics 1)
    # Far less memory than the tasks need, so the device evicts and reuses
    # copies constantly. Nothing else in the suite makes it reclaim memory,
    # where a copy left with readers leaks and teardown reports it.
    parsec_addtest_cmd(runtime/cuda/stress:gpu:capped ${SHM_TEST_CMD_LIST} ${CTEST_CUDA_LAUNCHER_OPTIONS} runtime/cuda/stress -n 512 -d 60 -- --mca device_cuda_enabled 1 --mca device_cuda_memory_number_of_blocks 32 --mca device_show_statistics 1)
    # A task needs 8 blocks (its two tiles) and the device has 6: it can never be
    # placed. It goes back to the scheduler and runs on a CPU instead of being
    # retried for ever, so the timeout is what fails the test.
    parsec_addtest_cmd(runtime/cuda/stress:gpu:capped:oversized ${SHM_TEST_CMD_LIST} ${CTEST_CUDA_LAUNCHER_OPTIONS} runtime/cuda/stress -n 512 -d 60 -- --mca device_cuda_enabled 1 --mca device_cuda_memory_number_of_blocks 6 --mca device_show_statistics 1)
    set_tests_properties(runtime/cuda/stress:gpu:capped:oversized PROPERTIES TIMEOUT 60)
    if(PARSEC_DEBUG OR PARSEC_DEBUG_NOISIER)
      # device_inject_disable is debug-only. It sends a task back out through
      # parsec_device_kernel_cleanout(), the exit that skips the pop stage.
      parsec_addtest_cmd(runtime/cuda/stress:gpu:capped:disable ${SHM_TEST_CMD_LIST} ${CTEST_CUDA_LAUNCHER_OPTIONS} runtime/cuda/stress -n 512 -d 60 -- --mca device_cuda_enabled 1 --mca device_cuda_memory_number_of_blocks 32 --mca device_inject_disable 7 --mca device_show_statistics 1)
    endif()
  endif()
  if(TARGET new_staging)
    # NEW buffers read by GPU tasks (issues #795 and #872). The drain between
    # runs warns about every buffer a device still holds after its last reader.
    parsec_addtest_cmd(runtime/cuda/new_staging:gpu ${SHM_TEST_CMD_LIST} ${CTEST_CUDA_LAUNCHER_OPTIONS} runtime/cuda/new_staging -r 3 -- --mca device_cuda_enabled 1 --mca device_show_statistics 1)
    # The buffers are written on the device, so they never have a host copy.
    parsec_addtest_cmd(runtime/cuda/new_staging:gpu:gpu_writer ${SHM_TEST_CMD_LIST} ${CTEST_CUDA_LAUNCHER_OPTIONS} runtime/cuda/new_staging -g -r 3 -- --mca device_cuda_enabled 1 --mca device_show_statistics 1)
    # No drain between runs, and memory for the buffers of about two runs: a
    # device that keeps them runs out of memory and stops making progress.
    parsec_addtest_cmd(runtime/cuda/new_staging:gpu:gpu_writer:keep ${SHM_TEST_CMD_LIST} ${CTEST_CUDA_LAUNCHER_OPTIONS} runtime/cuda/new_staging -g -k -t 256 -r 6 -- --mca device_cuda_enabled 1 --mca device_cuda_memory_number_of_blocks 160 --mca device_show_statistics 1)
    set_tests_properties(runtime/cuda/new_staging:gpu runtime/cuda/new_staging:gpu:gpu_writer runtime/cuda/new_staging:gpu:gpu_writer:keep
                         PROPERTIES FAIL_REGULAR_EXPRESSION "still OWNS")
    set_tests_properties(runtime/cuda/new_staging:gpu:gpu_writer:keep PROPERTIES TIMEOUT 120)
    if(MPI_C_FOUND)
      # The buffers cross processes, so most readers receive them.
      parsec_addtest_cmd(runtime/cuda/new_staging:mp:gpu:gpu_writer ${MPI_TEST_CMD_LIST} 2 ${CTEST_CUDA_LAUNCHER_OPTIONS} runtime/cuda/new_staging -g -r 3 -- --mca device_cuda_enabled 1 --mca device_show_statistics 1)
      set_tests_properties(runtime/cuda/new_staging:mp:gpu:gpu_writer PROPERTIES FAIL_REGULAR_EXPRESSION "still OWNS")
    endif()
  endif()
  if(TARGET prefetch_advice)
    # Hangs if the manager does not count the prefetch it takes from the queue
    parsec_addtest_cmd(runtime/cuda/prefetch_advice:gpu ${SHM_TEST_CMD_LIST} ${CTEST_CUDA_LAUNCHER_OPTIONS} runtime/cuda/prefetch_advice --require-gpu --mca device_cuda_enabled 1 --mca device cuda)
    set_tests_properties(runtime/cuda/prefetch_advice:gpu PROPERTIES TIMEOUT 120 FIXTURES_REQUIRED parsec_cuda_kernels_run)
    # A pool of 4 blocks of 4 KiB: a prefetch of a tile larger than that can never
    # be satisfied. It must be dropped, or the manager never leaves and this hangs.
    # (Not meaningful when the pool is allocated per tile: there is no pool to exceed.)
    if(NOT PARSEC_GPU_ALLOC_PER_TILE)
      parsec_addtest_cmd(runtime/cuda/prefetch_advice:gpu:oversized ${SHM_TEST_CMD_LIST} ${CTEST_CUDA_LAUNCHER_OPTIONS} runtime/cuda/prefetch_advice --require-gpu --oversized --mca device_cuda_enabled 1 --mca device cuda --mca device_cuda_memory_block_size 4096 --mca device_cuda_memory_number_of_blocks 4)
      set_tests_properties(runtime/cuda/prefetch_advice:gpu:oversized PROPERTIES TIMEOUT 120 FIXTURES_REQUIRED parsec_cuda_kernels_run)
      # Three flows of 8 KiB, each fits that pool, all three together do not: the
      # device declines the task, which goes on with its incarnation on the host.
      parsec_addtest_cmd(runtime/cuda/prefetch_advice:gpu:oversized_task ${SHM_TEST_CMD_LIST} ${CTEST_CUDA_LAUNCHER_OPTIONS} runtime/cuda/prefetch_advice --require-gpu --oversized-task --mca device_cuda_enabled 1 --mca device cuda --mca device_cuda_memory_block_size 4096 --mca device_cuda_memory_number_of_blocks 4)
      set_tests_properties(runtime/cuda/prefetch_advice:gpu:oversized_task PROPERTIES TIMEOUT 120 FIXTURES_REQUIRED parsec_cuda_kernels_run
                           FAIL_REGULAR_EXPRESSION "was run on it|did not go on|did not decline")
      # The same task with no other incarnation has nowhere to go: the device reports
      # it, and the process ends. The test runs it in a child, and checks how it ended.
      parsec_addtest_cmd(runtime/cuda/prefetch_advice:gpu:oversized_task_fatal ${SHM_TEST_CMD_LIST} ${CTEST_CUDA_LAUNCHER_OPTIONS} runtime/cuda/prefetch_advice --require-gpu --oversized-task-fatal --mca device_cuda_enabled 1 --mca device cuda --mca device_cuda_memory_block_size 4096 --mca device_cuda_memory_number_of_blocks 4)
      set_tests_properties(runtime/cuda/prefetch_advice:gpu:oversized_task_fatal PROPERTIES TIMEOUT 120 FIXTURES_REQUIRED parsec_cuda_kernels_run
                           FAIL_REGULAR_EXPRESSION "was run on it|must be declined")
    endif()
  endif()
  if(TARGET stage)
    parsec_addtest_cmd(runtime/cuda/stage:gpu ${SHM_TEST_CMD_LIST} ${CTEST_CUDA_LAUNCHER_OPTIONS} runtime/cuda/stage --mca device_cuda_enabled 2 --mca device_show_statistics 1)
  endif()
  if(TARGET cuda_rtt)
    parsec_addtest_cmd(runtime/cuda/rtt:gpu ${SHM_TEST_CMD_LIST} ${CTEST_CUDA_LAUNCHER_OPTIONS} runtime/cuda/cuda_rtt -g 1 -l 10 -m 4096 -- --mca device_cuda_enabled 1 --mca device_show_statistics 1)
  endif()
  if(TARGET gpu_info_fini)
    parsec_addtest_cmd(runtime/cuda/gpu_info_fini:gpu ${SHM_TEST_CMD_LIST} ${CTEST_CUDA_LAUNCHER_OPTIONS} runtime/cuda/gpu_info_fini --mca device_cuda_enabled 1 --mca device_cuda_memory_number_of_blocks 32)
  endif()
  if(TARGET gpu_body_error)
    # The device takes a task whose body failed off itself, so the task comes
    # back from its hook with no device. The run must stop in parsec_fatal(),
    # whose message names the task class. The regular expression makes ctest
    # ignore the exit code of parsec_fatal(); a signal still fails the test.
    parsec_addtest_cmd(runtime/cuda/gpu_body_error:gpu ${SHM_TEST_CMD_LIST} ${CTEST_CUDA_LAUNCHER_OPTIONS} runtime/cuda/gpu_body_error --mca device_cuda_enabled 1)
    set_tests_properties(runtime/cuda/gpu_body_error:gpu PROPERTIES
                         PASS_REGULAR_EXPRESSION "Executing task of class FAILING failed with parsec_hook_return_t error")
  endif()
  if(TARGET gpu_empty_flow)
    # Data of span 0 used to starve its task forever: the test hung until the timeout
    parsec_addtest_cmd(runtime/cuda/gpu_empty_flow:gpu ${SHM_TEST_CMD_LIST} ${CTEST_CUDA_LAUNCHER_OPTIONS} runtime/cuda/gpu_empty_flow --mca device_cuda_enabled 1)
    set_tests_properties(runtime/cuda/gpu_empty_flow:gpu PROPERTIES TIMEOUT 60)
  endif()
  if(TARGET gpu_empty_evict)
    # Self-checking: the result is the exit code.
    parsec_addtest_cmd(runtime/cuda/gpu_empty_evict:gpu ${SHM_TEST_CMD_LIST} ${CTEST_CUDA_LAUNCHER_OPTIONS} runtime/cuda/gpu_empty_evict --mca device_show_statistics 1)
    set_tests_properties(runtime/cuda/gpu_empty_evict:gpu PROPERTIES TIMEOUT 60 FIXTURES_REQUIRED parsec_cuda_kernels_run)
  endif()
  if(TARGET gpu_output_copy)
    # Self-checking: the result is the exit code.
    parsec_addtest_cmd(runtime/cuda/gpu_output_copy:gpu ${SHM_TEST_CMD_LIST} ${CTEST_CUDA_LAUNCHER_OPTIONS} runtime/cuda/gpu_output_copy)
    set_tests_properties(runtime/cuda/gpu_output_copy:gpu PROPERTIES FIXTURES_REQUIRED parsec_cuda_kernels_run)
  endif()
  if(TARGET gpu_shift_completion)
    # Exercise the per-chore flag with global delegation disabled.
    parsec_addtest_cmd(runtime/cuda/gpu_shift_completion:gpu ${SHM_TEST_CMD_LIST} ${CTEST_CUDA_LAUNCHER_OPTIONS} runtime/cuda/gpu_shift_completion --mca runtime_num_cores 4 --mca device_shift_completion 0)
    set_tests_properties(runtime/cuda/gpu_shift_completion:gpu PROPERTIES FIXTURES_REQUIRED parsec_cuda_kernels_run)
    # Without per-chore flags, delegation must come from the runtime default.
    parsec_addtest_cmd(runtime/cuda/gpu_shift_completion:gpu:mca ${SHM_TEST_CMD_LIST} ${CTEST_CUDA_LAUNCHER_OPTIONS} runtime/cuda/gpu_shift_completion -m --mca runtime_num_cores 4)
    set_tests_properties(runtime/cuda/gpu_shift_completion:gpu:mca PROPERTIES FIXTURES_REQUIRED parsec_cuda_kernels_run)
  endif()
  if(TARGET gemm_small_tiles)
    # Self-checking: the result is the exit code. Tiles small enough for the
    # manager of the device to be the bottleneck, with the completions run by the
    # manager and by the worker threads.
    parsec_addtest_cmd(runtime/cuda/gemm_small_tiles:gpu ${SHM_TEST_CMD_LIST} ${CTEST_CUDA_LAUNCHER_OPTIONS} runtime/cuda/gemm_small_tiles -b 16 -m 16 -n 16 -k 8 -- --mca device_cuda_enabled 2 --mca device_shift_completion 0)
    set_tests_properties(runtime/cuda/gemm_small_tiles:gpu PROPERTIES FIXTURES_REQUIRED parsec_cuda_kernels_run)
    parsec_addtest_cmd(runtime/cuda/gemm_small_tiles:gpu:shift ${SHM_TEST_CMD_LIST} ${CTEST_CUDA_LAUNCHER_OPTIONS} runtime/cuda/gemm_small_tiles -b 16 -m 16 -n 16 -k 8 -- --mca device_cuda_enabled 2 --mca device_shift_completion 1)
    set_tests_properties(runtime/cuda/gemm_small_tiles:gpu:shift PROPERTIES FIXTURES_REQUIRED parsec_cuda_kernels_run)
  endif()
  parsec_addtest_cmd(runtime/cuda/dc_memory_register:gpu ${SHM_TEST_CMD_LIST} ${CTEST_CUDA_LAUNCHER_OPTIONS} runtime/cuda/dc_memory_register -b cuda)
  parsec_addtest_cmd(runtime/cuda/dc_memory_register:gpu:multi ${SHM_TEST_CMD_LIST} ${CTEST_CUDA_LAUNCHER_OPTIONS} runtime/cuda/dc_memory_register -b cuda --mca device_cuda_enabled 4)
  set_tests_properties(runtime/cuda/dc_memory_register:gpu runtime/cuda/dc_memory_register:gpu:multi PROPERTIES FIXTURES_REQUIRED parsec_cuda_kernels_run)
  foreach(_name gpu_rw_new gpu_writeback_other)
    if(TARGET ${_name})
      # Self-checking: the result is the exit code.
      parsec_addtest_cmd(runtime/cuda/${_name}:gpu ${SHM_TEST_CMD_LIST} ${CTEST_CUDA_LAUNCHER_OPTIONS} runtime/cuda/${_name})
      set_tests_properties(runtime/cuda/${_name}:gpu PROPERTIES FIXTURES_REQUIRED parsec_cuda_kernels_run)
    endif()
  endforeach()
  if(TARGET gpu_writeback_version)
    # Self-checking: the result is the exit code.
    parsec_addtest_cmd(runtime/cuda/gpu_writeback_version:gpu ${SHM_TEST_CMD_LIST} ${CTEST_CUDA_LAUNCHER_OPTIONS} runtime/cuda/gpu_writeback_version)
    set_tests_properties(runtime/cuda/gpu_writeback_version:gpu PROPERTIES FIXTURES_REQUIRED parsec_cuda_kernels_run)
    if(PARSEC_HAVE_MPI)
      # The copy is queued for the communication engine, not made by the thread that completes the task
      parsec_addtest_cmd(runtime/cuda/gpu_writeback_version:gpu:queued ${SHM_TEST_CMD_LIST} ${CTEST_CUDA_LAUNCHER_OPTIONS} runtime/cuda/gpu_writeback_version --mca runtime_comm_thread_multiple 0)
      set_tests_properties(runtime/cuda/gpu_writeback_version:gpu:queued PROPERTIES FIXTURES_REQUIRED parsec_cuda_kernels_run)
      # A copy made by a device is read from its host mirror, as without MPI
      parsec_addtest_cmd(runtime/cuda/gpu_writeback_version:gpu:hostcomm ${SHM_TEST_CMD_LIST} ${CTEST_CUDA_LAUNCHER_OPTIONS} runtime/cuda/gpu_writeback_version --mca runtime_comm_use_device_types ^gpu)
      set_tests_properties(runtime/cuda/gpu_writeback_version:gpu:hostcomm PROPERTIES FIXTURES_REQUIRED parsec_cuda_kernels_run)
    endif()
    if(PARSEC_PROF_TRACE)
      # The partial assignment waits for the GPU in a runtime-internal task, which the profiler must skip
      parsec_addtest_cmd(runtime/cuda/gpu_writeback_version:gpu:profiled ${SHM_TEST_CMD_LIST} ${CTEST_CUDA_LAUNCHER_OPTIONS} runtime/cuda/gpu_writeback_version --mca mca_pins task_profiler --mca profile_filename gpu_writeback_version)
      set_tests_properties(runtime/cuda/gpu_writeback_version:gpu:profiled PROPERTIES FIXTURES_REQUIRED parsec_cuda_kernels_run)
    endif()
  endif()
  if(TARGET user_gpu_copy)
    # The tile takes 4 blocks and the device has 2, but its device copy is the user's: the tasks run.
    parsec_addtest_cmd(runtime/cuda/user_gpu_copy:gpu ${SHM_TEST_CMD_LIST} ${CTEST_CUDA_LAUNCHER_OPTIONS} runtime/cuda/user_gpu_copy --mca device_cuda_enabled 1 --mca device_cuda_memory_number_of_blocks 2)
    set_tests_properties(runtime/cuda/user_gpu_copy:gpu PROPERTIES
                         TIMEOUT 60
                         PASS_REGULAR_EXPRESSION "TEST PASSED: 64 of 64 CUDA bodies ran")
  endif()
  if(TARGET gpu_reshape)
    parsec_addtest_cmd(runtime/cuda/gpu_reshape:gpu ${SHM_TEST_CMD_LIST} ${CTEST_CUDA_LAUNCHER_OPTIONS} runtime/cuda/gpu_reshape --mca device_cuda_enabled 1)
    # The host path of a reshape, instead of the device holding the value: the engine reads the
    # device memory, or, when it cannot, the value is written back first.
    parsec_addtest_cmd(runtime/cuda/gpu_reshape:gpu:engine ${SHM_TEST_CMD_LIST} ${CTEST_CUDA_LAUNCHER_OPTIONS} runtime/cuda/gpu_reshape --mca device_cuda_enabled 1 --mca device_reshape 0)
    parsec_addtest_cmd(runtime/cuda/gpu_reshape:gpu:through_host ${SHM_TEST_CMD_LIST} ${CTEST_CUDA_LAUNCHER_OPTIONS} runtime/cuda/gpu_reshape --mca device_cuda_enabled 1 --mca device_reshape 0 --mca runtime_comm_use_device_types ^gpu)
  endif()
  if(TARGET gpu_lapack)
    parsec_addtest_cmd(runtime/cuda/gpu_lapack:gpu ${SHM_TEST_CMD_LIST} ${CTEST_CUDA_LAUNCHER_OPTIONS} runtime/cuda/gpu_lapack --mca device_cuda_enabled 1)
    # Two GPUs, each with room for few tiles: the tiles move between them and are evicted.
    parsec_addtest_cmd(runtime/cuda/gpu_lapack:gpu:capped ${SHM_TEST_CMD_LIST} ${CTEST_CUDA_LAUNCHER_OPTIONS} runtime/cuda/gpu_lapack --mca device_cuda_enabled 2 --mca device_cuda_memory_number_of_blocks 4)
    parsec_addtest_cmd(runtime/cuda/gpu_lapack:gpu:through_host ${SHM_TEST_CMD_LIST} ${CTEST_CUDA_LAUNCHER_OPTIONS} runtime/cuda/gpu_lapack --mca device_cuda_enabled 1 --mca device_reshape 0)
    if(MPI_C_FOUND)
      # Each tile is also read by the rank that owns the next tile row.
      parsec_addtest_cmd(runtime/cuda/gpu_lapack:mp:gpu ${MPI_TEST_CMD_LIST} 2 ${CTEST_CUDA_LAUNCHER_OPTIONS} runtime/cuda/gpu_lapack --mca device_cuda_enabled 1)
      parsec_addtest_cmd(runtime/cuda/gpu_lapack:mp:gpu:hostcomm ${MPI_TEST_CMD_LIST} 2 ${CTEST_CUDA_LAUNCHER_OPTIONS} runtime/cuda/gpu_lapack --mca device_cuda_enabled 1 --mca runtime_comm_use_device_types ^gpu)
    endif()
  endif()
  if(TARGET ptg_pingpong)
    parsec_addtest_cmd(runtime/cuda/ptg_pingpong:gpu ${SHM_TEST_CMD_LIST} ${CTEST_CUDA_LAUNCHER_OPTIONS} runtime/cuda/ptg_pingpong --mca device_cuda_enabled 2 --mca device_show_statistics 1)
    set_tests_properties(runtime/cuda/ptg_pingpong:gpu PROPERTIES FIXTURES_REQUIRED parsec_cuda_kernels_run)
  endif()
  if(TARGET dtd_pingpong)
    parsec_addtest_cmd(runtime/cuda/dtd_pingpong:gpu ${SHM_TEST_CMD_LIST} ${CTEST_CUDA_LAUNCHER_OPTIONS} runtime/cuda/dtd_pingpong --mca device_cuda_enabled 2 --mca device_show_statistics 1)
    set_tests_properties(runtime/cuda/dtd_pingpong:gpu PROPERTIES FIXTURES_REQUIRED parsec_cuda_kernels_run)
    # Same run, with every pong asking for a push out: the data goes to the host
    # whether or not a successor needs it. The plain run above leaves that to the runtime.
    parsec_addtest_cmd(runtime/cuda/dtd_pingpong:gpu:pushout ${SHM_TEST_CMD_LIST} ${CTEST_CUDA_LAUNCHER_OPTIONS} runtime/cuda/dtd_pingpong --mca device_cuda_enabled 2 --mca device_show_statistics 1 -- -p)
    set_tests_properties(runtime/cuda/dtd_pingpong:gpu:pushout PROPERTIES FIXTURES_REQUIRED parsec_cuda_kernels_run)
  endif()
  if(TARGET dtd_multigpu_read)
    parsec_addtest_cmd(runtime/cuda/dtd_multigpu_read:gpu ${SHM_TEST_CMD_LIST} ${CTEST_CUDA_LAUNCHER_OPTIONS} runtime/cuda/dtd_multigpu_read --mca device_cuda_enabled 2 --mca device_cuda_memory_use 10)
    set_tests_properties(runtime/cuda/dtd_multigpu_read:gpu PROPERTIES FIXTURES_REQUIRED parsec_cuda_kernels_run)
  endif()
  if(TARGET dtd_gpu_late_successor)
    parsec_addtest_cmd(runtime/cuda/dtd_gpu_late_successor:gpu ${SHM_TEST_CMD_LIST} ${CTEST_CUDA_LAUNCHER_OPTIONS} runtime/cuda/dtd_gpu_late_successor --mca device_cuda_enabled 2 --mca device_cuda_memory_use 10)
    set_tests_properties(runtime/cuda/dtd_gpu_late_successor:gpu PROPERTIES FIXTURES_REQUIRED parsec_cuda_kernels_run)
    parsec_addtest_cmd(runtime/cuda/dtd_gpu_late_successor:gpu:small ${SHM_TEST_CMD_LIST} ${CTEST_CUDA_LAUNCHER_OPTIONS} runtime/cuda/dtd_gpu_late_successor --mca device_cuda_enabled 2 --mca device_cuda_memory_number_of_blocks 4)
    set_tests_properties(runtime/cuda/dtd_gpu_late_successor:gpu:small PROPERTIES FIXTURES_REQUIRED parsec_cuda_kernels_run)
    # The GPUs cannot read each other's memory: a task on the second one can
    # only get what the first wrote through the host.
    parsec_addtest_cmd(runtime/cuda/dtd_gpu_late_successor:gpu:nopeer ${SHM_TEST_CMD_LIST} ${CTEST_CUDA_LAUNCHER_OPTIONS} runtime/cuda/dtd_gpu_late_successor --mca device_cuda_enabled 2 --mca device_cuda_memory_use 10 --mca device_cuda_nvlink_mask 0)
    set_tests_properties(runtime/cuda/dtd_gpu_late_successor:gpu:nopeer PROPERTIES FIXTURES_REQUIRED parsec_cuda_kernels_run)
  endif()
  if(MPI_C_FOUND AND TARGET dtd_gpu_late_successor)
    # The value a process reads is sent from the one that wrote it on a GPU,
    # after that task is done and with no pushout asked for.
    parsec_addtest_cmd(runtime/cuda/dtd_gpu_late_successor:mp:gpu ${MPI_TEST_CMD_LIST} 2 ${CTEST_CUDA_LAUNCHER_OPTIONS} runtime/cuda/dtd_gpu_late_successor --mca device_cuda_enabled 1 --mca device_cuda_memory_use 10)
    set_tests_properties(runtime/cuda/dtd_gpu_late_successor:mp:gpu PROPERTIES FIXTURES_REQUIRED parsec_cuda_kernels_run)
    # The same with a communication engine that is not handed the memory of a
    # GPU: the value has to be written back to the host before it is sent.
    parsec_addtest_cmd(runtime/cuda/dtd_gpu_late_successor:mp:gpu:hostcomm ${MPI_TEST_CMD_LIST} 2 ${CTEST_CUDA_LAUNCHER_OPTIONS} runtime/cuda/dtd_gpu_late_successor --mca device_cuda_enabled 1 --mca device_cuda_memory_use 10 --mca runtime_comm_use_device_types ^gpu)
    set_tests_properties(runtime/cuda/dtd_gpu_late_successor:mp:gpu:hostcomm PROPERTIES FIXTURES_REQUIRED parsec_cuda_kernels_run)
  endif()
  if(MPI_C_FOUND AND TARGET dtd_gpu_remote_reader)
    # A writer on a GPU waits for the message that still reads the tile it
    # wrote, with a communication engine that reads the memory of the GPU, and
    # with one that does not.
    parsec_addtest_cmd(runtime/cuda/dtd_gpu_remote_reader:mp:gpu ${MPI_TEST_CMD_LIST} 2 ${CTEST_CUDA_LAUNCHER_OPTIONS} runtime/cuda/dtd_gpu_remote_reader -- --mca device_cuda_enabled 1 --mca device_cuda_memory_use 10)
    set_tests_properties(runtime/cuda/dtd_gpu_remote_reader:mp:gpu PROPERTIES FIXTURES_REQUIRED parsec_cuda_kernels_run)
    parsec_addtest_cmd(runtime/cuda/dtd_gpu_remote_reader:mp:gpu:hostcomm ${MPI_TEST_CMD_LIST} 2 ${CTEST_CUDA_LAUNCHER_OPTIONS} runtime/cuda/dtd_gpu_remote_reader -- --mca device_cuda_enabled 1 --mca device_cuda_memory_use 10 --mca runtime_comm_use_device_types ^gpu)
    set_tests_properties(runtime/cuda/dtd_gpu_remote_reader:mp:gpu:hostcomm PROPERTIES FIXTURES_REQUIRED parsec_cuda_kernels_run)
  endif()
  if(MPI_C_FOUND AND TARGET ptg_pingpong)
    # Eviction with remote dependencies: the comm thread reads copies the
    # device may be reclaiming, and a forwarded output is read by both the
    # receive and the send. Neither happens in a single-process run.
    parsec_addtest_cmd(runtime/cuda/ptg_pingpong:mp:gpu:capped ${MPI_TEST_CMD_LIST} 2 ${CTEST_CUDA_LAUNCHER_OPTIONS} runtime/cuda/ptg_pingpong --mca device_cuda_enabled 1 --mca device_cuda_memory_number_of_blocks 32 --mca device_show_statistics 1)
    set_tests_properties(runtime/cuda/ptg_pingpong:mp:gpu:capped PROPERTIES FIXTURES_REQUIRED parsec_cuda_kernels_run)
  endif()
endif()

if(PARSEC_HAVE_LEVEL_ZERO AND NOT PARSEC_HAVE_CUDA)
  if(TARGET nvlink)
    parsec_addtest_cmd(runtime/cuda/nvlink:level_zero ${SHM_TEST_CMD_LIST} ${CTEST_LEVEL_ZERO_LAUNCHER_OPTIONS} runtime/cuda/nvlink --mca device_level_zero_enabled 2 --mca device_show_statistics 1)
  endif()
endif()

if(PARSEC_HAVE_HIP)
  # Self-checking: the result is the exit code, so do not add a PASS_REGULAR_EXPRESSION.
  # -b selects the backend, which matters when CUDA is compiled in as well.
  parsec_addtest_cmd(runtime/cuda/device_statistics:hip ${SHM_TEST_CMD_LIST} ${CTEST_HIP_LAUNCHER_OPTIONS} runtime/cuda/device_statistics -b hip)
  parsec_addtest_cmd(runtime/cuda/dc_memory_register:hip ${SHM_TEST_CMD_LIST} ${CTEST_HIP_LAUNCHER_OPTIONS} runtime/cuda/dc_memory_register -b hip)
  parsec_addtest_cmd(runtime/cuda/dc_memory_register:hip:multi ${SHM_TEST_CMD_LIST} ${CTEST_HIP_LAUNCHER_OPTIONS} runtime/cuda/dc_memory_register -b hip --mca device_hip_enabled 2)
  if(TARGET ptg_pingpong)
    parsec_addtest_cmd(runtime/cuda/ptg_pingpong:hip ${SHM_TEST_CMD_LIST} ${CTEST_HIP_LAUNCHER_OPTIONS} runtime/cuda/ptg_pingpong --mca device_hip_enabled 2 --mca device_show_statistics 1)
  endif()
  if(TARGET dtd_pingpong)
    parsec_addtest_cmd(runtime/cuda/dtd_pingpong:hip ${SHM_TEST_CMD_LIST} ${CTEST_HIP_LAUNCHER_OPTIONS} runtime/cuda/dtd_pingpong --mca device_hip_enabled 2 --mca device_show_statistics 1)
  endif()
endif()
