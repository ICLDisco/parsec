#
# Copyright (c) 2026      NVIDIA Corporation.  All rights reserved.
#

parsec_addtest_cmd(runtime/nb_tasks/hold_user_trigger ${SHM_TEST_CMD_LIST} runtime/nb_tasks/hold_user_trigger)
parsec_addtest_cmd(runtime/nb_tasks/nested_wait_callback ${SHM_TEST_CMD_LIST} runtime/nb_tasks/nested_wait_callback)
set_tests_properties(runtime/nb_tasks/nested_wait_callback PROPERTIES TIMEOUT 120)
parsec_addtest_cmd(runtime/nb_tasks/callback_adds_taskpool ${SHM_TEST_CMD_LIST} runtime/nb_tasks/callback_adds_taskpool)
set_tests_properties(runtime/nb_tasks/callback_adds_taskpool PROPERTIES TIMEOUT 120)
parsec_addtest_cmd(runtime/nb_tasks/complete_outside_loop ${SHM_TEST_CMD_LIST} runtime/nb_tasks/complete_outside_loop)
set_tests_properties(runtime/nb_tasks/complete_outside_loop PROPERTIES TIMEOUT 120)
parsec_addtest_cmd(runtime/nb_tasks/recursive_completion ${SHM_TEST_CMD_LIST} runtime/nb_tasks/recursive_completion)
set_tests_properties(runtime/nb_tasks/recursive_completion PROPERTIES TIMEOUT 120)
if( PARSEC_HAVE_CUDA AND CMAKE_CUDA_COMPILER )
  parsec_addtest_cmd(runtime/nb_tasks/gpu_manager_hold:gpu ${SHM_TEST_CMD_LIST} ${CTEST_CUDA_LAUNCHER_OPTIONS}
                     runtime/nb_tasks/gpu_manager_hold --require-gpu --mca device_cuda_enabled 1 --mca device cuda)
  set_tests_properties(runtime/nb_tasks/gpu_manager_hold:gpu PROPERTIES TIMEOUT 120 FIXTURES_REQUIRED parsec_cuda_kernels_run)
endif()
