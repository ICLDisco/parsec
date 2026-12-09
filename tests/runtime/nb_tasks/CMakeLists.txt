#
# Copyright (c) 2026      NVIDIA Corporation.  All rights reserved.
#
# Regression tests for the task-count decrements an execution stream may hold
# back (parsec_taskpool_nb_tasks_done() in parsec/scheduling.h).

include(ParsecCompilePTG)

parsec_addtest_executable(C hold_user_trigger)
target_ptg_sources(hold_user_trigger PRIVATE "hold_user_trigger.jdf")
target_link_libraries(hold_user_trigger PRIVATE tests_common tests_runtime_common)

parsec_addtest_executable(C nested_wait_callback)
target_ptg_sources(nested_wait_callback PRIVATE "nested_wait_callback.jdf")
target_link_libraries(nested_wait_callback PRIVATE tests_common tests_runtime_common)

parsec_addtest_executable(C nested_wait_other_stream)
target_ptg_sources(nested_wait_other_stream PRIVATE "nested_wait_other_stream.jdf")
target_link_libraries(nested_wait_other_stream PRIVATE tests_common tests_runtime_common)

parsec_addtest_executable(C callback_adds_taskpool)
target_ptg_sources(callback_adds_taskpool PRIVATE "callback_adds_taskpool.jdf")
target_link_libraries(callback_adds_taskpool PRIVATE tests_common tests_runtime_common)

parsec_addtest_executable(C complete_outside_loop)
target_ptg_sources(complete_outside_loop PRIVATE "complete_outside_loop.jdf")
target_link_libraries(complete_outside_loop PRIVATE tests_common tests_runtime_common)

parsec_addtest_executable(C recursive_completion)
target_ptg_sources(recursive_completion PRIVATE "recursive_completion.jdf")
target_link_libraries(recursive_completion PRIVATE tests_common tests_runtime_common)

parsec_addtest_executable(C defer_max_param)
target_ptg_sources(defer_max_param PRIVATE "defer_max_param.jdf")
target_link_libraries(defer_max_param PRIVATE tests_common tests_runtime_common)

if( PARSEC_HAVE_CUDA AND CMAKE_CUDA_COMPILER )
  parsec_addtest_executable(C gpu_manager_hold SOURCES gpu_manager_hold.c gpu_manager_hold_kernels.cu)
  target_link_libraries(gpu_manager_hold PRIVATE tests_common tests_runtime_common)
endif()
