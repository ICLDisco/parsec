#
# Copyright (c) 2026      NVIDIA Corporation.  All rights reserved.
#

add_subdirectory(ptgpp)

parsec_addtest_executable(C strange)
target_link_libraries(strange PRIVATE tests_runtime_common)
target_ptg_sources(strange PRIVATE "strange.jdf")

parsec_addtest_executable(C recursive)
target_link_libraries(recursive PRIVATE tests_runtime_common)
target_ptg_sources(recursive PRIVATE "recursive.jdf")

if(PARSEC_HAVE_RANDOM)
  parsec_addtest_executable(C startup)
  target_link_libraries(startup PRIVATE tests_runtime_common)
  target_ptg_sources(startup PRIVATE "startup.jdf")
endif(PARSEC_HAVE_RANDOM)

parsec_addtest_executable(C dynamic_termdet)
target_link_libraries(dynamic_termdet PRIVATE tests_runtime_common)
target_ptg_sources(dynamic_termdet PRIVATE "dynamic_termdet.jdf")

parsec_addtest_executable(C complex_deps)
target_link_libraries(complex_deps PRIVATE tests_runtime_common)
target_ptg_sources(complex_deps PRIVATE "complex_deps.jdf")

parsec_addtest_executable(C displ_remote)
target_link_libraries(displ_remote PRIVATE tests_runtime_common)
target_ptg_sources(displ_remote PRIVATE "displ_remote.jdf")

if(PARSEC_HAVE_DEV_CAPABILITY_BATCH)
  parsec_addtest_executable(C batch_cpu)
  target_link_libraries(batch_cpu PRIVATE tests_runtime_common)
  target_ptg_sources(batch_cpu PRIVATE "batch_cpu.jdf")
endif(PARSEC_HAVE_DEV_CAPABILITY_BATCH)

add_subdirectory(branching)
add_subdirectory(choice)
add_subdirectory(controlgather)
add_subdirectory(user-defined-functions)
add_subdirectory(local-indices)
add_subdirectory(multisize_bcast)
add_subdirectory(partial_bcast)

# the inline C code of a dependency property sees the dependency (dep_ctx)
parsec_addtest_executable(C receive_ctx)
target_link_libraries(receive_ctx PRIVATE tests_runtime_common)
target_ptg_sources(receive_ctx PRIVATE "receive_ctx.jdf")

# the same, with the dependencies described by shapes
parsec_addtest_executable(C receive_shape)
target_link_libraries(receive_shape PRIVATE tests_runtime_common)
target_ptg_sources(receive_shape PRIVATE "receive_shape.jdf")

# AUTO: receive data whose size is only known at runtime
parsec_addtest_executable(C receive_auto)
target_link_libraries(receive_auto PRIVATE tests_runtime_common)
target_ptg_sources(receive_auto PRIVATE "receive_auto.jdf")

parsec_addtest_executable(C receive_auto_mixed)
target_link_libraries(receive_auto_mixed PRIVATE tests_runtime_common)
target_ptg_sources(receive_auto_mixed PRIVATE "receive_auto_mixed.jdf")

# a padded receive and AUTO receives of one payload, in both orders
parsec_addtest_executable(C receive_auto_pad)
target_link_libraries(receive_auto_pad PRIVATE tests_runtime_common)
target_ptg_sources(receive_auto_pad PRIVATE "receive_auto_pad.jdf")

# AUTO data forwarded from a READ flow (and a quoted dependency property)
parsec_addtest_executable(C receive_auto_fwd)
target_link_libraries(receive_auto_fwd PRIVATE tests_runtime_common)
target_ptg_sources(receive_auto_fwd PRIVATE "receive_auto_fwd.jdf")

# AUTO data received at a displacement, and forwarded from where it landed
parsec_addtest_executable(C receive_auto_displ)
target_link_libraries(receive_auto_displ PRIVATE tests_runtime_common)
target_ptg_sources(receive_auto_displ PRIVATE "receive_auto_displ.jdf")

# AUTO data broadcast, and forwarded along the broadcast tree
parsec_addtest_executable(C receive_auto_bcast)
target_link_libraries(receive_auto_bcast PRIVATE tests_runtime_common)
target_ptg_sources(receive_auto_bcast PRIVATE "receive_auto_bcast.jdf")

# what the runtime works out of a shape that leaves out what it knows from the incoming data
parsec_addtest_executable(C receive_defaults)
target_link_libraries(receive_defaults PRIVATE tests_runtime_common)
target_ptg_sources(receive_defaults PRIVATE "receive_defaults.jdf")

# the receive of a task branch is the same whatever the other branch or dependency is
parsec_addtest_executable(C receive_tern_shape)
target_link_libraries(receive_tern_shape PRIVATE tests_runtime_common)
target_ptg_sources(receive_tern_shape PRIVATE "receive_tern_shape.jdf")

parsec_addtest_executable(C receive_tern_pair)
target_link_libraries(receive_tern_pair PRIVATE tests_runtime_common)
target_ptg_sources(receive_tern_pair PRIVATE "receive_tern_pair.jdf")

parsec_addtest_executable(C receive_tern_auto)
target_link_libraries(receive_tern_auto PRIVATE tests_runtime_common)
target_ptg_sources(receive_tern_auto PRIVATE "receive_tern_auto.jdf")

# counts that are different expressions of one parameter are different datatypes
parsec_addtest_executable(C receive_count_expr)
target_link_libraries(receive_count_expr PRIVATE tests_runtime_common)
target_ptg_sources(receive_count_expr PRIVATE "receive_count_expr.jdf")

# the input dependencies are tried in the order they are written in
parsec_addtest_executable(C receive_dep_order)
target_link_libraries(receive_dep_order PRIVATE tests_runtime_common)
target_ptg_sources(receive_dep_order PRIVATE "receive_dep_order.jdf")

# AUTO where it is not valid, which the compiler cannot see: the generated code refuses it
parsec_addtest_executable(C receive_auto_refused)
target_link_libraries(receive_auto_refused PRIVATE tests_runtime_common)
target_ptg_sources(receive_auto_refused PRIVATE "receive_auto_refused.jdf")

# one payload to two successors on one process, at different displacements
parsec_addtest_executable(C receive_displ)
target_link_libraries(receive_displ PRIVATE tests_runtime_common)
target_ptg_sources(receive_displ PRIVATE "receive_displ.jdf")

# one payload read by successors that declare it differently
parsec_addtest_executable(C receive_mixed)
target_link_libraries(receive_mixed PRIVATE tests_runtime_common)
target_ptg_sources(receive_mixed PRIVATE "receive_mixed.jdf")

# a packed payload and an exact one from the same flow, on the same process
parsec_addtest_executable(C receive_packed_exact)
target_link_libraries(receive_packed_exact PRIVATE tests_runtime_common)
target_ptg_sources(receive_packed_exact PRIVATE "receive_packed_exact.jdf")

# benchmark (see its header): receives sized after the incoming data against
# padded receives for variable-rank payloads; ctest runs a short case of each mode
parsec_addtest_executable(C tlr_bench)
target_link_libraries(tlr_bench PRIVATE tests_runtime_common)
target_ptg_sources(tlr_bench PRIVATE "tlr_bench.jdf")
