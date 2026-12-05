#
# Copyright (c) 2026      NVIDIA Corporation.  All rights reserved.
#

include(ParsecCompilePTG)

set(JDF_SOURCES "local_no_reshape.jdf;local_read_reshape.jdf;local_output_reshape.jdf;local_input_reshape.jdf;remote_read_reshape.jdf;remote_no_re_reshape.jdf;local_input_LU_LL.jdf;")
parsec_addtest_executable(C reshape SOURCES testing_reshape.c common.c)
target_link_libraries(reshape PRIVATE tests_runtime_common)
target_ptg_sources(reshape PRIVATE ${JDF_SOURCES})

# The same reshapes, with the data of the dependencies described by accessors
set(JDF_ACCESSOR_SOURCES "accessor_local_no_reshape.jdf;accessor_local_read_reshape.jdf;accessor_local_output_reshape.jdf;accessor_local_input_reshape.jdf;accessor_remote_read_reshape.jdf;accessor_remote_no_re_reshape.jdf;accessor_local_input_LU_LL.jdf;")
parsec_addtest_executable(C reshape_accessor SOURCES testing_reshape_accessor.c common.c)
target_link_libraries(reshape_accessor PRIVATE tests_runtime_common)
target_ptg_sources(reshape_accessor PRIVATE ${JDF_ACCESSOR_SOURCES})

parsec_addtest_executable(C input_dep_reshape_single_copy SOURCES testing_input_dep_reshape_single_copy.c common.c)
target_link_libraries(input_dep_reshape_single_copy PRIVATE tests_runtime_common)
target_ptg_sources(input_dep_reshape_single_copy PRIVATE "input_dep_single_copy_reshape.jdf;")

parsec_addtest_executable(C remote_multiple_outs_same_pred_flow SOURCES testing_remote_multiple_outs_same_pred_flow.c common.c)
target_link_libraries(remote_multiple_outs_same_pred_flow PRIVATE tests_runtime_common)
target_ptg_sources(remote_multiple_outs_same_pred_flow PRIVATE "remote_multiple_outs_same_pred_flow.jdf;remote_multiple_outs_same_pred_flow_multiple_deps.jdf;")

set(JDF_SOURCES "avoidable_reshape.jdf;")
parsec_addtest_executable(C avoidable_reshape SOURCES testing_avoidable_reshape.c common.c)
target_link_libraries(avoidable_reshape PRIVATE tests_runtime_common)
target_ptg_sources(avoidable_reshape PRIVATE ${JDF_SOURCES})

