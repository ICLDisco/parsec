include(ParsecCompilePTG)

#
# Test that NULL as output returns an error
#
parsec_addtest_cmd(dsl/ptg/ptgpp/output_NULL
  COMMAND ${PARSEC_PTGPP_EXECUTABLE} ${PARSEC_PTGPP_FLAGS} -E -i ${CMAKE_CURRENT_SOURCE_DIR}/dsl/ptg/ptgpp/output_NULL.jdf -o output_NULL -f output_NULL)

parsec_addtest_cmd(dsl/ptg/ptgpp/output_NULL_true
  COMMAND ${PARSEC_PTGPP_EXECUTABLE} ${PARSEC_PTGPP_FLAGS} -E -i ${CMAKE_CURRENT_SOURCE_DIR}/dsl/ptg/ptgpp/output_NULL_true.jdf -o output_NULL_true -f output_NULL_true)

parsec_addtest_cmd(dsl/ptg/ptgpp/output_NULL_false
  COMMAND ${PARSEC_PTGPP_EXECUTABLE} ${PARSEC_PTGPP_FLAGS} -E -i ${CMAKE_CURRENT_SOURCE_DIR}/dsl/ptg/ptgpp/output_NULL_false.jdf -o output_NULL_false -f output_NULL_false)

set_tests_properties(dsl/ptg/ptgpp/output_NULL dsl/ptg/ptgpp/output_NULL_true dsl/ptg/ptgpp/output_NULL_false
  PROPERTIES
  DEPENDS "${PARSEC_PTGPP_EXECUTABLE}"
  PASS_REGULAR_EXPRESSION "NULL data only supported in IN dependencies.")

#
# Test that NEW as output returns an error
#
parsec_addtest_cmd(dsl/ptg/ptgpp/output_NEW
  COMMAND ${PARSEC_PTGPP_EXECUTABLE} ${PARSEC_PTGPP_FLAGS} -E -i ${CMAKE_CURRENT_SOURCE_DIR}/dsl/ptg/ptgpp/output_NEW.jdf -o output_NEW -f output_NEW)

parsec_addtest_cmd(dsl/ptg/ptgpp/output_NEW_true
  COMMAND ${PARSEC_PTGPP_EXECUTABLE} ${PARSEC_PTGPP_FLAGS} -E -i ${CMAKE_CURRENT_SOURCE_DIR}/dsl/ptg/ptgpp/output_NEW_true.jdf -o output_NEW_true -f output_NEW_true)

parsec_addtest_cmd(dsl/ptg/ptgpp/output_NEW_false
  COMMAND ${PARSEC_PTGPP_EXECUTABLE} ${PARSEC_PTGPP_FLAGS} -E -i ${CMAKE_CURRENT_SOURCE_DIR}/dsl/ptg/ptgpp/output_NEW_false.jdf -o output_NEW_false -f output_NEW_false)

set_tests_properties(dsl/ptg/ptgpp/output_NEW dsl/ptg/ptgpp/output_NEW_true dsl/ptg/ptgpp/output_NEW_false
  PROPERTIES
  DEPENDS "${PARSEC_PTGPP_EXECUTABLE}"
  PASS_REGULAR_EXPRESSION "Automatic data allocation with NEW only supported in IN dependencies."
  )

#
# Test that NEW on a flow that also reads is reported, and that it stops the
# compiler: the message is checked by the first test, the exit code by the second.
#
parsec_addtest_cmd(dsl/ptg/ptgpp/rw_new
  COMMAND ${PARSEC_PTGPP_EXECUTABLE} ${PARSEC_PTGPP_FLAGS} -E -i ${CMAKE_CURRENT_SOURCE_DIR}/dsl/ptg/ptgpp/rw_new.jdf -o rw_new -f rw_new)
set_tests_properties(dsl/ptg/ptgpp/rw_new
  PROPERTIES
  DEPENDS "${PARSEC_PTGPP_EXECUTABLE}"
  PASS_REGULAR_EXPRESSION "Incorrect dependency \\(CTL or READ\\) in a WRITE-only flow")

parsec_addtest_cmd(dsl/ptg/ptgpp/rw_new:exit
  COMMAND ${PARSEC_PTGPP_EXECUTABLE} ${PARSEC_PTGPP_FLAGS} -E -i ${CMAKE_CURRENT_SOURCE_DIR}/dsl/ptg/ptgpp/rw_new.jdf -o rw_new_exit -f rw_new_exit)
set_tests_properties(dsl/ptg/ptgpp/rw_new:exit
  PROPERTIES
  DEPENDS "${PARSEC_PTGPP_EXECUTABLE}"
  WILL_FAIL TRUE)

#
# Test that the shape of a dependency is a block of C code, and cannot be
# used together with the keywords it replaces
#
parsec_addtest_cmd(dsl/ptg/ptgpp/shape_type
  COMMAND ${PARSEC_PTGPP_EXECUTABLE} ${PARSEC_PTGPP_FLAGS} -E -i ${CMAKE_CURRENT_SOURCE_DIR}/dsl/ptg/ptgpp/shape_type.jdf -o shape_type -f shape_type)
set_tests_properties(dsl/ptg/ptgpp/shape_type
  PROPERTIES
  DEPENDS "${PARSEC_PTGPP_EXECUTABLE}"
  PASS_REGULAR_EXPRESSION "type cannot be used together with a shape")

parsec_addtest_cmd(dsl/ptg/ptgpp/shape_not_code
  COMMAND ${PARSEC_PTGPP_EXECUTABLE} ${PARSEC_PTGPP_FLAGS} -E -i ${CMAKE_CURRENT_SOURCE_DIR}/dsl/ptg/ptgpp/shape_not_code.jdf -o shape_not_code -f shape_not_code)
set_tests_properties(dsl/ptg/ptgpp/shape_not_code
  PROPERTIES
  DEPENDS "${PARSEC_PTGPP_EXECUTABLE}"
  PASS_REGULAR_EXPRESSION "shape of a dependency must be a block of C code")

#
# Test that [type = AUTO], replaced by a shape, is rejected
#
parsec_addtest_cmd(dsl/ptg/ptgpp/auto_removed
  COMMAND ${PARSEC_PTGPP_EXECUTABLE} ${PARSEC_PTGPP_FLAGS} -E -i ${CMAKE_CURRENT_SOURCE_DIR}/dsl/ptg/ptgpp/auto_removed.jdf -o auto_removed -f auto_removed)
set_tests_properties(dsl/ptg/ptgpp/auto_removed
  PROPERTIES
  DEPENDS "${PARSEC_PTGPP_EXECUTABLE}"
  PASS_REGULAR_EXPRESSION "no longer supported")

#
# Test that a NULL cannot be forwarded
#
parsec_addtest_cmd(dsl/ptg/ptgpp/forward_RW_NULL   ${SHM_TEST_CMD_LIST}       dsl/ptg/ptgpp/jdf_forward_RW_NULL)
parsec_addtest_cmd(dsl/ptg/ptgpp/forward_READ_NULL ${SHM_TEST_CMD_LIST}       dsl/ptg/ptgpp/jdf_forward_READ_NULL)
set_tests_properties(
  dsl/ptg/ptgpp/forward_RW_NULL
  dsl/ptg/ptgpp/forward_READ_NULL
  PROPERTIES
  PASS_REGULAR_EXPRESSION "A NULL is forwarded"
)

parsec_addtest_cmd(dsl/ptg/ptgpp/write_check ${SHM_TEST_CMD_LIST} dsl/ptg/ptgpp/write_check)
parsec_addtest_cmd(dsl/ptg/ptgpp/new_copy ${SHM_TEST_CMD_LIST} dsl/ptg/ptgpp/new_copy)
# The regular expression makes ctest ignore the exit code of parsec_fatal()
parsec_addtest_cmd(dsl/ptg/ptgpp/new_zero_size ${SHM_TEST_CMD_LIST} dsl/ptg/ptgpp/new_zero_size)
set_tests_properties(dsl/ptg/ptgpp/new_zero_size PROPERTIES
                     PASS_REGULAR_EXPRESSION "Flow N of task class CREATOR is a NEW of no byte")

if( MPI_C_FOUND )
  parsec_addtest_cmd(dsl/ptg/ptgpp/forward_RW_NULL:mp   ${MPI_TEST_CMD_LIST} 2 dsl/ptg/ptgpp/jdf_forward_RW_NULL)
  parsec_addtest_cmd(dsl/ptg/ptgpp/forward_READ_NULL:mp ${MPI_TEST_CMD_LIST} 2 dsl/ptg/ptgpp/jdf_forward_READ_NULL)
  set_tests_properties(
    dsl/ptg/ptgpp/forward_RW_NULL:mp
    dsl/ptg/ptgpp/forward_READ_NULL:mp
    PROPERTIES
    PASS_REGULAR_EXPRESSION "A NULL is forwarded"
  )
  parsec_addtest_cmd(dsl/ptg/ptgpp/write_check:mp ${MPI_TEST_CMD_LIST} 4 dsl/ptg/ptgpp/write_check)
  parsec_addtest_cmd(dsl/ptg/ptgpp/new_copy:mp ${MPI_TEST_CMD_LIST} 4 dsl/ptg/ptgpp/new_copy)
endif( MPI_C_FOUND )

#
# Test to validate the number of input and output dependencies.
# Should fail is PaRSEC is compiled without support for more than 20
# output dependencies.
#
parsec_addtest_cmd(dsl/ptg/ptgpp/must_fail_too_many_in_deps
  COMMAND ${CMAKE_COMMAND} --build . --target must_fail_too_many_in_deps ${SHM_TEST_CMD_LIST} dsl/ptg/ptgpp/too_many_in_deps
          WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})
set_tests_properties(dsl/ptg/ptgpp/must_fail_too_many_in_deps PROPERTIES WILL_FAIL TRUE)

parsec_addtest_cmd(dsl/ptg/ptgpp/must_fail_too_many_out_deps
          COMMAND ${CMAKE_COMMAND} --build . --target must_fail_too_many_out_deps ${SHM_TEST_CMD_LIST} dsl/ptg/ptgpp/too_many_out_deps
          WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})
set_tests_properties(dsl/ptg/ptgpp/must_fail_too_many_out_deps PROPERTIES WILL_FAIL TRUE)

parsec_addtest_cmd(dsl/ptg/ptgpp/must_fail_too_many_read_flows
          COMMAND ${CMAKE_COMMAND} --build . --target must_fail_too_many_read_flows ${SHM_TEST_CMD_LIST} dsl/ptg/ptgpp/too_many_read_flows
          WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})
        set_tests_properties(dsl/ptg/ptgpp/must_fail_too_many_read_flows PROPERTIES WILL_FAIL TRUE)

parsec_addtest_cmd(dsl/ptg/ptgpp/must_fail_too_many_write_flows
                    COMMAND ${CMAKE_COMMAND} --build . --target must_fail_too_many_write_flows ${SHM_TEST_CMD_LIST} dsl/ptg/ptgpp/too_many_write_flows
                    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})
set_tests_properties(dsl/ptg/ptgpp/must_fail_too_many_write_flows PROPERTIES WILL_FAIL TRUE)

parsec_addtest_cmd(dsl/ptg/ptgpp/must_fail_too_many_local_vars
                    COMMAND ${CMAKE_COMMAND} --build . --target must_fail_too_many_local_vars ${SHM_TEST_CMD_LIST} dsl/ptg/ptgpp/too_many_local_vars
                    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})
set_tests_properties(dsl/ptg/ptgpp/must_fail_too_many_local_vars PROPERTIES WILL_FAIL TRUE)

#
# Test that a task class that implements an interface wrongly is rejected,
# with a message that says what to fix
#
foreach(_iface_test
    "iface_missing_value|does not define its value len"
    "iface_flow_access|Flow A of swap is RW, but READ in SWAP"
    "iface_flow_name|has no flow A"
    "iface_bind_count|swap implements SWAP.m, n. with 1 locals instead of 2"
    "iface_bind_local|swap implements SWAP: it has no local x to bind to parameter n"
    "iface_bind_names|swap implements SWAP but has no local m: bind the parameters of SWAP"
    "iface_value_param|swap defines @m, a parameter of SWAP: bind it in implements"
    "iface_redeclared|Interface SWAP is declared again, differently")
  string(REPLACE "|" ";" _iface_test "${_iface_test}")
  list(GET _iface_test 0 _name)
  list(GET _iface_test 1 _message)
  parsec_addtest_cmd(dsl/ptg/ptgpp/${_name}
    COMMAND ${PARSEC_PTGPP_EXECUTABLE} ${PARSEC_PTGPP_FLAGS} -E -i ${CMAKE_CURRENT_SOURCE_DIR}/dsl/ptg/ptgpp/${_name}.jdf -o ${_name} -f ${_name})
  set_tests_properties(dsl/ptg/ptgpp/${_name}
    PROPERTIES
    DEPENDS "${PARSEC_PTGPP_EXECUTABLE}"
    PASS_REGULAR_EXPRESSION "${_message}")
endforeach()
parsec_addtest_cmd(dsl/ptg/ptgpp/iface_missing_value:exit
  COMMAND ${PARSEC_PTGPP_EXECUTABLE} ${PARSEC_PTGPP_FLAGS} -E -i ${CMAKE_CURRENT_SOURCE_DIR}/dsl/ptg/ptgpp/iface_missing_value.jdf -o iface_missing_value_exit -f iface_missing_value_exit)
set_tests_properties(dsl/ptg/ptgpp/iface_missing_value:exit
  PROPERTIES
  DEPENDS "${PARSEC_PTGPP_EXECUTABLE}"
  WILL_FAIL TRUE)
