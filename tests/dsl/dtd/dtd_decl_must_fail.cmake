# Copyright (c) 2026 NVIDIA Corporation.  All rights reserved.
#
# Builds one target and checks that it does not compile, and that the compiler
# complained about what the test expects. A build that fails for any other
# reason (a missing header, a typo in the test) is a failure of the test.
#
# Variables: BUILD_DIR, TARGET, EXPECTED (a regular expression)

execute_process(COMMAND ${CMAKE_COMMAND} --build ${BUILD_DIR} --target ${TARGET}
                RESULT_VARIABLE build_result
                OUTPUT_VARIABLE build_output
                ERROR_VARIABLE  build_output)

if(build_result EQUAL 0)
  message(FATAL_ERROR "${TARGET} compiled, but the declaration must be rejected")
endif()
if(NOT build_output MATCHES "${EXPECTED}")
  message(FATAL_ERROR "${TARGET} failed to compile, but not with a message matching "
                      "'${EXPECTED}':\n${build_output}")
endif()
message(STATUS "${TARGET} was rejected as expected")
