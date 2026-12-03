# Runs EXE with the space separated ARGS and fails unless it succeeds and its
# output matches PATTERN exactly COUNT times.
#
#  cmake -DEXE=<program> -DARGS="<arguments>" -DPATTERN=<regex> -DCOUNT=<n> -P check_output.cmake

separate_arguments(args UNIX_COMMAND "${ARGS}")
execute_process(COMMAND ${EXE} ${args}
                RESULT_VARIABLE rc
                OUTPUT_VARIABLE out
                ERROR_VARIABLE out)
message("${out}")
if(NOT rc EQUAL 0)
  message(FATAL_ERROR "${EXE} failed: ${rc}")
endif()
string(REGEX MATCHALL "${PATTERN}" matches "${out}")
list(LENGTH matches nb)
if(NOT nb EQUAL COUNT)
  message(FATAL_ERROR "'${PATTERN}' found ${nb} times in the output, expected ${COUNT}")
endif()
