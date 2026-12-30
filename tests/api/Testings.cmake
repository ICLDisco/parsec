parsec_addtest_cmd(api/trim_chores ${SHM_TEST_CMD_LIST} api/trim_chores)
parsec_addtest_cmd(api/init_fini ${SHM_TEST_CMD_LIST} api/init_fini)
# The configuration, like the number of cores given to parsec_init(), wins over the MCA parameter
parsec_addtest_cmd(api/kv_config:config ${SHM_TEST_CMD_LIST} api/kv_config config -- --mca runtime_num_cores 2)
parsec_addtest_cmd(api/kv_config:fallback ${SHM_TEST_CMD_LIST} api/kv_config fallback -- --mca runtime_num_cores 2)
parsec_addtest_cmd(api/kv_config:nullcfg ${SHM_TEST_CMD_LIST} api/kv_config nullcfg -- --mca runtime_num_cores 2)
parsec_addtest_cmd(api/kv_config:badvalue ${SHM_TEST_CMD_LIST} api/kv_config badvalue -- --mca runtime_num_cores 2)
parsec_addtest_cmd(api/kv_config:legacy ${SHM_TEST_CMD_LIST} api/kv_config legacy -- --mca runtime_num_cores 3)
parsec_addtest_cmd(api/kv_config:symbol ${SHM_TEST_CMD_LIST} api/kv_config symbol -- --mca runtime_num_cores 3)
# A key that is not a registered MCA parameter, or a value that does not fit, is reported; the others are not.
# A test that looks for a warning ignores the exit code, so the failed checks are looked for too.
set(KV_CONFIG_NO_WARNING "not a registered MCA parameter|is not valid for this MCA parameter|check failed")
parsec_addtest_cmd(api/kv_config:nowarn ${SHM_TEST_CMD_LIST} api/kv_config nowarn -- --mca runtime_num_cores 2)
parsec_addtest_cmd(api/kv_config:warnkey ${SHM_TEST_CMD_LIST} api/kv_config warnkey -- --mca runtime_num_cores 2)
parsec_addtest_cmd(api/kv_config:warnvalue ${SHM_TEST_CMD_LIST} api/kv_config warnvalue -- --mca runtime_num_cores 2)
set_tests_properties(api/kv_config:nowarn PROPERTIES FAIL_REGULAR_EXPRESSION "${KV_CONFIG_NO_WARNING}")
set_tests_properties(api/kv_config:warnkey PROPERTIES
  PASS_REGULAR_EXPRESSION "key `no_such_parameter` of the configuration of the context is not a registered MCA parameter"
  FAIL_REGULAR_EXPRESSION "check failed|`runtime_num_cores` of the configuration")
set_tests_properties(api/kv_config:warnvalue PROPERTIES
  PASS_REGULAR_EXPRESSION "value `many` of the key `runtime_warn_slow_binding` of the configuration of the context is not valid for this MCA parameter"
  FAIL_REGULAR_EXPRESSION "check failed|not a registered MCA parameter")
# The overlay of a configuration: what a lookup returns, and what is reported
parsec_addtest_cmd(api/mca_overlay ${SHM_TEST_CMD_LIST} api/mca_overlay)
parsec_addtest_cmd(api/mca_overlay:nowarn ${SHM_TEST_CMD_LIST} api/mca_overlay nowarn)
parsec_addtest_cmd(api/mca_overlay:warnkey ${SHM_TEST_CMD_LIST} api/mca_overlay warnkey)
parsec_addtest_cmd(api/mca_overlay:warnvalue ${SHM_TEST_CMD_LIST} api/mca_overlay warnvalue)
set_tests_properties(api/mca_overlay:nowarn PROPERTIES FAIL_REGULAR_EXPRESSION "${KV_CONFIG_NO_WARNING}")
set_tests_properties(api/mca_overlay:warnkey PROPERTIES
  PASS_REGULAR_EXPRESSION "key `no_such_parameter` of the configuration of the test is not a registered MCA parameter"
  FAIL_REGULAR_EXPRESSION "check failed")
set_tests_properties(api/mca_overlay:warnvalue PROPERTIES
  PASS_REGULAR_EXPRESSION "value `wide` of the key `test_overlay_int` of the configuration of the test is not valid for this MCA parameter"
  FAIL_REGULAR_EXPRESSION "check failed|not a registered MCA parameter")
parsec_addtest_cmd(api/taskpool_config ${SHM_TEST_CMD_LIST} api/taskpool_config)
# The key of the context selects the scheduler over the MCA parameter, which selects it without the key
parsec_addtest_cmd(api/taskpool_config:context ${SHM_TEST_CMD_LIST} api/taskpool_config context -- --mca mca_sched lfq)
parsec_addtest_cmd(api/taskpool_config:scheduler ${SHM_TEST_CMD_LIST} api/taskpool_config scheduler -- --mca mca_sched lfq)
parsec_addtest_cmd(api/taskpool_config:nowarn ${SHM_TEST_CMD_LIST} api/taskpool_config nowarn)
parsec_addtest_cmd(api/taskpool_config:warnkey ${SHM_TEST_CMD_LIST} api/taskpool_config warnkey)
parsec_addtest_cmd(api/taskpool_config:warnvalue ${SHM_TEST_CMD_LIST} api/taskpool_config warnvalue)
set_tests_properties(api/taskpool_config:nowarn PROPERTIES FAIL_REGULAR_EXPRESSION "${KV_CONFIG_NO_WARNING}")
set_tests_properties(api/taskpool_config:warnkey PROPERTIES
  PASS_REGULAR_EXPRESSION "key `no_such_parameter` of the configuration of taskpool [^ ]+ is not a registered MCA parameter"
  FAIL_REGULAR_EXPRESSION "check failed")
set_tests_properties(api/taskpool_config:warnvalue PROPERTIES
  PASS_REGULAR_EXPRESSION "value `wide` of the key `dtd_window_size` of the configuration of taskpool [^ ]+ is not valid for this MCA parameter"
  FAIL_REGULAR_EXPRESSION "check failed|not a registered MCA parameter")
parsec_addtest_cmd(api/touch  ${SHM_TEST_CMD_LIST} api/touch_ex -v=5)
parsec_addtest_cmd(api/touch:inline  ${SHM_TEST_CMD_LIST} api/touch_ex_inline -v=5)

# Fortran Testings
if(MPI_Fortran_FOUND AND CMAKE_Fortran_COMPILER_WORKS AND CMAKE_Fortran_COMPILER_SUPPORTS_F90)
  parsec_addtest_cmd(api/touchf:fortran  ${SHM_TEST_CMD_LIST} api/touch_exf -v=5)
endif()

# The configurations from Fortran, even where the MPI Fortran bindings are not available
if(CMAKE_Fortran_COMPILER_WORKS AND CMAKE_Fortran_COMPILER_SUPPORTS_F90)
  parsec_addtest_cmd(api/kv_config:fortran ${SHM_TEST_CMD_LIST} api/kv_config_f)
endif()

# The devices follow the keys of the configuration of the context, over the MCA parameters
if( PARSEC_HAVE_CUDA )
  parsec_addtest_cmd(api/device_config:off ${SHM_TEST_CMD_LIST} api/device_config off -- --mca device_cuda_enabled 1)
  parsec_addtest_cmd(api/device_config:one ${SHM_TEST_CMD_LIST} api/device_config one -- --mca device_cuda_enabled 0 --mca device_cuda_mask 2)
endif( PARSEC_HAVE_CUDA )

parsec_addtest_cmd(api/compose ${SHM_TEST_CMD_LIST} api/compose)
parsec_addtest_cmd(api/arena_datatype ${SHM_TEST_CMD_LIST} api/arena_datatype)
parsec_addtest_cmd(api/data_mark_modified ${SHM_TEST_CMD_LIST} api/data_mark_modified)
parsec_addtest_cmd(api/datatype_references ${SHM_TEST_CMD_LIST} api/datatype_references)
parsec_addtest_cmd(api/comm_reshape ${SHM_TEST_CMD_LIST} api/comm_reshape)

if( MPI_C_FOUND )
  parsec_addtest_cmd(api/init_fini:mp ${MPI_TEST_CMD_LIST} 4 api/init_fini)
  parsec_addtest_cmd(api/compose:mp ${MPI_TEST_CMD_LIST} 4 api/compose)
  parsec_addtest_cmd(api/operator:mp ${MPI_TEST_CMD_LIST} 4 api/operator)
  # The context runs on the communicator of its configuration, which is not MPI_COMM_WORLD
  parsec_addtest_cmd(api/comm_ctx:group ${MPI_TEST_CMD_LIST} 4 api/comm_ctx group)
  parsec_addtest_cmd(api/comm_ctx:self ${MPI_TEST_CMD_LIST} 4 api/comm_ctx self)
  parsec_addtest_cmd(api/comm_ctx:string ${MPI_TEST_CMD_LIST} 4 api/comm_ctx string)
  if(CMAKE_Fortran_COMPILER_WORKS AND CMAKE_Fortran_COMPILER_SUPPORTS_F90)
    parsec_addtest_cmd(api/comm_ctx:fortran ${MPI_TEST_CMD_LIST} 4 api/comm_ctx fortran)
  endif()
  parsec_addtest_cmd(api/comm_ctx:bad ${MPI_TEST_CMD_LIST} 4 api/comm_ctx bad)
  set_tests_properties(api/comm_ctx:bad PROPERTIES
    PASS_REGULAR_EXPRESSION "value `not a communicator` of the key `runtime_comm_ctx` of the configuration of the context is not valid for this MCA parameter"
    FAIL_REGULAR_EXPRESSION "check failed")
endif( MPI_C_FOUND )

parsec_addtest_cmd(api/taskpool_free_unenqueued ${SHM_TEST_CMD_LIST} api/taskpool_free_unenqueued)

parsec_addtest_cmd(api/taskpool_wait ${SHM_TEST_CMD_LIST} api/taskpool_wait/taskpool_wait)
if( MPI_C_FOUND )
  parsec_addtest_cmd(api/taskpool_wait:mp ${MPI_TEST_CMD_LIST} 8 api/taskpool_wait/taskpool_wait)
endif()

# A taskpool waited (or polled) before any parsec_context_wait. The single
# process flavors are the ones that matter: the main thread then drives the
# communication engine itself. The :start flavors start the context before
# adding the taskpools, and run several of them in one epoch.
parsec_addtest_cmd(api/taskpool_wait_first ${SHM_TEST_CMD_LIST} api/taskpool_wait/taskpool_wait_first)
parsec_addtest_cmd(api/taskpool_wait_first:test ${SHM_TEST_CMD_LIST} api/taskpool_wait/taskpool_wait_first -t)
parsec_addtest_cmd(api/taskpool_wait_first:start ${SHM_TEST_CMD_LIST} api/taskpool_wait/taskpool_wait_first -s)
parsec_addtest_cmd(api/taskpool_wait_first:start:test ${SHM_TEST_CMD_LIST} api/taskpool_wait/taskpool_wait_first -s -t)
if( MPI_C_FOUND )
  parsec_addtest_cmd(api/taskpool_wait_first:mp ${MPI_TEST_CMD_LIST} 4 api/taskpool_wait/taskpool_wait_first)
  parsec_addtest_cmd(api/taskpool_wait_first:test:mp ${MPI_TEST_CMD_LIST} 4 api/taskpool_wait/taskpool_wait_first -t)
  parsec_addtest_cmd(api/taskpool_wait_first:start:mp ${MPI_TEST_CMD_LIST} 4 api/taskpool_wait/taskpool_wait_first -s)
  parsec_addtest_cmd(api/taskpool_wait_first:start:test:mp ${MPI_TEST_CMD_LIST} 4 api/taskpool_wait/taskpool_wait_first -s -t)
endif()
