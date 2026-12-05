parsec_addtest_cmd(api/trim_chores ${SHM_TEST_CMD_LIST} api/trim_chores)
parsec_addtest_cmd(api/init_fini ${SHM_TEST_CMD_LIST} api/init_fini)
# The configuration, like the number of cores given to parsec_init(), wins over the MCA parameter
parsec_addtest_cmd(api/kv_config:config ${SHM_TEST_CMD_LIST} api/kv_config config -- --mca runtime_num_cores 2)
parsec_addtest_cmd(api/kv_config:fallback ${SHM_TEST_CMD_LIST} api/kv_config fallback -- --mca runtime_num_cores 2)
parsec_addtest_cmd(api/kv_config:nullcfg ${SHM_TEST_CMD_LIST} api/kv_config nullcfg -- --mca runtime_num_cores 2)
parsec_addtest_cmd(api/kv_config:badvalue ${SHM_TEST_CMD_LIST} api/kv_config badvalue -- --mca runtime_num_cores 2)
parsec_addtest_cmd(api/kv_config:legacy ${SHM_TEST_CMD_LIST} api/kv_config legacy -- --mca runtime_num_cores 3)
parsec_addtest_cmd(api/kv_config:symbol ${SHM_TEST_CMD_LIST} api/kv_config symbol -- --mca runtime_num_cores 3)
parsec_addtest_cmd(api/touch  ${SHM_TEST_CMD_LIST} api/touch_ex -v=5)
parsec_addtest_cmd(api/touch:inline  ${SHM_TEST_CMD_LIST} api/touch_ex_inline -v=5)

# Fortran Testings
if(MPI_Fortran_FOUND AND CMAKE_Fortran_COMPILER_WORKS AND CMAKE_Fortran_COMPILER_SUPPORTS_F90)
  parsec_addtest_cmd(api/touchf:fortran  ${SHM_TEST_CMD_LIST} api/touch_exf -v=5)
endif()

parsec_addtest_cmd(api/compose ${SHM_TEST_CMD_LIST} api/compose)
parsec_addtest_cmd(api/arena_datatype ${SHM_TEST_CMD_LIST} api/arena_datatype)

if( MPI_C_FOUND )
  parsec_addtest_cmd(api/init_fini:mp ${MPI_TEST_CMD_LIST} 4 api/init_fini)
  parsec_addtest_cmd(api/compose:mp ${MPI_TEST_CMD_LIST} 4 api/compose)
  parsec_addtest_cmd(api/operator:mp ${MPI_TEST_CMD_LIST} 4 api/operator)
endif( MPI_C_FOUND )

parsec_addtest_cmd(api/taskpool_free_unenqueued ${SHM_TEST_CMD_LIST} api/taskpool_free_unenqueued)

parsec_addtest_cmd(api/taskpool_wait ${SHM_TEST_CMD_LIST} api/taskpool_wait/taskpool_wait)
if( MPI_C_FOUND )
  parsec_addtest_cmd(api/taskpool_wait:mp ${MPI_TEST_CMD_LIST} 8 api/taskpool_wait/taskpool_wait)
endif()
