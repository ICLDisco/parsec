#
# Copyright (c) 2026      NVIDIA Corporation.  All rights reserved.
#

if(TARGET parsec-ptgpp)
  parsec_addtest_executable(C touch_ex SOURCES touch_ex.c)
  target_link_libraries(touch_ex PRIVATE tests_runtime_common)
  target_ptg_sources(touch_ex PRIVATE "touch.jdf")

  parsec_addtest_executable(C taskpool_config SOURCES taskpool_config.c)
  target_link_libraries(taskpool_config PRIVATE tests_runtime_common)
  target_ptg_sources(taskpool_config PRIVATE "touch.jdf")

  parsec_addtest_executable(C touch_ex_inline SOURCES touch_ex.c)
  target_link_libraries(touch_ex_inline PRIVATE tests_runtime_common)
  target_ptg_sources(touch_ex_inline PRIVATE "touch.jdf")
  target_compile_definitions(touch_ex_inline PRIVATE BUILDING_PARSEC)
  target_compile_options(touch_ex_inline PRIVATE ${PARSEC_ATOMIC_SUPPORT_OPTIONS})

  if(MPI_Fortran_FOUND AND CMAKE_Fortran_COMPILER_WORKS)
    if(CMAKE_Fortran_COMPILER_SUPPORTS_F90)
      parsec_addtest_executable(Fortran touch_exf SOURCES touch_exf.F90)
      target_link_libraries(touch_exf PRIVATE $<$<BOOL:${MPI_Fortran_FOUND}>:MPI::MPI_Fortran>)
      target_ptg_sources(touch_exf PRIVATE "touch.jdf")
      # In some corner cases (using clang to compile the C parsec library
      # but gfortran to compile touch_exf.F90), for a reason we did not
      # understand, touch.c.o needs to be compiled with the option -fPIE
      # when linking with touch_exf. As this does not seem to impact negatively
      # in other cases, we decided to set this property here)
      set_target_properties(touch_exf PROPERTIES POSITION_INDEPENDENT_CODE TRUE)
    endif(CMAKE_Fortran_COMPILER_SUPPORTS_F90)
  endif(MPI_Fortran_FOUND AND CMAKE_Fortran_COMPILER_WORKS)
  if(CMAKE_Fortran_COMPILER_WORKS AND CMAKE_Fortran_COMPILER_SUPPORTS_F90)
    parsec_addtest_executable(Fortran kv_config_f SOURCES kv_config_f.F90)
    target_ptg_sources(kv_config_f PRIVATE "touch.jdf")
    set_target_properties(kv_config_f PROPERTIES POSITION_INDEPENDENT_CODE TRUE)
  endif(CMAKE_Fortran_COMPILER_WORKS AND CMAKE_Fortran_COMPILER_SUPPORTS_F90)
  add_subdirectory(taskpool_wait)

  parsec_addtest_executable(C taskpool_free_unenqueued SOURCES taskpool_free_unenqueued.c)
  target_link_libraries(taskpool_free_unenqueued PRIVATE tests_runtime_common)
endif(TARGET parsec-ptgpp)

parsec_addtest_executable(C trim_chores SOURCES trim_chores.c)
parsec_addtest_executable(C init_fini SOURCES init_fini.c)
parsec_addtest_executable(C kv_config SOURCES kv_config.c)
parsec_addtest_executable(C mca_overlay SOURCES mca_overlay.c)
if( PARSEC_HAVE_CUDA )
  parsec_addtest_executable(C device_config SOURCES device_config.c)
endif( PARSEC_HAVE_CUDA )
if( PARSEC_HAVE_MPI )
  parsec_addtest_executable(C comm_ctx SOURCES comm_ctx.c)
  if(CMAKE_Fortran_COMPILER_WORKS AND CMAKE_Fortran_COMPILER_SUPPORTS_F90)
    target_compile_definitions(comm_ctx PRIVATE COMM_CTX_FORTRAN)
  endif(CMAKE_Fortran_COMPILER_WORKS AND CMAKE_Fortran_COMPILER_SUPPORTS_F90)
endif( PARSEC_HAVE_MPI )
parsec_addtest_executable(C operator SOURCES operator.c)
parsec_addtest_executable(C compose SOURCES compose.c)
parsec_addtest_executable(C arena_datatype SOURCES arena_datatype.c)
parsec_addtest_executable(C data_mark_modified SOURCES data_mark_modified.c)
target_link_libraries(data_mark_modified PRIVATE tests_runtime_common)
parsec_addtest_executable(C datatype_references SOURCES datatype_references.c)
target_link_libraries(datatype_references PRIVATE tests_runtime_common)
parsec_addtest_executable(C comm_reshape SOURCES comm_reshape.c)
target_link_libraries(comm_reshape PRIVATE tests_runtime_common)
# comm_reshape hands the engine an execution stream and a data copy of its own
target_compile_definitions(comm_reshape PRIVATE BUILDING_PARSEC)
# arena_datatype reads parsec_arena_t fields: outside the library the LIFO
# embedded in the arena only has its real layout with BUILDING_PARSEC.
target_compile_definitions(arena_datatype PRIVATE BUILDING_PARSEC)
target_compile_options(arena_datatype PRIVATE ${PARSEC_ATOMIC_SUPPORT_OPTIONS})
target_link_libraries(init_fini PRIVATE tests_runtime_common)
target_link_libraries(operator PRIVATE tests_runtime_common)
target_link_libraries(compose PRIVATE tests_runtime_common)
