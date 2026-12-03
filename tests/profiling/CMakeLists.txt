#
# Copyright (c) 2026      NVIDIA Corporation.  All rights reserved.
#

include(ParsecCompilePTG)

if(TARGET parsec-ptgpp)
  parsec_addtest_executable(C async)
  target_link_libraries(async PRIVATE tests_runtime_common)
  target_ptg_sources(async PRIVATE "async.jdf")
endif(TARGET parsec-ptgpp)

if(PARSEC_PROF_TRACE)
  parsec_addtest_executable(C multi_format SOURCES multi_format.c)
  target_link_libraries(multi_format PRIVATE tests_runtime_common Threads::Threads)
  if(PARSEC_HAVE_OTF2)
    parsec_addtest_executable(C check_multi_format
                              SOURCES check_multi_format.c ${PROJECT_SOURCE_DIR}/tools/profiling/dbpreader.c)
    target_include_directories(check_multi_format PRIVATE ${PROJECT_SOURCE_DIR}/tools/profiling)
    target_link_libraries(check_multi_format PRIVATE OTF2::OTF2)
  endif(PARSEC_HAVE_OTF2)
endif(PARSEC_PROF_TRACE)

if(MPI_Fortran_FOUND AND CMAKE_Fortran_COMPILER_WORKS)
  if(CMAKE_Fortran_COMPILER_SUPPORTS_F90)
    parsec_addtest_executable(Fortran generate_f SOURCES generate_f.F90)
  endif(CMAKE_Fortran_COMPILER_SUPPORTS_F90)
endif(MPI_Fortran_FOUND AND CMAKE_Fortran_COMPILER_WORKS)
