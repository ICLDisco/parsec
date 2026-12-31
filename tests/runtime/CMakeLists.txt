#
# Copyright (c) 2026      NVIDIA Corporation.  All rights reserved.
#

add_subdirectory(data_overhead)
add_subdirectory(scheduling)
add_Subdirectory(cuda)
add_subdirectory(nb_tasks)

if( MPI_C_FOUND )
  parsec_addtest_executable(C multichain)
  target_ptg_sources(multichain PRIVATE "multichain.jdf")
endif( MPI_C_FOUND )

parsec_addtest_executable(C dtt_bug_replicator SOURCES dtt_bug_replicator_ex.c)
target_link_libraries(dtt_bug_replicator PRIVATE tests_runtime_common)
target_ptg_sources(dtt_bug_replicator PRIVATE "dtt_bug_replicator.jdf")
parsec_addtest_executable(C arena_classes SOURCES arena_classes.c)
target_link_libraries(arena_classes PRIVATE tests_runtime_common)
parsec_addtest_executable(C data_copy_release_race SOURCES data_copy_release_race.c)
target_link_libraries(data_copy_release_race PRIVATE tests_runtime_common)
