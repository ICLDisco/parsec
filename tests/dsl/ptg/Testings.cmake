include(${CMAKE_CURRENT_LIST_DIR}/ptgpp/Testings.cmake)
include(${CMAKE_CURRENT_LIST_DIR}/user-defined-functions/Testings.cmake)
include(${CMAKE_CURRENT_LIST_DIR}/branching/Testings.cmake)
include(${CMAKE_CURRENT_LIST_DIR}/multisize_bcast/Testings.cmake)
include(${CMAKE_CURRENT_LIST_DIR}/partial_bcast/Testings.cmake)

parsec_addtest_cmd(dsl/ptg/startup1 ${SHM_TEST_CMD_LIST} dsl/ptg/startup -i=10 -j=10 -k=10 -v=5)
parsec_addtest_cmd(dsl/ptg/startup2 ${SHM_TEST_CMD_LIST} dsl/ptg/startup -i=10 -j=20 -k=30 -v=5)
parsec_addtest_cmd(dsl/ptg/startup3 ${SHM_TEST_CMD_LIST} dsl/ptg/startup -i=30 -j=30 -k=30 -v=5)
parsec_addtest_cmd(dsl/ptg/strange ${SHM_TEST_CMD_LIST} dsl/ptg/strange)
parsec_addtest_cmd(dsl/ptg/dynamic_termdet ${SHM_TEST_CMD_LIST} dsl/ptg/dynamic_termdet)
if( MPI_C_FOUND )
  parsec_addtest_cmd(dsl/ptg/dynamic_termdet:mp ${MPI_TEST_CMD_LIST} 4 dsl/ptg/dynamic_termdet)
  # displ_remote on the eager path (512 B), on rendezvous forced by a zero
  # short limit, and on rendezvous for a payload over the short limit (32 KB)
  parsec_addtest_cmd(dsl/ptg/displ_remote:mp ${MPI_TEST_CMD_LIST} 2 dsl/ptg/displ_remote -n=64)
  parsec_addtest_cmd(dsl/ptg/displ_remote:mp:rendezvous ${MPI_TEST_CMD_LIST} 2 dsl/ptg/displ_remote -n=64 -- --mca runtime_comm_short_limit 0)
  parsec_addtest_cmd(dsl/ptg/displ_remote:mp:large ${MPI_TEST_CMD_LIST} 2 dsl/ptg/displ_remote -n=4096)
endif( MPI_C_FOUND )
if(PARSEC_HAVE_DEV_CAPABILITY_BATCH)
  parsec_addtest_cmd(dsl/ptg/batch_cpu ${SHM_TEST_CMD_LIST} dsl/ptg/batch_cpu)
endif(PARSEC_HAVE_DEV_CAPABILITY_BATCH)
# the inline C code of a dependency property sees its parent and the size of
# the incoming data: the receive count is computed from it
parsec_addtest_cmd(dsl/ptg/receive_ctx ${SHM_TEST_CMD_LIST} dsl/ptg/receive_ctx)
if( MPI_C_FOUND )
  parsec_addtest_cmd(dsl/ptg/receive_ctx:mp ${MPI_TEST_CMD_LIST} 2 dsl/ptg/receive_ctx)
  parsec_addtest_cmd(dsl/ptg/receive_ctx:rdv:mp ${MPI_TEST_CMD_LIST} 2 dsl/ptg/receive_ctx -d=4096 -- --mca runtime_comm_short_limit 0)
endif( MPI_C_FOUND )

# the same, with the dependencies described by shapes
parsec_addtest_cmd(dsl/ptg/receive_shape ${SHM_TEST_CMD_LIST} dsl/ptg/receive_shape)
if( MPI_C_FOUND )
  parsec_addtest_cmd(dsl/ptg/receive_shape:mp ${MPI_TEST_CMD_LIST} 2 dsl/ptg/receive_shape)
  parsec_addtest_cmd(dsl/ptg/receive_shape:rdv:mp ${MPI_TEST_CMD_LIST} 2 dsl/ptg/receive_shape -d=4096 -- --mca runtime_comm_short_limit 0)
endif( MPI_C_FOUND )

# AUTO only matters when data crosses processes. The single
# process flavor checks the generated code still runs when everything is local.
if( MPI_C_FOUND )
  parsec_addtest_cmd(dsl/ptg/receive_auto ${SHM_TEST_CMD_LIST} dsl/ptg/receive_auto)
  parsec_addtest_cmd(dsl/ptg/receive_auto:mp ${MPI_TEST_CMD_LIST} 2 dsl/ptg/receive_auto)
  # rendezvous only, no data embedded in the activation message
  parsec_addtest_cmd(dsl/ptg/receive_auto:rdv:mp ${MPI_TEST_CMD_LIST} 2 dsl/ptg/receive_auto -- --mca runtime_comm_short_limit 0)
  # payloads larger than the largest cached class of the AUTO arena (1GiB) would
  # be slow to test; these are larger than the eager limit and than most classes
  parsec_addtest_cmd(dsl/ptg/receive_auto:large:mp ${MPI_TEST_CMD_LIST} 2 dsl/ptg/receive_auto -n=8 -b=3145728)
  if(PARSEC_HAVE_CUDA)
    # SEND, MOD and RECV have CUDA incarnations: produce the data on a GPU,
    # check it once staged in GPU memory, and keep checking the datatypes on
    # the CPU incarnation. -G=1 gives each process its own GPU (none is
    # shared). A NEW data keeps its host copy until the data goes away, so the
    # stage out of D finds it and no mirror is rebuilt: -m is not asked for
    # (see CHECK).
    parsec_addtest_cmd(dsl/ptg/receive_auto:gpu:mp ${MPI_TEST_CMD_LIST} 2 ${CTEST_CUDA_LAUNCHER_OPTIONS} dsl/ptg/receive_auto -g=1 -G=1 -- --mca device_cuda_enabled 1)
    parsec_addtest_cmd(dsl/ptg/receive_auto:cpu:mp ${MPI_TEST_CMD_LIST} 2 dsl/ptg/receive_auto -- --mca device_cuda_enabled 0)
    if(PARSEC_MPI_IS_GPU_AWARE)
      # the tiles prefer the GPU: the data is received straight into GPU memory
      parsec_addtest_cmd(dsl/ptg/receive_auto:gpudirect:mp ${MPI_TEST_CMD_LIST} 2 ${CTEST_CUDA_LAUNCHER_OPTIONS} dsl/ptg/receive_auto -g=1 -G=1 -d=1 -- --mca device_cuda_enabled 1 --mca mpi_gpu_aware 3 --mca runtime_comm_short_limit 0)
    endif(PARSEC_MPI_IS_GPU_AWARE)
  endif(PARSEC_HAVE_CUDA)
  parsec_addtest_cmd(dsl/ptg/receive_auto_mixed ${SHM_TEST_CMD_LIST} dsl/ptg/receive_auto_mixed)
  parsec_addtest_cmd(dsl/ptg/receive_auto_mixed:mp ${MPI_TEST_CMD_LIST} 2 dsl/ptg/receive_auto_mixed)
  parsec_addtest_cmd(dsl/ptg/receive_auto_mixed:rdv:mp ${MPI_TEST_CMD_LIST} 2 dsl/ptg/receive_auto_mixed -- --mca runtime_comm_short_limit 0)
  # a padded receiver must not unpack more than was sent, and must not share
  # its copy with the AUTO receivers of the same datatype
  parsec_addtest_cmd(dsl/ptg/receive_auto_pad ${SHM_TEST_CMD_LIST} dsl/ptg/receive_auto_pad)
  parsec_addtest_cmd(dsl/ptg/receive_auto_pad:mp ${MPI_TEST_CMD_LIST} 2 dsl/ptg/receive_auto_pad)
  parsec_addtest_cmd(dsl/ptg/receive_auto_pad:rdv:mp ${MPI_TEST_CMD_LIST} 2 dsl/ptg/receive_auto_pad -- --mca runtime_comm_short_limit 0)
  # AUTO at a displacement (the buffer holds the displacement, then the data), forwarded from
  # where it landed; a negative displacement is refused naming the dependency
  parsec_addtest_cmd(dsl/ptg/receive_auto_displ ${SHM_TEST_CMD_LIST} dsl/ptg/receive_auto_displ)
  parsec_addtest_cmd(dsl/ptg/receive_auto_displ:mp ${MPI_TEST_CMD_LIST} 2 dsl/ptg/receive_auto_displ)
  parsec_addtest_cmd(dsl/ptg/receive_auto_displ:rdv:mp ${MPI_TEST_CMD_LIST} 2 dsl/ptg/receive_auto_displ -- --mca runtime_comm_short_limit 0)
  parsec_addtest_cmd(dsl/ptg/receive_auto_displ:negative:mp ${MPI_TEST_CMD_LIST} 2 dsl/ptg/receive_auto_displ -m=1)
  set_tests_properties(dsl/ptg/receive_auto_displ:negative:mp PROPERTIES
    PASS_REGULAR_EXPRESSION "task class R, flow A, dependency [0-9]+: the shape receives the data with AUTO.*at a displacement of -8 bytes")
  parsec_addtest_cmd(dsl/ptg/receive_auto_fwd ${SHM_TEST_CMD_LIST} dsl/ptg/receive_auto_fwd)
  parsec_addtest_cmd(dsl/ptg/receive_auto_fwd:mp ${MPI_TEST_CMD_LIST} 2 dsl/ptg/receive_auto_fwd)
  parsec_addtest_cmd(dsl/ptg/receive_auto_fwd:rdv:mp ${MPI_TEST_CMD_LIST} 2 dsl/ptg/receive_auto_fwd -- --mca runtime_comm_short_limit 0)
  if(PARSEC_HAVE_CUDA)
    # R and R1 forward from a GPU copy: staged in from the host, eager and
    # rendezvous, then received straight into GPU memory
    parsec_addtest_cmd(dsl/ptg/receive_auto_fwd:gpu:mp ${MPI_TEST_CMD_LIST} 2 ${CTEST_CUDA_LAUNCHER_OPTIONS} dsl/ptg/receive_auto_fwd -g=1 -G=1 -- --mca device_cuda_enabled 1)
    parsec_addtest_cmd(dsl/ptg/receive_auto_fwd:gpu:rdv:mp ${MPI_TEST_CMD_LIST} 2 ${CTEST_CUDA_LAUNCHER_OPTIONS} dsl/ptg/receive_auto_fwd -g=1 -G=1 -- --mca device_cuda_enabled 1 --mca runtime_comm_short_limit 0)
    if(PARSEC_MPI_IS_GPU_AWARE)
      parsec_addtest_cmd(dsl/ptg/receive_auto_fwd:gpudirect:mp ${MPI_TEST_CMD_LIST} 2 ${CTEST_CUDA_LAUNCHER_OPTIONS} dsl/ptg/receive_auto_fwd -g=1 -G=1 -d=1 -- --mca device_cuda_enabled 1 --mca mpi_gpu_aware 3 --mca runtime_comm_short_limit 0)
    endif(PARSEC_MPI_IS_GPU_AWARE)
  endif(PARSEC_HAVE_CUDA)
  # AUTO bytes on the even processes, AUTO doubles (-m=0) or a padded receive
  # (-m=1) on the odd ones, each topology forwarding to both, eager and
  # rendezvous (16 payloads of up to 4KiB)
  parsec_addtest_cmd(dsl/ptg/receive_auto_bcast:star:mp ${MPI_TEST_CMD_LIST} 3 dsl/ptg/receive_auto_bcast -m=0 -- --mca runtime_comm_coll_bcast 0)
  if( PARSEC_DIST_COLLECTIVES )
    parsec_addtest_cmd(dsl/ptg/receive_auto_bcast:chain:mp ${MPI_TEST_CMD_LIST} 4 dsl/ptg/receive_auto_bcast -m=1 -- --mca runtime_comm_coll_bcast 1)
    parsec_addtest_cmd(dsl/ptg/receive_auto_bcast:chain:rdv:mp ${MPI_TEST_CMD_LIST} 4 dsl/ptg/receive_auto_bcast -m=0 -- --mca runtime_comm_coll_bcast 1 --mca runtime_comm_short_limit 0)
    parsec_addtest_cmd(dsl/ptg/receive_auto_bcast:binomial:mp ${MPI_TEST_CMD_LIST} 4 dsl/ptg/receive_auto_bcast -m=0 -- --mca runtime_comm_coll_bcast 2)
    parsec_addtest_cmd(dsl/ptg/receive_auto_bcast:binomial:rdv:mp ${MPI_TEST_CMD_LIST} 3 dsl/ptg/receive_auto_bcast -m=1 -- --mca runtime_comm_coll_bcast 2 --mca runtime_comm_short_limit 0)
  endif( PARSEC_DIST_COLLECTIVES )
  # A shape that leaves out what the runtime knows from the incoming data: the AUTO arena
  # alone (bytes), a datatype alone (the count that makes the payload, in the DEFAULT arena),
  # nothing (the DEFAULT arena and its datatype), AUTO with a datatype, nothing on a RW flow;
  # on one process, and on two for the receives that come in over the network.
  foreach(mode 0 1 2 4 5)
    parsec_addtest_cmd(dsl/ptg/receive_defaults:${mode} ${SHM_TEST_CMD_LIST} dsl/ptg/receive_defaults -m=${mode})
    parsec_addtest_cmd(dsl/ptg/receive_defaults:${mode}:mp ${MPI_TEST_CMD_LIST} 2 dsl/ptg/receive_defaults -m=${mode})
    parsec_addtest_cmd(dsl/ptg/receive_defaults:${mode}:rdv:mp ${MPI_TEST_CMD_LIST} 2 dsl/ptg/receive_defaults -m=${mode} -- --mca runtime_comm_short_limit 0)
  endforeach()
  # a datatype alone on a payload that is not whole elements of it: abort naming the dependency
  parsec_addtest_cmd(dsl/ptg/receive_defaults:3:mp ${MPI_TEST_CMD_LIST} 2 dsl/ptg/receive_defaults -m=3)
  set_tests_properties(dsl/ptg/receive_defaults:3:mp PROPERTIES
    PASS_REGULAR_EXPRESSION "task class RECV, flow A, dependency [0-9]+: the count of the receive is left to the runtime, but the [0-9]+ bytes that come in are not a whole number")
  # An input from a task that shares its shape with a data collection (the branch of a ternary,
  # or another dependency) receives as one that does not, eager and rendezvous.
  foreach(test receive_tern_shape receive_tern_pair receive_tern_auto)
    parsec_addtest_cmd(dsl/ptg/${test} ${SHM_TEST_CMD_LIST} dsl/ptg/${test})
    parsec_addtest_cmd(dsl/ptg/${test}:mp ${MPI_TEST_CMD_LIST} 2 dsl/ptg/${test})
    parsec_addtest_cmd(dsl/ptg/${test}:rdv:mp ${MPI_TEST_CMD_LIST} 2 dsl/ptg/${test} -- --mca runtime_comm_short_limit 0)
  endforeach()
  # counts that are different expressions of one parameter are different datatypes
  parsec_addtest_cmd(dsl/ptg/receive_count_expr ${SHM_TEST_CMD_LIST} dsl/ptg/receive_count_expr)
  parsec_addtest_cmd(dsl/ptg/receive_count_expr:mp ${MPI_TEST_CMD_LIST} 2 dsl/ptg/receive_count_expr)
  parsec_addtest_cmd(dsl/ptg/receive_count_expr:rdv:mp ${MPI_TEST_CMD_LIST} 2 dsl/ptg/receive_count_expr -- --mca runtime_comm_short_limit 0)
  # the input dependencies are tried in the order they are written in
  parsec_addtest_cmd(dsl/ptg/receive_dep_order ${SHM_TEST_CMD_LIST} dsl/ptg/receive_dep_order)
  # A shape that reaches AUTO where it is not valid, without the compiler seeing it in
  # its text: the generated code aborts naming the dependency (an output dependency, an input
  # from a data collection, a NEW), and the receive of a RW flow, which takes two processes.
  # The first test of the series is the control, the same taskpool and no shape for AUTO.
  parsec_addtest_cmd(dsl/ptg/receive_auto_refused:control ${SHM_TEST_CMD_LIST} dsl/ptg/receive_auto_refused -m=4)
  parsec_addtest_cmd(dsl/ptg/receive_auto_refused:output ${SHM_TEST_CMD_LIST} dsl/ptg/receive_auto_refused -m=0)
  set_tests_properties(dsl/ptg/receive_auto_refused:output PROPERTIES
    PASS_REGULAR_EXPRESSION "dependency [0-9]+ of flow A of task class SRC receives the data with AUTO.*only valid on an input dependency")
  parsec_addtest_cmd(dsl/ptg/receive_auto_refused:desc ${SHM_TEST_CMD_LIST} dsl/ptg/receive_auto_refused -m=1)
  set_tests_properties(dsl/ptg/receive_auto_refused:desc PROPERTIES
    PASS_REGULAR_EXPRESSION "dependency [0-9]+ of flow A of task class SRC receives the data with AUTO.*only valid on a dependency from another task")
  parsec_addtest_cmd(dsl/ptg/receive_auto_refused:new ${SHM_TEST_CMD_LIST} dsl/ptg/receive_auto_refused -m=3)
  set_tests_properties(dsl/ptg/receive_auto_refused:new PROPERTIES
    PASS_REGULAR_EXPRESSION "dependency [0-9]+ of flow B of task class NEWT receives the data with AUTO.*only valid on a dependency from another task")
  parsec_addtest_cmd(dsl/ptg/receive_auto_refused:control:mp ${MPI_TEST_CMD_LIST} 2 dsl/ptg/receive_auto_refused -m=4)
  parsec_addtest_cmd(dsl/ptg/receive_auto_refused:rw:mp ${MPI_TEST_CMD_LIST} 2 dsl/ptg/receive_auto_refused -m=2)
  set_tests_properties(dsl/ptg/receive_auto_refused:rw:mp PROPERTIES
    PASS_REGULAR_EXPRESSION "dependency [0-9]+ of flow A of task class DST receives the data with AUTO.*only valid on a READ flow")
  # two successors on one process receive one payload with the same datatype
  # and count, at different displacements
  parsec_addtest_cmd(dsl/ptg/receive_displ ${SHM_TEST_CMD_LIST} dsl/ptg/receive_displ)
  parsec_addtest_cmd(dsl/ptg/receive_displ:mp ${MPI_TEST_CMD_LIST} 2 dsl/ptg/receive_displ)
  parsec_addtest_cmd(dsl/ptg/receive_displ:rdv:mp ${MPI_TEST_CMD_LIST} 2 dsl/ptg/receive_displ -- --mca runtime_comm_short_limit 0)
  # a payload received packed and another one of the same flow received
  # exactly, on the same process, in both orders; with -b=256 both payloads
  # always come in the activation message
  parsec_addtest_cmd(dsl/ptg/receive_packed_exact ${SHM_TEST_CMD_LIST} dsl/ptg/receive_packed_exact)
  parsec_addtest_cmd(dsl/ptg/receive_packed_exact:mp ${MPI_TEST_CMD_LIST} 2 dsl/ptg/receive_packed_exact)
  parsec_addtest_cmd(dsl/ptg/receive_packed_exact:eager:mp ${MPI_TEST_CMD_LIST} 2 dsl/ptg/receive_packed_exact -b=256)
  parsec_addtest_cmd(dsl/ptg/receive_packed_exact:rdv:mp ${MPI_TEST_CMD_LIST} 2 dsl/ptg/receive_packed_exact -- --mca runtime_comm_short_limit 0)
  # one payload read by successors that declare it differently, one of which
  # writes; eager, rendezvous, and forwarded along a chain
  parsec_addtest_cmd(dsl/ptg/receive_mixed:mp ${MPI_TEST_CMD_LIST} 2 dsl/ptg/receive_mixed)
  parsec_addtest_cmd(dsl/ptg/receive_mixed:rdv:mp ${MPI_TEST_CMD_LIST} 2 dsl/ptg/receive_mixed -d=4096 -- --mca runtime_comm_short_limit 0)
  parsec_addtest_cmd(dsl/ptg/receive_mixed:chain:mp ${MPI_TEST_CMD_LIST} 4 dsl/ptg/receive_mixed -- --mca runtime_comm_coll_bcast 1)
  parsec_addtest_cmd(dsl/ptg/receive_mixed:chain:rdv:mp ${MPI_TEST_CMD_LIST} 4 dsl/ptg/receive_mixed -d=4096 -- --mca runtime_comm_coll_bcast 1 --mca runtime_comm_short_limit 0)
  # tlr_bench is a benchmark; a short run of each mode keeps it working: every
  # mode checks the payloads it receives and the span of their copies
  foreach(mode auto ctx ctxtile padded fixed)
    parsec_addtest_cmd(dsl/ptg/tlr_bench:${mode}:mp ${MPI_TEST_CMD_LIST} 2 dsl/ptg/tlr_bench -m=${mode} -n=8 -k=4 -w=1 -b=64 -r=2-16 -t=2)
  endforeach()
endif( MPI_C_FOUND )
