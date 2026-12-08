/*
 * Copyright (c) 2026      NVIDIA Corporation.  All rights reserved.
 */

/* The communicator of a context, given in its configuration (the key runtime_comm_ctx).
 *
 * The application creates MPI, and a communicator that does not span MPI_COMM_WORLD, then
 * creates the context on it: the context has to be on that communicator, not on a duplicate of
 * MPI_COMM_WORLD, and the processes that are not on it do not take part. The processes of
 * MPI_COMM_WORLD are split in two groups, by the parity of their rank, and the context of each
 * is created on its group, then on MPI_COMM_SELF (alone).
 *
 * Usage (run with 2 processes or more): comm_ctx [group|self|string|fortran|bad] [-- <parsec parameters>]
 *
 *   group   the context is on the group of the process (default)
 *   self    the context is on MPI_COMM_SELF
 *   string  the key is given as text (a hexadecimal value), through parsec_config_set()
 *   fortran the key is set by the function of the Fortran bindings, from the integer that is
 *           the communicator in Fortran (when the bindings are built)
 *   bad     the key is not an integer: reported, and the default communicator is used
 */

#include <mpi.h>
#include "parsec/runtime.h"
#undef NDEBUG
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

#define CHECK(condition)                                                    \
    do {                                                                    \
        if( !(condition) ) {                                                \
            fprintf(stderr, "%s:%d: check failed: %s\n",                    \
                    __FILE__, __LINE__, #condition);                        \
            MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);                        \
        }                                                                   \
    } while(0)

#if defined(COMM_CTX_FORTRAN)
/* What the Fortran subroutine parsec_config_set_comm() calls */
extern void parsec_config_set_comm_f08(parsec_config_t **config, const int *fortran_comm, int *ierr);
#endif

int main(int argc, char **argv)
{
    const char *mode = "group";
    parsec_context_t *parsec;
    parsec_config_t *config = NULL;
    MPI_Comm group = MPI_COMM_NULL, wanted;
    int provided, world_rank, world_size, group_rank, group_size, expected_nodes, expected_rank;
    int pargc = 0;
    char **pargv = NULL;

    CHECK(MPI_SUCCESS == MPI_Init_thread(&argc, &argv, MPI_THREAD_MULTIPLE, &provided));
    MPI_Comm_rank(MPI_COMM_WORLD, &world_rank);
    MPI_Comm_size(MPI_COMM_WORLD, &world_size);
    CHECK(world_size >= 2);

    for( int i = 1; i < argc; i++ ) {
        if( 0 == strcmp(argv[i], "--") ) {
            pargc = argc - i;
            pargv = argv + i;
            break;
        }
        mode = argv[i];
    }
    CHECK((0 == strcmp(mode, "group")) || (0 == strcmp(mode, "self")) ||
          (0 == strcmp(mode, "string")) || (0 == strcmp(mode, "fortran")) || (0 == strcmp(mode, "bad")));

    CHECK(MPI_SUCCESS == MPI_Comm_split(MPI_COMM_WORLD, world_rank % 2, world_rank, &group));
    MPI_Comm_rank(group, &group_rank);
    MPI_Comm_size(group, &group_size);
    CHECK(group_size < world_size);   /* the communicator does not span the world */

    wanted = (0 == strcmp(mode, "self")) ? MPI_COMM_SELF : group;
    if( 0 == strcmp(mode, "self") ) {
        expected_nodes = 1;
        expected_rank = 0;
    } else if( 0 == strcmp(mode, "bad") ) {
        expected_nodes = world_size;
        expected_rank = world_rank;
    } else {
        expected_nodes = group_size;
        expected_rank = group_rank;
    }

    CHECK(PARSEC_SUCCESS == parsec_config_create(&config));
    CHECK(PARSEC_SUCCESS == parsec_config_set(config, "runtime_num_cores", "1"));
    if( 0 == strcmp(mode, "string") ) {
        char text[40];
        snprintf(text, sizeof(text), "0x%llx", (unsigned long long)(uintptr_t)wanted);
        CHECK(PARSEC_SUCCESS == parsec_config_set(config, "runtime_comm_ctx", text));
    } else if( 0 == strcmp(mode, "fortran") ) {
#if defined(COMM_CTX_FORTRAN)
        int fortran_comm = (int)MPI_Comm_c2f(wanted), status = -1;
        parsec_config_set_comm_f08(&config, &fortran_comm, &status);
        CHECK(PARSEC_SUCCESS == status);
#else
        fprintf(stderr, "The Fortran bindings are not built\n");
        MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
#endif
    } else if( 0 == strcmp(mode, "bad") ) {
        CHECK(PARSEC_SUCCESS == parsec_config_set(config, "runtime_comm_ctx", "not a communicator"));
    } else {
        CHECK(PARSEC_SUCCESS == parsec_config_set_intptr(config, "runtime_comm_ctx", (intptr_t)wanted));
    }
    CHECK(NULL != (parsec = parsec_init_config(&pargc, &pargv, config)));
    CHECK(PARSEC_SUCCESS == parsec_config_free(&config));

    /* The context knows who it is among the processes of its communicator */
    CHECK(expected_nodes == parsec_context_query(parsec, PARSEC_CONTEXT_QUERY_NODES));
    CHECK(expected_rank == parsec_context_query(parsec, PARSEC_CONTEXT_QUERY_RANK));

    /* and can be used there: starting and waiting are collective over that communicator, the
     * other group is not involved */
    CHECK(0 == parsec_context_start(parsec));
    CHECK(0 == parsec_context_wait(parsec));

    CHECK(PARSEC_SUCCESS == parsec_fini(&parsec));

    /* The communicator of the application is still its own */
    {
        int still_group_size = -1;
        CHECK(MPI_SUCCESS == MPI_Comm_size(group, &still_group_size));
        CHECK(group_size == still_group_size);
    }
    MPI_Comm_free(&group);
    MPI_Barrier(MPI_COMM_WORLD);
    MPI_Finalize();
    return EXIT_SUCCESS;
}
