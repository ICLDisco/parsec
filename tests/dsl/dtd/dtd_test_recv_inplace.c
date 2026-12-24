/*
 * Copyright (c) 2026      NVIDIA Corporation.  All rights reserved.
 */

/* The owner of a tile receives its new versions in the memory of the matrix.
 *
 * One tile, owned by rank 0, is written over and over by another rank, and
 * every version is consumed by someone else, alternately:
 *  - the even versions by a task that modifies the tile (and sends it back to
 *    the writer);
 *  - the odd versions by a slow reader, which has the version it reads in the
 *    memory of the matrix when the owner received it there, and is still
 *    reading when the writer's next version comes in. That version has to go
 *    elsewhere, or the reader sees it.
 * Every task checks what it finds, whatever the way it got there: the values
 * come out right whether the memory of the matrix was used or not. At the end
 * the memory of the matrix holds the last version, after the flush.
 *
 * Who is who depends on the mode (the third argument), the owner is rank 0:
 *  0  the owner modifies the even versions, rank 2 reads the odd ones;
 *  1  a third rank owns the tile: rank 2 modifies, rank 3 reads;
 *  2  the owner is the slow reader, rank 2 modifies the even versions.
 * (the ranks wrap around the size of the job, so the modes are only what they
 * say with enough of them).
 *
 * The runtime counts the versions it receives in the memory of the matrix and
 * those it receives in a new copy (its statistics, see the mca parameter
 * runtime_show_statistics), and the test reads them:
 *  - the owner has to have received in the memory of the matrix at least once
 *    when it is a consumer (the modes 0 and 2), and in a new copy at least once
 *    when a slow reader is the owner (mode 2, and mode 0 when the job has two
 *    ranks), because the memory was in use when the next version came in;
 *  - a rank that does not own the tile never receives in the memory of the
 *    matrix, and the owner of mode 1 only does with the flush;
 *  - nothing is received there when the feature is off (mca parameter
 *    dtd_recv_inplace=0).
 *
 * The size of the tile is the second argument: a small one travels in the
 * activation message (eager), a large one is fetched. The last one is the
 * number of versions: an even one ends with the modification of the tile, an
 * odd one with a read.
 */

#include "parsec/runtime.h"

#include <stdatomic.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>

#include "tests/tests_data.h"
#include "tests/tests_runtime.h"
#include "parsec/interfaces/dtd/insert_function_internal.h"
#include "parsec/utils/debug.h"
#include "parsec/utils/mca_param.h"
#include "parsec/remote_dep.h"

#define NB_VERSIONS_DEFAULT 64
#define READER_DELAY_US    1000
#define INITIAL_VALUE      -5.0

static int TILE_FULL;
static int NB_VERSIONS = NB_VERSIONS_DEFAULT;
static _Atomic int wrong_values;
static _Atomic int inplace_hits;
static _Atomic int owner_receives;
static double *matrix_tile;     /* the memory of the matrix, on the owner */

static double after_write(int i)  { return 3.0 * i + 1.0; }
static double after_owner(int i)  { return after_write(i) + 1.0; }
/* what the writer of version i finds when it starts */
static double before_write(int i)
{
    if( 0 == i ) return INITIAL_VALUE;
    return (0 == ((i - 1) & 1)) ? after_owner(i - 1) : after_write(i - 1);
}

static void
check_all(const char *who, int rank, int i, const double *data, int n, double expected)
{
    for( int k = 0; k < n; k++ ) {
        if( data[k] != expected ) {
            parsec_output(0, "[%d] %s of version %d found %g at word %d instead of %g\n",
                          rank, who, i, data[k], k, expected);
            atomic_fetch_add(&wrong_values, 1);
            return;
        }
    }
}

static int
write_tile(parsec_execution_stream_t *es, parsec_task_t *this_task, parsec_body_args_t *args)
{
    (void)es; (void)args;
    int rank, i, n;
    double *data;

    parsec_dtd_unpack_args(this_task, &rank, &i, &n, &data);
    check_all("the writer", rank, i, data, n, before_write(i));
    for( int k = 0; k < n; k++ ) data[k] = after_write(i);
    return PARSEC_HOOK_RETURN_DONE;
}

static int
owner_modify_tile(parsec_execution_stream_t *es, parsec_task_t *this_task,
                  parsec_body_args_t *args)
{
    (void)es; (void)args;
    int rank, i, n;
    double *data;

    parsec_dtd_unpack_args(this_task, &rank, &i, &n, &data);
    atomic_fetch_add(&owner_receives, 1);
    if( data == matrix_tile ) atomic_fetch_add(&inplace_hits, 1);
    check_all("the owner", rank, i, data, n, after_write(i));
    for( int k = 0; k < n; k++ ) data[k] = after_owner(i);
    return PARSEC_HOOK_RETURN_DONE;
}

static int
slow_read_tile(parsec_execution_stream_t *es, parsec_task_t *this_task, parsec_body_args_t *args)
{
    (void)es; (void)args;
    int rank, i, n;
    double *data;

    parsec_dtd_unpack_args(this_task, &rank, &i, &n, &data);
    check_all("a reader", rank, i, data, n, after_write(i));
    usleep(READER_DELAY_US);
    check_all("a reader, later", rank, i, data, n, after_write(i));
    return PARSEC_HOOK_RETURN_DONE;
}

int main(int argc, char **argv)
{
    parsec_context_t *parsec;
    parsec_taskpool_t *dtd_tp;
    parsec_tiled_matrix_t *dcA;
    int rank, world, rc, i;
    int cores = -1, n = 8, mode = 0;

    if( (argc > 1) && (argv[1][0] != '-') ) {
        cores = atoi(argv[1]);
    }
    if( (argc > 2) && (argv[2][0] != '-') ) {
        n = atoi(argv[2]);
    }
    if( (argc > 3) && (argv[3][0] != '-') ) {
        mode = atoi(argv[3]);
    }
    if( (argc > 4) && (argv[4][0] != '-') ) {
        NB_VERSIONS = atoi(argv[4]);
    }

    rc = parsec_tests_context_init(cores, PARSEC_TEST_THREAD_SERIALIZED,
                                   &argc, &argv, &parsec, &rank, &world);
    PARSEC_CHECK_ERROR(rc, "parsec_tests_context_init");

    /* The tile is n complex doubles: twice as many words */
    const int nwords = 2 * n;
    const int writer_rank = 1 % world;
    int modify_rank, reader_rank;
    switch( mode ) {
    case 0:  modify_rank = 0;         reader_rank = 2 % world; break;
    case 1:  modify_rank = 2 % world; reader_rank = 3 % world; break;
    default: modify_rank = 2 % world; reader_rank = 0;         break;
    }

    parsec_arena_datatype_t *adt = parsec_matrix_adt_new_rect(parsec_datatype_double_complex_t, n, 1, n);
    rc = parsec_dtd_attach_arena_datatype(parsec, adt, &TILE_FULL);
    PARSEC_CHECK_ERROR(rc, "parsec_dtd_attach_arena_datatype");

    dcA = create_and_distribute_data(rank, world, n, world);
    parsec_data_collection_t *A = (parsec_data_collection_t *)dcA;
    parsec_data_collection_set_key(A, "A");
    parsec_dtd_data_collection_init(A);

    /* tile 0 of the matrix lives on rank 0 */
    parsec_data_key_t key = A->data_key(A, 0, 0);
    if( 0 == rank ) {
        matrix_tile = PARSEC_DATA_COPY_GET_PTR(A->data_of_key(A, key)->device_copies[0]);
        for( int k = 0; k < nwords; k++ ) matrix_tile[k] = INITIAL_VALUE;
    }

    rc = parsec_context_start(parsec);
    PARSEC_CHECK_ERROR(rc, "parsec_context_start");

    dtd_tp = parsec_dtd_taskpool_new();
    rc = parsec_context_add_taskpool(parsec, dtd_tp);
    PARSEC_CHECK_ERROR(rc, "parsec_context_add_taskpool");

    for( i = 0; i < NB_VERSIONS; i++ ) {
        parsec_dtd_insert_task(dtd_tp, write_tile, 0, PARSEC_DEV_CPU, "write_tile",
                               sizeof(int), &writer_rank, PARSEC_VALUE | PARSEC_AFFINITY,
                               sizeof(int), &i,           PARSEC_VALUE,
                               sizeof(int), &nwords,      PARSEC_VALUE,
                               PASSED_BY_REF, PARSEC_DTD_TILE_OF_KEY(A, key), PARSEC_INOUT | TILE_FULL,
                               PARSEC_DTD_ARG_END);
        if( 0 == (i & 1) ) {
            parsec_dtd_insert_task(dtd_tp, owner_modify_tile, 0, PARSEC_DEV_CPU, "owner_modify_tile",
                                   sizeof(int), &modify_rank, PARSEC_VALUE | PARSEC_AFFINITY,
                                   sizeof(int), &i,      PARSEC_VALUE,
                                   sizeof(int), &nwords, PARSEC_VALUE,
                                   PASSED_BY_REF, PARSEC_DTD_TILE_OF_KEY(A, key), PARSEC_INOUT | TILE_FULL,
                                   PARSEC_DTD_ARG_END);
        } else {
            parsec_dtd_insert_task(dtd_tp, slow_read_tile, 0, PARSEC_DEV_CPU, "slow_read_tile",
                                   sizeof(int), &reader_rank, PARSEC_VALUE | PARSEC_AFFINITY,
                                   sizeof(int), &i,           PARSEC_VALUE,
                                   sizeof(int), &nwords,      PARSEC_VALUE,
                                   PASSED_BY_REF, PARSEC_DTD_TILE_OF_KEY(A, key), PARSEC_INPUT | TILE_FULL,
                                   PARSEC_DTD_ARG_END);
        }
    }
    parsec_dtd_data_flush(dtd_tp, PARSEC_DTD_TILE_OF_KEY(A, key));

    rc = parsec_taskpool_wait(dtd_tp);
    PARSEC_CHECK_ERROR(rc, "parsec_taskpool_wait");
    parsec_taskpool_free(dtd_tp);

    rc = parsec_context_wait(parsec);
    PARSEC_CHECK_ERROR(rc, "parsec_context_wait");

    int enabled = 1;
    {
        int idx = parsec_mca_param_find("dtd", NULL, "recv_inplace");
        if( idx >= 0 ) (void)parsec_mca_param_lookup_int(idx, &enabled);
    }
    /* what the runtime counted: the versions received in the matrix, and in a new copy */
    uint64_t stats[PARSEC_REMOTE_DEP_STAT_COUNT];
    parsec_remote_dep_get_statistics(stats);
    const uint64_t hits   = stats[PARSEC_REMOTE_DEP_STAT_RECV_IN_PLACE];
    const uint64_t copied = stats[PARSEC_REMOTE_DEP_STAT_RECV_COPIED];

    if( 0 == rank ) {
        /* the memory of the matrix holds the last version, if the flush did its job */
        int last = NB_VERSIONS - 1;
        check_all("the matrix", rank, last, matrix_tile, nwords,
                  (0 == (last & 1)) ? after_owner(last) : after_write(last));
        parsec_output(0, "rank 0: mode %d, %d of the %d versions the owner modified were received in the matrix; "
                      "%"PRIu64" receives in the matrix, %"PRIu64" in a new copy\n",
                      mode, atomic_load(&inplace_hits), atomic_load(&owner_receives), hits, copied);
        if( !enabled ) {
            if( (0 != atomic_load(&inplace_hits)) || (0 != hits) ) {
                parsec_output(0, "the owner went through the in-place receive with the feature turned off\n");
                atomic_fetch_add(&wrong_values, 1);
            }
        } else if( world > 1 ) {
            if( (1 == mode) && (world >= 4) ) {
                /* nobody consumes on the owner: only the flush can bring a version */
                if( hits > 1 ) {
                    parsec_output(0, "the owner received %"PRIu64" versions in the matrix, only the flush brings some\n", hits);
                    atomic_fetch_add(&wrong_values, 1);
                }
            } else {
                if( 0 == hits ) {
                    parsec_output(0, "the owner never received in the memory of the matrix\n");
                    atomic_fetch_add(&wrong_values, 1);
                }
                if( (0 == mode) && (0 == atomic_load(&inplace_hits)) ) {
                    parsec_output(0, "the task of the owner never found the new version in the matrix\n");
                    atomic_fetch_add(&wrong_values, 1);
                }
            }
            /* the slow reader holds the memory of the matrix when the next version comes in:
             * with a producer way faster than a reader it has to be refused at least once */
            if( (0 == reader_rank) && (0 == copied) ) {
                parsec_output(0, "the memory of the matrix was never in use when a version came in, "
                              "with a slow reader on the owner\n");
                atomic_fetch_add(&wrong_values, 1);
            }
        }
    } else if( 0 != hits ) {
        parsec_output(0, "[%d] a rank that does not own the tile received %"PRIu64" versions in the memory of the matrix\n",
                      rank, hits);
        atomic_fetch_add(&wrong_values, 1);
    }

    parsec_dtd_data_collection_fini(A);
    free_data(dcA);
    parsec_dtd_free_arena_datatype(parsec, TILE_FULL);

    rc = (0 != atomic_load(&wrong_values));
    parsec_tests_context_fini(&parsec);
    return rc;
}
