/*
 * Copyright (c) 2026      NVIDIA Corporation.  All rights reserved.
 */

/* A tile is flushed while tasks that use it are still to run.
 *
 * Flushing is asynchronous: parsec_dtd_data_flush() returns once the flush is
 * inserted, and the tasks inserted before it may not even have started. On the
 * rank that owns the tile and on the rank of its last writer, the flush task
 * is ordered after them. On any other rank there is no flush task, and the tile
 * must still be there for the tasks of the rank that use it, whatever they do
 * to it when they complete (give their reader back, in particular).
 *
 * Every round, for a set of tiles owned by rank 0: rank 1 writes half of them
 * (the others are only read), rank 2 reads them all with slow tasks, and each
 * tile is flushed right after its readers are inserted. The tile that comes
 * next is created from the memory the previous one had if it was released at
 * the flush, so a reader that completes late gives its reader back to
 * the wrong tile, which does not expect it. With less than three ranks the roles
 * overlap, which is fine as well.
 */

#include "parsec/runtime.h"

#include <stdatomic.h>
#include <stdlib.h>
#include <stdio.h>
#include <unistd.h>

#include "tests/tests_data.h"
#include "tests/tests_runtime.h"
#include "parsec/interfaces/dtd/insert_function_internal.h"
#include "parsec/utils/debug.h"

#define NB_ROUNDS            6
#define NB_TILES_PER_ROUND   8   /* even: half written, half only read */
#define NB_READERS_PER_TILE  2
#define READER_DELAY_US      20000
#define INITIAL_VALUE        7

static int TILE_FULL;
static _Atomic int wrong_values;
static _Atomic int reads_done;

static int
write_tile(parsec_execution_stream_t *es, parsec_task_exec_t *exec)
{
    parsec_task_t *this_task = exec->task;
    (void)es;
    int rank, value;
    int *data;

    parsec_dtd_unpack_args(this_task, &rank, &value, &data);
    *data = value;
    return PARSEC_HOOK_RETURN_DONE;
}

static int
slow_read_tile(parsec_execution_stream_t *es, parsec_task_exec_t *exec)
{
    parsec_task_t *this_task = exec->task;
    (void)es;
    int rank, expected;
    int *data;

    parsec_dtd_unpack_args(this_task, &rank, &expected, &data);
    usleep(READER_DELAY_US);
    if( *data != expected ) {
        parsec_output(0, "[%d] a reader found %d instead of %d\n", rank, *data, expected);
        atomic_fetch_add(&wrong_values, 1);
    }
    atomic_fetch_add(&reads_done, 1);
    return PARSEC_HOOK_RETURN_DONE;
}

int main(int argc, char **argv)
{
    parsec_context_t *parsec;
    parsec_taskpool_t *dtd_tp;
    parsec_tiled_matrix_t *dcA;
    int rank, world, rc, round, tile, reader;
    int cores = -1;

    if( (argc > 1) && (argv[1][0] != '-') ) {
        cores = atoi(argv[1]);
    }

    rc = parsec_tests_context_init(cores, PARSEC_TEST_THREAD_SERIALIZED,
                                   &argc, &argv, &parsec, &rank, &world);
    PARSEC_CHECK_ERROR(rc, "parsec_tests_context_init");

    const int writer_rank = 1 % world;
    const int reader_rank = 2 % world;
    /* tile i of the matrix lives on rank i % world: these all live on rank 0 */
    const int nb_tiles = NB_TILES_PER_ROUND * world;

    parsec_arena_datatype_t *adt = parsec_matrix_adt_new_rect(parsec_datatype_int32_t, 1, 1, 1);
    rc = parsec_dtd_attach_arena_datatype(parsec, adt, &TILE_FULL);
    PARSEC_CHECK_ERROR(rc, "parsec_dtd_attach_arena_datatype");

    dcA = create_and_distribute_data(rank, world, 1, nb_tiles);
    parsec_data_collection_t *A = (parsec_data_collection_t *)dcA;
    parsec_data_collection_set_key(A, "A");
    parsec_dtd_data_collection_init(A);

    rc = parsec_context_start(parsec);
    PARSEC_CHECK_ERROR(rc, "parsec_context_start");

    for( round = 0; round < NB_ROUNDS; round++ ) {
        if( 0 == rank ) {
            for( tile = 0; tile < NB_TILES_PER_ROUND; tile++ ) {
                parsec_data_key_t key = A->data_key(A, tile * world, 0);
                int *value = PARSEC_DATA_COPY_GET_PTR(A->data_of_key(A, key)->device_copies[0]);
                *value = INITIAL_VALUE;
            }
        }

        dtd_tp = parsec_dtd_taskpool_new();
        rc = parsec_context_add_taskpool(parsec, dtd_tp);
        PARSEC_CHECK_ERROR(rc, "parsec_context_add_taskpool");

        for( tile = 0; tile < NB_TILES_PER_ROUND; tile++ ) {
            parsec_data_key_t key = A->data_key(A, tile * world, 0);
            /* even tiles are written by another rank than their owner, odd ones are only read */
            int written = (0 == (tile & 1));
            int value = written ? 100 * (round + 1) + tile : INITIAL_VALUE;

            if( written ) {
                parsec_dtd_insert_task(dtd_tp, write_tile, 0, PARSEC_DEV_CPU, "write_tile",
                                       sizeof(int), &writer_rank, PARSEC_VALUE | PARSEC_AFFINITY,
                                       sizeof(int), &value,       PARSEC_VALUE,
                                       PASSED_BY_REF, PARSEC_DTD_TILE_OF_KEY(A, key), PARSEC_INOUT | TILE_FULL,
                                       PARSEC_DTD_ARG_END);
            }
            for( reader = 0; reader < NB_READERS_PER_TILE; reader++ ) {
                parsec_dtd_insert_task(dtd_tp, slow_read_tile, 0, PARSEC_DEV_CPU, "slow_read_tile",
                                       sizeof(int), &reader_rank, PARSEC_VALUE | PARSEC_AFFINITY,
                                       sizeof(int), &value,       PARSEC_VALUE,
                                       PASSED_BY_REF, PARSEC_DTD_TILE_OF_KEY(A, key), PARSEC_INPUT | TILE_FULL,
                                       PARSEC_DTD_ARG_END);
            }
            /* The readers are barely started */
            parsec_dtd_data_flush(dtd_tp, PARSEC_DTD_TILE_OF_KEY(A, key));
        }

        rc = parsec_taskpool_wait(dtd_tp);
        PARSEC_CHECK_ERROR(rc, "parsec_taskpool_wait");
        parsec_taskpool_free(dtd_tp);

        if( 0 == rank ) {
            /* the writers' values are back at the owner */
            for( tile = 0; tile < NB_TILES_PER_ROUND; tile += 2 ) {
                parsec_data_key_t key = A->data_key(A, tile * world, 0);
                int *value = PARSEC_DATA_COPY_GET_PTR(A->data_of_key(A, key)->device_copies[0]);
                if( *value != 100 * (round + 1) + tile ) {
                    parsec_output(0, "round %d: tile %d came back as %d\n", round, tile, *value);
                    atomic_fetch_add(&wrong_values, 1);
                }
            }
        }
    }

    rc = parsec_context_wait(parsec);
    PARSEC_CHECK_ERROR(rc, "parsec_context_wait");

    parsec_dtd_data_collection_fini(A);
    free_data(dcA);
    parsec_dtd_free_arena_datatype(parsec, TILE_FULL);

    if( reader_rank == rank ) {
        int expected = NB_ROUNDS * NB_TILES_PER_ROUND * NB_READERS_PER_TILE;
        if( atomic_load(&reads_done) != expected ) {
            parsec_output(0, "rank %d ran %d readers instead of %d\n", rank, atomic_load(&reads_done), expected);
            atomic_fetch_add(&wrong_values, 1);
        }
    }
    rc = (0 != atomic_load(&wrong_values));

    parsec_tests_context_fini(&parsec);
    return rc;
}
