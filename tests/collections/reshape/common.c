/*
 * Copyright (c) 2017-2022 The University of Tennessee and The University
 *                         of Tennessee Research Foundation.  All rights
 *                         reserved.
 * Copyright (c) 2024      NVIDIA Corporation.  All rights reserved.
 */

#include "common.h"
#include "parsec/arena.h"
#include "parsec/sys/atomic.h"

/* The copies made by a reshape, and the ones that carry a reshaped input to a
 * task, come out of the arenas of the datatypes. A copy that is never released
 * never gives its chunk back, whatever the arena does when it is destroyed.
 * Count the chunks the arenas ask for and give back to find out. */
static volatile int32_t arena_chunks_allocated = 0;
static volatile int32_t arena_chunks_freed     = 0;

static void *counting_chunk_malloc(size_t size)
{
    void *chunk = parsec_data_allocate(size);
    if( NULL != chunk ) parsec_atomic_fetch_inc_int32(&arena_chunks_allocated);
    return chunk;
}

static void counting_chunk_free(void *chunk)
{
    parsec_atomic_fetch_inc_int32(&arena_chunks_freed);
    parsec_data_free(chunk);
}

void reshape_count_arena_chunks(parsec_arena_datatype_t *adt)
{
    parsec_arena_t *arena = adt->arena;
    arena->data_malloc  = counting_chunk_malloc;
    arena->data_free    = counting_chunk_free;
    /* Do not cache the chunks that are given back: they all go through
     * data_free as soon as their copy is released. */
    arena->max_released = 0;
}

/* The tiles of the matrix are not arena chunks, and their copy is kept by the
 * data collection: once a taskpool is done, the collection is the only holder
 * of a reference on it. A reference that remains was taken by a task, or by a
 * reshape promise, and never given back. */
int reshape_check_tile_copies(parsec_matrix_block_cyclic_t *dc, const char *name, int rank)
{
    parsec_data_collection_t *dcol = &dc->super.super;
    int nb_bad = 0, first_m = -1, first_n = -1, first_refs = 0;

    for(int n = 0; n < dc->super.lnt; n++) {
        for(int m = 0; m < dc->super.lmt; m++) {
            parsec_data_t *data;
            parsec_data_copy_t *copy;
            int refs;
            if( dcol->rank_of(dcol, m, n) != (uint32_t)rank ) continue;
            data = dcol->data_of(dcol, m, n);
            copy = parsec_data_get_copy(data, 0);
            if( NULL == copy ) continue;
            refs = ((parsec_object_t*)copy)->obj_reference_count;
            if( 1 != refs ) {
                if( 0 == nb_bad ) { first_m = m; first_n = n; first_refs = refs; }
                nb_bad++;
            }
        }
    }
    if( nb_bad ) {
        printf("Test tile copies FAILED on rank %d (%s): %d tiles still referenced, (%d, %d) %d times\n",
               rank, name, nb_bad, first_m, first_n, first_refs);
        return 1;
    }
    return 0;
}

int reshape_check_arena_chunks(int rank)
{
    int32_t allocated = arena_chunks_allocated;
    int32_t freed     = arena_chunks_freed;
    if( allocated != freed ) {
        printf("Test arena chunks FAILED on rank %d: %d chunks allocated, %d given back\n",
               rank, allocated, freed);
        return 1;
    }
    if( 0 == rank ) {
        printf("Test arena chunks PASSED: the %d chunks allocated were given back\n", allocated);
    }
    return 0;
}

int reshape_set_matrix_value(parsec_execution_stream_t *es,
                        const parsec_tiled_matrix_t *descA,
                        void *_A, parsec_matrix_uplo_t uplo,
                        int m, int n, void *args)
{
    int *A = (int *)_A;
    int value = ((int *)args)[0];

    for(int i = 0; i < descA->mb; i++){
        for(int j = 0; j < descA->nb; j++){
            A[j*descA->mb + i] = value;
        }
    }
    (void)es; (void)uplo; (void)m; (void)n; (void) args;
    return 0;
}

int reshape_set_matrix_value_count(parsec_execution_stream_t *es,
                        const parsec_tiled_matrix_t *descA,
                        void *_A, parsec_matrix_uplo_t uplo,
                        int m, int n, void *args)
{
    int *A = (int *)_A;
    int count=1;
    for(int j = 0; j < descA->nb; j++){
        for(int i = 0; i < descA->mb; i++){
            A[j*descA->mb + i] = count +10*(m);
            count++;
        }
    }
    (void)es; (void)uplo; (void)m; (void)n; (void) args;
    return 0;
}

int reshape_set_matrix_value_count_lower2upper_matrix(parsec_execution_stream_t *es,
                        const parsec_tiled_matrix_t *descA,
                        void *_A, parsec_matrix_uplo_t uplo,
                        int m, int n, void *args)
{
    int *A = (int *)_A;
    int count=1;
    for(int j = 0; j < descA->nb; j++){
        for(int i = 0; i < descA->mb; i++){
            A[j*descA->mb + i] = count +10*(m);
            count++;
        }
    }

    count=1;
    int auxcount = 0;
    int increase = 0;
    for(int j = 0; j < descA->nb; j++){
        for(int i = 0; i < descA->mb; i++){
            if( j >= i ){
                A[j*descA->mb + i] = count +10*(m);
                count++;
                auxcount++;
                if( (auxcount+increase) == descA->mb ){
                    auxcount = 0;
                    count+=1+increase;
                    increase++;
                }

            }
        }
    }
    (void)es; (void)uplo; (void)m; (void)n; (void) args;
    return 0;
}


int reshape_set_matrix_value_lower_tile(parsec_execution_stream_t *es,
                        const parsec_tiled_matrix_t *descA,
                        void *_A, parsec_matrix_uplo_t uplo,
                        int m, int n, void *args)
{
    int *A = (int *)_A;
    int value_upper = ((int *)args)[0];
    int value_lower = ((int *)args)[1];

    for(int i = 0; i < descA->mb; i++){
        for(int j = 0; j < descA->nb; j++){
            if( j <= i){
                A[j*descA->mb + i] = value_lower;
            }else{
                A[j*descA->mb + i] = value_upper;
            }
        }
    }

    (void)es; (void)uplo; (void)m; (void)n; (void) args;
    return 0;
}

int reshape_set_matrix_value_position(parsec_execution_stream_t *es,
                                      const parsec_tiled_matrix_t *descA,
                                      void *_A, parsec_matrix_uplo_t uplo,
                                      int m, int n, void *args)
{
    int *A = (int *)_A;
    int value = 0;
    for(int i = 0; i < descA->mb; i++){
        for(int j = 0; j < descA->nb; j++){
            A[j*descA->mb + i] = value;
            value++;
        }
    }
    (void)es; (void)uplo; (void)m; (void)n; (void) args;
    return 0;
}

int reshape_set_matrix_value_position_swap(parsec_execution_stream_t *es,
                                      const parsec_tiled_matrix_t *descA,
                                      void *_A, parsec_matrix_uplo_t uplo,
                                      int m, int n, void *args)
{
    int *A = (int *)_A;
    int value = 0;
    //int all = ((int *)args)[0];

    int type = 0;
    if(n%2 == 0){//lower
        type = 0;
    }else{//upper
        type = 1;
    }
    for(int i = 0; i < descA->mb; i++){
        for(int j = 0; j < descA->nb; j++){

            // if(all == 0){
            //     if(m==n){
            //         A[j*descA->mb + i] = value;
            //     }
            // }
            if(type==0){//lower
                if( j <= i){
                    A[j*descA->mb + i] = value;
                }
            }else{//upper
                if( j >= i){
                    A[j*descA->mb + i] = value;
                }
            }
            value++;
        }
    }
    (void)es; (void)uplo; (void)m; (void)n; (void) args;
    return 0;
}

int check_matrix_equal(parsec_context_t *parsec,
                       parsec_matrix_block_cyclic_t dcA,
                       parsec_matrix_block_cyclic_t dcA_check)
{
    int ret = 0;
    for(size_t i = 0; i < (dcA_check.super.nb_local_tiles * dcA_check.super.bsiz); i++) {
        if( ((int*)dcA.mat)[i] != ((int*)dcA_check.mat)[i]){
            ret = 1;
            break;
        }
    }
    int rc = parsec_tests_allreduce(parsec, NULL, &ret, 1,
                                    parsec_datatype_int_t,
                                    PARSEC_TESTS_REDUCE_SUM);
    if( (PARSEC_SUCCESS != rc) && (PARSEC_ERR_NOT_IMPLEMENTED != rc) ) {
        PARSEC_CHECK_ERROR(rc, "parsec_tests_allreduce");
    }
    return ret;
}


int reshape_print(parsec_execution_stream_t *es,
                  const parsec_tiled_matrix_t *descA,
                  void *_A, parsec_matrix_uplo_t uplo,
                  int m, int n, void *args)
{
    int *A = (int *)_A;
    char *name = (char*)args;
    printf("%2d %10s (%2d, %2d) ", getpid(), name, m, n);
    for(int i = 0; i<descA->mb; i++){
        for(int j = 0; j<descA->nb; j++){
            printf("%3d ", A[j * descA->mb + i]);
        }
        printf("\n\t\t\t  ");
    }
    printf("\n");

    (void)es; (void)uplo; (void)m; (void)n; (void) args;
    return 0;
}
