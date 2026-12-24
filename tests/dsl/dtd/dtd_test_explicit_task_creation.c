/*
 * Copyright (c) 2017-2023 The University of Tennessee and The University
 *                         of Tennessee Research Foundation.  All rights
 *                         reserved.
 * Copyright (c) 2026      NVIDIA Corporation.  All rights reserved.
 */

/* parsec things */
#include "parsec/runtime.h"

/* system and io */
#include <stdlib.h>
#include <stdio.h>

#include "tests/tests_data.h"
#include "tests/tests_runtime.h"
#include "parsec/interfaces/dtd/insert_function_internal.h"
#include "parsec/utils/debug.h"

#if defined(PARSEC_HAVE_STRING_H)
#include <string.h>
#endif  /* defined(PARSEC_HAVE_STRING_H) */

/* IDs for the Arena Datatypes */
static int TILE_FULL;

struct my_datatype {
    int a;
    int b;
    int c;
};

void *ref_check;

int
call_to_kernel_type_write( parsec_execution_stream_t    *es,
                           parsec_task_t *this_task, parsec_body_args_t *args)
{
    int data1, data2;
    double data3;
    struct my_datatype data4;
    int *data5;
    void *ref;

    parsec_dtd_unpack_args(this_task, &data1, &data2, &data3, &data4, &data5, &ref);

    assert(data1 == 10);
    assert(data2 == 20);
    assert(data3 == 10.05);
    assert(data4.a == 1);
    assert(data4.b == 2);
    assert(data4.c == 3);
    assert(*data5 == 30);
    assert(ref == ref_check);

    (void)es; (void)args;
    return PARSEC_HOOK_RETURN_DONE;
}

int main(int argc, char ** argv)
{
    parsec_context_t* parsec;
    int rc, rank = 0, world = 1, cores = -1;
    int nb, nt, i, no_of_tasks, key;
    parsec_tiled_matrix_t *dcA;
    parsec_arena_datatype_t *adt;

    if(argv[1] != NULL){
        cores = atoi(argv[1]);
    }

    rc = parsec_tests_context_init(cores, PARSEC_TEST_THREAD_SERIALIZED,
                                   &argc, &argv,
                                   &parsec, &rank, &world);
    PARSEC_CHECK_ERROR(rc, "parsec_tests_context_init");

    if( world != 1 ) {
        parsec_fatal( "Nope! world is not right, we need exactly one process. "
                      "Try with a single-process launcher.\n" );
    }

    no_of_tasks = world;
    nb = 1; /* tile_size */
    nt = no_of_tasks; /* total no. of tiles */

    parsec_taskpool_t *dtd_tp = parsec_dtd_taskpool_new(  );

    adt = parsec_matrix_adt_new_rect(
            parsec_datatype_int32_t, nb, 1, nb);
    parsec_dtd_attach_arena_datatype(parsec, adt, &TILE_FULL);

    dcA = create_and_distribute_data(rank, world, nb, nt);
    parsec_data_collection_set_key((parsec_data_collection_t *)dcA, "A");

    parsec_data_collection_t *A = (parsec_data_collection_t *)dcA;
    parsec_dtd_data_collection_init(A);

    ref_check = (void *)A;

    parsec_data_copy_t *gdata;
    parsec_data_t *data;
    int *real_data;
    for( i = 0; i < no_of_tasks; i++ ) {
        key = A->data_key(A, i, 0);
        if( rank == (int)A->rank_of_key(A, key) ) {
            data = A->data_of_key(A, key);
            gdata = data->device_copies[0];
            real_data = PARSEC_DATA_COPY_GET_PTR((parsec_data_copy_t *) gdata);
            *real_data = 30;
            parsec_output( 0, "Node: %d A At key[%d]: %d\n", rank, key, *real_data );
        }
    }

    /* Registering the dtd_taskpool with PARSEC context */
    int data1 = 10, data2 = 20;
    double data3 = 10.05;
    struct my_datatype data4;
    data4.a = 1;
    data4.b = 2;
    data4.c = 3;

    rc = parsec_context_add_taskpool( parsec, dtd_tp );
    PARSEC_CHECK_ERROR(rc, "parsec_context_add_taskpool");

    rc = parsec_context_start(parsec);
    PARSEC_CHECK_ERROR(rc, "parsec_context_start");

    parsec_task_t *task = parsec_dtd_create_task(dtd_tp,
                                                 call_to_kernel_type_write, 0, PARSEC_DEV_CPU, "Write_Task",
                                                 sizeof(int), &data1, PARSEC_VALUE,
                                                 sizeof(int), &data2, PARSEC_VALUE | PARSEC_AFFINITY,
                                                 sizeof(double), &data3, PARSEC_VALUE,
                                                 sizeof(struct my_datatype), &data4, PARSEC_VALUE,
                                                 PASSED_BY_REF, PARSEC_DTD_TILE_OF_KEY(A, 0),   PARSEC_INOUT | TILE_FULL,
                                                 sizeof(void *), A, PARSEC_REF,
                                                 PARSEC_DTD_ARG_END);
    parsec_insert_dtd_task(task);

    parsec_dtd_data_flush_all( dtd_tp, A );

    rc = parsec_taskpool_wait( dtd_tp );
    PARSEC_CHECK_ERROR(rc, "parsec_taskpool_wait");

    rc = parsec_context_wait(parsec);
    PARSEC_CHECK_ERROR(rc, "parsec_context_wait");

    parsec_taskpool_free( dtd_tp );

    parsec_dtd_free_arena_datatype(parsec, TILE_FULL);

    parsec_dtd_data_collection_fini( A );
    free_data(dcA);

    rc = parsec_tests_context_fini(&parsec);
    PARSEC_CHECK_ERROR(rc, "parsec_tests_context_fini");

    return 0;
}
