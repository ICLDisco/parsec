/*
 * Copyright (c) 2026      NVIDIA Corporation.  All rights reserved.
 */

/*
 * Task classes declared once with PARSEC_DTD_DECLARE_TASK_CLASS.
 *
 * The values a body reads back must be the ones that were inserted, whichever
 * way it reads them, and whatever the sizes and order of the parameters: the
 * runtime starts every by-value parameter on a pointer-sized boundary, and the
 * generated struct has to agree with it. The declared sizes are the true ones,
 * so the same class must also be readable with parsec_dtd_unpack_args().
 *
 * The header is deliberately the first thing included after the public
 * runtime header, and only public API is used: this is what an installed
 * consumer sees.
 */

#include "parsec/runtime.h"
#include "parsec/interfaces/dtd/dtd_task_class_decl.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "tests/tests_data.h"
#include "tests/tests_runtime.h"
#include "parsec/utils/debug.h"

static int TILE_FULL;
static int32_t nb_errors = 0;

#define CHECK(COND, WHAT)                                                      \
    do {                                                                       \
        if( !(COND) ) {                                                        \
            fprintf(stderr, "%s:%d: %s failed: %s\n", __FILE__, __LINE__,      \
                    WHAT, #COND);                                              \
            (void)parsec_atomic_fetch_inc_int32(&nb_errors);                   \
        }                                                                      \
    } while(0)

typedef struct { char bytes[12]; } twelve_t;

/* Sizes that are not multiples of a pointer, in an order that would make the
 * compiler pad a plain struct differently from the runtime. */
#define MIXED_PARAMS(_)                                                        \
    _(VALUE,   char,     c,       0              )                             \
    _(VALUE,   short,    s,       0              )                             \
    _(VALUE,   twelve_t, twelve,  0              )                             \
    _(VALUE,   double,   d,       0              )                             \
    _(INOUT,   int32_t,  x,       PARSEC_AFFINITY)                             \
    _(SCRATCH, int32_t,  scratch, 0              )                             \
    _(REF,     int32_t,  ref,     0              )                             \
    _(VALUE,   char,     last,    0              )

PARSEC_DTD_DECLARE_TASK_CLASS(mixed, MIXED_PARAMS);

static int32_t ref_target = 4242;

/* The tasks of the four styles all write the same tile, so they run in the
 * order they were inserted and each sees the one before it: the style sets the
 * value the tile must hold. */
static void
mixed_check(const char *style, int32_t expected_x, char c, short s, const twelve_t *twelve, double d,
            const int32_t *x, const int32_t *scratch, int32_t *const *ref, char last)
{
    CHECK('a' == c, style);
    CHECK(-7 == s, style);
    CHECK(0 == memcmp(twelve->bytes, "abcdefghijk", 12), style);
    CHECK(2.5 == d, style);
    CHECK(NULL != x && expected_x == *x, style);
    CHECK(NULL != scratch && 0 == ((uintptr_t)scratch % sizeof(void *)), style);
    CHECK(*ref == &ref_target, style);
    CHECK('z' == last, style);
}

/* Style 1: in place. */
static int
mixed_in_place(parsec_execution_stream_t *es, parsec_task_t *this_task, parsec_body_args_t *args)
{
    (void)es; (void)args;
    const mixed_values_t *v = mixed_values(this_task);
    mixed_flows_t         f = mixed_flows(this_task);

    mixed_check("in place", 100, v->c, v->s, &v->twelve, v->d, f.x, &v->scratch, &v->ref, v->last);
    *f.x += 1;
    return PARSEC_HOOK_RETURN_DONE;
}

/* Style 2: one struct. */
static int
mixed_struct(parsec_execution_stream_t *es, parsec_task_t *this_task, parsec_body_args_t *args)
{
    (void)es; (void)args;
    mixed_body_t task;
    mixed_unpack(this_task, &task);

    mixed_check("struct", 101, task.c, task.s, &task.twelve, task.d, task.x, task.scratch,
                &task.ref, task.last);
    *task.x += 1;
    return PARSEC_HOOK_RETURN_DONE;
}

/* Style 3: bare locals. */
static int
mixed_locals(parsec_execution_stream_t *es, parsec_task_t *this_task, parsec_body_args_t *args)
{
    (void)es; (void)args;
    PARSEC_DTD_UNPACK_LOCALS(mixed, MIXED_PARAMS, this_task);

    mixed_check("locals", 102, c, s, &twelve, d, x, scratch, &ref, last);
    *x += 1;
    return PARSEC_HOOK_RETURN_DONE;
}

/* The declared sizes are the true ones, so a hand-written reader works too. */
static int
mixed_unpack_args(parsec_execution_stream_t *es, parsec_task_t *this_task,
                  parsec_body_args_t *args)
{
    (void)es; (void)args;
    char c, last;
    short s;
    twelve_t twelve;
    double d;
    int32_t *x, *scratch, *ref;

    parsec_dtd_unpack_args(this_task, &c, &s, &twelve, &d, &x, &scratch, &ref, &last);

    mixed_check("unpack_args", 103, c, s, &twelve, d, x, scratch, &ref, last);
    *x += 1;
    return PARSEC_HOOK_RETURN_DONE;
}

/* A class with only flows, one with only scratch, and one with nothing at all:
 * none of the generated structs may be empty. */
#define FLOWS_ONLY_PARAMS(_) _(INOUT, int32_t, a, PARSEC_AFFINITY)
PARSEC_DTD_DECLARE_TASK_CLASS(flows_only, FLOWS_ONLY_PARAMS);

#define SCRATCH_ONLY_PARAMS(_) _(SCRATCH, int32_t, s, 0)
PARSEC_DTD_DECLARE_TASK_CLASS(scratch_only, SCRATCH_ONLY_PARAMS);

#define NOTHING_PARAMS(_)
PARSEC_DTD_DECLARE_TASK_CLASS(nothing, NOTHING_PARAMS);

static int
flows_only_body(parsec_execution_stream_t *es, parsec_task_t *this_task, parsec_body_args_t *args)
{
    (void)es; (void)args;
    flows_only_flows_t f = flows_only_flows(this_task);
    CHECK(NULL == flows_only_values(this_task), "a class with no by-value parameter has no value block");
    *f.a += 10;
    return PARSEC_HOOK_RETURN_DONE;
}

static int
scratch_only_body(parsec_execution_stream_t *es, parsec_task_t *this_task,
                  parsec_body_args_t *args)
{
    (void)es; (void)args;
    scratch_only_body_t task;
    scratch_only_unpack(this_task, &task);
    CHECK(NULL != task.s, "scratch");
    return PARSEC_HOOK_RETURN_DONE;
}

static int
nothing_body(parsec_execution_stream_t *es, parsec_task_t *this_task, parsec_body_args_t *args)
{
    (void)es; (void)args; (void)this_task;
    return PARSEC_HOOK_RETURN_DONE;
}

/* A rank given as a VALUE places the task, and a value of kind INFO is saved in
 * the profile besides being read like any other. Both must also be readable by
 * the hand-written reader, as the sizes declared are the true ones. */
typedef enum { RANK_ENUM_FIRST = 0 } rank_enum_t;

#define PLACED_PARAMS(_)                                                       \
    _(VALUE, rank_enum_t, where, PARSEC_AFFINITY)                              \
    _(INFO,  double,      step,  0              )                              \
    _(INOUT, int32_t,     a,     0              )

PARSEC_DTD_DECLARE_TASK_CLASS(placed, PLACED_PARAMS);

static int
placed_body(parsec_execution_stream_t *es, parsec_task_t *this_task, parsec_body_args_t *args)
{
    (void)es; (void)args;
    const placed_values_t *v = placed_values(this_task);
    placed_flows_t         f = placed_flows(this_task);
    rank_enum_t where;
    double step;
    int32_t *a;

    parsec_dtd_unpack_args(this_task, &where, &step, &a);

    CHECK(v->where == where, "placed where, in place and by unpack_args");
    CHECK(0.25 == v->step && 0.25 == step, "placed step");
    CHECK(a == f.a, "placed flow");
    *f.a += 1000;
    return PARSEC_HOOK_RETURN_DONE;
}

/* The runtime's layout without the generated interface: every by-value
 * parameter starts on a pointer boundary, however small the one before it. */
static int
plain_body(parsec_execution_stream_t *es, parsec_task_t *this_task, parsec_body_args_t *args)
{
    (void)es; (void)args;
    char a, e;
    short b;
    double c;
    void *scratch_first, *scratch_second;
    int d;

    parsec_dtd_unpack_args(this_task, &a, &b, &scratch_first, &c, &scratch_second, &d, &e);

    CHECK('p' == a, "plain a");
    CHECK(3 == b, "plain b");
    CHECK(1.5 == c, "plain c");
    CHECK(9 == d, "plain d");
    CHECK('q' == e, "plain e");
    CHECK(0 == ((uintptr_t)scratch_first % sizeof(void *)), "plain scratch alignment");
    CHECK(0 == ((uintptr_t)scratch_second % sizeof(void *)), "plain scratch alignment");
    CHECK((char *)scratch_second >= (char *)scratch_first + 3, "plain scratch overlap");
    return PARSEC_HOOK_RETURN_DONE;
}

int
main(int argc, char **argv)
{
    parsec_context_t *parsec;
    int rank, world, cores = -1, rc;
    parsec_tiled_matrix_t *dcA;
    parsec_arena_datatype_t *adt;

    if( NULL != argv[1] ) cores = atoi(argv[1]);

    rc = parsec_tests_context_init(cores, PARSEC_TEST_THREAD_SERIALIZED,
                                   &argc, &argv, &parsec, &rank, &world);
    PARSEC_CHECK_ERROR(rc, "parsec_tests_context_init");

    parsec_taskpool_t *dtd_tp = parsec_dtd_taskpool_new();

    adt = parsec_matrix_adt_new_rect(parsec_datatype_int32_t, 1, 1, 1);
    parsec_dtd_attach_arena_datatype(parsec, adt, &TILE_FULL);

    dcA = create_and_distribute_data(rank, world, 1, world);
    parsec_data_collection_set_key((parsec_data_collection_t *)dcA, "A");
    parsec_data_collection_t *A = (parsec_data_collection_t *)dcA;
    parsec_dtd_data_collection_init(A);

    rc = parsec_context_add_taskpool(parsec, dtd_tp);
    PARSEC_CHECK_ERROR(rc, "parsec_context_add_taskpool");
    rc = parsec_context_start(parsec);
    PARSEC_CHECK_ERROR(rc, "parsec_context_start");

    /* Tile 'rank' belongs to this rank. */
    parsec_data_t *data = A->data_of_key(A, A->data_key(A, rank, 0));
    int32_t *tile_value = PARSEC_DATA_COPY_GET_PTR(data->device_copies[0]);
    *tile_value = 100;

    parsec_dtd_tile_t *tile = PARSEC_DTD_TILE_OF_KEY(A, A->data_key(A, rank, 0));

    /* The same class, read four ways. The tile goes up by one each time. */
    parsec_task_class_t *mixed_tc = mixed_task_class_new(dtd_tp, TILE_FULL);
    parsec_dtd_task_class_add_chore(dtd_tp, mixed_tc, PARSEC_DEV_CPU, mixed_in_place);
    parsec_task_class_t *struct_tc = mixed_task_class_new(dtd_tp, TILE_FULL);
    parsec_dtd_task_class_add_chore(dtd_tp, struct_tc, PARSEC_DEV_CPU, mixed_struct);
    parsec_task_class_t *locals_tc = mixed_task_class_new(dtd_tp, TILE_FULL);
    parsec_dtd_task_class_add_chore(dtd_tp, locals_tc, PARSEC_DEV_CPU, mixed_locals);
    parsec_task_class_t *unpack_tc = mixed_task_class_new(dtd_tp, TILE_FULL);
    parsec_dtd_task_class_add_chore(dtd_tp, unpack_tc, PARSEC_DEV_CPU, mixed_unpack_args);

    parsec_task_class_t *mixed_tcs[4] = { mixed_tc, struct_tc, locals_tc, unpack_tc };
    for( int i = 0; i < 4; i++ ) {
        mixed_insert(dtd_tp, mixed_tcs[i], 0, PARSEC_DEV_CPU, &(mixed_args_t){
            .c = 'a', .s = -7, .twelve = { "abcdefghijk" }, .d = 2.5,
            .x = tile, .ref = &ref_target, .last = 'z',
        });
    }

    parsec_task_class_t *flows_tc = flows_only_task_class_new(dtd_tp, TILE_FULL);
    parsec_dtd_task_class_add_chore(dtd_tp, flows_tc, PARSEC_DEV_CPU, flows_only_body);
    flows_only_insert(dtd_tp, flows_tc, 0, PARSEC_DEV_CPU, &(flows_only_args_t){ .a = tile });

    parsec_task_class_t *scratch_tc = scratch_only_task_class_new(dtd_tp, TILE_FULL);
    parsec_dtd_task_class_add_chore(dtd_tp, scratch_tc, PARSEC_DEV_CPU, scratch_only_body);
    scratch_only_insert(dtd_tp, scratch_tc, 0, PARSEC_DEV_CPU, &(scratch_only_args_t){ 0 });

    parsec_task_class_t *nothing_tc = nothing_task_class_new(dtd_tp, TILE_FULL);
    parsec_dtd_task_class_add_chore(dtd_tp, nothing_tc, PARSEC_DEV_CPU, nothing_body);
    nothing_insert(dtd_tp, nothing_tc, 0, PARSEC_DEV_CPU, &(nothing_args_t){ 0 });

    {
        char a = 'p', e = 'q';
        short b = 3;
        double c = 1.5;
        int d = 9;
        parsec_dtd_insert_task(dtd_tp, plain_body, 0, PARSEC_DEV_CPU, "plain",
                               sizeof(char),   &a, PARSEC_VALUE,
                               sizeof(short),  &b, PARSEC_VALUE,
                               3,              NULL, PARSEC_SCRATCH,
                               sizeof(double), &c, PARSEC_VALUE,
                               5,              NULL, PARSEC_SCRATCH,
                               sizeof(int),    &d, PARSEC_VALUE,
                               sizeof(char),   &e, PARSEC_VALUE,
                               PARSEC_DTD_ARG_END);
    }

    parsec_task_class_t *placed_tc = placed_task_class_new(dtd_tp, TILE_FULL);
    parsec_dtd_task_class_add_chore(dtd_tp, placed_tc, PARSEC_DEV_CPU, placed_body);
    placed_insert(dtd_tp, placed_tc, 0, PARSEC_DEV_CPU, &(placed_args_t){
        .where = (rank_enum_t)rank, .step = 0.25, .a = tile });

    parsec_dtd_data_flush_all(dtd_tp, A);

    rc = parsec_taskpool_wait(dtd_tp);
    PARSEC_CHECK_ERROR(rc, "parsec_taskpool_wait");
    rc = parsec_context_wait(parsec);
    PARSEC_CHECK_ERROR(rc, "parsec_context_wait");

    /* Four mixed tasks add one each, the flows-only one adds ten, the placed
     * one a thousand. */
    CHECK(1114 == *tile_value, "final tile value");

    for( int i = 0; i < 4; i++ ) parsec_dtd_task_class_release(dtd_tp, mixed_tcs[i]);
    parsec_dtd_task_class_release(dtd_tp, flows_tc);
    parsec_dtd_task_class_release(dtd_tp, scratch_tc);
    parsec_dtd_task_class_release(dtd_tp, nothing_tc);
    parsec_dtd_task_class_release(dtd_tp, placed_tc);

    parsec_taskpool_free(dtd_tp);
    parsec_dtd_free_arena_datatype(parsec, TILE_FULL);
    parsec_dtd_data_collection_fini(A);
    free_data(dcA);

    rc = parsec_tests_context_fini(&parsec);
    PARSEC_CHECK_ERROR(rc, "parsec_tests_context_fini");

    return 0 == nb_errors ? 0 : 1;
}
