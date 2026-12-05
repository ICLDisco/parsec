/*
 * Copyright (c) 2026      NVIDIA Corporation.  All rights reserved.
 */

/**
 * PROTOTYPE -- single-declaration DTD task classes.
 *
 * A DTD task currently describes its parameter list three times: once in
 * parsec_dtd_create_task_class(), once at every parsec_dtd_insert_task*()
 * call site, and once in the body's parsec_dtd_unpack_args(). The three
 * lists must agree on order, count and size, and nothing checks that they
 * do -- a mismatch is a silent memcpy of the wrong number of bytes into a
 * caller-supplied void*.
 *
 * This header lets the parameter list be written once, as an X-macro, and
 * generates all three uses from it. Drift between them becomes impossible,
 * and every scalar is type-checked by the compiler at both ends.
 *
 * Usage:
 *
 *   #define ZGEMM_PARAMS(_)                                      \
 *       _(VALUE, int,                 transA, 0              )   \
 *       _(VALUE, dplasma_complex64_t, alpha,  0              )   \
 *       _(INPUT, dplasma_complex64_t, A,      0              )   \
 *       _(INOUT, dplasma_complex64_t, C,      PARSEC_AFFINITY)
 *
 *   PARSEC_DTD_DECLARE_TASK_CLASS(zgemm, ZGEMM_PARAMS);
 *
 * Each entry is (KIND, TYPE, NAME, CLASS_FLAGS):
 *   KIND        one of VALUE, INFO, REF, SCRATCH, INPUT, INOUT, OUTPUT.
 *               INFO is a VALUE that is also saved in the profile of the task
 *               (PARSEC_PROFILE_INFO), under its NAME.
 *   TYPE        the C type of the scalar, or the element type of the tile
 *   NAME        the field name, used identically at insertion and in the body
 *   CLASS_FLAGS flags fixed for every task of the class, e.g. PARSEC_AFFINITY
 *               or PARSEC_DONT_TRACK; 0 for none. See FLAGS below for which
 *               are accepted where.
 *
 *
 * READING THE PARAMETERS BACK
 *
 * Three styles are generated from the same list, and a body picks whichever
 * suits it. They differ only in how much copying they do; all three see the
 * same values.
 *
 *   1. In place, no copy. The by-value parameters are read where the runtime
 *      already put them, and only the data flows are fetched:
 *
 *          const zgemm_values_t *v = zgemm_values(this_task);
 *          zgemm_flows_t         f = zgemm_flows(this_task);
 *          CORE_zgemm(v->transA, ..., f.A, ..., f.C, v->ldc);
 *
 *   2. One struct, copied. Gives a private, mutable copy of everything:
 *
 *          zgemm_body_t task;
 *          zgemm_unpack(this_task, &task);
 *          CORE_zgemm(task.transA, ..., task.A, ...);
 *
 *   3. Bare locals, copied. Reads like the parameter list itself:
 *
 *          PARSEC_DTD_UNPACK_LOCALS(zgemm, ZGEMM_PARAMS, this_task);
 *          CORE_zgemm(transA, transB, m, n, k, alpha, A, lda, ...);
 *
 * Style 1 costs a pointer addition plus one load per flow. Styles 2 and 3 add
 * one load and one store per parameter on top of that; the compiler removes
 * both for any parameter the body does not read.
 *
 * All three hand out a flow as the copy held by the device the task is running
 * on, which is what parsec_dtd_unpack_args() does, so one body source serves
 * the host and an accelerator chore alike.
 *
 *
 * HOW THE IN-PLACE READ IS POSSIBLE
 *
 * The runtime stores the by-value parameters of a task back to back, in
 * declaration order, each starting on a sizeof(void *) boundary and taking as
 * many bytes as the task class declared for it. That block is reachable with
 * parsec_dtd_task_values().
 *
 * So the layout is already a struct; it is simply one the compiler has never
 * been told about. This header tells it: NAME##_values_t is declared with the
 * same fields in the same order, and each field is widened to a multiple of
 * sizeof(void *), which is where the runtime put the next one. The compiler
 * therefore inserts no padding of its own, which is checked, not assumed, by a
 * _Static_assert on the offset of the end of the struct. A field type that
 * needs more than sizeof(void *) alignment (__int128, long double on some
 * targets, an _Alignas(16) struct) cannot be read in place and is rejected at
 * compile time.
 *
 * The sizes handed to the task class are the true sizes of the types, so a
 * class declared here can still be read with parsec_dtd_unpack_args(), shows
 * its values in debug output, and can save a parameter in the profile (kind
 * INFO).
 *
 * NAME##_values_t is for in-place access only. It ends in one extra member, so
 * that the offset of the end of the fields can be checked, and that member makes
 * sizeof(NAME##_values_t) larger than the value block the runtime allocated.
 * Use the pointer from NAME##_values() to read the fields, and never copy the
 * whole struct (assigning it, passing it by value, memcpy of its sizeof): that
 * reads past the end of the block. When a private copy is wanted, use
 * NAME##_unpack(), which copies the fields one by one into a NAME##_body_t, or
 * copy the fields you need. NAME##_values() returns NULL when the class has no
 * by-value parameter, and for a task that is not local to this rank.
 *
 * This is the reason the parameter list has to be written once: the struct the
 * body reads and the sizes the runtime was given come out of the same list, so
 * they cannot disagree.
 *
 *
 * FLAGS
 *
 * The CLASS_FLAGS of an entry are fixed for every task of the class, and what
 * an entry may hold depends on its kind. Anything else is a compile-time error
 * naming the parameter:
 *
 *   INPUT, INOUT, OUTPUT   PARSEC_AFFINITY, PARSEC_DONT_TRACK, PARSEC_PUSHOUT,
 *                          PARSEC_PULLIN
 *   VALUE, INFO            PARSEC_AFFINITY, and then the type must be an integer
 *                          type (or enum) of sizeof(int) bytes, because the
 *                          runtime reads the rank of the task from it as an int
 *   REF, SCRATCH           none
 *
 * The profile and region bits are not flags to be given here: the profile is
 * asked for with the INFO kind, and the arena index is the one given to
 * NAME_task_class_new().
 *
 * The NAME##_flags member of the insertion struct is for the same four flags,
 * applied to a single insertion. It is combined with the class flags, and the
 * low 16 bits are the arena index chosen when the class was created, so a
 * region index put there would be mixed with it: this is checked in debug
 * builds.
 *
 *
 * Known prototype limitations:
 *   - one arena/region index is applied to every flow of the class;
 *   - SCRATCH is fixed-size (sizeof(TYPE)). Runtime-sized scratch needs a
 *     count expression that parsec_dtd_create_task_class() cannot take;
 *   - PARSEC_DTD_UNPACK_LOCALS can be used once per scope: two uses in the
 *     same scope declare the same helper names. Use one of the other two
 *     styles for the second class, or open a block.
 */

#ifndef PARSEC_DTD_TASK_CLASS_DECL_H_HAS_BEEN_INCLUDED
#define PARSEC_DTD_TASK_CLASS_DECL_H_HAS_BEEN_INCLUDED

/* Public API only: this header is installed, and must compile when it is the
 * first thing a translation unit includes. */
#include "parsec/interfaces/dtd/insert_function.h"

#include <assert.h>
#include <stddef.h>
#include <string.h>

BEGIN_C_DECLS

/* The header is meant to be usable from C++ too, where the C11 spellings are
 * not available. */
#if defined(__cplusplus)
#define PARSEC_DTD__STATIC_ASSERT(COND, MSG) static_assert(COND, MSG)
#define PARSEC_DTD__ALIGNOF(TYPE)            alignof(TYPE)
#else
#define PARSEC_DTD__STATIC_ASSERT(COND, MSG) _Static_assert(COND, MSG)
#define PARSEC_DTD__ALIGNOF(TYPE)            _Alignof(TYPE)
#endif

/* The generated functions are expanded into the including file, so a body that
 * reads its parameters in one style leaves the other readers unused. */
#if defined(__GNUC__)
#define PARSEC_DTD__INLINE static inline __attribute__((unused))
#else
#define PARSEC_DTD__INLINE static inline
#endif

/* The runtime starts every by-value parameter on a sizeof(void *) boundary of
 * the value block. NAME##_values_t mirrors that by giving each field a whole
 * number of pointer-sized slots, so no padding is left for the compiler to
 * decide on. */
#define PARSEC_DTD__SLOT_ALIGN     (sizeof(void *))
#define PARSEC_DTD__SLOT_SIZE(TYPE)                                             \
    ((((sizeof(TYPE)) + PARSEC_DTD__SLOT_ALIGN - 1) / PARSEC_DTD__SLOT_ALIGN)   \
     * PARSEC_DTD__SLOT_ALIGN)

/* A field of the value block, named so the body can read it, and widened to
 * the slot size so the struct matches what the runtime laid out. The widening
 * is only in this struct: the size declared to the runtime is sizeof(TYPE). */
#define PARSEC_DTD__SLOT(TYPE, NAME)                                            \
    union { TYPE NAME; char NAME##__slot[PARSEC_DTD__SLOT_SIZE(TYPE)]; };

/*
 * Per-kind dispatch. Each generated construct pastes the kind onto a macro
 * name, so an unsupported kind is a compile error naming the kind rather than
 * a runtime surprise.
 *
 * REF is carried as a by-value pointer: the body wants the pointer, and a
 * pointer copied into the value block is readable in place, whereas one held
 * in the runtime's parameter descriptor is not.
 */

/* Field in the insertion argument struct. The runtime copies sizeof(TYPE)
 * bytes out of it, so it needs no widening. */
#define PARSEC_DTD__ARG_FIELD_VALUE(TYPE, NAME)   TYPE NAME;
#define PARSEC_DTD__ARG_FIELD_INFO(TYPE, NAME)    TYPE NAME;
#define PARSEC_DTD__ARG_FIELD_REF(TYPE, NAME)     TYPE *NAME;
#define PARSEC_DTD__ARG_FIELD_SCRATCH(TYPE, NAME) /* runtime allocated, nothing to pass */
#define PARSEC_DTD__ARG_FIELD_INPUT(TYPE, NAME)   parsec_dtd_tile_t *NAME; int NAME##_flags;
#define PARSEC_DTD__ARG_FIELD_INOUT(TYPE, NAME)   parsec_dtd_tile_t *NAME; int NAME##_flags;
#define PARSEC_DTD__ARG_FIELD_OUTPUT(TYPE, NAME)  parsec_dtd_tile_t *NAME; int NAME##_flags;

/* Field in the value block. Flows are not in it: their address is not known
 * until the task is scheduled. */
#define PARSEC_DTD__VAL_FIELD_VALUE(TYPE, NAME)   PARSEC_DTD__SLOT(TYPE, NAME)
#define PARSEC_DTD__VAL_FIELD_INFO(TYPE, NAME)    PARSEC_DTD__SLOT(TYPE, NAME)
#define PARSEC_DTD__VAL_FIELD_REF(TYPE, NAME)     PARSEC_DTD__SLOT(TYPE *, NAME)
#define PARSEC_DTD__VAL_FIELD_SCRATCH(TYPE, NAME) PARSEC_DTD__SLOT(TYPE, NAME)
#define PARSEC_DTD__VAL_FIELD_INPUT(TYPE, NAME)
#define PARSEC_DTD__VAL_FIELD_INOUT(TYPE, NAME)
#define PARSEC_DTD__VAL_FIELD_OUTPUT(TYPE, NAME)

/* Bytes the kind takes in the value block, slot included. This is what the
 * runtime's layout adds up to, and so what NAME##_values_t must add up to. */
#define PARSEC_DTD__VAL_BYTES_VALUE(TYPE)   PARSEC_DTD__SLOT_SIZE(TYPE)
#define PARSEC_DTD__VAL_BYTES_INFO(TYPE)    PARSEC_DTD__SLOT_SIZE(TYPE)
#define PARSEC_DTD__VAL_BYTES_REF(TYPE)     PARSEC_DTD__SLOT_SIZE(TYPE *)
#define PARSEC_DTD__VAL_BYTES_SCRATCH(TYPE) PARSEC_DTD__SLOT_SIZE(TYPE)
#define PARSEC_DTD__VAL_BYTES_INPUT(TYPE)   0
#define PARSEC_DTD__VAL_BYTES_INOUT(TYPE)   0
#define PARSEC_DTD__VAL_BYTES_OUTPUT(TYPE)  0

/* The copy of a flow that lives on the device the task runs on, same as
 * parsec_dtd_unpack_args() hands out. */
#define PARSEC_DTD__FLOW_PTR(THIS_TASK, FLOW_INDEX) \
    parsec_dtd_task_flow_ptr((THIS_TASK), (FLOW_INDEX))

/* Field in the flows struct, and the fetch that fills it. */
#define PARSEC_DTD__FLOW_FIELD_VALUE(TYPE, NAME)
#define PARSEC_DTD__FLOW_FIELD_INFO(TYPE, NAME)
#define PARSEC_DTD__FLOW_FIELD_REF(TYPE, NAME)
#define PARSEC_DTD__FLOW_FIELD_SCRATCH(TYPE, NAME)
#define PARSEC_DTD__FLOW_FIELD_INPUT(TYPE, NAME)   TYPE *NAME;
#define PARSEC_DTD__FLOW_FIELD_INOUT(TYPE, NAME)   TYPE *NAME;
#define PARSEC_DTD__FLOW_FIELD_OUTPUT(TYPE, NAME)  TYPE *NAME;

#define PARSEC_DTD__FLOW_FETCH_VALUE(TYPE, NAME)
#define PARSEC_DTD__FLOW_FETCH_INFO(TYPE, NAME)
#define PARSEC_DTD__FLOW_FETCH_REF(TYPE, NAME)
#define PARSEC_DTD__FLOW_FETCH_SCRATCH(TYPE, NAME)
#define PARSEC_DTD__FLOW_FETCH_INPUT(TYPE, NAME)                                \
    flows__.NAME = (TYPE *)PARSEC_DTD__FLOW_PTR(this_task, flow__++);
#define PARSEC_DTD__FLOW_FETCH_INOUT(TYPE, NAME)                                \
    PARSEC_DTD__FLOW_FETCH_INPUT(TYPE, NAME)
#define PARSEC_DTD__FLOW_FETCH_OUTPUT(TYPE, NAME)                               \
    PARSEC_DTD__FLOW_FETCH_INPUT(TYPE, NAME)

/* Field in the body struct. A flow is handed to the body as a pointer to the
 * copy that lives on the device the task was scheduled on; a scratch as a
 * pointer to its slot in the task's own value block. */
#define PARSEC_DTD__BODY_FIELD_VALUE(TYPE, NAME)   TYPE NAME;
#define PARSEC_DTD__BODY_FIELD_INFO(TYPE, NAME)    TYPE NAME;
#define PARSEC_DTD__BODY_FIELD_REF(TYPE, NAME)     TYPE *NAME;
#define PARSEC_DTD__BODY_FIELD_SCRATCH(TYPE, NAME) TYPE *NAME;
#define PARSEC_DTD__BODY_FIELD_INPUT(TYPE, NAME)   TYPE *NAME;
#define PARSEC_DTD__BODY_FIELD_INOUT(TYPE, NAME)   TYPE *NAME;
#define PARSEC_DTD__BODY_FIELD_OUTPUT(TYPE, NAME)  TYPE *NAME;

/* Same, read out of the value block and the flows. */
#define PARSEC_DTD__BODY_READ_VALUE(TYPE, NAME)   values__->NAME
#define PARSEC_DTD__BODY_READ_INFO(TYPE, NAME)    values__->NAME
#define PARSEC_DTD__BODY_READ_REF(TYPE, NAME)     values__->NAME
#define PARSEC_DTD__BODY_READ_SCRATCH(TYPE, NAME) &values__->NAME
#define PARSEC_DTD__BODY_READ_INPUT(TYPE, NAME)   flows__.NAME
#define PARSEC_DTD__BODY_READ_INOUT(TYPE, NAME)   flows__.NAME
#define PARSEC_DTD__BODY_READ_OUTPUT(TYPE, NAME)  flows__.NAME

/* Operation type recorded in the task class. */
#define PARSEC_DTD__OP_VALUE    PARSEC_VALUE
#define PARSEC_DTD__OP_INFO     (PARSEC_VALUE | PARSEC_PROFILE_INFO)
#define PARSEC_DTD__OP_REF      PARSEC_VALUE
#define PARSEC_DTD__OP_SCRATCH  PARSEC_SCRATCH
#define PARSEC_DTD__OP_INPUT    PARSEC_INPUT
#define PARSEC_DTD__OP_INOUT    PARSEC_INOUT
#define PARSEC_DTD__OP_OUTPUT   PARSEC_OUTPUT

/* Only flows carry an arena/region index, and only flows are passed by
 * reference rather than occupying a slot in the value block. */
#define PARSEC_DTD__ARENA_VALUE(A)   0
#define PARSEC_DTD__ARENA_INFO(A)    0
#define PARSEC_DTD__ARENA_REF(A)     0
#define PARSEC_DTD__ARENA_SCRATCH(A) 0
#define PARSEC_DTD__ARENA_INPUT(A)   (A)
#define PARSEC_DTD__ARENA_INOUT(A)   (A)
#define PARSEC_DTD__ARENA_OUTPUT(A)  (A)

/* The size declared to the task class is the true size of the value. */
#define PARSEC_DTD__CLASS_SIZE_VALUE(TYPE)   ((int)sizeof(TYPE))
#define PARSEC_DTD__CLASS_SIZE_INFO(TYPE)    ((int)sizeof(TYPE))
#define PARSEC_DTD__CLASS_SIZE_REF(TYPE)     ((int)sizeof(TYPE *))
#define PARSEC_DTD__CLASS_SIZE_SCRATCH(TYPE) ((int)sizeof(TYPE))
#define PARSEC_DTD__CLASS_SIZE_INPUT(TYPE)   ((int)PASSED_BY_REF)
#define PARSEC_DTD__CLASS_SIZE_INOUT(TYPE)   ((int)PASSED_BY_REF)
#define PARSEC_DTD__CLASS_SIZE_OUTPUT(TYPE)  ((int)PASSED_BY_REF)

/* The flags a data flow accepts, whether given to the class or to one
 * insertion. The profile bit and the region and operation bits are deliberately
 * not among them: the first is asked for with the INFO kind, the others are the
 * arena index and the kind of the parameter. */
#define PARSEC_DTD__FLOW_FLAGS                                                  \
    ((int)(PARSEC_AFFINITY | PARSEC_DONT_TRACK | PARSEC_PUSHOUT | PARSEC_PULLIN))

/* Per-insertion flags are combined with the class flags, whose low 16 bits are
 * the arena index. A region index, an operation type or a profile bit put here
 * would be mixed into them. */
static inline int
parsec_dtd__insertion_flags(int flags)
{
    assert(0 == (flags & ~PARSEC_DTD__FLOW_FLAGS));
    return flags;
}

/* The (flags, pointer) pair the insertion vararg list expects. Per-insertion
 * flags exist only for flows; the class-level flags live in the task class. */
#define PARSEC_DTD__INSERT_ARG_VALUE(TYPE, NAME)   PARSEC_DTD_EMPTY_FLAG, &args->NAME,
#define PARSEC_DTD__INSERT_ARG_INFO(TYPE, NAME)    PARSEC_DTD_EMPTY_FLAG, &args->NAME,
#define PARSEC_DTD__INSERT_ARG_REF(TYPE, NAME)     PARSEC_DTD_EMPTY_FLAG, &args->NAME,
#define PARSEC_DTD__INSERT_ARG_SCRATCH(TYPE, NAME) PARSEC_DTD_EMPTY_FLAG, NULL,
#define PARSEC_DTD__INSERT_ARG_INPUT(TYPE, NAME)                                \
    parsec_dtd__insertion_flags(args->NAME##_flags), args->NAME,
#define PARSEC_DTD__INSERT_ARG_INOUT(TYPE, NAME)                                \
    PARSEC_DTD__INSERT_ARG_INPUT(TYPE, NAME)
#define PARSEC_DTD__INSERT_ARG_OUTPUT(TYPE, NAME)                               \
    PARSEC_DTD__INSERT_ARG_INPUT(TYPE, NAME)

/* Whether TYPE is an integer type, which is what a rank is read from. The
 * builtin accepts any complete type, a struct included, so this can be
 * evaluated for every VALUE whether or not it carries an affinity. Integer,
 * character, enumeration and boolean types are classes 1 to 4. Where the
 * builtin does not exist the size alone is checked. */
#if defined(__GNUC__)
#define PARSEC_DTD__IS_INTEGRAL(TYPE)                                           \
    (1 <= __builtin_classify_type(*(TYPE *)0) &&                                \
     4 >= __builtin_classify_type(*(TYPE *)0))
#else
#define PARSEC_DTD__IS_INTEGRAL(TYPE) 1
#endif

/* Compile-time checks on one entry, each naming the parameter. The runtime
 * reads the rank of a task out of a VALUE as an int; out of a REF it would be
 * the low bits of the pointer, and a SCRATCH has no value to read. */
#define PARSEC_DTD__CHECK_BY_VALUE(TYPE, NAME, FLAGS)                           \
    PARSEC_DTD__STATIC_ASSERT(0 == (((int)(FLAGS)) & ~((int)PARSEC_AFFINITY)),  \
        "DTD parameter " #NAME ": a VALUE or INFO accepts only PARSEC_AFFINITY"); \
    PARSEC_DTD__STATIC_ASSERT(0 == (((int)(FLAGS)) & (int)PARSEC_AFFINITY) ||   \
        (sizeof(TYPE) == sizeof(int) && PARSEC_DTD__IS_INTEGRAL(TYPE)),         \
        "DTD parameter " #NAME ": PARSEC_AFFINITY on a VALUE or INFO needs an " \
        "integer type of sizeof(int) bytes, the runtime reads a rank from it");
#define PARSEC_DTD__CHECK_VALUE(TYPE, NAME, FLAGS)                              \
    PARSEC_DTD__CHECK_BY_VALUE(TYPE, NAME, FLAGS)
#define PARSEC_DTD__CHECK_INFO(TYPE, NAME, FLAGS)                               \
    PARSEC_DTD__CHECK_BY_VALUE(TYPE, NAME, FLAGS)
#define PARSEC_DTD__CHECK_REF(TYPE, NAME, FLAGS)                                \
    PARSEC_DTD__STATIC_ASSERT(0 == ((int)(FLAGS)),                              \
        "DTD parameter " #NAME ": a REF accepts no flag");
#define PARSEC_DTD__CHECK_SCRATCH(TYPE, NAME, FLAGS)                            \
    PARSEC_DTD__STATIC_ASSERT(0 == ((int)(FLAGS)),                              \
        "DTD parameter " #NAME ": a SCRATCH accepts no flag");
#define PARSEC_DTD__CHECK_FLOW(TYPE, NAME, FLAGS)                               \
    PARSEC_DTD__STATIC_ASSERT(0 == (((int)(FLAGS)) & ~PARSEC_DTD__FLOW_FLAGS),  \
        "DTD parameter " #NAME ": a data flow accepts only PARSEC_AFFINITY, "   \
        "PARSEC_DONT_TRACK, PARSEC_PUSHOUT and PARSEC_PULLIN");
#define PARSEC_DTD__CHECK_INPUT(TYPE, NAME, FLAGS)  PARSEC_DTD__CHECK_FLOW(TYPE, NAME, FLAGS)
#define PARSEC_DTD__CHECK_INOUT(TYPE, NAME, FLAGS)  PARSEC_DTD__CHECK_FLOW(TYPE, NAME, FLAGS)
#define PARSEC_DTD__CHECK_OUTPUT(TYPE, NAME, FLAGS) PARSEC_DTD__CHECK_FLOW(TYPE, NAME, FLAGS)

/*
 * Per-entry expansions used by PARSEC_DTD_DECLARE_TASK_CLASS.
 */
#define PARSEC_DTD__EMIT_CHECK(KIND, TYPE, NAME, FLAGS) \
    PARSEC_DTD__CHECK_##KIND(TYPE, NAME, FLAGS)

#define PARSEC_DTD__EMIT_ARG_FIELD(KIND, TYPE, NAME, FLAGS) \
    PARSEC_DTD__ARG_FIELD_##KIND(TYPE, NAME)

#define PARSEC_DTD__EMIT_VAL_FIELD(KIND, TYPE, NAME, FLAGS) \
    PARSEC_DTD__VAL_FIELD_##KIND(TYPE, NAME)

#define PARSEC_DTD__EMIT_VAL_BYTES(KIND, TYPE, NAME, FLAGS) \
    + PARSEC_DTD__VAL_BYTES_##KIND(TYPE)

#define PARSEC_DTD__EMIT_FLOW_FIELD(KIND, TYPE, NAME, FLAGS) \
    PARSEC_DTD__FLOW_FIELD_##KIND(TYPE, NAME)

#define PARSEC_DTD__EMIT_FLOW_FETCH(KIND, TYPE, NAME, FLAGS) \
    PARSEC_DTD__FLOW_FETCH_##KIND(TYPE, NAME)

#define PARSEC_DTD__EMIT_BODY_FIELD(KIND, TYPE, NAME, FLAGS) \
    PARSEC_DTD__BODY_FIELD_##KIND(TYPE, NAME)

#define PARSEC_DTD__EMIT_BODY_ASSIGN(KIND, TYPE, NAME, FLAGS) \
    body->NAME = PARSEC_DTD__BODY_READ_##KIND(TYPE, NAME);

/* parsec_dtd_create_task_class() reads (int size, int op) pairs, and a
 * PARSEC_PROFILE_INFO op is followed by the name the value goes by in the
 * profile. */
#define PARSEC_DTD__CLASS_EXTRA_VALUE(NAME)
#define PARSEC_DTD__CLASS_EXTRA_INFO(NAME)    #NAME,
#define PARSEC_DTD__CLASS_EXTRA_REF(NAME)
#define PARSEC_DTD__CLASS_EXTRA_SCRATCH(NAME)
#define PARSEC_DTD__CLASS_EXTRA_INPUT(NAME)
#define PARSEC_DTD__CLASS_EXTRA_INOUT(NAME)
#define PARSEC_DTD__CLASS_EXTRA_OUTPUT(NAME)

#define PARSEC_DTD__EMIT_CLASS_ARG(KIND, TYPE, NAME, FLAGS)                \
    PARSEC_DTD__CLASS_SIZE_##KIND(TYPE),                                   \
    PARSEC_DTD__OP_##KIND | (FLAGS) | PARSEC_DTD__ARENA_##KIND(arena_index), \
    PARSEC_DTD__CLASS_EXTRA_##KIND(NAME)

#define PARSEC_DTD__EMIT_INSERT_ARG(KIND, TYPE, NAME, FLAGS) \
    PARSEC_DTD__INSERT_ARG_##KIND(TYPE, NAME)

#define PARSEC_DTD__EMIT_COUNT(KIND, TYPE, NAME, FLAGS) +1

/* One typed local per parameter. The cast to void keeps a parameter the body
 * happens not to read from drawing an unused-variable warning. */
#define PARSEC_DTD__EMIT_LOCAL(KIND, TYPE, NAME, FLAGS)                         \
    PARSEC_DTD__BODY_FIELD_##KIND(TYPE, NAME)                                   \
    NAME = PARSEC_DTD__BODY_READ_##KIND(TYPE, NAME);                            \
    (void)NAME;

/**
 * Declare one local per parameter, with the type taken from the parameter
 * list, and read them out of the task. For bodies that would rather say
 * `alpha` than `task.alpha`; NAME##_unpack() with an explicit NAME##_body_t
 * is otherwise equivalent.
 *
 *   int zgemm_body(parsec_execution_stream_t *es, parsec_task_t *this_task)
 *   {
 *       PARSEC_DTD_UNPACK_LOCALS(zgemm, ZGEMM_PARAMS, this_task);
 *       CORE_zgemm(transA, transB, m, n, k, alpha, A, lda, ...);
 *   }
 */
#define PARSEC_DTD_UNPACK_LOCALS(NAME, PARAMS, THIS_TASK)                       \
    NAME##_values_t *values__ = NAME##_values(THIS_TASK);                       \
    NAME##_flows_t   flows__  = NAME##_flows(THIS_TASK);                        \
    (void)values__; (void)flows__;                                              \
    PARAMS(PARSEC_DTD__EMIT_LOCAL)

/**
 * Generate the argument structs, the task-class constructor, the typed
 * insertion function and the three readers for task class NAME.
 */
#define PARSEC_DTD_DECLARE_TASK_CLASS(NAME, PARAMS)                             \
                                                                                \
enum { NAME##_NB_PARAMS = (0 PARAMS(PARSEC_DTD__EMIT_COUNT)) };                 \
                                                                                \
PARAMS(PARSEC_DTD__EMIT_CHECK)                                                  \
                                                                                \
/* None of the structs below may be empty: ISO C does not allow it, and C++     \
 * gives it a size of 1. Each could be, depending on the parameter list (a      \
 * class with only scratch has nothing to pass at insertion, one with only      \
 * flows has no by-value field). The extra member comes last, so it moves no    \
 * field. */                                                                    \
typedef struct NAME##_args_s {                                                  \
    PARAMS(PARSEC_DTD__EMIT_ARG_FIELD)                                          \
    char NAME##__at_least_one_member;                                           \
} NAME##_args_t;                                                                \
                                                                                \
typedef struct NAME##_values_s {                                                \
    PARAMS(PARSEC_DTD__EMIT_VAL_FIELD)                                          \
    char NAME##__end; /* marks the end of the fields, see the asserts below */   \
} NAME##_values_t;                                                              \
                                                                                \
typedef struct NAME##_flows_s {                                                 \
    PARAMS(PARSEC_DTD__EMIT_FLOW_FIELD)                                         \
    char NAME##__at_least_one_member;                                           \
} NAME##_flows_t;                                                               \
                                                                                \
typedef struct NAME##_body_s {                                                  \
    PARAMS(PARSEC_DTD__EMIT_BODY_FIELD)                                         \
    char NAME##__at_least_one_member;                                           \
} NAME##_body_t;                                                                \
                                                                                \
PARSEC_DTD__INLINE parsec_task_class_t *                                        \
NAME##_task_class_new(parsec_taskpool_t *tp, int arena_index)                    \
{                                                                               \
    /* The arena index is the low 16 bits of the operation word, and anything */\
    /* above them is a flag that would be set by accident. */                    \
    assert(0 == (arena_index & ~PARSEC_GET_REGION_INFO));                       \
    (void)arena_index; /* a task class with no data flow has no use for it */    \
    return parsec_dtd_create_task_class(tp, #NAME,                              \
                                        PARAMS(PARSEC_DTD__EMIT_CLASS_ARG)      \
                                        PARSEC_DTD_ARG_END);                    \
}                                                                               \
                                                                                \
PARSEC_DTD__INLINE void                                                         \
NAME##_insert(parsec_taskpool_t *tp, parsec_task_class_t *tc,                   \
              int priority, int device_type, const NAME##_args_t *args)         \
{                                                                               \
    (void)args; /* a class with no parameter has nothing to read from it */      \
    parsec_dtd_insert_task_with_task_class(tp, tc, priority, device_type,       \
                                          PARAMS(PARSEC_DTD__EMIT_INSERT_ARG)   \
                                          PARSEC_DTD_ARG_END);                  \
}                                                                               \
                                                                                \
/* The by-value parameters, where the runtime already put them. */              \
PARSEC_DTD__INLINE NAME##_values_t *                                            \
NAME##_values(parsec_task_t *this_task)                                         \
{                                                                               \
    return (NAME##_values_t *)parsec_dtd_task_values(this_task);                \
}                                                                               \
                                                                                \
/* The data copies on the device the task was scheduled on. */                  \
PARSEC_DTD__INLINE NAME##_flows_t                                               \
NAME##_flows(const parsec_task_t *this_task)                                    \
{                                                                               \
    NAME##_flows_t flows__;                                                     \
    int flow__ = 0; (void)flow__; (void)this_task;                              \
    memset(&flows__, 0, sizeof(flows__));                                       \
    PARAMS(PARSEC_DTD__EMIT_FLOW_FETCH)                                         \
    return flows__;                                                             \
}                                                                               \
                                                                                \
PARSEC_DTD__INLINE void                                                         \
NAME##_unpack(parsec_task_t *this_task, NAME##_body_t *body)                    \
{                                                                               \
    NAME##_values_t *values__ = NAME##_values(this_task);                       \
    NAME##_flows_t   flows__  = NAME##_flows(this_task);                        \
    (void)values__; (void)flows__; (void)body;                                  \
    PARAMS(PARSEC_DTD__EMIT_BODY_ASSIGN)                                        \
}                                                                               \
                                                                                \
/* If the compiler laid NAME##_values_t out with any padding of its own, it no  \
 * longer describes the value block and every field past the padding would be   \
 * read from the wrong offset. */                                               \
PARSEC_DTD__STATIC_ASSERT(offsetof(NAME##_values_t, NAME##__end) ==             \
        (0 PARAMS(PARSEC_DTD__EMIT_VAL_BYTES)),                                 \
        "DTD task class " #NAME ": the generated value struct does not "        \
        "match the layout of the runtime's value block");                       \
                                                                                \
/* The value block is only sizeof(void *)-aligned. A field that needs more      \
 * would be read misaligned however its size works out. */                      \
PARSEC_DTD__STATIC_ASSERT(                                                      \
        PARSEC_DTD__ALIGNOF(NAME##_values_t) <= PARSEC_DTD__SLOT_ALIGN,         \
        "DTD task class " #NAME ": a by-value parameter needs more "            \
        "alignment than the runtime's value block provides");                   \
                                                                                \
PARSEC_DTD__STATIC_ASSERT(NAME##_NB_PARAMS <= PARSEC_DTD_MAX_PARAMS,            \
        "DTD task class " #NAME " declares too many parameters")

END_C_DECLS

#endif /* PARSEC_DTD_TASK_CLASS_DECL_H_HAS_BEEN_INCLUDED */
