/*
 * Copyright (c) 2026      The University of Tennessee and The University
 *                         of Tennessee Research Foundation.  All rights
 *                         reserved.
 */

#ifndef PARSEC_INDEX_H_HAS_BEEN_INCLUDED
#define PARSEC_INDEX_H_HAS_BEEN_INCLUDED

/**
 * The integer types of task parameters, tile indices and task counts.
 *
 * Without PARSEC_64BIT_INDICES they are the 32-bit types PaRSEC has always
 * used. With it, they are 64-bit, so that an application can have more than
 * INT_MAX tiles in one dimension and more than INT32_MAX tasks on a rank;
 * everything built on PaRSEC must then use the same setting.
 *
 * - parsec_index_t: a task parameter (parsec_assignment_t.value), a tile
 *   index, a tile count per dimension. PARSEC_INDEX_PRI prints one.
 * - parsec_task_count_t: the number of tasks of a taskpool on this rank.
 *   PARSEC_TASK_COUNT_PRI prints one.
 *
 * The other macros are what the PTG compiler emits, so that generated code
 * reads the same whatever the setting.
 */

#include "parsec/parsec_config.h"
#include <stdint.h>
#include <inttypes.h>
#include <limits.h>

#if defined(PARSEC_64BIT_INDICES)
typedef int64_t parsec_index_t;
#define PARSEC_INDEX_PRI               PRId64
#define PARSEC_INDEX_MIN               INT64_MIN
#define PARSEC_INDEX_MAX               INT64_MAX
#define PARSEC_INDEX_PROF_TYPE         "int64_t"
#define PARSEC_INDEX_RETURN_TYPE       PARSEC_RETURN_TYPE_INT64
#define PARSEC_INDEX_INLINE_FUNC       inline_func_int64

typedef int64_t parsec_task_count_t;
#define PARSEC_TASK_COUNT_PRI          PRId64
#define PARSEC_TASK_COUNT_MIN          INT64_MIN
#define PARSEC_TASK_COUNT_MAX          INT64_MAX
/* a task count as the unsigned int size hint of a hash table */
#define PARSEC_TASK_COUNT_HINT(N)      (((N) > (parsec_task_count_t)UINT_MAX) ? UINT_MAX : (unsigned int)(N))
#else
typedef int parsec_index_t;
#define PARSEC_INDEX_PRI               "d"
#define PARSEC_INDEX_MIN               INT_MIN
#define PARSEC_INDEX_MAX               INT_MAX
#define PARSEC_INDEX_PROF_TYPE         "int32_t"
#define PARSEC_INDEX_RETURN_TYPE       PARSEC_RETURN_TYPE_INT32
#define PARSEC_INDEX_INLINE_FUNC       inline_func_int32

typedef int32_t parsec_task_count_t;
#define PARSEC_TASK_COUNT_PRI          PRId32
#define PARSEC_TASK_COUNT_MIN          INT32_MIN
#define PARSEC_TASK_COUNT_MAX          INT32_MAX
#define PARSEC_TASK_COUNT_HINT(N)      (N)
#endif  /* defined(PARSEC_64BIT_INDICES) */

/**
 * PARSEC_INDEX_DIV(M, B) and PARSEC_INDEX_MOD(M, B): M / B and M % B for a
 * tile index M and a positive int B (a grid size, a cyclicity), as the data
 * collections compute them on every call. With PARSEC_64BIT_INDICES, M is
 * 64-bit, and a 64-bit division costs several times a 32-bit one on many x86
 * cores, so they divide in 32 bits when M is in [0, UINT32_MAX], as it nearly
 * always is. PARSEC_INDEX_MOD gives an int. Without the option they are M / B
 * and M % B.
 */
#if defined(PARSEC_64BIT_INDICES)
static inline parsec_index_t parsec_index_div(parsec_index_t m, int b)
{
    if( PARSEC_LIKELY((uint64_t)m <= UINT32_MAX) ) {
        return (parsec_index_t)((uint32_t)m / (uint32_t)b);
    }
    return m / b;
}
static inline int parsec_index_mod(parsec_index_t m, int b)
{
    if( PARSEC_LIKELY((uint64_t)m <= UINT32_MAX) ) {
        return (int)((uint32_t)m % (uint32_t)b);
    }
    return (int)(m % b);
}
#define PARSEC_INDEX_DIV(M, B) parsec_index_div((M), (B))
#define PARSEC_INDEX_MOD(M, B) parsec_index_mod((M), (B))
#else
#define PARSEC_INDEX_DIV(M, B) ((M) / (B))
#define PARSEC_INDEX_MOD(M, B) ((M) % (B))
#endif  /* defined(PARSEC_64BIT_INDICES) */

#endif  /* PARSEC_INDEX_H_HAS_BEEN_INCLUDED */
