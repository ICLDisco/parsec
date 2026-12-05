/*
 * Copyright (c) 2026      NVIDIA Corporation.  All rights reserved.
 */

/*
 * Declarations that PARSEC_DTD_DECLARE_TASK_CLASS must reject when the file is
 * compiled, and one that it must accept. Nothing here is linked or run: each
 * CASE_* macro selects one bad declaration, and the matching test checks that
 * compiling it fails with the message that names the mistake, not for some
 * other reason. The case with no macro is the control, and must compile; it
 * is what makes sure a failure above is the declaration's and not the file's.
 */

#include "parsec/runtime.h"
#include "parsec/interfaces/dtd/dtd_task_class_decl.h"

#include <stdint.h>

typedef struct { int rank; } rank_struct_t;
typedef enum { FIRST_RANK = 0 } rank_enum_t;

#if defined(CASE_PROFILE_INFO_ON_VALUE)
/* The runtime would expect a name after the pair, and this list gives none. */
#define BAD_PARAMS(_) _(VALUE, double, d, PARSEC_PROFILE_INFO)
#elif defined(CASE_PROFILE_INFO_ON_FLOW)
#define BAD_PARAMS(_) _(INOUT, double, a, PARSEC_PROFILE_INFO)
#elif defined(CASE_REGION_BITS_ON_FLOW)
/* The arena index is the one given to NAME_task_class_new(). */
#define BAD_PARAMS(_) _(INOUT, double, a, 3)
#elif defined(CASE_PUSHOUT_ON_VALUE)
#define BAD_PARAMS(_) _(VALUE, double, d, PARSEC_PUSHOUT)
#elif defined(CASE_AFFINITY_ON_REF)
#define BAD_PARAMS(_) _(REF, int, r, PARSEC_AFFINITY)
#elif defined(CASE_AFFINITY_ON_SCRATCH)
#define BAD_PARAMS(_) _(SCRATCH, int, s, PARSEC_AFFINITY)
#elif defined(CASE_AFFINITY_ON_FLOAT)
#define BAD_PARAMS(_) _(VALUE, float, r, PARSEC_AFFINITY)
#elif defined(CASE_AFFINITY_ON_WIDE_INTEGER)
#define BAD_PARAMS(_) _(VALUE, int64_t, r, PARSEC_AFFINITY)
#elif defined(CASE_AFFINITY_ON_STRUCT)
#define BAD_PARAMS(_) _(VALUE, rank_struct_t, r, PARSEC_AFFINITY)
#elif defined(CASE_AFFINITY_ON_INFO)
#define BAD_PARAMS(_) _(INFO, double, r, PARSEC_AFFINITY)
#else
/* Accepted: every kind, and every flag where it is allowed. A struct, a
 * double and a pointer-sized value carry no affinity; an int, an unsigned
 * and an enum do. */
#define BAD_PARAMS(_)                                                          \
    _(VALUE,   int,            rank,     PARSEC_AFFINITY)                      \
    _(VALUE,   unsigned,       other,    0              )                      \
    _(VALUE,   rank_enum_t,    kind,     0              )                      \
    _(VALUE,   rank_struct_t,  wrapped,  0              )                      \
    _(VALUE,   double,         d,        0              )                      \
    _(INFO,    double,         step,     0              )                      \
    _(INFO,    int,            where,    PARSEC_AFFINITY)                      \
    _(REF,     int,            r,        0              )                      \
    _(SCRATCH, int,            s,        0              )                      \
    _(INPUT,   double,         in,       PARSEC_DONT_TRACK)                    \
    _(INOUT,   double,         inout,    PARSEC_PUSHOUT | PARSEC_PULLIN)       \
    _(OUTPUT,  double,         out,      0              )
#endif

PARSEC_DTD_DECLARE_TASK_CLASS(bad, BAD_PARAMS);
