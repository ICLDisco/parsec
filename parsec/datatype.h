/*
 * Copyright (c) 2015-2021 The University of Tennessee and The University
 *                         of Tennessee Research Foundation.  All rights
 *                         reserved.
 * Copyright (c) 2026      NVIDIA Corporation.  All rights reserved.
 */

#ifndef PARSEC_DATATYPE_H_HAS_BEEN_INCLUDED
#define PARSEC_DATATYPE_H_HAS_BEEN_INCLUDED

#include "parsec/parsec_config.h"
#include "parsec/constants.h"
#if defined(PARSEC_HAVE_MPI)
#include <mpi.h>

/**
 *  @defgroup parsec_internal_datatype Datatype portability
 *  @ingroup parsec_internal
 *    The Datatype portability group defines an abstract API that
 *    allows to define basic data types on top of a variety of
 *    communication and data movement engines.
 *  @{
 */

#define PARSEC_DATATYPE_NULL  MPI_DATATYPE_NULL
#define PARSEC_DATATYPE_PACKED  MPI_PACKED
typedef MPI_Datatype parsec_datatype_t;

#define parsec_datatype_int_t              MPI_INT
#define parsec_datatype_int8_t             MPI_INT8_T
#define parsec_datatype_int16_t            MPI_INT16_T
#define parsec_datatype_int32_t            MPI_INT32_T
#define parsec_datatype_int64_t            MPI_INT64_T
#define parsec_datatype_uint8_t            MPI_UINT8_T
#define parsec_datatype_uint16_t           MPI_UINT16_T
#define parsec_datatype_uint32_t           MPI_UINT32_T
#define parsec_datatype_uint64_t           MPI_UINT64_T
#define parsec_datatype_float_t            MPI_FLOAT
#define parsec_datatype_double_t           MPI_DOUBLE
#define parsec_datatype_long_double_t      MPI_LONG_DOUBLE
#define parsec_datatype_complex_t          MPI_C_COMPLEX
#define parsec_datatype_double_complex_t   MPI_C_DOUBLE_COMPLEX

#else  /* !defined(PARSEC_HAVE_MPI) */

#define PARSEC_DATATYPE_NULL  ((intptr_t)NULL)
/* Not NULL, which the matching of datatypes would take for "no datatype": the
 * handle of a stream of bytes, one beyond the predefined types below. */
#define PARSEC_DATATYPE_PACKED  ((intptr_t)15)
typedef intptr_t  parsec_datatype_t;

#define parsec_datatype_int_t              1
#define parsec_datatype_int8_t             2
#define parsec_datatype_int16_t            3
#define parsec_datatype_int32_t            4
#define parsec_datatype_int64_t            5
#define parsec_datatype_uint8_t            6
#define parsec_datatype_uint16_t           7
#define parsec_datatype_uint32_t           8
#define parsec_datatype_uint64_t           9
#define parsec_datatype_float_t            10
#define parsec_datatype_double_t           11
#define parsec_datatype_long_double_t      12
#define parsec_datatype_complex_t          13
#define parsec_datatype_double_complex_t   14

#endif  /* !defined(PARSEC_HAVE_MPI) */

BEGIN_C_DECLS

/**
 * Datatype portability API used by communication and data-movement engines.
 *
 * The public parsec_type_* functions are stable entry points.  Their
 * implementation is selected by the active communication backend, so MPI builds
 * can keep MPI datatypes while other transports can provide another
 * representation.
 *
 * The backend owns the datatype representation, so these routines are only
 * usable between parsec_init() and parsec_fini(). Building datatypes or arenas
 * before, or releasing them after, fails with PARSEC_ERR_NOT_FOUND.
 */
int parsec_type_size(parsec_datatype_t type,
                     int *size);
PARSEC_DECLSPEC int parsec_type_extent(parsec_datatype_t type, ptrdiff_t *lb, ptrdiff_t *extent);
/**
 * Bounds of the bytes one element of a datatype actually touches, which a
 * resized type can put outside [lb, lb + extent): count elements starting at
 * buf touch [buf + true_lb, buf + (count - 1) * extent + true_lb + true_extent).
 * A backend that does not provide it reports the extent instead.
 */
int parsec_type_true_extent(parsec_datatype_t type, ptrdiff_t *true_lb, ptrdiff_t *true_extent);

/**
 * A datatype can have several owners, each holding a reference:
 * parsec_type_retain() adds one, and parsec_type_free() drops one and frees
 * the datatype with the last. A datatype nobody retained has a single owner,
 * and parsec_type_free() frees it right away.
 *
 * parsec_type_get_shared() returns, with one more reference, the datatype
 * registered under key, or builds it with create and registers it. The keys
 * are compared byte by byte. Two threads can build the datatype of a new key
 * at the same time: one datatype is kept, and the other freed. Sharing
 * one datatype between the users of equal layouts matters: PaRSEC decides
 * whether to reshape a data by comparing datatypes.
 */
int parsec_type_free(parsec_datatype_t* type);
int parsec_type_retain(parsec_datatype_t type);
int parsec_type_get_shared(parsec_datatype_t *type, const void *key, size_t key_size,
                           int (*create)(parsec_datatype_t *type, const void *key));
int parsec_type_create_contiguous(int count,
                                  parsec_datatype_t oldtype,
                                  parsec_datatype_t* newtype );
int parsec_type_create_vector(int count,
                              int blocklength,
                              int stride,
                              parsec_datatype_t oldtype,
                              parsec_datatype_t* newtype );
int parsec_type_create_hvector(int count,
                               int blocklength,
                               ptrdiff_t stride,
                               parsec_datatype_t oldtype,
                               parsec_datatype_t* newtype );
int parsec_type_create_indexed(int count,
                               const int array_of_blocklengths[],
                               const int array_of_displacements[],
                               parsec_datatype_t oldtype,
                               parsec_datatype_t *newtype);
int parsec_type_create_indexed_block(int count,
                                     int blocklength,
                                     const int array_of_displacements[],
                                     parsec_datatype_t oldtype,
                                     parsec_datatype_t *newtype);
int parsec_type_create_struct(int count,
                              const int array_of_blocklengths[],
                              const ptrdiff_t array_of_displacements[],
                              const parsec_datatype_t array_of_types[],
                              parsec_datatype_t *newtype);
int parsec_type_create_resized(parsec_datatype_t oldtype,
                               ptrdiff_t lb,
                               ptrdiff_t extent,
                               parsec_datatype_t *newtype);

/**
 * Routine to check if two datatypes represent the same data extraction.
 * @param[in] parsec_datatype_t datatype
 * @param[in] parsec_datatype_t datatype
 * @return PARSEC_SUCCESS if the two datatypes matches, PARSEC_ERROR otherwise.
 */
int parsec_type_match(parsec_datatype_t dtt1,
                      parsec_datatype_t dtt2);

/**
 * Routine to check if a datatype is contiguous.
 * @param[in] parsec_datatype_t datatype
 * @return PARSEC_SUCCESS if the selected backend recognizes it as contiguous,
 *         PARSEC_ERROR otherwise.
 */
int parsec_type_contiguous(parsec_datatype_t dtt);

/**
 * Routine to check if one element of a datatype is contiguous in order: its
 * data is the bytes [0, size) of the element, with no gaps, and its typemap
 * visits them in increasing address order. Packing such an element copies its
 * first size bytes as they are, so the first N bytes of a message received
 * into it are its first N bytes in memory.
 *
 * This is stronger than parsec_type_contiguous(), which only looks at how the
 * type was built, and size, lb and extent cannot tell it either: a transposed
 * tile (an hvector of strided columns) has no gaps, lb == 0 and
 * extent == size, but visits memory out of order, so a partial receive into it
 * is scattered over the tile.
 *
 * Only one element is checked. count elements are contiguous in order if, in
 * addition, the extent is the size.
 *
 * A backend may leave this check out of its datatype module. Callers must
 * treat anything but PARSEC_SUCCESS as "not known to be", so a false negative
 * may cost them work but never correctness.
 * @param[in] parsec_datatype_t datatype
 * @return PARSEC_SUCCESS if the selected backend can prove it,
 *         PARSEC_ERR_NOT_SUPPORTED if the backend does not implement the check,
 *         PARSEC_ERROR otherwise, including when it cannot tell.
 */
int parsec_type_contiguous_in_order(parsec_datatype_t dtt);

/**
 * Routine to name a datatype in a message meant for a human, a debug trace for
 * instance. The name is whatever the selected backend knows the type by. When
 * it has none to offer, or no backend is installed, the name is the handle in
 * hexadecimal. In every case @p name receives a NUL-terminated string, so the
 * result may be ignored when the name is all that matters.
 * @param[in]  type datatype
 * @param[out] name buffer that receives the name
 * @param[in]  size size of name, in bytes, at least 1
 * @return PARSEC_SUCCESS if the backend named the type,
 *         PARSEC_ERR_NOT_SUPPORTED if name holds the handle instead.
 */
int parsec_type_get_name(parsec_datatype_t type, char *name, size_t size);

/**
 * Routine to give a datatype a name, which parsec_type_get_name() then returns.
 * It is a help for debugging and no more: a backend that cannot keep names
 * ignores the request, and one with a limit on their length keeps the front of
 * the name.
 * @param[in] type datatype
 * @param[in] name NUL-terminated name
 * @return PARSEC_SUCCESS if the backend kept the name,
 *         PARSEC_ERR_NOT_SUPPORTED if it did not, which is not worth reporting.
 */
int parsec_type_set_name(parsec_datatype_t type, const char *name);
END_C_DECLS

/** @} */

#endif  /* PARSEC_DATATYPE_H_HAS_BEEN_INCLUDED */
