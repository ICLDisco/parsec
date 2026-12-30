/*
 * Copyright (c) 2026      NVIDIA Corporation.  All rights reserved.
 */
/**
 * @file
 *
 * Backend datatype module interface.
 *
 * PaRSEC keeps the public parsec_type_* API stable, but the implementation of
 * those routines is provided by the communication backend selected for the
 * process.  This lets an MPI backend keep using MPI datatypes while another
 * backend can provide a different representation.
 *
 * Datatype matching is intentionally not part of this module.  The current
 * parsec_type_match() API is a lightweight compatibility helper and does not
 * require backend-specific layout comparison.
 */
#ifndef PARSEC_DATATYPE_MODULE_H_HAS_BEEN_INCLUDED
#define PARSEC_DATATYPE_MODULE_H_HAS_BEEN_INCLUDED

#include "parsec/parsec_config.h"
#include "parsec/datatype.h"

BEGIN_C_DECLS

/**
 * The datatypes of the backend: MPI datatypes in MPI builds. Without MPI, the
 * predefined datatypes are the small integers below, and a backend gives its
 * derived datatypes values that cannot be confused with them.
 */
#if defined(PARSEC_HAVE_MPI)
typedef MPI_Datatype parsec_datatype_backend_t;
#define PARSEC_DATATYPE_BACKEND_NULL            MPI_DATATYPE_NULL
#define PARSEC_DATATYPE_BACKEND_PACKED          MPI_PACKED
#define PARSEC_DATATYPE_BACKEND_INT             MPI_INT
#define PARSEC_DATATYPE_BACKEND_INT8            MPI_INT8_T
#define PARSEC_DATATYPE_BACKEND_INT16           MPI_INT16_T
#define PARSEC_DATATYPE_BACKEND_INT32           MPI_INT32_T
#define PARSEC_DATATYPE_BACKEND_INT64           MPI_INT64_T
#define PARSEC_DATATYPE_BACKEND_UINT8           MPI_UINT8_T
#define PARSEC_DATATYPE_BACKEND_UINT16          MPI_UINT16_T
#define PARSEC_DATATYPE_BACKEND_UINT32          MPI_UINT32_T
#define PARSEC_DATATYPE_BACKEND_UINT64          MPI_UINT64_T
#define PARSEC_DATATYPE_BACKEND_FLOAT           MPI_FLOAT
#define PARSEC_DATATYPE_BACKEND_DOUBLE          MPI_DOUBLE
#define PARSEC_DATATYPE_BACKEND_LONG_DOUBLE     MPI_LONG_DOUBLE
#define PARSEC_DATATYPE_BACKEND_COMPLEX         MPI_C_COMPLEX
#define PARSEC_DATATYPE_BACKEND_DOUBLE_COMPLEX  MPI_C_DOUBLE_COMPLEX
#else
typedef intptr_t parsec_datatype_backend_t;
#define PARSEC_DATATYPE_BACKEND_NULL            ((intptr_t)0)
#define PARSEC_DATATYPE_BACKEND_INT             ((intptr_t)1)
#define PARSEC_DATATYPE_BACKEND_INT8            ((intptr_t)2)
#define PARSEC_DATATYPE_BACKEND_INT16           ((intptr_t)3)
#define PARSEC_DATATYPE_BACKEND_INT32           ((intptr_t)4)
#define PARSEC_DATATYPE_BACKEND_INT64           ((intptr_t)5)
#define PARSEC_DATATYPE_BACKEND_UINT8           ((intptr_t)6)
#define PARSEC_DATATYPE_BACKEND_UINT16          ((intptr_t)7)
#define PARSEC_DATATYPE_BACKEND_UINT32          ((intptr_t)8)
#define PARSEC_DATATYPE_BACKEND_UINT64          ((intptr_t)9)
#define PARSEC_DATATYPE_BACKEND_FLOAT           ((intptr_t)10)
#define PARSEC_DATATYPE_BACKEND_DOUBLE          ((intptr_t)11)
#define PARSEC_DATATYPE_BACKEND_LONG_DOUBLE     ((intptr_t)12)
#define PARSEC_DATATYPE_BACKEND_COMPLEX         ((intptr_t)13)
#define PARSEC_DATATYPE_BACKEND_DOUBLE_COMPLEX  ((intptr_t)14)
/* a stream of bytes, one beyond the other predefined datatypes */
#define PARSEC_DATATYPE_BACKEND_PACKED          ((intptr_t)15)
#endif  /* defined(PARSEC_HAVE_MPI) */

/**
 * What a parsec_datatype_t points to. The modules see only the datatypes of
 * the backend; the communication engines take them out of the PaRSEC
 * datatypes with parsec_datatype_backend().
 */
struct parsec_datatype_s {
    parsec_datatype_backend_t backend;
    int32_t                   references;  /* 0: predefined, never freed */
};

static inline parsec_datatype_backend_t
parsec_datatype_backend(parsec_datatype_t type)
{
    return (PARSEC_DATATYPE_NULL == type) ? PARSEC_DATATYPE_BACKEND_NULL : type->backend;
}

typedef int (*parsec_datatype_module_size_fn_t)(parsec_datatype_backend_t type,
                                                int *size);
typedef int (*parsec_datatype_module_extent_fn_t)(parsec_datatype_backend_t type,
                                                  ptrdiff_t *lb,
                                                  ptrdiff_t *extent);
typedef int (*parsec_datatype_module_true_extent_fn_t)(parsec_datatype_backend_t type,
                                                       ptrdiff_t *true_lb,
                                                       ptrdiff_t *true_extent);
typedef int (*parsec_datatype_module_free_fn_t)(parsec_datatype_backend_t *type);
typedef int (*parsec_datatype_module_create_contiguous_fn_t)(int count,
                                                             parsec_datatype_backend_t oldtype,
                                                             parsec_datatype_backend_t *newtype);
typedef int (*parsec_datatype_module_create_vector_fn_t)(int count,
                                                         int blocklength,
                                                         int stride,
                                                         parsec_datatype_backend_t oldtype,
                                                         parsec_datatype_backend_t *newtype);
typedef int (*parsec_datatype_module_create_hvector_fn_t)(int count,
                                                          int blocklength,
                                                          ptrdiff_t stride,
                                                          parsec_datatype_backend_t oldtype,
                                                          parsec_datatype_backend_t *newtype);
typedef int (*parsec_datatype_module_create_indexed_fn_t)(int count,
                                                          const int array_of_blocklengths[],
                                                          const int array_of_displacements[],
                                                          parsec_datatype_backend_t oldtype,
                                                          parsec_datatype_backend_t *newtype);
typedef int (*parsec_datatype_module_create_indexed_block_fn_t)(int count,
                                                                int blocklength,
                                                                const int array_of_displacements[],
                                                                parsec_datatype_backend_t oldtype,
                                                                parsec_datatype_backend_t *newtype);
typedef int (*parsec_datatype_module_create_struct_fn_t)(int count,
                                                         const int array_of_blocklengths[],
                                                         const ptrdiff_t array_of_displacements[],
                                                         const parsec_datatype_backend_t array_of_types[],
                                                         parsec_datatype_backend_t *newtype);
typedef int (*parsec_datatype_module_create_resized_fn_t)(parsec_datatype_backend_t oldtype,
                                                          ptrdiff_t lb,
                                                          ptrdiff_t extent,
                                                          parsec_datatype_backend_t *newtype);
typedef int (*parsec_datatype_module_contiguous_fn_t)(parsec_datatype_backend_t type);
typedef int (*parsec_datatype_module_contiguous_in_order_fn_t)(parsec_datatype_backend_t type);
typedef int (*parsec_datatype_module_get_name_fn_t)(parsec_datatype_backend_t type,
                                                    char *name, size_t size);
typedef int (*parsec_datatype_module_set_name_fn_t)(parsec_datatype_backend_t type,
                                                    const char *name);

typedef struct parsec_datatype_module_s {
    parsec_datatype_module_size_fn_t                 size;
    parsec_datatype_module_extent_fn_t               extent;
    parsec_datatype_module_free_fn_t                 free;
    parsec_datatype_module_create_contiguous_fn_t    create_contiguous;
    parsec_datatype_module_create_vector_fn_t        create_vector;
    parsec_datatype_module_create_hvector_fn_t       create_hvector;
    parsec_datatype_module_create_indexed_fn_t       create_indexed;
    parsec_datatype_module_create_indexed_block_fn_t create_indexed_block;
    parsec_datatype_module_create_struct_fn_t        create_struct;
    parsec_datatype_module_create_resized_fn_t       create_resized;
    parsec_datatype_module_contiguous_fn_t           contiguous;
    /* Optional, may be NULL: see parsec_type_contiguous_in_order(). Without
     * it, broadcast forwards of partial payloads are larger. */
    parsec_datatype_module_contiguous_in_order_fn_t  contiguous_in_order;
    /* Optional, may be NULL: parsec_type_true_extent() then reports extent. */
    parsec_datatype_module_true_extent_fn_t          true_extent;
    /* Optional, may be NULL: see parsec_type_get_name(). */
    parsec_datatype_module_get_name_fn_t             get_name;
    /* Optional, may be NULL: see parsec_type_set_name(). */
    parsec_datatype_module_set_name_fn_t             set_name;
} parsec_datatype_module_t;

/**
 * Install the datatype backend used by the public parsec_type_* API.
 *
 * The selected communication component calls this during initialization.  The
 * installed module must remain valid until the communication engine is
 * finalized, at which point parsec_datatype_module_uninstall() removes it.
 */
int parsec_datatype_module_install(const parsec_datatype_module_t *module);

/**
 * Remove the datatype backend installed by the selected communication
 * component, so that no parsec_type_* call can reach the transport once it is
 * finalized. They then fail with PARSEC_ERR_NOT_FOUND, unless the build has a
 * transport-independent fallback.
 */
int parsec_datatype_module_uninstall(void);

END_C_DECLS

#endif  /* PARSEC_DATATYPE_MODULE_H_HAS_BEEN_INCLUDED */
