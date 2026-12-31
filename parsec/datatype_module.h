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

/** A run of contiguous bytes of one element of a datatype. */
typedef struct parsec_type_segment_s {
    ptrdiff_t displacement;  /**< from the start of the element */
    size_t    length;
} parsec_type_segment_t;

typedef int (*parsec_datatype_module_segments_fn_t)(parsec_datatype_t type, int max_segments,
                                                    parsec_type_segment_t **segments,
                                                    int *nb_segments);
typedef int (*parsec_datatype_module_size_fn_t)(parsec_datatype_t type,
                                                int *size);
typedef int (*parsec_datatype_module_extent_fn_t)(parsec_datatype_t type,
                                                  ptrdiff_t *lb,
                                                  ptrdiff_t *extent);
typedef int (*parsec_datatype_module_true_extent_fn_t)(parsec_datatype_t type,
                                                       ptrdiff_t *true_lb,
                                                       ptrdiff_t *true_extent);
typedef int (*parsec_datatype_module_free_fn_t)(parsec_datatype_t *type);
typedef int (*parsec_datatype_module_create_contiguous_fn_t)(int count,
                                                             parsec_datatype_t oldtype,
                                                             parsec_datatype_t *newtype);
typedef int (*parsec_datatype_module_create_vector_fn_t)(int count,
                                                         int blocklength,
                                                         int stride,
                                                         parsec_datatype_t oldtype,
                                                         parsec_datatype_t *newtype);
typedef int (*parsec_datatype_module_create_hvector_fn_t)(int count,
                                                          int blocklength,
                                                          ptrdiff_t stride,
                                                          parsec_datatype_t oldtype,
                                                          parsec_datatype_t *newtype);
typedef int (*parsec_datatype_module_create_indexed_fn_t)(int count,
                                                          const int array_of_blocklengths[],
                                                          const int array_of_displacements[],
                                                          parsec_datatype_t oldtype,
                                                          parsec_datatype_t *newtype);
typedef int (*parsec_datatype_module_create_indexed_block_fn_t)(int count,
                                                                int blocklength,
                                                                const int array_of_displacements[],
                                                                parsec_datatype_t oldtype,
                                                                parsec_datatype_t *newtype);
typedef int (*parsec_datatype_module_create_struct_fn_t)(int count,
                                                         const int array_of_blocklengths[],
                                                         const ptrdiff_t array_of_displacements[],
                                                         const parsec_datatype_t array_of_types[],
                                                         parsec_datatype_t *newtype);
typedef int (*parsec_datatype_module_create_resized_fn_t)(parsec_datatype_t oldtype,
                                                          ptrdiff_t lb,
                                                          ptrdiff_t extent,
                                                          parsec_datatype_t *newtype);
typedef int (*parsec_datatype_module_contiguous_fn_t)(parsec_datatype_t type);
typedef int (*parsec_datatype_module_contiguous_in_order_fn_t)(parsec_datatype_t type);
typedef int (*parsec_datatype_module_get_name_fn_t)(parsec_datatype_t type,
                                                    char *name, size_t size);
typedef int (*parsec_datatype_module_set_name_fn_t)(parsec_datatype_t type,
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
    /* Optional, may be NULL: see parsec_type_segments(). */
    parsec_datatype_module_segments_fn_t             segments;
} parsec_datatype_module_t;

/**
 * The runs of contiguous bytes of one element of @p type, in the order its
 * bytes are packed. @p segments is allocated, and the caller frees it.
 *
 * @return PARSEC_ERR_NOT_SUPPORTED when the backend cannot tell, or when there
 *         are more than @p max_segments of them.
 */
int parsec_type_segments(parsec_datatype_t type, int max_segments,
                         parsec_type_segment_t **segments, int *nb_segments);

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
