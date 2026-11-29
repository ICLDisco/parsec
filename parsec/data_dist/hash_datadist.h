/*
 * Copyright (c) 2009-2017 The University of Tennessee and The University
 *                         of Tennessee Research Foundation.  All rights
 *                         reserved.
 */

#ifndef HASH_DATATIST_H
#define HASH_DATATIST_H

#include "parsec/parsec_config.h"

#include <stdarg.h>
#include <assert.h>
#include <inttypes.h>

#include "parsec/data_distribution.h"
#include "parsec/data_internal.h"

BEGIN_C_DECLS

/**
 * The key and the size of an element: 32-bit, or with
 * PARSEC_TILED_MATRIX_64BIT, a full parsec_data_key_t and a size_t.
 * PARSEC_HASH_DATADIST_KEY_PRI and PARSEC_HASH_DATADIST_SIZE_PRI print them.
 */
#if defined(PARSEC_TILED_MATRIX_64BIT)
typedef parsec_data_key_t parsec_hash_datadist_key_t;
typedef size_t            parsec_hash_datadist_size_t;
#define PARSEC_HASH_DATADIST_KEY_PRI  PRIu64
#define PARSEC_HASH_DATADIST_SIZE_PRI "zu"
#else
typedef uint32_t          parsec_hash_datadist_key_t;
typedef uint32_t          parsec_hash_datadist_size_t;
#define PARSEC_HASH_DATADIST_KEY_PRI  "u"
#define PARSEC_HASH_DATADIST_SIZE_PRI "u"
#endif  /* defined(PARSEC_TILED_MATRIX_64BIT) */

typedef struct parsec_hash_datadist_entry_s {
    parsec_hash_datadist_key_t  key;  /**< Unique key */
    parsec_data_t *data; /**< pointer to data meta information (if allocated) */
    /* User's parameters */
    void         *actual_data;
    int           rank;
    int           vpid;
    parsec_hash_datadist_size_t size;
    struct parsec_hash_datadist_entry_s *next; /**< Next entry with the same hash */
} parsec_hash_datadist_entry_t;

typedef struct parsec_hash_datadist_s {
    parsec_data_collection_t super;
    uint32_t hash_size;
    parsec_hash_datadist_entry_t **hash;
} parsec_hash_datadist_t;

/**
 * @FILE Interface for a hash-based PaRSEC data distribution.
 *
 * Usage:
 *  - Create the hash-based structure with parsec_hash_datadist_create
 *  - Add each data element one after the other using parsec_hash_datadist_set_data
 *    Each MPI rank must add each key at least with the rank. 
 *    data pointer and vpid must be defined only for the local node.
 *  - PaRSEC uses the data distribution
 *  - Destroy the structure with parsec_hash_datadist_destroy
 */

/**
 * @PARAM [IN] np: the number of MPI ranks on which that data is distributed
 * @PARAM [IN] myrank: the rank of the calling process
 *
 * @RETURN the newly hash datadist (empty)
 */
parsec_hash_datadist_t *parsec_hash_datadist_create(int np, int myrank);

/**
 * @PARAM [IN] d: the datadist to destroy
 */
void parsec_hash_datadist_destroy(parsec_hash_datadist_t *d);

/**
 * @PARAM [INOUT] d: hash datadist on which we are adding a new data element
 * @PARAM [IN] actual_data: pointer to the memory area that hold the data
 *                          actual_data is NULL iff rank != myrank
 * @PARAM [IN] key: unique key to find the data (if the JDF writes A(x), x is the key)
 * @PARAM [IN] vpid: the vpid that hosts this data (undefined iff rank != myrank)
 * @PARAM [IN] rank: the rank that hosts this data
 * @PARAM [IN] size: the size in bytes of this data element
 */
void parsec_hash_datadist_set_data(parsec_hash_datadist_t *d, void *actual_data, parsec_hash_datadist_key_t key,
                                   int vpid, int rank, parsec_hash_datadist_size_t size);

END_C_DECLS

#endif /* HASH_DATATIST_H */
