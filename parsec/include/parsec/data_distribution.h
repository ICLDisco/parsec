/*
 * Copyright (c) 2010-2021 The University of Tennessee and The University
 *                         of Tennessee Research Foundation.  All rights
 *                         reserved.
 */


#ifndef _PARSEC_DATA_DISTRIBUTION_H_
#define _PARSEC_DATA_DISTRIBUTION_H_

#include "parsec/data.h"
#include "parsec/class/parsec_hash_table.h"
#include "parsec/datatype.h"
#include "parsec/parsec_index.h"

BEGIN_C_DECLS

struct parsec_device_module_s;
typedef int (*parsec_memory_region_management_f)(parsec_data_collection_t*, struct parsec_device_module_s*);

typedef uint8_t parsec_memory_registration_status_t;
#define    PARSEC_MEMORY_STATUS_UNREGISTERED      ((parsec_memory_registration_status_t)0x0)
#define    PARSEC_MEMORY_STATUS_REGISTERED        ((parsec_memory_registration_status_t)0x1)

typedef uint64_t parsec_dc_key_t;

#if defined(PARSEC_64BIT_INDICES)
/**
 * The typed calls of a data collection, with PARSEC_64BIT_INDICES.
 *
 * The variadic calls (data_key, rank_of, data_of, vpid_of) read the indices
 * of a data as int, and stay so. A collection that can have more than
 * INT_MAX tiles in one dimension also registers typed calls, which take the
 * nb indices of a data (at most PARSEC_DC_MAX_INDICES) as parsec_index_t,
 * with parsec_data_collection_set_idx(). The runtime, the PTG compiler and
 * the PaRSEC collections call a collection through the PARSEC_DC_* macros
 * below: they use the typed call while its variadic twin is still in place,
 * and otherwise (a collection without typed calls, or a wrapper that has
 * replaced a variadic call) call the variadic one, after checking that every
 * index fits an int.
 */
#define PARSEC_DC_MAX_INDICES 8
typedef parsec_data_key_t (*parsec_dc_data_key_idx_fn_t)(parsec_data_collection_t *d, int nb, const parsec_index_t *idx);
typedef uint32_t          (*parsec_dc_rank_of_idx_fn_t)(parsec_data_collection_t *d, int nb, const parsec_index_t *idx);
typedef parsec_data_t*    (*parsec_dc_data_of_idx_fn_t)(parsec_data_collection_t *d, int nb, const parsec_index_t *idx);
typedef int32_t           (*parsec_dc_vpid_of_idx_fn_t)(parsec_data_collection_t *d, int nb, const parsec_index_t *idx);

typedef struct parsec_dc_idx_calls_s {
    parsec_dc_data_key_idx_fn_t data_key;
    parsec_dc_rank_of_idx_fn_t  rank_of;
    parsec_dc_data_of_idx_fn_t  data_of;
    parsec_dc_vpid_of_idx_fn_t  vpid_of;
    /* the variadic calls the typed ones were registered with */
    parsec_data_key_t (*data_key_v)(parsec_data_collection_t *d, ...);
    uint32_t          (*rank_of_v)(parsec_data_collection_t *d, ...);
    parsec_data_t*    (*data_of_v)(parsec_data_collection_t *d, ...);
    int32_t           (*vpid_of_v)(parsec_data_collection_t *d, ...);
} parsec_dc_idx_calls_t;
#endif  /* defined(PARSEC_64BIT_INDICES) */

struct parsec_data_collection_s {
    parsec_dc_key_t     dc_id;     /**< DC are uniquely globally consistently named */
    parsec_hash_table_item_t ht_item; /**< to be pushable in a hash table */

    uint32_t            myrank;    /**< process rank */
    uint32_t            nodes;     /**< number of nodes involved in the computation */

    /* This hash table book keep dtd interface */
    parsec_hash_table_t *tile_h_table;

    /* return a unique key (unique only for the specified parsec_dc) associated to a data */
    parsec_data_key_t (*data_key)(parsec_data_collection_t *d, ...);

    /* return the rank of the process owning the data  */
    uint32_t (*rank_of)(parsec_data_collection_t *d, ...);
    uint32_t (*rank_of_key)(parsec_data_collection_t *d, parsec_data_key_t key);

    /* return the pointer to the data possessed locally */
    parsec_data_t* (*data_of)(parsec_data_collection_t *d, ...);
    parsec_data_t* (*data_of_key)(parsec_data_collection_t *d, parsec_data_key_t key);

    /* return the virtual process ID of data possessed locally */
    int32_t  (*vpid_of)(parsec_data_collection_t *d, ...);
    int32_t  (*vpid_of_key)(parsec_data_collection_t *d, parsec_data_key_t key);

    /* Memory management function. They are used to register/unregister the data description
     * with the active devices.
     */
    parsec_memory_region_management_f register_memory;
    parsec_memory_region_management_f unregister_memory;
    parsec_memory_registration_status_t memory_registration_status;

    char      *key_base;

    /* compute a string in 'buffer' meaningful for profiling about data, return the size of the string */
    int (*key_to_string)(parsec_data_collection_t *d, parsec_data_key_t key, char * buffer, uint32_t buffer_size);
    char      *key_dim;
    char      *key;

    parsec_datatype_t       default_dtt; /**< default datatype for the datacopies of this data collection*/
#if defined(PARSEC_64BIT_INDICES)
    parsec_dc_idx_calls_t   idx;         /**< the typed calls, see parsec_data_collection_set_idx */
#endif  /* defined(PARSEC_64BIT_INDICES) */
};

/**
 * Initialize/destroy the parsec_dc to default values.
 */
void
parsec_data_collection_init(parsec_data_collection_t *d,
                            int nodes, int myrank );

void
parsec_data_collection_destroy(parsec_data_collection_t *d);

PARSEC_DECLSPEC int
parsec_data_dist_init(void);

PARSEC_DECLSPEC int
parsec_data_dist_fini(void);

int
parsec_dc_register_id(parsec_dc_t* dc, parsec_dc_key_t key);

int
parsec_dc_unregister_id(parsec_dc_key_t key);

parsec_dc_t *
parsec_dc_lookup(parsec_dc_key_t key);

#if defined(PARSEC_64BIT_INDICES)
/**
 * Registers the typed calls of a collection, once its variadic calls are
 * set: each typed call is used while the variadic call it was registered
 * with stays in place. A NULL leaves that typed call as it is.
 */
PARSEC_DECLSPEC void
parsec_data_collection_set_idx(parsec_data_collection_t *d,
                               parsec_dc_data_key_idx_fn_t data_key,
                               parsec_dc_rank_of_idx_fn_t rank_of,
                               parsec_dc_data_of_idx_fn_t data_of,
                               parsec_dc_vpid_of_idx_fn_t vpid_of);

/* The variadic calls, with indices checked to fit an int */
PARSEC_DECLSPEC parsec_data_key_t parsec_dc_data_key_narrow(parsec_data_collection_t *d, int nb, const parsec_index_t *idx);
PARSEC_DECLSPEC uint32_t          parsec_dc_rank_of_narrow(parsec_data_collection_t *d, int nb, const parsec_index_t *idx);
PARSEC_DECLSPEC parsec_data_t*    parsec_dc_data_of_narrow(parsec_data_collection_t *d, int nb, const parsec_index_t *idx);
PARSEC_DECLSPEC int32_t           parsec_dc_vpid_of_narrow(parsec_data_collection_t *d, int nb, const parsec_index_t *idx);

static inline parsec_data_key_t
parsec_dc_data_key_idx(parsec_data_collection_t *d, int nb, const parsec_index_t *idx)
{
    if( (NULL != d->idx.data_key) && (d->data_key == d->idx.data_key_v) )
        return d->idx.data_key(d, nb, idx);
    return parsec_dc_data_key_narrow(d, nb, idx);
}

static inline uint32_t
parsec_dc_rank_of_idx(parsec_data_collection_t *d, int nb, const parsec_index_t *idx)
{
    if( (NULL != d->idx.rank_of) && (d->rank_of == d->idx.rank_of_v) )
        return d->idx.rank_of(d, nb, idx);
    return parsec_dc_rank_of_narrow(d, nb, idx);
}

static inline parsec_data_t*
parsec_dc_data_of_idx(parsec_data_collection_t *d, int nb, const parsec_index_t *idx)
{
    if( (NULL != d->idx.data_of) && (d->data_of == d->idx.data_of_v) )
        return d->idx.data_of(d, nb, idx);
    return parsec_dc_data_of_narrow(d, nb, idx);
}

static inline int32_t
parsec_dc_vpid_of_idx(parsec_data_collection_t *d, int nb, const parsec_index_t *idx)
{
    if( (NULL != d->idx.vpid_of) && (d->vpid_of == d->idx.vpid_of_v) )
        return d->idx.vpid_of(d, nb, idx);
    return parsec_dc_vpid_of_narrow(d, nb, idx);
}

/* The number of indices and the array of the indices of a call (C only) */
#define PARSEC_DC_INDICES(...)                                              \
    (int)(sizeof((parsec_index_t[]){ __VA_ARGS__ }) / sizeof(parsec_index_t)), \
    (const parsec_index_t[]){ __VA_ARGS__ }
#if defined(__cplusplus)
/* C++ has no compound literals: the function templates at the end of this
 * file put the indices in a local array */
#define PARSEC_DC_DATA_KEY(D, ...) parsec_dc_data_key_list((D), __VA_ARGS__)
#define PARSEC_DC_RANK_OF(D, ...)  parsec_dc_rank_of_list((D), __VA_ARGS__)
#define PARSEC_DC_DATA_OF(D, ...)  parsec_dc_data_of_list((D), __VA_ARGS__)
#define PARSEC_DC_VPID_OF(D, ...)  parsec_dc_vpid_of_list((D), __VA_ARGS__)
#else
#define PARSEC_DC_DATA_KEY(D, ...) parsec_dc_data_key_idx((D), PARSEC_DC_INDICES(__VA_ARGS__))
#define PARSEC_DC_RANK_OF(D, ...)  parsec_dc_rank_of_idx((D), PARSEC_DC_INDICES(__VA_ARGS__))
#define PARSEC_DC_DATA_OF(D, ...)  parsec_dc_data_of_idx((D), PARSEC_DC_INDICES(__VA_ARGS__))
#define PARSEC_DC_VPID_OF(D, ...)  parsec_dc_vpid_of_idx((D), PARSEC_DC_INDICES(__VA_ARGS__))
#endif  /* defined(__cplusplus) */
#else
/**
 * The calls of a collection on the indices of a data. With
 * PARSEC_64BIT_INDICES they go through the typed calls of the collection;
 * without, they are the variadic calls.
 */
#define PARSEC_DC_DATA_KEY(D, ...) (D)->data_key((D), __VA_ARGS__)
#define PARSEC_DC_RANK_OF(D, ...)  (D)->rank_of((D), __VA_ARGS__)
#define PARSEC_DC_DATA_OF(D, ...)  (D)->data_of((D), __VA_ARGS__)
#define PARSEC_DC_VPID_OF(D, ...)  (D)->vpid_of((D), __VA_ARGS__)
#endif  /* defined(PARSEC_64BIT_INDICES) */

#if defined(PARSEC_PROF_TRACE)
void parsec_data_collection_set_key( parsec_data_collection_t* d, const char* name);
#else
#define parsec_data_collection_set_key(d, k) do {} while(0)
#endif

END_C_DECLS

#if defined(PARSEC_64BIT_INDICES) && defined(__cplusplus)
/* The PARSEC_DC_* calls in C++: the indices, of any integer type, converted
 * to parsec_index_t as the compound literal of the C macros does. In an
 * extern "C++" block, so that the header can still be included from inside
 * an extern "C" block. */
extern "C++" {
template <typename... I>
static inline parsec_data_key_t
parsec_dc_data_key_list(parsec_data_collection_t *d, I... i)
{
    const parsec_index_t idx[] = { static_cast<parsec_index_t>(i)... };
    return parsec_dc_data_key_idx(d, (int)sizeof...(I), idx);
}

template <typename... I>
static inline uint32_t
parsec_dc_rank_of_list(parsec_data_collection_t *d, I... i)
{
    const parsec_index_t idx[] = { static_cast<parsec_index_t>(i)... };
    return parsec_dc_rank_of_idx(d, (int)sizeof...(I), idx);
}

template <typename... I>
static inline parsec_data_t*
parsec_dc_data_of_list(parsec_data_collection_t *d, I... i)
{
    const parsec_index_t idx[] = { static_cast<parsec_index_t>(i)... };
    return parsec_dc_data_of_idx(d, (int)sizeof...(I), idx);
}

template <typename... I>
static inline int32_t
parsec_dc_vpid_of_list(parsec_data_collection_t *d, I... i)
{
    const parsec_index_t idx[] = { static_cast<parsec_index_t>(i)... };
    return parsec_dc_vpid_of_idx(d, (int)sizeof...(I), idx);
}
}  /* extern "C++" */
#endif  /* defined(PARSEC_64BIT_INDICES) && defined(__cplusplus) */

#endif /* _DATA_DISTRIBUTION_H_ */

