/*
 * Copyright (c) 2013-2020 The University of Tennessee and The University
 *                         of Tennessee Research Foundation.  All rights
 *                         reserved.
 */

#include "hash_datadist.h"
#include "parsec/vpmap.h"
#include "parsec/utils/output.h"
#include <string.h>

#define DEFAULT_HASH_SIZE 65536

static inline uint32_t hash_hash(uint32_t hash_size, parsec_hash_datadist_key_t key)
{
    return (uint32_t)(key % hash_size);
}

static parsec_data_key_t hash_data_key(   parsec_data_collection_t *desc, ...);
static uint32_t      hash_rank_of(    parsec_data_collection_t* dc, ... );
static uint32_t      hash_rank_of_key(parsec_data_collection_t* dc, parsec_data_key_t key);
static int32_t       hash_vpid_of(    parsec_data_collection_t* dc, ... );
static int32_t       hash_vpid_of_key(parsec_data_collection_t* dc, parsec_data_key_t key);
static parsec_data_t* hash_data_of(    parsec_data_collection_t* dc, ... );
static parsec_data_t* hash_data_of_key(parsec_data_collection_t* dc, parsec_data_key_t key);
#if defined(PARSEC_64BIT_INDICES)
static parsec_data_key_t hash_data_key_idx(parsec_data_collection_t *desc, int nb, const parsec_index_t *idx);
static uint32_t      hash_rank_of_idx(parsec_data_collection_t* dc, int nb, const parsec_index_t *idx);
static int32_t       hash_vpid_of_idx(parsec_data_collection_t* dc, int nb, const parsec_index_t *idx);
static parsec_data_t* hash_data_of_idx(parsec_data_collection_t* dc, int nb, const parsec_index_t *idx);
#endif  /* defined(PARSEC_64BIT_INDICES) */

parsec_hash_datadist_t *parsec_hash_datadist_create(int np, int myrank)
{
    parsec_hash_datadist_t *o;

    o = (parsec_hash_datadist_t*)malloc(sizeof(parsec_hash_datadist_t));
    parsec_data_collection_init( (parsec_data_collection_t*)o, np, myrank );

    o->super.data_key      = hash_data_key;
    o->super.rank_of       = hash_rank_of;
    o->super.rank_of_key   = hash_rank_of_key;
    o->super.data_of       = hash_data_of;
    o->super.data_of_key   = hash_data_of_key;
    o->super.vpid_of       = hash_vpid_of;
    o->super.vpid_of_key   = hash_vpid_of_key;
#if defined(PARSEC_64BIT_INDICES)
    parsec_data_collection_set_idx(&o->super, hash_data_key_idx, hash_rank_of_idx,
                                   hash_data_of_idx, hash_vpid_of_idx);
#endif  /* defined(PARSEC_64BIT_INDICES) */

    o->hash_size = DEFAULT_HASH_SIZE;
    o->hash = (parsec_hash_datadist_entry_t **)calloc(DEFAULT_HASH_SIZE,
                                                     sizeof(parsec_hash_datadist_entry_t *));

    assert(parsec_vpmap_get_nb_vp() > 0);

    return o;
}

void parsec_hash_datadist_destroy(parsec_hash_datadist_t *d)
{
    parsec_hash_datadist_entry_t *n, *next;
    uint32_t i;

    for(i = 0; i < d->hash_size; i++) {
        if( NULL == d->hash[i] ) continue;
        for(n = d->hash[i]; NULL != n; n = next) {
            next = n->next;
            if( n->data != NULL ) {
                parsec_data_destroy( n->data );
            }
            free(n);
        }
        d->hash[i] = NULL;
    }
    free(d->hash);
    d->hash = NULL;
    d->hash_size = 0;
    parsec_data_collection_destroy( &d->super );
    free(d);
}

void parsec_hash_datadist_dump(parsec_hash_datadist_t *d)
{
    parsec_hash_datadist_entry_t *n;
    uint32_t i;

    for(i = 0; i < d->hash_size; i++) {
        if( NULL == d->hash[i] ) continue;
        for(n = d->hash[i]; n!= NULL; n = n->next) {
            if( n->data != NULL ) {
                parsec_output(0, "key %" PARSEC_HASH_DATADIST_KEY_PRI " rank %d vpid %d size %" PARSEC_HASH_DATADIST_SIZE_PRI "\n",
                             n->key, n->rank, n->vpid, n->size);
            }
        }
    }
}

static parsec_hash_datadist_entry_t *hash_lookup(parsec_hash_datadist_t *d, parsec_data_key_t key)
{
    parsec_hash_datadist_entry_t *u;

    /* A key that the entries cannot hold was never set: without this check,
     * key 2^32 + k would find the entry of key k. */
    if( key != (parsec_data_key_t)(parsec_hash_datadist_key_t)key ) {
        return NULL;
    }
    u = d->hash[ hash_hash(d->hash_size, (parsec_hash_datadist_key_t)key ) ];
    while(u != NULL) {
        if( u->key == key) {
            return u;
        }
        u = u->next;
    }
    return NULL;
}

static parsec_hash_datadist_entry_t *hash_lookup_or_create(parsec_hash_datadist_t *d, parsec_hash_datadist_key_t key)
{
    parsec_hash_datadist_entry_t *u = hash_lookup(d, key);
    uint32_t h;

    if( NULL != u ) {
        return u;
    }

    u = (parsec_hash_datadist_entry_t*)malloc(sizeof(parsec_hash_datadist_entry_t));
    memset(u, 0, sizeof(parsec_hash_datadist_entry_t));
    u->key = key;

    h = hash_hash(d->hash_size, key);
    u->next = d->hash[h];
    d->hash[h] = u;

    return u;
}

void parsec_hash_datadist_set_data(parsec_hash_datadist_t *d, void *actual_data, parsec_hash_datadist_key_t key,
                                   int vpid, int rank, parsec_hash_datadist_size_t size)
{
    parsec_hash_datadist_entry_t *u;

    u = hash_lookup_or_create(d, key);
    u->actual_data = actual_data;
    u->vpid = vpid;
    u->rank = rank;
    u->size = size;
}

#if !defined(PARSEC_64BIT_INDICES)
static parsec_data_key_t      hash_data_key(    parsec_data_collection_t *desc, ...)
{
    uint32_t k;
    va_list ap;

    va_start(ap, desc);
    k = va_arg(ap, int);
    va_end(ap);
    return k;
}
#endif  /* !defined(PARSEC_64BIT_INDICES) */

#if !defined(PARSEC_64BIT_INDICES)
static uint32_t      hash_rank_of(    parsec_data_collection_t* dc, ... )
{
    uint32_t k;
    va_list ap;

    va_start(ap, dc);
    k = va_arg(ap, int);
    va_end(ap);
    return hash_rank_of_key(dc, k);
}
#endif  /* !defined(PARSEC_64BIT_INDICES) */

static uint32_t      hash_rank_of_key(parsec_data_collection_t* dc, parsec_data_key_t key)
{
    parsec_hash_datadist_entry_t *e = hash_lookup( (parsec_hash_datadist_t*)dc, key );
    /**
     * Allow for incomplete hash data collections (each node has a partial view).
     * If we don't know the datadist entry then let's return a non-existing rank,
     * that will break the communication engine if it makes it's way down there,
     * but will allow the high level language to make assumptions about the
     * locality of the data.
     */
    return (NULL == e ? dc->nodes : (uint32_t)e->rank);
}

#if !defined(PARSEC_64BIT_INDICES)
static int32_t       hash_vpid_of(    parsec_data_collection_t* dc, ... )
{
    uint32_t k;
    va_list ap;

    va_start(ap, dc);
    k = va_arg(ap, int);
    va_end(ap);
    return hash_vpid_of_key(dc, k);
}
#endif  /* !defined(PARSEC_64BIT_INDICES) */

static int32_t       hash_vpid_of_key(parsec_data_collection_t* dc, parsec_data_key_t key)
{
    parsec_hash_datadist_entry_t *e = hash_lookup( (parsec_hash_datadist_t*)dc, key );
    assert(e != NULL);
    return e->vpid;
}

#if !defined(PARSEC_64BIT_INDICES)
static parsec_data_t* hash_data_of(    parsec_data_collection_t* dc, ... )
{
    uint32_t k;
    va_list ap;

    va_start(ap, dc);
    k = va_arg(ap, int);
    va_end(ap);
    return hash_data_of_key(dc, k);
}
#endif  /* !defined(PARSEC_64BIT_INDICES) */

static parsec_data_t* hash_data_of_key(parsec_data_collection_t* dc, parsec_data_key_t key)
{
    parsec_hash_datadist_entry_t *e = hash_lookup( (parsec_hash_datadist_t*)dc, key );
    assert(e != NULL);
    return parsec_data_create( &(e->data), dc, key,
                               e->actual_data, e->size,
                              PARSEC_DATA_FLAG_PARSEC_MANAGED);
}

#if defined(PARSEC_64BIT_INDICES)
/*
 * With PARSEC_64BIT_INDICES: the typed calls, which take the key of a data as
 * its first index, as the variadic calls do, and the variadic calls on top of
 * them, which read that index as an int and take it as unsigned, as they
 * always have: a key in [2^31, 2^32) passed to them is that key.
 */
static parsec_data_key_t hash_data_key_idx(parsec_data_collection_t *desc, int nb, const parsec_index_t *idx)
{
    (void)desc;
    assert(nb >= 1); (void)nb;
    return (parsec_data_key_t)idx[0];
}

static uint32_t hash_rank_of_idx(parsec_data_collection_t* dc, int nb, const parsec_index_t *idx)
{
    assert(nb >= 1); (void)nb;
    return hash_rank_of_key(dc, (parsec_data_key_t)idx[0]);
}

static int32_t hash_vpid_of_idx(parsec_data_collection_t* dc, int nb, const parsec_index_t *idx)
{
    assert(nb >= 1); (void)nb;
    return hash_vpid_of_key(dc, (parsec_data_key_t)idx[0]);
}

static parsec_data_t* hash_data_of_idx(parsec_data_collection_t* dc, int nb, const parsec_index_t *idx)
{
    assert(nb >= 1); (void)nb;
    return hash_data_of_key(dc, (parsec_data_key_t)idx[0]);
}

#define HASH_VARIADIC_FROM_IDX(NAME, RET, IDXFN)        \
    static RET NAME(parsec_data_collection_t *dc, ...)  \
    {                                                   \
        parsec_index_t k;                               \
        va_list ap;                                     \
        va_start(ap, dc);                               \
        k = (parsec_index_t)(uint32_t)va_arg(ap, int);  \
        va_end(ap);                                     \
        return IDXFN(dc, 1, &k);                        \
    }

HASH_VARIADIC_FROM_IDX(hash_data_key, parsec_data_key_t, hash_data_key_idx)
HASH_VARIADIC_FROM_IDX(hash_rank_of, uint32_t, hash_rank_of_idx)
HASH_VARIADIC_FROM_IDX(hash_vpid_of, int32_t, hash_vpid_of_idx)
HASH_VARIADIC_FROM_IDX(hash_data_of, parsec_data_t*, hash_data_of_idx)
#endif  /* defined(PARSEC_64BIT_INDICES) */
