/*
 * Copyright (c) 2012-2024 The University of Tennessee and The University
 *                         of Tennessee Research Foundation.  All rights
 *                         reserved.
 * Copyright (c) 2026      Stony Brook University.  All rights reserved.
 * Copyright (c) 2026      NVIDIA Corporation.  All rights reserved.
 */

#ifndef _ZONE_MALLOC_H_
#define _ZONE_MALLOC_H_

#include "parsec/parsec_config.h"
#include "parsec/sys/atomic.h"

#include "parsec/class/parsec_rbtree.h"
#include "parsec/class/lifo.h"

#include <stdlib.h>
#include <assert.h>

BEGIN_C_DECLS

#define SEGMENT_EMPTY      1
#define SEGMENT_FULL       2
#define SEGMENT_UNDEFINED  3

typedef struct segment {
    parsec_list_item_t super;
    int status;     /* True if this segment is full, false if it is free */
    int nb_units;   /* Number of units on this segment */
    int nb_prev;    /* Number of units on the segment before */
} segment_t;

typedef struct zone_malloc_s {
    char      *base;                 /* Base pointer              */
    segment_t *segments;             /* Array of segments */
    size_t     unit_size;            /* Basic Unit                */
    int        max_segment;          /* Maximum number of segment */
    int        next_tid;             /* Next TID to look at for a malloc */
    size_t     in_use;               /* Bytes held by the segments that are allocated (under the lock) */
    parsec_atomic_lock_t lock;
    parsec_rbtree_t rbtree;          /* RB tree tracking chunks of free segments */
    parsec_lifo_t rbtree_free_list;
    void *empty;                     /* What zone_malloc() hands out for an empty request: an address
                                      * inside the last unit, never the start of an allocation. */
} zone_malloc_t;


/**
 * Define a memory allocator starting from base_ptr, with a length of
 * _max_segment * _unit_size bytes. The base_ptr can be any type of
 * memory, it is not directly used by the allocator.
 */
zone_malloc_t* zone_malloc_init(void* base_ptr, int _max_segment, size_t _unit_size);

/**
 * Release all resources related to the memory zone, including the zone itself.
 */
void* zone_malloc_fini(zone_malloc_t** gdata);

/**
 * Allocate a memory area of length size bytes. In worst case the search is linear
 * with the number of existing allocations.
 *
 * An empty request (size 0) is not a failure: it returns the same valid address
 * every time, and never needs memory. That address lies inside the zone, in its last
 * unit but not at the start of it, so it is never the address of another allocation.
 * It reserves nothing, and must not be accessed, as it may overlap a real allocation.
 * Freeing it does nothing. NULL still means that there is no room (or, for a zone
 * of one-byte units, that there is no such address).
 */
void *zone_malloc(zone_malloc_t *gdata, size_t size);

/**
 * Release a specific memory zone. When possible this memory zone is
 * merged with similar memory zones surrounding its position.
 */
void zone_free(zone_malloc_t *gdata, void *add);

/**
 * Bytes of the zone that are allocated. Constant time: the allocator keeps the count.
 */
size_t zone_in_use(zone_malloc_t *gdata);

/**
 * Prints information on the amount of available blocks
 * Do not print anything if prefix is NULL
 */
size_t zone_debug(zone_malloc_t *gdata, int level, int output_id, const char *prefix);

END_C_DECLS

#endif /* _ZONE_MALLOC_H_ */
