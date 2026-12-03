/*
 * Copyright (c) 2010-2019 The University of Tennessee and The University
 *                         of Tennessee Research Foundation.  All rights
 *                         reserved.
 */

#include "parsec/runtime.h"
#include "mempool.h"
#ifdef PARSEC_HAVE_STRING_H
#include <string.h>
#endif

/* Allocator interface: provide raw storage for an object */
static void *parsec_thread_mempool_obj_alloc( parsec_obj_allocator_t *allocator, parsec_class_t *cls )
{
    parsec_thread_mempool_t *thread_mempool = (parsec_thread_mempool_t *)allocator;
    assert(cls->cls_sizeof <= thread_mempool->parent->elt_size); (void)cls;
    return parsec_thread_mempool_pop(thread_mempool);
}

/* Allocator interface: destruct the object and return it to the thread mempool */
static void parsec_thread_mempool_obj_release( parsec_obj_allocator_t *allocator, parsec_object_t *object )
{
    parsec_thread_mempool_t *thread_mempool = (parsec_thread_mempool_t *)allocator;
    /* only objects created from this mempool can be returned to it */
    assert(object->obj_class->cls_sizeof <= thread_mempool->parent->elt_size);
    parsec_obj_destruct(object);
    parsec_thread_mempool_push(thread_mempool, parsec_list_item_from_storage(object));
}

/** parsec_thread_mempool_construct
 *    constructs the thread-specific memory pool.
 */
static void parsec_thread_mempool_construct( parsec_thread_mempool_t *thread_mempool,
                                            parsec_mempool_t *mempool )
{
    thread_mempool->super.obj_alloc   = parsec_thread_mempool_obj_alloc;
    thread_mempool->super.obj_release = parsec_thread_mempool_obj_release;
    thread_mempool->parent = mempool;
    PARSEC_OBJ_CONSTRUCT(&thread_mempool->mempool, parsec_lifo_t);
    thread_mempool->nb_elt = 0;
}

static void parsec_thread_mempool_destruct( parsec_thread_mempool_t *thread_mempool )
{
    void *elt;
    /* elements in the mempool are raw storage from parsec_lifo_item_alloc */
    while(NULL != (elt = parsec_lifo_pop(&thread_mempool->mempool))) {
        parsec_lifo_item_storage_free(elt);
    }
    PARSEC_OBJ_DESTRUCT(&thread_mempool->mempool);
}

void parsec_mempool_construct( parsec_mempool_t *mempool,
                              parsec_class_t* obj_class, size_t elt_size,
                              size_t pool_offset,
                              unsigned int nbthreads )
{
    uint32_t tid;

    /* Elements are chained as list items while in the mempool, which overwrites
     * the list item fields of every element, so the back pointer must lie
     * beyond them. Pools without a class are exempt only because one of them,
     * the dependencies mempool, overlaps its back pointer with list_next and
     * re-assigns it after every allocation. */
    assert(NULL == obj_class || pool_offset >= sizeof(parsec_list_item_t));

    mempool->nb_thread_mempools = nbthreads;
    mempool->elt_size = elt_size < sizeof(parsec_list_item_t) ? sizeof(parsec_list_item_t) : elt_size;
    mempool->pool_owner_offset = pool_offset;
    mempool->nb_max_elt = 0;
    mempool->obj_class = obj_class;
    {
        void *storage = NULL;
        int rc = posix_memalign(&storage, PARSEC_THREAD_MEMPOOL_ALIGNMENT,
                                sizeof(parsec_thread_mempool_t) * nbthreads);
        assert(0 == rc && NULL != storage); (void)rc;
        mempool->thread_mempools = (parsec_thread_mempool_t *)storage;
    }
    memset( mempool->thread_mempools, 0, sizeof(parsec_thread_mempool_t) * nbthreads );

    for(tid = 0; tid < mempool->nb_thread_mempools; tid++)
        parsec_thread_mempool_construct(&mempool->thread_mempools[tid], mempool);
}

uint64_t parsec_mempool_destruct( parsec_mempool_t *mempool )
{
    uint32_t tid;
    uint64_t usage_counter = 0;

    for(tid = 0; tid < mempool->nb_thread_mempools; tid++) {
        usage_counter += mempool->thread_mempools[tid].nb_elt;
        parsec_thread_mempool_destruct(&mempool->thread_mempools[tid]);
    }

    free(mempool->thread_mempools);
    mempool->thread_mempools = NULL;
    mempool->nb_thread_mempools = 0;

    return usage_counter;
}

void *parsec_thread_mempool_allocate_when_empty( parsec_thread_mempool_t *thread_mempool )
{
    /*
     * Simple heuristic: don't try to balance things between threads,
     * just allocate within this thread
     */
    void *elt;
    parsec_thread_mempool_t **owner;

    elt = parsec_lifo_item_alloc(&thread_mempool->mempool, thread_mempool->parent->elt_size );
    owner = (parsec_thread_mempool_t **)((char*)elt + thread_mempool->parent->pool_owner_offset);
    *owner = thread_mempool;
    thread_mempool->nb_elt++;
    return elt;
}
