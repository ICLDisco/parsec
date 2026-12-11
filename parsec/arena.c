/*
 * Copyright (c) 2010-2023 The University of Tennessee and The University
 *                         of Tennessee Research Foundation.  All rights
 *                         reserved.
 * Copyright (c) 2026      NVIDIA Corporation.  All rights reserved.
 */

#include "parsec/parsec_config.h"
#include "parsec/parsec_internal.h"
#include "parsec/arena.h"
#include "parsec/class/lifo.h"
#include "parsec/data_internal.h"
#include "parsec/utils/debug.h"
#include "parsec/papi_sde.h"
#include <limits.h>

#if defined(PARSEC_PROF_TRACE_ACTIVE_ARENA_SET)

#include "profiling.h"

/* The user wants the amount of memory logged in the trace for each
 * arena malloc/free, we also expose it as a counter through PAPI-SDE
 * if another tool uses that info and PARSEC_PAPI_SDE is enabled */

extern int arena_memory_alloc_key, arena_memory_free_key;
extern int arena_memory_used_key, arena_memory_unused_key;
#define TRACE_MALLOC(key, size, ptr) do {                               \
        parsec_profiling_ts_trace_flags_info_fn(key, (uint64_t)ptr, PROFILE_OBJECT_ID_NULL, \
                                                memcpy, &size, PARSEC_PROFILING_EVENT_COUNTER|PARSEC_PROFILING_EVENT_HAS_INFO); \
        PARSEC_PAPI_SDE_COUNTER_ADD(PARSEC_PAPI_SDE_MEM_ALLOC, size);   \
    } while(0)
#define TRACE_FREE(key, size, ptr) do {                                 \
        parsec_profiling_ts_trace_flags_info_fn(key, (uint64_t)ptr, PROFILE_OBJECT_ID_NULL, \
                                                NULL, NULL, PARSEC_PROFILING_EVENT_COUNTER); \
        PARSEC_PAPI_SDE_COUNTER_ADD(PARSEC_PAPI_SDE_MEM_ALLOC, -size);  \
    } while(0)

#else

/* The user does not want to log the amount of memory used for each
 * malloc/free; we just expose the current value to external tools
 * through PAPI-SDE. NB: if PARSEC_PAPI_SDE is not defined, this
 * translates into no-op */

#define TRACE_MALLOC(key, size, ptr) do {                               \
        PARSEC_PAPI_SDE_COUNTER_ADD(PARSEC_PAPI_SDE_MEM_ALLOC, size);   \
    } while(0)
#define TRACE_FREE(key, size, ptr) do {                                 \
        PARSEC_PAPI_SDE_COUNTER_ADD(PARSEC_PAPI_SDE_MEM_ALLOC, -size);  \
    } while(0)

#endif

#define PARSEC_ARENA_MIN_ALIGNMENT(align) ((ptrdiff_t)(align*((sizeof(parsec_arena_chunk_t)-1)/align+1)))

size_t parsec_arena_max_allocated_memory = SIZE_MAX;  /* unlimited */
size_t parsec_arena_max_cached_memory    = 256*1024*1024; /* limited to 256MB */


int parsec_arena_construct_ex(parsec_arena_t* arena,
                             size_t elem_size,
                             size_t alignment,
                             size_t max_allocated_memory,
                             size_t max_cached_memory)
{
    arena->elem_size = 0;  /* make sure the arena is marked as uninitialized to allow
                              the destructor to skip the lifo destruction. */
    /* alignment must be more than zero and power of two */
    if( (alignment <= 1) || (alignment & (alignment - 1)) )
        return PARSEC_ERR_BAD_PARAM;

    /* avoid dividing by zero */
    if( elem_size == 0 )
        return PARSEC_ERR_BAD_PARAM;

    assert(0 == (((uintptr_t)arena) % sizeof(uintptr_t))); /* is it aligned */

    PARSEC_OBJ_CONSTRUCT(&arena->area_lifo, parsec_lifo_t);
    arena->alignment    = alignment;
    arena->elem_size    = elem_size;
    arena->used         = 0;
    arena->max_used     = (max_allocated_memory / elem_size > (size_t)INT32_MAX)? INT32_MAX: max_allocated_memory / elem_size;
    arena->released     = 0;
    arena->max_released = (max_cached_memory / elem_size > (size_t)INT32_MAX)? INT32_MAX: max_cached_memory / elem_size;
    arena->data_malloc  = parsec_data_allocate;
    arena->data_free    = parsec_data_free;
    arena->nb_classes   = 0;
    arena->class_lifo   = NULL;
    return PARSEC_SUCCESS;
}

int parsec_arena_set_count_classes(parsec_arena_t *arena, size_t max_count)
{
    int nb = 0;
    assert((0 == arena->nb_classes) && (0 != arena->elem_size));
    while( (nb < 29) && ((((size_t)1) << (nb + 1)) < max_count) ) nb++;  /* classes up to 2^30 elements */
    nb++;  /* class nb-1 holds 2^nb >= max_count elements */
    arena->class_lifo = (parsec_lifo_t*)malloc(nb * sizeof(parsec_lifo_t));
    if( NULL == arena->class_lifo ) return PARSEC_ERR_OUT_OF_RESOURCE;
    for( int c = 0; c < nb; c++ ) {
        PARSEC_OBJ_CONSTRUCT(&arena->class_lifo[c], parsec_lifo_t);
    }
    arena->nb_classes = nb;
    return PARSEC_SUCCESS;
}

/* The class caching chunks of count > 1 elements, -1 if none: class c holds
 * 2^(c+1) elements, so count goes to class ceil(log2(count)) - 1 */
static inline int parsec_arena_class_of(const parsec_arena_t *arena, size_t count)
{
    int c;
    assert(count > 1);
#if defined(__GNUC__)
    c = (int)(8 * sizeof(unsigned long long)) - __builtin_clzll((unsigned long long)(count - 1)) - 1;
#else
    for( c = 0; (((size_t)1) << (c + 1)) < count; c++ );
#endif
    return (c < arena->nb_classes) ? c : -1;
}

/* The single elements and the chunks of the classes share one budget of
 * max_released cached elements, counted in released. A chunk is cached only
 * once its elements are reserved there, and gives them back when it leaves
 * the cache, so the cache never holds more than max_released elements. An
 * arena that caches without bound (max_released == INT32_MAX) counts nothing. */
static inline int parsec_arena_cache_reserve(parsec_arena_t *arena, int32_t count)
{
    int32_t cached;
    if( INT32_MAX == arena->max_released ) return 1;
    do {
        cached = arena->released;  /* within [0, max_released]: cached + count cannot overflow */
        if( count > arena->max_released - cached ) return 0;
    } while( !parsec_atomic_cas_int32(&arena->released, cached, cached + count) );
    return 1;
}

static inline void parsec_arena_cache_unreserve(parsec_arena_t *arena, int32_t count)
{
    if( INT32_MAX != arena->max_released )
        (void)parsec_atomic_fetch_sub_int32(&arena->released, count);
}

int parsec_arena_construct(parsec_arena_t* arena,
                          size_t elem_size,
                          size_t alignment)
{
    return parsec_arena_construct_ex(arena, elem_size,
                                    alignment,
                                    parsec_arena_max_allocated_memory,
                                    parsec_arena_max_cached_memory);
}

parsec_arena_t parsec_arena_auto;

int parsec_arena_auto_init(void)
{
    int rc;
    PARSEC_OBJ_CONSTRUCT(&parsec_arena_auto, parsec_arena_t);
    rc = parsec_arena_construct_ex(&parsec_arena_auto, PARSEC_ARENA_AUTO_GRAIN, PARSEC_ARENA_ALIGNMENT_CL1,
                                   parsec_arena_max_allocated_memory, parsec_arena_max_cached_memory);
    if( PARSEC_SUCCESS != rc ) return rc;
    /* classes up to 1GiB, larger requests are served on demand */
    return parsec_arena_set_count_classes(&parsec_arena_auto, ((size_t)1 << 30) / PARSEC_ARENA_AUTO_GRAIN);
}

void parsec_arena_auto_fini(void)
{
    PARSEC_OBJ_DESTRUCT(&parsec_arena_auto);
}

/* Give every field a known value as soon as the object exists, so that an
 * arena released before parsec_arena_construct_ex() succeeded (it was never
 * called, or it rejected its parameters) is recognized as not constructed. */
static void parsec_arena_constructor(parsec_arena_t* arena)
{
    arena->alignment    = 0;
    arena->elem_size    = 0;
    arena->used         = 0;
    arena->max_used     = 0;
    arena->released     = 0;
    arena->max_released = 0;
    arena->data_malloc  = NULL;
    arena->data_free    = NULL;
    arena->nb_classes   = 0;
    arena->class_lifo   = NULL;
}

static void parsec_arena_destructor(parsec_arena_t* arena)
{
    parsec_list_item_t* item;

    /* If elem_size == 0, the arena has not been initialized: the LIFOs were
     * never constructed and there is nothing to release. */
    if ( 0 != arena->elem_size ) {
        /* Cached multi-element chunks are still counted in used: give them back first */
        for( int c = 0; c < arena->nb_classes; c++ ) {
            while(NULL != (item = parsec_lifo_pop(&arena->class_lifo[c]))) {
                parsec_arena_cache_unreserve(arena, (int32_t)((parsec_arena_chunk_t*)item)->count);
                if(arena->max_used != 0 && arena->max_used != INT32_MAX)
                    (void)parsec_atomic_fetch_sub_int32(&arena->used, ((parsec_arena_chunk_t*)item)->count);
                arena->data_free(item);
            }
        }
        assert( arena->used == arena->released
             || arena->max_released == 0
             || arena->max_released == INT32_MAX
             || arena->max_used == 0
             || arena->max_used == INT32_MAX );

        while(NULL != (item = parsec_lifo_pop(&arena->area_lifo))) {
            PARSEC_DEBUG_VERBOSE(20, parsec_debug_output, "Arena:\tfree element base ptr %p, data ptr %p (from arena %p)",
                                item, ((parsec_arena_chunk_t*)item)->data, arena);
            TRACE_FREE(arena_memory_free_key, -arena->elem_size, item);
            arena->data_free(item);
        }
        PARSEC_OBJ_DESTRUCT(&arena->area_lifo);
        for( int c = 0; c < arena->nb_classes; c++ ) {
            PARSEC_OBJ_DESTRUCT(&arena->class_lifo[c]);  /* drained above */
        }
        free(arena->class_lifo);
        arena->class_lifo = NULL;
        arena->nb_classes = 0;
    }
}

PARSEC_OBJ_CLASS_INSTANCE(parsec_arena_t, parsec_object_t,
                          parsec_arena_constructor, parsec_arena_destructor);

/* Cached chunks stay counted in used, and a chunk of one class cannot serve
 * a request of another: free cached chunks, of the classes from the largest
 * down and then single elements, until needed elements are no longer counted
 * in used or nothing is cached. Returns the number of elements freed. */
static int32_t parsec_arena_trim_cache(parsec_arena_t *arena, int32_t needed)
{
    parsec_arena_chunk_t *chunk;
    int32_t freed = 0;

    for( int c = arena->nb_classes - 1; (c >= 0) && (freed < needed); c-- ) {
        while( (freed < needed) &&
               (NULL != (chunk = (parsec_arena_chunk_t*)parsec_lifo_pop(&arena->class_lifo[c]))) ) {
            parsec_arena_cache_unreserve(arena, (int32_t)chunk->count);
            if(arena->max_used != 0 && arena->max_used != INT32_MAX)
                (void)parsec_atomic_fetch_sub_int32(&arena->used, (int32_t)chunk->count);
            freed += (int32_t)chunk->count;
            TRACE_FREE(arena_memory_free_key, -arena->elem_size*chunk->count, chunk);
            arena->data_free(chunk);
        }
    }
    while( (freed < needed) &&
           (NULL != (chunk = (parsec_arena_chunk_t*)parsec_lifo_pop(&arena->area_lifo))) ) {
        parsec_arena_cache_unreserve(arena, 1);
        if(arena->max_used != 0 && arena->max_used != INT32_MAX)
            (void)parsec_atomic_fetch_dec_int32(&arena->used);
        freed++;
        TRACE_FREE(arena_memory_free_key, -arena->elem_size, chunk);
        arena->data_free(chunk);
    }
    return freed;
}

static inline parsec_list_item_t*
parsec_arena_get_chunk( parsec_arena_t *arena, size_t size, parsec_data_allocate_t alloc )
{
    parsec_lifo_t *list = &arena->area_lifo;
    parsec_list_item_t *item;
    const char *allocation_error = "out of resource";
    item = parsec_lifo_pop(list);
    if( NULL != item ) {
        parsec_arena_cache_unreserve(arena, 1);
    }
    else {
        if(arena->max_used != INT32_MAX) {
            int32_t current = parsec_atomic_fetch_inc_int32(&arena->used) + 1;
            if( (current > arena->max_used) &&
                (parsec_arena_trim_cache(arena, current - arena->max_used) < current - arena->max_used) ) {
                allocation_error = "maximum allocation count reached";
                goto allocation_failed;
            }
        }
        if( size < sizeof( parsec_list_item_t ) )
            size = sizeof( parsec_list_item_t );
        item = (parsec_list_item_t *)alloc( size );
        if( NULL == item ) {
            allocation_error = "allocator returned NULL";
            goto allocation_failed;
        }
        TRACE_MALLOC(arena_memory_alloc_key, size, item);
        PARSEC_OBJ_CONSTRUCT(item, parsec_list_item_t);
    }
    PARSEC_DEBUG_VERBOSE(10, parsec_debug_output, "Arena:\tpop a data of size %zu from arena %p, aligned by %zu, base ptr %p, data ptr %p, sizeof prefix %zu(%zd)",
                arena->elem_size, arena, arena->alignment, item, ((parsec_arena_chunk_t*)item)->data, sizeof(parsec_arena_chunk_t),
                PARSEC_ARENA_MIN_ALIGNMENT(arena->alignment));
    return item;

  allocation_failed:
    PARSEC_DEBUG_VERBOSE(10, parsec_debug_output,
                         "Arena:\tfailed to allocate data of size %zu from arena %p, aligned by %zu: %s (used %d max %d)",
                         arena->elem_size, arena, arena->alignment, allocation_error, arena->used, arena->max_used);
    if(arena->max_used != INT32_MAX) {
        (void)parsec_atomic_fetch_dec_int32(&arena->used);
    }
    (void)allocation_error;
    return NULL;
}

static void
parsec_arena_release_chunk(parsec_arena_t* arena,
                          parsec_arena_chunk_t *chunk)
{
    TRACE_FREE(arena_memory_unused_key, -arena->elem_size*chunk->count, chunk);

    if( (chunk->count > 1) && (arena->nb_classes > 0) ) {
        int c = parsec_arena_class_of(arena, chunk->count);
        if( (c >= 0) && (chunk->count == (((uint32_t)1) << (c + 1))) &&
            parsec_arena_cache_reserve(arena, (int32_t)chunk->count) ) {
            parsec_lifo_push(&arena->class_lifo[c], &chunk->item);  /* stays counted in used */
            return;
        }
    }
    if( (chunk->count == 1) && parsec_arena_cache_reserve(arena, 1) ) {
        PARSEC_DEBUG_VERBOSE(10, parsec_debug_output, "Arena:\tpush a data of size %zu from arena %p, aligned by %zu, base ptr %p, data ptr %p, sizeof prefix %zu(%zd)",
                arena->elem_size, arena, arena->alignment, chunk, chunk->data, sizeof(parsec_arena_chunk_t),
                PARSEC_ARENA_MIN_ALIGNMENT(arena->alignment));
        parsec_lifo_push(&arena->area_lifo, &chunk->item);
        return;
    }
    PARSEC_DEBUG_VERBOSE(10, parsec_debug_output, "Arena:\tdeallocate a tile of size %zu x %zu from arena %p, aligned by %zu, base ptr %p, data ptr %p, sizeof prefix %zu(%zd)",
            arena->elem_size, chunk->count, arena, arena->alignment, chunk, chunk->data, sizeof(parsec_arena_chunk_t),
            PARSEC_ARENA_MIN_ALIGNMENT(arena->alignment));
    TRACE_FREE(arena_memory_free_key, -arena->elem_size*chunk->count, chunk);
    if(arena->max_used != 0 && arena->max_used != INT32_MAX)
        (void)parsec_atomic_fetch_sub_int32(&arena->used, chunk->count);
    arena->data_free(chunk);
}

int  parsec_arena_allocate_device_private(parsec_data_copy_t *copy,
                                          parsec_arena_t *arena,
                                          size_t count, int device,
                                          parsec_datatype_t dtt)
{
    parsec_arena_chunk_t *chunk;
    parsec_data_t *data = copy->original;
    size_t size;
    const char *allocation_error = "out of resource"; (void)allocation_error;

    assert(device == copy->device_index);
    (void)device;

    if( count == 1 ) {
        size = PARSEC_ALIGN(arena->elem_size + arena->alignment + sizeof(parsec_arena_chunk_t),
                            arena->alignment, size_t);
        chunk = (parsec_arena_chunk_t *)parsec_arena_get_chunk( arena, size, arena->data_malloc );
    } else {
        size_t request = count;
        int c;
        assert(count > 1);
        chunk = NULL;
        /* A cached chunk of the class holding count elements, if any */
        if( (arena->nb_classes > 0) && (0 <= (c = parsec_arena_class_of(arena, count))) ) {
            count = ((size_t)1) << (c + 1);
            chunk = (parsec_arena_chunk_t*)parsec_lifo_pop(&arena->class_lifo[c]);
            if( NULL != chunk ) {
                parsec_arena_cache_unreserve(arena, (int32_t)count);  /* still in used */
            }
        }
        size = PARSEC_ALIGN(arena->elem_size * count + arena->alignment + sizeof(parsec_arena_chunk_t),
                            arena->alignment, size_t);
        if( NULL == chunk ) {
            if(arena->max_used != INT32_MAX) {
                int32_t current = parsec_atomic_fetch_add_int32(&arena->used, count) + count;
                if( (current > arena->max_used) &&
                    (parsec_arena_trim_cache(arena, current - arena->max_used) < current - arena->max_used) ) {
                    allocation_error = "maximum allocation count reached";
                    goto allocation_failed;
                }
            }
            chunk = (parsec_arena_chunk_t*)arena->data_malloc(size);
            if(NULL == chunk) {
                allocation_error = "allocator returned NULL";
                goto allocation_failed;
            }
            PARSEC_OBJ_CONSTRUCT(&chunk->item, parsec_list_item_t);
            TRACE_MALLOC(arena_memory_alloc_key, size, chunk);
        }
        data->span = request * arena->elem_size;  /* the data is what was asked for, not the class */
    }
    if(NULL == chunk) return PARSEC_ERR_OUT_OF_RESOURCE;  /* no more */

#if defined(PARSEC_DEBUG_PARANOID)
    PARSEC_LIST_ITEM_SINGLETON( &chunk->item );
#endif
    TRACE_MALLOC(arena_memory_used_key, size, chunk);

    chunk->origin = arena;
    chunk->count = count;
    chunk->data = PARSEC_ALIGN_PTR( ((ptrdiff_t)chunk + sizeof(parsec_arena_chunk_t)),
                                    arena->alignment, void* );

    assert(0 == (((ptrdiff_t)chunk->data) % arena->alignment));
    assert((arena->elem_size + (ptrdiff_t)chunk->data)  <= (size + (ptrdiff_t)chunk));

    if( 1 == count ) data->span = arena->elem_size;  /* multi-element chunks set it above */

    copy->flags = PARSEC_DATA_FLAG_ARENA |
                  PARSEC_DATA_FLAG_PARSEC_OWNED |
                  PARSEC_DATA_FLAG_PARSEC_MANAGED;
    copy->dtt = dtt;
    copy->device_private = chunk->data;
    copy->arena_chunk = chunk;

    return PARSEC_SUCCESS;

  allocation_failed:
    PARSEC_DEBUG_VERBOSE(10, parsec_debug_output,
                         "Arena:\tfailed to allocate %zu data items of size %zu from arena %p, aligned by %zu: %s (used %d max %d)",
                         count, arena->elem_size, arena, arena->alignment, allocation_error, arena->used, arena->max_used);
    if(arena->max_used != INT32_MAX) {
        (void)parsec_atomic_fetch_sub_int32(&arena->used, count);
    }
    return PARSEC_ERR_OUT_OF_RESOURCE;
}

#include "parsec/utils/zone_malloc.h"
#include "mca/device/device_gpu.h"

#if defined(PARSEC_DEBUG)
static int64_t parsec_countable_incoming_message = 0xF000000000000000;
#endif  /* defined(PARSEC_DEBUG) */

static inline parsec_data_copy_t *
parsec_arena_internal_copy_new(parsec_arena_t *arena,
                               parsec_data_t *data,
                               size_t count, int device,
                               parsec_datatype_t dtt)
{
    parsec_data_copy_t *copy = NULL;
    parsec_data_t* ldata = data;
    if( NULL == data ) {
        ldata = parsec_data_new();
        if( NULL == ldata ) {
            return NULL;
        }
#if defined(PARSEC_DEBUG)
        /* Name the data with a default key to facilitate debugging */
        ldata->key = (uint64_t)parsec_atomic_fetch_inc_int64(&parsec_countable_incoming_message);
        ldata->key |= ((uint64_t)device) << 56;
#endif  /* defined(PARSEC_DEBUG) */
    }
    if( 0 == device ) {
        copy = parsec_data_copy_new(ldata, device, dtt,
                                    PARSEC_DATA_FLAG_PARSEC_OWNED | PARSEC_DATA_FLAG_PARSEC_MANAGED | PARSEC_DATA_FLAG_ARENA);
        if (NULL == copy) {
            goto free_and_return;
        }
        int rc = parsec_arena_allocate_device_private(copy, arena, count, device, dtt);
        if (PARSEC_SUCCESS != rc) {
            goto free_and_return;
        }
        return copy;
    }
    /**
     * This part is not really nice, it breaks the separation between devices, and how their memory is
     * managed. But, it should give nice performance improvements if the communication layer is
     * capable of sending or receiving data directly to and from the accelerator memory. The only drawback
     * is that once the GPU memory is full, this will fail, so the software will fall back to the
     * prior behavior, going through the CPU memory.
     *
     * The deallocation is not symmetric: regular GPU task copies are released
     * by the GPU management code, while self-contained temporaries are released
     * with their owning parsec_data_t.
     */
    parsec_device_gpu_module_t *gpu_device = (parsec_device_gpu_module_t *)parsec_mca_device_get(device);
    if (NULL == gpu_device) {
        goto free_and_return;
    }
    size_t size = count * arena->elem_size;
    void *device_private;
#if defined(PARSEC_GPU_ALLOC_PER_TILE)
    int rc = gpu_device->memory_allocate(gpu_device, size, &device_private);
    if( PARSEC_SUCCESS != rc ) {
        PARSEC_DEBUG_VERBOSE(10, parsec_debug_output, "Arena:\tallocate data copy on device %d of size %zu failed (out of memory)\n",
                             device, size);
        goto free_and_return;
    }
#else
    device_private = zone_malloc(gpu_device->memory, size);
    if( NULL == device_private ) {
        PARSEC_DEBUG_VERBOSE(10, parsec_debug_output, "Arena:\tallocate data copy on device %d of size %zu from zone %p failed (out of memory)\n",
                             device, size, (void *)gpu_device->memory);
        goto free_and_return;
    }
#endif
    copy = parsec_data_copy_new(ldata, device, dtt,
                                PARSEC_DATA_FLAG_PARSEC_OWNED | PARSEC_DATA_FLAG_PARSEC_MANAGED);
    if (NULL == copy) {
#if defined(PARSEC_GPU_ALLOC_PER_TILE)
        gpu_device->memory_free(gpu_device, device_private);
        PARSEC_DEBUG_VERBOSE(10, parsec_debug_output, "Arena:\tallocate data copy on device %d of size %zu failed to allocate copy (out of memory)\n",
                             device, size);
#else
        PARSEC_DEBUG_VERBOSE(10, parsec_debug_output, "Arena:\tallocate data copy on device %d of size %zu from zone %p failed to allocate copy (out of memory)\n",
                             device, size, (void *)gpu_device->memory);
        zone_free(gpu_device->memory, device_private);
#endif
        goto free_and_return;
    }
    copy->dtt = dtt;
    copy->device_private = device_private;
#if defined(PARSEC_GPU_ALLOC_PER_TILE)
    copy->arena_chunk = NULL;
    PARSEC_DEBUG_VERBOSE(10, parsec_debug_output, "Arena:\tallocate data copy on device %d of size %zu, data ptr %p",
                         device, size, (void*)copy->device_private);
#else
    copy->arena_chunk = (parsec_arena_chunk_t*)gpu_device->memory;
    PARSEC_DEBUG_VERBOSE(10, parsec_debug_output, "Arena:\tallocate data copy on device %d of size %zu from zone %p, data ptr %p",
                         device, size, (void*)copy->arena_chunk, (void*)copy->device_private);
#endif
    copy->version = 0;
    copy->coherency_state = PARSEC_DATA_COHERENCY_INVALID;
    copy->original->owner_device = device;
    copy->original->preferred_device = device;
    return copy;
  free_and_return:
    if( NULL != copy )
        PARSEC_DATA_COPY_RELEASE_NOCHECK(copy);
    if( NULL == data)
        PARSEC_OBJ_RELEASE(ldata); /* release the locally allocated data */
    return NULL;
}

parsec_data_copy_t *
parsec_arena_get_new_copy(parsec_arena_t *arena,
                          size_t count, int device,
                          parsec_datatype_t dtt)
{
    parsec_data_copy_t *dev0_copy, *copy;

    dev0_copy = parsec_arena_internal_copy_new(arena, NULL, count, 0 /* first allocate the copy on the device 0 */, dtt);
    if( NULL == dev0_copy ) {
        return NULL;
    }
    dev0_copy->coherency_state = PARSEC_DATA_COHERENCY_INVALID;
    dev0_copy->version = 0;  /* start from somewhere */
    if( 0 == device ) {
        copy = dev0_copy;
    } else {
        copy = parsec_arena_internal_copy_new(arena, dev0_copy->original, count, device, dtt);
        if( NULL == copy ) {
            copy = dev0_copy;  /* return the main memory data copy */
        }
    }
    /* The data exists only through its copies: drop the reference taken when
     * it was created. The copy we hand back keeps one reference of its own,
     * so the caller's release leaves it alive until every user has let go
     * and parsec_data_release_self_contained_data() returns the memory.
     */
    PARSEC_OBJ_RELEASE(dev0_copy->original);
    PARSEC_DATA_COPY_RETAIN(copy);
    return copy;
}

parsec_data_copy_t *
parsec_arena_get_new_flow_copy(parsec_arena_t *arena,
                               size_t count, int device,
                               parsec_datatype_t dtt,
                               const char *task_class, const char *flow)
{
    if( (0 == count) || (0 == arena->elem_size) ) {
        parsec_fatal("Flow %s of task class %s is a NEW of no byte (%zu elements of %zu bytes): "
                     "a NEW is the data its task writes, so it needs a size. "
                     "Data of no byte must come from a data collection.",
                     flow, task_class, count, arena->elem_size);
    }
    return parsec_arena_get_new_copy(arena, count, device, dtt);
}

void parsec_arena_release(parsec_data_copy_t* copy)
{
    parsec_data_t *data;
    parsec_arena_chunk_t *chunk;
    parsec_arena_t* arena;

    data  = copy->original;
    chunk = copy->arena_chunk;
    arena = chunk->origin;

    assert(NULL != arena);
    assert(0 == (((uintptr_t)arena)%sizeof(uintptr_t))); /* is it aligned */

    if( NULL != data )
        parsec_data_copy_detach( data, copy, 0 );

    parsec_arena_release_chunk(arena, chunk);
}
