/*
 * Copyright (c) 2015-2024 The University of Tennessee and The University
 *                         of Tennessee Research Foundation.  All rights
 *                         reserved.
 * Copyright (c) 2026      NVIDIA Corporation.  All rights reserved.
 */

#if !defined(PARSEC_CONFIG_H_HAS_BEEN_INCLUDED)
#error data_internal.h header should only be used after parsec_config.h has been included.
#endif  /* !defined(PARSEC_CONFIG_H_HAS_BEEN_INCLUDED) */

#ifndef DATA_INTERNAL_H_HAS_BEEN_INCLUDED
#define DATA_INTERNAL_H_HAS_BEEN_INCLUDED

/** @addtogroup parsec_internal_data
 *  @{
 */

#include "parsec/class/parsec_object.h"
#include "parsec/arena.h"
#include "parsec/data.h"
#include "parsec/class/parsec_future.h"
#include "parsec/utils/debug.h"
#include <limits.h>

/**
 * A memory layout: count elements of datatype, starting displ bytes after the
 * pointer of the data copy.
 */
typedef struct parsec_dep_layout_s {
    parsec_datatype_t          datatype;
    uint64_t                   count;
    int64_t                    displ;
} parsec_dep_layout_t;

/**
 * A tile whose columns are apart in host memory (a LAPACK storage). Its copies
 * on the devices keep the mb of the tile as leading dimension, as the tiles of
 * a tile storage do, and the default stage in and out convert between the two.
 * Layouts describe the host side: the communication engine is not handed a
 * device copy of such a tile.
 */
typedef struct parsec_data_strided_s {
    size_t                     column_bytes;    /**< bytes of a column the tile owns */
    size_t                     nb_columns;
    size_t                     host_stride;     /**< bytes between two columns in host memory */
    size_t                     device_stride;   /**< bytes between two columns on a device */
} parsec_data_strided_t;

/**
 * This structure is the keeper of all the information regarding
 * each unique data that can be handled by the system. It contains
 * pointers to the versions managed by each supported devices.
 */
struct parsec_data_s {
    parsec_object_t            super;

    parsec_atomic_lock_t       lock;

    int8_t                     owner_device;
    int8_t                     preferred_device; /* Hint set from the MEMADVICE device API to define on
                                                  * which device this data should be modified RW when there
                                                  * are multiple choices. -1 means no preference. */
    uint8_t                    has_user_device_copy; /* Sticky hint: an application device buffer was attached.
                                                      * Check the current slots before using it. */
    uint8_t                    short_columns;    /* The tile owns fewer rows than the full one of its
                                                  * collection: its packed bytes do not line up with
                                                  * the columns of a larger layout. */
    int32_t                    nb_copies;        /* How many valid copies are attached to this data */
    uint32_t                   mixed_receive_bytes; /* For a payload received for successors that declare
                                                     * it differently: its size, in bytes that lie in order
                                                     * in the buffer. Successors may then need a converted
                                                     * copy of their own. 0 for any other data. */
    parsec_data_key_t          key;
    struct parsec_data_collection_s*     dc;
    size_t                     span;          /* size in bytes of the memory layout */
    const parsec_data_strided_t *strided;     /* NULL unless host and device copies are laid out differently */
    struct parsec_data_copy_s *device_copies[];  /* this array allocated according to the number of devices
                                                  * (parsec_nb_devices). It points to the most recent
                                                  * version of the data.
                                                  */
};
PARSEC_DECLSPEC PARSEC_OBJ_CLASS_DECLARATION(parsec_data_t);

/**
 * This structure represent a device copy of a parsec_data_t.
 */
struct parsec_data_copy_s {
    parsec_list_item_t           super;

    int8_t                       device_index;         /**< Index in the original->device_copies array */
    parsec_data_flag_t           flags;
    uint8_t                      valid;                /**< Whether the bytes can be read. Which value they
                                                      *   are is the version's business. */
    uint8_t                      dirty;                /**< Set when the copy is written, cleared once the
                                                      *   value has reached the host. Of the dirty copies
                                                      *   only the one of the owner device is written back,
                                                      *   see parsec_data_copy_owns_value(). */

    int32_t                      readers;

    uint32_t                     version;

    struct parsec_data_copy_s   *older;              /**< unused yet */
    parsec_data_t               *original;
    struct parsec_arena_chunk_s *arena_chunk;        /**< If this is an arena-based data, keep
                                                      *   the chunk pointer here, to avoid
                                                      *   risky pointers arithmetic (pointers misalignment
                                                      *   depending on many parameters) */
    void                        *device_private;     /**< The pointer to the device-specific data.
                                                      *   Overlay data distributions assume that arithmetic
                                                      *   can be done on these pointers. */
    parsec_data_status_t         data_transfer_status;  /**< Have we scheduled a communication to update this data yet?
                                                      *   Possible values are NOT_TRANSFER, UNDER_TRANSFER, TRANSFER_COMPLETE.
                                                      *   NB: this closely follows, but is not equivalent, to
                                                      *   an invalid copy. A data copy that is 'under transfer' is
                                                      *   always invalid. However, a data copy that is invalid could be
                                                      *   so for many reasons, not necessarily because a transfer is ongoing.
                                                      *   We use this transfer_status to guard scheduling multiple transfers
                                                      *   on the same data. */
    parsec_dep_layout_t          layout;             /**< What this copy holds, and what a dependency that does not say
                                                      *   otherwise sends of it: its datatype, one element at
                                                      *   displacement 0. A copy received as AUTO
                                                      *   (PARSEC_ARENA_AUTO) instead holds the elements that
                                                      *   arrived, where they arrived. Every copy of a data takes
                                                      *   the layout of the one it is made from. */
    parsec_data_copy_alloc_cb   *alloc_cb;           /**< callback to allocate data copy memory */
    parsec_data_copy_release_cb *release_cb;         /**< callback to release data copy memory */
    int32_t                      writers;            /**< Tasks writing this device copy together, unordered by the runtime
                                                      *   (PARSEC_FLOW_CONCURRENT_WRITE flows); exclusive writers are not
                                                      *   counted. The device keeps the copy off its lists until the last
                                                      *   is done. */
};

#define PARSEC_DATA_CREATE_ON_DEMAND ((parsec_data_copy_t*)(intptr_t)(-1))

PARSEC_DECLSPEC PARSEC_OBJ_CLASS_DECLARATION(parsec_data_copy_t);

#define PARSEC_DATA_GET_COPY(DATA, DEVID) \
    ((DATA)->device_copies[(DEVID)])

/* parsec_data_create() for a tile that does not have the default datatype of
 * its collection. */
parsec_data_t *parsec_data_create_typed(parsec_data_t **holder, parsec_data_collection_t *desc,
                                        parsec_data_key_t key, void *ptr, size_t size,
                                        parsec_data_flag_t flags, parsec_datatype_t datatype,
                                        int short_columns, const parsec_data_strided_t *strided);

/* Publish a write to a pinned host copy. An assignment starts at 1;
 * a returning tile carries its remote version as a lower bound. */
void parsec_data_mark_written_back(parsec_data_copy_t *destination, uint32_t minimum_version);

/**
 * An accelerator copy becomes a placeholder when a device reclaims its memory
 * while somebody else still points at it. A reshape promise parked in a data
 * repository, an outbound message, or a task that has not been scheduled yet
 * all hold a reference on the copy object, so the object cannot be destroyed,
 * but the bytes it used to hold are needed by another data.
 *
 * A placeholder stays attached to its original, keeps the version its content
 * had when the memory was taken, and is invalid with nothing in flight. That is
 * enough for every consumer to recover: the device it belongs to gives it memory
 * again and stages the value back in from the host mirror, a transfer looking
 * for a source passes it over because it holds no memory, and a host task reads
 * the mirror directly.
 */
static inline int parsec_data_copy_is_placeholder(const parsec_data_copy_t *copy)
{
    return (0 != copy->device_index) && (NULL == copy->device_private) &&
           (NULL != copy->original);
}

/*
 * The state of a data copy (version, validity, transfer status, readers,
 * writers) and the owner of a data change only through data.c and the
 * functions below. They are inline: each is the field update it names, with
 * no test or atomic of its own beyond what the name says.
 */

/** A copy claimed exclusively has its readers driven this far below zero.
 *  Whoever wants to read it counts itself in and then looks at what it got: a
 *  negative count means somebody is emptying or disposing of the copy, and the
 *  reader steps back out. */
#define PARSEC_DATA_COPY_CLAIMED 1024

/** The version of a copy that holds no value. */
#define PARSEC_DATA_COPY_NO_VERSION UINT_MAX

/* Readers. Both return the count before the call. */
static inline int32_t parsec_data_copy_pin(parsec_data_copy_t *copy)
{
    return parsec_atomic_fetch_inc_int32(&copy->readers);
}

static inline int32_t parsec_data_copy_unpin(parsec_data_copy_t *copy)
{
    return parsec_atomic_fetch_dec_int32(&copy->readers);
}

/** Count a reader, unless the copy is claimed. Return 0 if it is. */
static inline int parsec_data_copy_try_pin(parsec_data_copy_t *copy)
{
    if( parsec_data_copy_pin(copy) >= 0 ) return 1;
    (void)parsec_data_copy_unpin(copy);
    return 0;
}

/** Claim a copy nobody reads. Return 0 if somebody does. */
static inline int parsec_data_copy_try_claim(parsec_data_copy_t *copy)
{
    return parsec_atomic_cas_int32(&copy->readers, 0, -PARSEC_DATA_COPY_CLAIMED);
}

static inline void parsec_data_copy_unclaim(parsec_data_copy_t *copy)
{
    (void)parsec_atomic_fetch_add_int32(&copy->readers, PARSEC_DATA_COPY_CLAIMED);
}

/* The tasks writing a device copy together. */
static inline void parsec_data_copy_join_writers(parsec_data_copy_t *copy)
{
    (void)parsec_atomic_fetch_inc_int32(&copy->writers);
}

/** Return 1 to the last writer out. */
static inline int parsec_data_copy_leave_writers(parsec_data_copy_t *copy)
{
    return 1 == parsec_atomic_fetch_dec_int32(&copy->writers);
}

/* Transfer status. */
static inline void parsec_data_copy_begin_transfer(parsec_data_copy_t *copy)
{
    copy->data_transfer_status = PARSEC_DATA_STATUS_UNDER_TRANSFER;
}

static inline void parsec_data_copy_end_transfer(parsec_data_copy_t *copy)
{
    copy->data_transfer_status = PARSEC_DATA_STATUS_COMPLETE_TRANSFER;
}

/** Nothing is in flight and nothing was brought in. */
static inline void parsec_data_copy_reset_transfer(parsec_data_copy_t *copy)
{
    copy->data_transfer_status = PARSEC_DATA_STATUS_NOT_TRANSFER;
}

/* A message coming into a copy. */
static inline void parsec_data_copy_begin_receive(parsec_data_copy_t *copy)
{
    parsec_data_copy_begin_transfer(copy);
    copy->flags |= PARSEC_DATA_FLAG_TRANSIT;
}

static inline void parsec_data_copy_end_receive(parsec_data_copy_t *copy)
{
    copy->valid = 1;
    copy->dirty = 1;
    copy->flags &= ~PARSEC_DATA_FLAG_TRANSIT;
    parsec_data_copy_end_transfer(copy);
}

/* Validity. */

/** The copy can be read, and holds nothing that would be lost with it. */
static inline void parsec_data_copy_validate(parsec_data_copy_t *copy)
{
    copy->valid = 1;
    copy->dirty = 0;
}

/** The host has the value of the copy, or does not want it anymore. */
static inline void parsec_data_copy_clean(parsec_data_copy_t *copy)
{
    copy->dirty = 0;
}

/** The copy cannot be read; it keeps the version it last held. */
static inline void parsec_data_copy_invalidate(parsec_data_copy_t *copy)
{
    copy->valid = 0;
    copy->dirty = 0;
}

/* Versions. */
static inline void parsec_data_copy_set_version(parsec_data_copy_t *copy, uint32_t version)
{
    copy->version = version;
}

/** The copy holds no value: invalid, and of no version. */
static inline void parsec_data_copy_discard_value(parsec_data_copy_t *copy)
{
    parsec_data_copy_invalidate(copy);
    parsec_data_copy_set_version(copy, PARSEC_DATA_COPY_NO_VERSION);
}

/** A newly allocated buffer, at version 0 and holding nothing yet. */
static inline void parsec_data_copy_reset(parsec_data_copy_t *copy)
{
    parsec_data_copy_invalidate(copy);
    parsec_data_copy_set_version(copy, 0);
}

/** DESTINATION holds, or is about to, the value of SOURCE, followed by
 *  WRITES modifications of it. */
static inline void parsec_data_copy_take_version(parsec_data_copy_t *destination,
                                                 const parsec_data_copy_t *source,
                                                 uint32_t writes)
{
    parsec_data_copy_set_version(destination, source->version + writes);
}

/** The value of the copy was modified in place. */
static inline void parsec_data_copy_advance_version(parsec_data_copy_t *copy)
{
    copy->version++;
}

/** The modification counted on did not happen. */
static inline void parsec_data_copy_revert_version(parsec_data_copy_t *copy)
{
    copy->version--;
}

/** The value of SOURCE reached DESTINATION: both now hold it. */
static inline void parsec_data_copy_share_value(parsec_data_copy_t *destination,
                                                parsec_data_copy_t *source)
{
    parsec_data_copy_take_version(destination, source, 0);
    parsec_data_copy_validate(destination);
    parsec_data_copy_validate(source);
}

/** Whether an accelerator copy holds the only instance of a value that has to
 *  survive it: it was written on the device that owns the data, and has not been
 *  written back since. A replica of it on another device is not the owner. */
static inline int parsec_data_copy_owns_value(const parsec_data_copy_t *copy)
{
    return copy->dirty && (NULL != copy->original) &&
           (copy->original->owner_device == copy->device_index);
}

/* Ownership. */
static inline void parsec_data_set_owner(parsec_data_t *data, int device)
{
    data->owner_device = (int8_t)device;
}

/** Hand the data to NEW_OWNER if DEVICE owns it. */
static inline void parsec_data_replace_owner(parsec_data_t *data, int device, int new_owner)
{
    if( data->owner_device == device ) {
        parsec_data_set_owner(data, new_owner);
    }
}

int parsec_data_release_self_contained_data(parsec_data_t* data);
/** Same, for callers that already hold EXTRA_REFS (at least one) references on
 *  DATA beyond the ones held by its own copies. Those references keep DATA
 *  alive for the duration of the call, are discounted when deciding whether
 *  the data is only reachable through its own copies, and the call gives them
 *  back: the caller must not touch DATA afterwards. The plain variant above
 *  takes the reference it needs itself. */
int parsec_data_release_self_contained_data_ext(parsec_data_t* data, int32_t extra_refs);
void parsec_data_protect_cpu_mirror(parsec_data_t* data);
/**
 * Retain and release the copies of a data. Every reference taken on or given
 * back by a copy goes through these, never through PARSEC_OBJ_RETAIN or
 * PARSEC_OBJ_RELEASE (which refuse to compile on a copy): this is where what
 * the data needs to know about the use of its copies is kept up to date.
 *
 * PARSEC_DATA_COPY_RELEASE decreases the refcount of the copy. If the refcount
 * reaches 0 the copy is destroyed and the pointer is set to NULL. It also
 * releases the data and all its copies when this was their last use, see
 * parsec_data_release_self_contained_data. Use PARSEC_DATA_COPY_RELEASE_NOCHECK
 * where that is not wanted, typically while doing it, or for a copy that is not
 * attached to a data.
 */
static inline void __parsec_data_copy_release_nocheck(parsec_data_copy_t** copy)
{
    int32_t remaining;
    PARSEC_DEBUG_VERBOSE(20, parsec_debug_output, "Release data copy %p at %s:%d", *copy, __FILE__, __LINE__);
    PARSEC_OBJ_RELEASE_REMAINING(*copy, remaining);
    (void)remaining;
}
#define PARSEC_DATA_COPY_RELEASE_NOCHECK(COPY) \
    __parsec_data_copy_release_nocheck(&(COPY))

static inline void __parsec_data_copy_release(parsec_data_copy_t** copy)
{
    parsec_data_copy_t *data_copy = *copy;
    parsec_data_t *original = (NULL != data_copy) ? data_copy->original : NULL;
    int release_protected_cpu_mirror, releasing_protected_cpu_mirror;
    int32_t refs, remaining;

    PARSEC_DEBUG_VERBOSE(20, parsec_debug_output, "Release data copy %p at %s:%d", *copy, __FILE__, __LINE__);
    /* Only a data without a collection can be self-contained: a collection
     * holds a reference on the data it hands out, so there is nothing to look
     * for once this copy is released. Do not touch the data at all.
     */
    if( (NULL == original) || (NULL != original->dc) ) {
        PARSEC_OBJ_RELEASE_REMAINING(*copy, remaining);
        (void)remaining;
        return;
    }
    release_protected_cpu_mirror =
        (NULL != original->device_copies[0]) &&
        (0 != (original->device_copies[0]->flags & PARSEC_DATA_FLAG_CPU_MIRROR_PROTECTED));
    releasing_protected_cpu_mirror =
        release_protected_cpu_mirror && (data_copy == original->device_copies[0]);

    /* A self-contained CPU mirror can be the last host-side handle for GPU
     * propagated data. Keep that final reference until the GPU copies can be
     * released with the rest of the self-contained data.
     */
    if( (0 != (data_copy->flags & PARSEC_DATA_FLAG_CPU_MIRROR_PROTECTED)) &&
        (1 == data_copy->super.super.obj_reference_count) ) {
        if( parsec_data_release_self_contained_data(original) ) {
            *copy = NULL;
        }
        return;
    }
    /* Somebody besides the data and us is still using the copy, so after our
     * release it still has a user and the data cannot be self-contained: give
     * our reference back and leave, without ever holding the data. Whoever
     * drops the copy to its last user looks at the data then. We must not hold
     * the data meanwhile: that look counts every reference it finds on the data,
     * ours included, and finding it would conclude the data is still in use,
     * while we have gone without looking again.
     */
    refs = data_copy->super.super.obj_reference_count;
    while( refs > 2 ) {
        if( parsec_atomic_cas_int32(&data_copy->super.super.obj_reference_count, refs, refs - 1) ) {
            return;
        }
        refs = data_copy->super.super.obj_reference_count;
    }
    /* Hold the original across the release of our copy. Dropping our reference
     * hands the copy to whoever still owns one, and destroying the last copy
     * destroys the original too, so neither may be dereferenced afterwards.
     * This reference is what the _ext variant below relies on, discounts, and
     * gives back, under the lock, whatever the count the release leaves: a
     * user that arrived since the test above must not find it still held.
     */
    PARSEC_OBJ_RETAIN(original);
    PARSEC_OBJ_RELEASE_REMAINING(*copy, remaining);
    (void)remaining;
    if( release_protected_cpu_mirror ) {
        if( parsec_data_release_self_contained_data_ext(original, 1) && releasing_protected_cpu_mirror ) {
            *copy = NULL;
        }
        return;
    }
    parsec_data_release_self_contained_data_ext(original, 1);
}
#define PARSEC_DATA_COPY_RELEASE(COPY) \
    __parsec_data_copy_release(&(COPY))

/* Retain the copy, and return its reference count once this retain is accounted for */
static inline int32_t __parsec_data_copy_retain(parsec_data_copy_t* copy)
{
    PARSEC_DEBUG_VERBOSE(20, parsec_debug_output, "Retain data copy %p at %s:%d", copy, __FILE__, __LINE__);
    return parsec_obj_update((parsec_object_t*)copy, 1);
}
#define PARSEC_DATA_COPY_RETAIN(COPY) \
    __parsec_data_copy_retain((COPY))

/**
 * Return the device private pointer for a datacopy.
 */
#define PARSEC_DATA_COPY_GET_PTR(COPY) \
    ((COPY) ? (COPY)->device_private : NULL)

/** @} */

#endif  /* DATA_INTERNAL_H_HAS_BEEN_INCLUDED */
