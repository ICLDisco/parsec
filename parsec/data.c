/*
 * Copyright (c) 2012-2025 The University of Tennessee and The University
 *                         of Tennessee Research Foundation.  All rights
 *                         reserved.
 * Copyright (c) 2026      NVIDIA Corporation.  All rights reserved.
 */

#include "parsec/parsec_config.h"
#include "parsec/class/lifo.h"
#include "parsec/constants.h"
#include "parsec/mca/device/device.h"
#include "parsec/utils/debug.h"
#include "parsec/data_internal.h"
#include "parsec/arena.h"
#include "parsec/parsec_description_structures.h"
#include "parsec/sys/atomic.h"
#include "parsec/remote_dep.h"
#include "parsec/parsec_internal.h"
#include "parsec/utils/zone_malloc.h"
#include "parsec/mca/device/device_gpu.h"

static parsec_lifo_t parsec_data_lifo;
static parsec_lifo_t parsec_data_copies_lifo;


static void parsec_data_copy_construct(parsec_data_copy_t* obj)
{
    obj->device_index         = 0;
    obj->flags                = 0;
    obj->coherency_state      = PARSEC_DATA_COHERENCY_INVALID;
    obj->readers              = 0;
    obj->version              = 0;
    obj->older                = NULL;
    obj->original             = NULL;
    obj->device_private       = NULL;
    obj->arena_chunk          = NULL;
    obj->data_transfer_status = PARSEC_DATA_STATUS_NOT_TRANSFER;
    obj->dtt                  = PARSEC_DATATYPE_NULL;
    obj->alloc_cb             = NULL;
    obj->release_cb           = NULL;
    obj->writers              = 0;
    PARSEC_DEBUG_VERBOSE(20, parsec_debug_output, "Allocate data copy %p", obj);
}

static void parsec_data_copy_destruct(parsec_data_copy_t* obj)
{
    PARSEC_DEBUG_VERBOSE(20, parsec_debug_output, "Destruct data copy %p (attached to %p)", obj, obj->original);

    /* If the copy is still attached to a data we should detach it first */
    if( NULL != obj->original) {
        parsec_data_copy_detach(obj->original, obj, obj->device_index);
        assert( NULL == obj->original );
    }

    if( (obj->flags & PARSEC_DATA_FLAG_ARENA) && (NULL != obj->arena_chunk) ) {
        /* It is an arena that is now unused.
         * give the chunk back to the arena memory management.
         * obj is already detached from obj->original, but this frees the arena chunk */
        parsec_arena_release(obj);
    }

    if (NULL != obj->release_cb) {
        obj->release_cb(obj, obj->device_index);
    }
}

PARSEC_OBJ_CLASS_INSTANCE(parsec_data_copy_t, parsec_list_item_t,
                   parsec_data_copy_construct,
                   parsec_data_copy_destruct);

static void parsec_data_construct(parsec_data_t* obj )
{
    obj->owner_device     = -1;
    obj->preferred_device = -1;
    obj->auto_sized       = 0;
    obj->has_user_device_copy = 0;
    obj->auto_displ       = 0;
    obj->key              = 0;
    obj->span             = 0;
    obj->nb_copies        = 0;
    for( uint32_t i = 0; i < parsec_nb_devices;
         obj->device_copies[i] = NULL, i++ );
    obj->dc               = NULL;
    parsec_atomic_lock_init(&obj->lock);
    PARSEC_DEBUG_VERBOSE(20, parsec_debug_output, "Allocate data %p", obj);
}

/**
 * Detach the copies of OBJ and drop the data's own reference on them.
 *
 * With KEEP_HELD_HOST, a lone host copy that somebody else still references is
 * not detached: it is orphaned instead. It stays attached to OBJ, which it keeps
 * alive through its attachment reference, until its last reference is released.
 * A copy on an accelerator that is read or referenced is left attached too, but
 * it is not orphaned: its device still owns the reference the data would drop.
 */
static void parsec_data_release_copies(parsec_data_t* obj, int keep_held_host)
{
    for( uint32_t i = 0; i < parsec_nb_devices; i++ ) {
        parsec_data_copy_t *copy = NULL;
        parsec_device_module_t *device = parsec_mca_device_get(i);
#if !defined(PARSEC_DEBUG_PARANOID)
        if(NULL == device) {
            assert(NULL == obj->device_copies[i]);
            continue;
        }
#endif  /* !defined(PARSEC_DEBUG_PARANOID) */
        while( (copy = obj->device_copies[i]) != NULL ) {
#if defined(PARSEC_DEBUG_PARANOID)
            if( NULL == device ) {  /* complain if data copies exists for devices that have been removed */
                parsec_output(1, "Data copy %p for data_t %p reside on an non-valid device (%d).\n",
                              copy, copy->original, i);
            }
#endif  /* defined(PARSEC_DEBUG_PARANOID) */
            /* A placeholder is in none of its device's lists, so the release
             * list never reaches it: it goes with its data. */
            int placeholder = parsec_data_copy_is_placeholder(copy);
            int releasable = placeholder || !PARSEC_DEV_IS_GPU(device->type);
            if( keep_held_host && releasable && (NULL == copy->older)
             && (copy->super.super.obj_reference_count > 1) ) {
                /* Whoever holds the copy may still be about to dereference its
                 * original, and detaching would let the data go from under
                 * them. Flag the copy so that the self-contained data logic
                 * leaves it alone, then give up the data's own reference.
                 */
                parsec_atomic_lock(&obj->lock);
                copy->flags |= PARSEC_DATA_FLAG_ORPHAN;
                parsec_atomic_unlock(&obj->lock);
                PARSEC_DATA_COPY_RELEASE(copy);
                break;
            }
            int claimed_device_copy = 0;
            if( keep_held_host && !releasable && (NULL == copy->older)
             && ((0 != copy->readers) || (copy->super.super.obj_reference_count > 1)
                 || !(claimed_device_copy = parsec_atomic_cas_int32(&copy->readers, 0,
                                                                    -PARSEC_DEVICE_DATA_COPY_ATOMIC_SENTINEL))) ) {
                /* A copy on an accelerator that somebody still reads, or holds,
                 * must stay attached: whoever holds it dereferences its original
                 * (a reader handing its pin back does so to find the data to
                 * keep alive), and detaching would let the data go from under
                 * them. The device owns the reference that keeps the copy in its
                 * lists, so there is none to give up here. The copy keeps the
                 * data, which the release of the last reader, or the eviction of
                 * the copy, takes down through the self-contained logic. */
                break;
            }
            assert(obj->super.obj_reference_count > 1);
            parsec_data_copy_detach( obj, copy, i );
            if( claimed_device_copy ) {
                /* The device never saw the copy change hands: it frees the memory of what it
                 * finds detached when it gets to it. The claim only had to keep it from
                 * emptying the copy, and dropping the data, from under us while we did. */
                (void)parsec_atomic_fetch_add_int32(&copy->readers,
                                                    PARSEC_DEVICE_DATA_COPY_ATOMIC_SENTINEL);
            }
            if ( releasable ) {
                /**
                 * GPU copies are normally stored in LRU lists, and must be
                 * destroyed by the release list to free the memory on the device
                 */
                PARSEC_DATA_COPY_RELEASE(copy);
            }
        }
    }
}

static void parsec_data_destruct(parsec_data_t* obj )
{
    PARSEC_DEBUG_VERBOSE(20, parsec_debug_output, "Destruct data %p", obj);
    /* A release that leaves the data in place gives its references back while
     * it holds the lock, and lets go of the lock after: the last reference may
     * have gone in between (see parsec_data_release_self_contained_data_ext).
     * Wait for it before the memory goes. */
    parsec_atomic_lock(&obj->lock);
    parsec_atomic_unlock(&obj->lock);
    parsec_data_release_copies(obj, 0);
    for( uint32_t i = 0; i < parsec_nb_devices; i++ )
        assert(NULL == obj->device_copies[i]);
    assert(0 == obj->nb_copies);
}

PARSEC_OBJ_CLASS_INSTANCE(parsec_data_t, parsec_object_t,
                   parsec_data_construct,
                   parsec_data_destruct
                   );

int parsec_data_init(parsec_context_t* context)
{
    PARSEC_OBJ_CONSTRUCT(&parsec_data_lifo, parsec_lifo_t);
    PARSEC_OBJ_CONSTRUCT(&parsec_data_copies_lifo, parsec_lifo_t);
    /**
     * This is a trick. Now that we know the number of available devices
     * we can update the size of the parsec_data_t class to the correct value.
     * The size is computed from the static size of the type, not incremented,
     * so it does not grow if the runtime is initialized multiple times.
     */
    if( !parsec_mca_device_registration_completed(context) ) {
        parsec_warning("Cannot configure the data infrastructure as the devices layer has not yet been froze.");
        return PARSEC_ERROR;
    }
    parsec_data_t_class.cls_sizeof = sizeof(parsec_data_t) + sizeof(parsec_data_copy_t*) * parsec_nb_devices;
    return PARSEC_SUCCESS;
}

int parsec_data_fini(parsec_context_t* context)
{
    PARSEC_OBJ_DESTRUCT(&parsec_data_lifo);
    PARSEC_OBJ_DESTRUCT(&parsec_data_copies_lifo);
    /* back to the static size, the number of devices may differ next time */
    parsec_data_t_class.cls_sizeof = sizeof(parsec_data_t);
    (void)context;
    return PARSEC_SUCCESS;
}

/**
 *
 */
parsec_data_t* parsec_data_new(void)
{
    parsec_data_t* item = (parsec_data_t*)parsec_lifo_pop(&parsec_data_lifo);
    if( NULL == item ) {
        item = PARSEC_OBJ_NEW(parsec_data_t);
        if( NULL == item ) return NULL;
    } else {
        PARSEC_OBJ_CONSTRUCT(item, parsec_object_t);
    }
    return item;
}

/**
 *
 */
void parsec_data_delete(parsec_data_t* data)
{
    PARSEC_LIST_ITEM_SINGLETON((parsec_list_item_t*)data);
    parsec_lifo_push(&parsec_data_lifo, (parsec_list_item_t*)data);
}

inline int
parsec_data_copy_attach(parsec_data_t* data,
                        parsec_data_copy_t* copy,
                        uint8_t device)
{
    assert(NULL == copy->original);
    assert(NULL == copy->older);

    copy->device_index    = device;
    copy->original        = data;
    /* Never hide an application buffer behind a second copy. The device
     * manager must always find the same storage until explicit detach. */
    copy->older = (0 == device) ? data->device_copies[device] : NULL;
    if( !parsec_atomic_cas_ptr(&data->device_copies[device], copy->older, copy) ) {
        copy->older    = NULL;
        copy->original = NULL;  /* reset the original if the CAS fails */
        return PARSEC_ERROR;
    }
    if( (0 != device) && !(copy->flags & PARSEC_DATA_FLAG_PARSEC_OWNED) ) {
        data->has_user_device_copy = 1;
        /* The runtime gives a layout only to the device copies it allocates. A
         * transfer described against this copy and read from the host one keeps
         * its layout only if the two copies have the same datatype. */
        if( (PARSEC_DATATYPE_NULL == copy->dtt) && (NULL != data->device_copies[0]) ) {
            copy->dtt = data->device_copies[0]->dtt;
        }
    }
    parsec_atomic_fetch_add_int32(&data->nb_copies, 1);
    PARSEC_OBJ_RETAIN(data);
    return PARSEC_SUCCESS;
}

/**
 * In the current version only the latest copy of a data for each device can
 * be safely removed.
 */
int parsec_data_copy_detach(parsec_data_t* data,
                            parsec_data_copy_t* copy,
                            uint8_t device)
{
    parsec_data_copy_t* obj = data->device_copies[device];
    if( obj != copy ) {
        return PARSEC_ERR_NOT_FOUND;
    }
    data->device_copies[device] = copy->older;
    parsec_atomic_fetch_add_int32(&data->nb_copies, -1);
    if( device == data->owner_device ) {
        /* The owner is about to be gone, and a later copy allocated on the same
         * device would otherwise be taken for the reference value and left
         * unread. Let the next accessor find out who holds it. */
        data->owner_device = -1;
    }

    copy->original     = NULL;
    copy->older        = NULL;
    PARSEC_OBJ_RELEASE(data);

    return PARSEC_SUCCESS;
}

/**
 * Allocate a data copy and attach it as a device specific copy. The data must
 * not be NULL in order for this operation to be relevant.
 * Data copy type is set to the specified one.
 */
parsec_data_copy_t* parsec_data_copy_new(parsec_data_t* data, uint8_t device,
                                         parsec_datatype_t dtt, parsec_data_flag_t flags)
{
    parsec_data_copy_t* copy;

    copy = (parsec_data_copy_t*)parsec_lifo_pop(&parsec_data_copies_lifo);
    if( NULL == copy ) {
        copy = PARSEC_OBJ_NEW(parsec_data_copy_t);
        if( NULL == copy ) {
            return NULL;
        }
    } else {
        PARSEC_OBJ_CONSTRUCT(copy, parsec_data_copy_t);
    }
    copy->flags = flags;
    copy->dtt = dtt;
    if( PARSEC_SUCCESS != parsec_data_copy_attach(data, copy, device) ) {
        PARSEC_DATA_COPY_RELEASE(copy);
        return NULL;
    }
    return copy;
}


#if 0
/*
 * WARNING: Is this function useful or should it be removed ?
 */
/**
 * Find the corresponding copy of the data on the requested device. If the
 * copy is not available in the access mode requested, a new version will
 * be created. If no transfer is required the correct version will be set
 * into dest and the function returns 0. If a transfer is necessary, dest
 * will contain the pointer to the copy to be transferred to, and the function
 * will return 1. All other cases should be considered as errors, and a
 * negative value must be returned (corresponding to a specific PARSEC_
 * error code.
 */
int parsec_data_get_device_copy(parsec_data_copy_t* source,
                               parsec_data_copy_t** dest,
                               uint8_t device,
                               uint8_t access_mode)
{
    parsec_data_copy_t* copy;
    parsec_data_t* original;
    int transfer = 0;

    if( device == source->device_index ) {
        *dest = source;
        return 0;
    }
    original = source->original;
    /* lock the original data */
    copy = original->device_copies[device];
    while( NULL != copy ) {
        if( source->version == copy->version )
            break;
        copy = copy->older;
    }
    if( NULL == copy ) {
        *dest = copy = parsec_data_copy_new(original, device);
        transfer = 1;
    } else if( source->version == copy->version ) {
        *dest = copy;
    }
    /* unlock the original data */

    return transfer;
}
#endif

/**
 * Beware: Before calling this function the owner of the data must be
 * saved in order to know where to transfer the data from. Once this
 * function returns, the ownership is transferred based on the access
 * mode and the knowledge about the location of the most up-to-date
 * version of the data is lost.
 */
int parsec_data_transfer_ownership_to_copy(parsec_data_t* data,
                                           uint8_t device,
                                           uint8_t access_mode)
{
    int transfer_required;
    parsec_atomic_lock(&data->lock);
    transfer_required = parsec_data_start_transfer_ownership_to_copy(data, device, access_mode);
    parsec_data_end_transfer_ownership_to_copy(data, device, access_mode);
    parsec_atomic_unlock(&data->lock);
    return transfer_required;
}

/* The caller holds data->lock. A write-back may bring a version from a
 * different data object, whose version counter is independent of ours. */
static void parsec_data_mark_modified_locked(parsec_data_t *data, uint32_t device,
                                             uint32_t version)
{
    for( uint32_t index = 0; index < parsec_nb_devices; index++ ) {
        const parsec_data_copy_t *copy = data->device_copies[index];
        if( (NULL == copy) || (PARSEC_DATA_COHERENCY_INVALID == copy->coherency_state) ) continue;
        if( copy->version >= version ) version = copy->version + 1;
    }
    data->device_copies[device]->version = version;
    parsec_data_start_transfer_ownership_to_copy(data, device, PARSEC_FLOW_ACCESS_WRITE);
    parsec_data_end_transfer_ownership_to_copy(data, device, PARSEC_FLOW_ACCESS_WRITE);
}

int parsec_data_mark_modified(parsec_data_t *data, uint32_t device)
{
    int rc = PARSEC_SUCCESS;
    if( (NULL == data) || (device >= parsec_nb_devices) ) return PARSEC_ERR_BAD_PARAM;

    parsec_atomic_lock(&data->lock);
    parsec_data_copy_t *copy = data->device_copies[device];
    if( (NULL == copy) || (NULL == copy->device_private) ||
        (PARSEC_DATA_CREATE_ON_DEMAND == copy->device_private) ) {
        rc = PARSEC_ERR_NOT_FOUND;
    } else if( (0 != device) && (copy->flags & PARSEC_DATA_FLAG_PARSEC_OWNED) ) {
        /* Only the accelerator manager can move a cached copy to its dirty list. */
        rc = PARSEC_ERR_NOT_SUPPORTED;
    } else if( (0 != copy->readers) || (0 != copy->writers) ||
               (PARSEC_DATA_STATUS_UNDER_TRANSFER == copy->data_transfer_status) ) {
        rc = PARSEC_ERR_BUSY;
    } else {
        parsec_data_mark_modified_locked(data, device, 1);
    }
    parsec_atomic_unlock(&data->lock);
    return rc;
}

void parsec_data_mark_modified_from_copy(parsec_data_copy_t *destination,
                                         const parsec_data_copy_t *source)
{
    parsec_data_t *data = destination->original;
    if( NULL == data ) return;

    /* The caller's reader pin keeps an older GPU write-back out until the
     * new version is visible. Only an attached host copy publishes a write. */
    parsec_atomic_lock(&data->lock);
    if( data->device_copies[0] == destination ) {
        parsec_data_mark_modified_locked(data, 0, source->version);
    }
    parsec_atomic_unlock(&data->lock);
}

void parsec_data_end_transfer_ownership_to_copy(parsec_data_t* data,
                                                uint8_t device,
                                                uint8_t access_mode)
{
    parsec_data_copy_t* copy;

    assert(NULL != data);
    copy = data->device_copies[device];
    PARSEC_DEBUG_VERBOSE(10, parsec_debug_output,
                         "DEV[%d]: end transfer ownership of data %p to copy %p in mode %d",
                         device, data, copy, access_mode);
    assert( NULL != copy );
    assert(copy->data_transfer_status != PARSEC_DATA_STATUS_UNDER_TRANSFER /* this must be set by the caller */);
    /* A copy that already holds the latest, not yet written back, value stays
     * owned when it is only read: nothing is shared with another copy, so
     * demoting it would let the device reclaim it as if the host had its value. */
    if( (PARSEC_FLOW_ACCESS_READ & access_mode)
     && ((PARSEC_DATA_COHERENCY_OWNED != copy->coherency_state)
         || (PARSEC_FLOW_ACCESS_WRITE & access_mode)) ) {
        copy->coherency_state = PARSEC_DATA_COHERENCY_SHARED;
    }
    if( PARSEC_FLOW_ACCESS_WRITE & access_mode ) {
        copy->coherency_state = PARSEC_DATA_COHERENCY_OWNED;
    }
}

int parsec_data_start_transfer_ownership_to_copy(parsec_data_t* data,
                                                 uint8_t device,
                                                 uint8_t access_mode)
{
    uint32_t i;
    int transfer_required = 0;
    int valid_copy = data->owner_device;
    parsec_data_copy_t* copy;

    assert(NULL != data);

    copy = data->device_copies[device];
    assert( NULL != copy );

    if( valid_copy == device ) {
        PARSEC_DEBUG_VERBOSE(10, parsec_debug_output,
                             "DEV[%d]: already has ownership of data %p to copy %p in mode %d",
                             device, data, copy, access_mode);
        goto bookkeeping;
    }
    PARSEC_DEBUG_VERBOSE(10, parsec_debug_output,
                         "DEV[%d]: start transfer ownership of data %p to copy %p in mode %d",
                         device, data, copy, access_mode);

    switch( copy->coherency_state ) {
    case PARSEC_DATA_COHERENCY_INVALID:
        transfer_required = 1;
        if( -1 == valid_copy ) {
            for( i = 0; i < parsec_nb_devices; i++ ) {
                if( NULL == data->device_copies[i] ) continue;
                if( PARSEC_DATA_COHERENCY_INVALID == data->device_copies[i]->coherency_state ) continue;
                assert( PARSEC_DATA_COHERENCY_EXCLUSIVE == data->device_copies[i]->coherency_state
                     || PARSEC_DATA_COHERENCY_SHARED == data->device_copies[i]->coherency_state );
                valid_copy = i;
            }
        }
        break;

    case PARSEC_DATA_COHERENCY_SHARED:
        /* Ownership is not a reliable marker of the most recent value here: a
         * copy written on an accelerator is demoted to SHARED once it has been
         * pushed out to the host, while the replicas that the write superseded
         * on the other devices also stay SHARED. Only the version distinguishes
         * them, so refresh this copy as soon as a readable one is newer. */
        for( i = 0; i < parsec_nb_devices; i++ ) {
            if( NULL == data->device_copies[i] ) continue;
            if( PARSEC_DATA_COHERENCY_INVALID == data->device_copies[i]->coherency_state ) continue;
            if( data->device_copies[i]->version <= copy->version ) continue;
            if( !transfer_required ||
                (data->device_copies[i]->version > data->device_copies[valid_copy]->version) ) {
                valid_copy = i;
            }
            transfer_required = 1;
        }
        break;

    case PARSEC_DATA_COHERENCY_EXCLUSIVE:
#if defined(PARSEC_DEBUG_PARANOID)
        for( i = 0; i < parsec_nb_devices; i++ ) {
            if( device == i || NULL == data->device_copies[i] ) continue;
            assert( PARSEC_DATA_COHERENCY_INVALID == data->device_copies[i]->coherency_state );
        }
#endif  /* defined(PARSEC_DEBUG_PARANOID) */
        break;

    case PARSEC_DATA_COHERENCY_OWNED:
        assert( device == data->owner_device ); /* memory is owned, better be me otherwise 2 writers: wrong JDF */
#if defined(PARSEC_DEBUG_PARANOID)
        for( i = 0; i < parsec_nb_devices; i++ ) {
            if( device == i || NULL == data->device_copies[i] ) continue;
            assert( PARSEC_DATA_COHERENCY_INVALID == data->device_copies[i]->coherency_state
                 || PARSEC_DATA_COHERENCY_SHARED == data->device_copies[i]->coherency_state );
            assert( copy->version >= data->device_copies[i]->version );
        }
#endif  /* defined(PARSEC_DEBUG_PARANOID) */
        break;
    }

    if( PARSEC_FLOW_ACCESS_READ & access_mode ) {
        for( i = 0; i < parsec_nb_devices; i++ ) {
            if( device == i || NULL == data->device_copies[i] ) continue;
            if( PARSEC_DATA_COHERENCY_INVALID == data->device_copies[i]->coherency_state ) continue;
            if( PARSEC_DATA_COHERENCY_OWNED == copy->coherency_state
             && !(PARSEC_FLOW_ACCESS_WRITE & access_mode) ) {
                 if( data->device_copies[i]->version < copy->version ) {
                     data->device_copies[i]->coherency_state = PARSEC_DATA_COHERENCY_INVALID;
                 }
                 data->owner_device = -1;
            }
            if( PARSEC_DATA_COHERENCY_EXCLUSIVE == data->device_copies[i]->coherency_state ) {
                assert(data->device_copies[i]->data_transfer_status != PARSEC_DATA_STATUS_UNDER_TRANSFER);
                data->device_copies[i]->coherency_state = PARSEC_DATA_COHERENCY_SHARED;
            }
        }
    }
    else transfer_required = 0; /* finally we'll just overwrite w/o read */

    if( PARSEC_FLOW_ACCESS_WRITE & access_mode ) {
        for( i = 0; i < parsec_nb_devices; i++ ) {
            if( NULL == data->device_copies[i] ) continue;
            if( PARSEC_DATA_COHERENCY_INVALID == data->device_copies[i]->coherency_state ) continue;
            /* A copy being filled is invalid and was skipped above. One that
             * still holds its value and is marked under transfer is at one end
             * of a write-back to the host: the device copy it reads, or the host
             * copy it overwrites with an older version. Demoting it to shared
             * is harmless (the host copy already is): the write-back completion
             * marks both ends shared with the version that reached the host,
             * which is older than the one the new owner is about to write.
             */
            data->device_copies[i]->coherency_state = PARSEC_DATA_COHERENCY_SHARED;
        }
    }

  bookkeeping:
    /* Changing ownership says who is allowed to hold the value, not who is
     * reading it right now, and only the caller knows how long it intends to
     * read. Counting a reader here would hand one to every caller, including
     * the ones that transfer ownership after their body is done, and nothing
     * would ever give it back. Callers that keep reading take their own.
     */
    if( PARSEC_FLOW_ACCESS_WRITE & access_mode ) {
        data->owner_device = (uint8_t)device;
    }

    if( !transfer_required ) {
        return -1;
    }

    assert( -1 != valid_copy );
    /* transfer is required, mark the destination copy invalid until
     * end_transfer_ownership removes the UNDER_TRANSFER flag. */
    copy->coherency_state = PARSEC_DATA_COHERENCY_INVALID;
    return valid_copy;
}

void parsec_data_copy_dump(parsec_data_copy_t* copy)
{
    char *transfer = "---", flags[] = "-----", *coherency = "undef";
    switch(copy->data_transfer_status) {
        case PARSEC_DATA_STATUS_NOT_TRANSFER: transfer = "no"; break;
        case PARSEC_DATA_STATUS_UNDER_TRANSFER: transfer = "yes"; break;
        case PARSEC_DATA_STATUS_COMPLETE_TRANSFER: transfer = "no"; break;
    }
    if (copy->flags & PARSEC_DATA_FLAG_ARENA) flags[0] = 'A';
    if (copy->flags & PARSEC_DATA_FLAG_TRANSIT) flags[1] = 'T';
    if (copy->flags & PARSEC_DATA_FLAG_CPU_MIRROR_PROTECTED) flags[2] = 'P';
    if (copy->flags & PARSEC_DATA_FLAG_PARSEC_MANAGED) flags[3] = 'M';
    if (copy->flags & PARSEC_DATA_FLAG_PARSEC_OWNED) flags[4] = 'O';

    if( PARSEC_DATA_COHERENCY_INVALID   == copy->coherency_state ) coherency = "invalid";
    if( PARSEC_DATA_COHERENCY_OWNED     == copy->coherency_state ) coherency = "owned";
    if( PARSEC_DATA_COHERENCY_EXCLUSIVE == copy->coherency_state ) coherency = "exclusive";
    if( PARSEC_DATA_COHERENCY_SHARED    == copy->coherency_state ) coherency = "shared";

    parsec_debug_verbose(0, 0, "%s  [%d]: copy %p [ref %d] coherency %s readers %d version %u transit %s flags %s\n"
                               "          older %p orig %p [%llx] arena %p dev_priv %p\n",
                         ((NULL != copy->original) && (copy->original->owner_device == copy->device_index)) ? "*" : " ",
                         (int)copy->device_index, copy, copy->super.super.obj_reference_count, coherency, copy->readers, copy->version, transfer, flags,
                         (void *)copy->older, (void *)copy->original,
                         (NULL != copy->original) ? (unsigned long)copy->original->key : (unsigned long)-1, (void *)copy->arena_chunk, copy->device_private);
}

void parsec_data_dump(parsec_data_t* data)
{
    parsec_debug_verbose(0, 0, "data %p [ref %d] key %lu owner dev %d pref dev %d copies %d dc %p [span %zu]\n",
                         data, data->super.obj_reference_count, data->key, data->owner_device, data->preferred_device, data->nb_copies,
                         (void*)data->dc, data->span);

    for( uint32_t i = 0; i < parsec_nb_devices; i++ ) {
        if( NULL != data->device_copies[i])
            parsec_data_copy_dump(data->device_copies[i]);
    }
}

parsec_data_copy_t*
parsec_data_get_copy(parsec_data_t* data, uint32_t device)
{
   return PARSEC_DATA_GET_COPY(data, device);
}

void parsec_data_copy_release(parsec_data_copy_t* copy)
{
   /* TODO: Move the copy back to the CPU before destroying it */
    PARSEC_DATA_COPY_RELEASE(copy);
}

void* parsec_data_copy_get_ptr(parsec_data_copy_t* data)
{
    return PARSEC_DATA_COPY_GET_PTR(data);
}

/* Return the pointer on the selected device */
void* parsec_data_get_ptr(parsec_data_t* data, uint32_t device)
{
    parsec_data_copy_t *copy = parsec_data_get_copy( data, device );
    return PARSEC_DATA_COPY_GET_PTR(copy);
}

parsec_data_t*
parsec_data_create( parsec_data_t **holder,
                   parsec_data_collection_t *desc,
                   parsec_data_key_t key,
                   void *ptr, size_t size, parsec_data_flag_t flags )
{
    parsec_data_t *data = *holder;

    if( NULL == data ) {
        parsec_data_copy_t* data_copy = PARSEC_OBJ_NEW(parsec_data_copy_t);
        data = PARSEC_OBJ_NEW(parsec_data_t);

        data_copy->coherency_state = PARSEC_DATA_COHERENCY_OWNED;
        data_copy->device_private = ptr;
        data_copy->dtt = desc->default_dtt;
        data_copy->flags = flags;

        data->owner_device = 0;
        data->key = key;
        data->dc = desc;
        data->span = size;
        parsec_data_copy_attach(data, data_copy, 0);

        if( !parsec_atomic_cas_ptr(holder, NULL, data) ) {
            /* Somebody else was faster: drop everything that was created, the
             * data included, and use theirs. */
            parsec_data_copy_detach(data, data_copy, 0);
            PARSEC_DATA_COPY_RELEASE(data_copy);
            PARSEC_OBJ_RELEASE(data);
            data = *holder;
        }
    } else {
        /* Do we have a copy of this data */
        if( NULL == data->device_copies[0] ) {
            parsec_data_copy_t* data_copy = parsec_data_copy_new(data, 0, desc->default_dtt, flags);
            data_copy->device_private = ptr;
        }
    }

    assert( data->key == key );
    return data;
}

parsec_data_t*
parsec_data_create_with_type( parsec_data_collection_t *desc,
                              parsec_data_key_t key, void *ptr, size_t size,
                              parsec_datatype_t dtt)
{
    parsec_data_t *clone;

    parsec_data_copy_t* data_copy = PARSEC_OBJ_NEW(parsec_data_copy_t);
    clone = PARSEC_OBJ_NEW(parsec_data_t);

    data_copy->coherency_state = PARSEC_DATA_COHERENCY_OWNED;
    data_copy->device_private = ptr;
    data_copy->dtt = dtt;

    clone->owner_device = 0;
    clone->key = key;
    clone->dc = desc;
    clone->span = size;
    parsec_data_copy_attach(clone, data_copy, 0);

    return clone;
}

void
parsec_data_destroy( parsec_data_t *data )
{
    /*
     * Need to call destruct before release due to circular
     * dependency between the parsec_data_copy_t and the parsec_data_t
     */
    PARSEC_OBJ_DESTRUCT(data);
#if defined(PARSEC_DEBUG_PARANOID)
    ((parsec_object_t *)(data))->obj_magic_id = PARSEC_OBJ_MAGIC_ID;
#endif
    PARSEC_OBJ_RELEASE(data);
}

void
parsec_data_destroy_deferred( parsec_data_t *data )
{
    /* Same as parsec_data_destroy, except that a host copy still referenced
     * elsewhere keeps the data alive, and goes with it when released. */
    parsec_data_release_copies(data, 1);
    PARSEC_OBJ_RELEASE(data);
}

/**
 * Arena-datatype management.
 */

/* adt constructor is split in two stages: when the adt is constructed
 * with OBJ_CONSTRUCT (or allocated with OBJ_NEW), we initialize the
 * adt object with static zero values.
 * The user code must then call the parameterized constructor
 * (init, below) that attaches the datatype and creates the associated arena.
 *
 * When the adt object is destructed (or released), the implicit destructor
 * releases all resources created by both split constructor stages.
 *
 * Freeing the type is not part of the implicit destructor.
 */
int parsec_arena_datatype_set_type(parsec_arena_datatype_t *adt,
                                   size_t elem_size,
                                   size_t alignment,
                                   parsec_datatype_t opaque_dtt) {
    int rc;
    adt->arena = PARSEC_OBJ_NEW(parsec_arena_t);
    /* On failure (e.g. elem_size == 0) the arena stays attached but marked
     * as not constructed, so the adt destructor can still release it. */
    rc = parsec_arena_construct(adt->arena, elem_size,
                                alignment);
    adt->opaque_dtt = opaque_dtt;
    return rc;
}

/* This constructor must only initialize fields with static values.
 * When the user is using a persistent adt, the PTG generator will
 * construct the static arenas, and the user will overwrite them
 * without calling destruct, which is valid only if this function does
 * not allocate memory.
 */
static void parsec_arena_datatype_construct(parsec_object_t *obj) {
    parsec_arena_datatype_t *adt = (parsec_arena_datatype_t *)obj;
    adt->arena              = NULL;
    adt->ht_item.next_item  = NULL; /* keep Coverity happy */
    adt->ht_item.hash64     = 0;    /* keep Coverity happy */
    adt->ht_item.key        = 0;    /* keep Coverity happy */
    adt->opaque_dtt         = PARSEC_DATATYPE_NULL;
}

static void parsec_arena_datatype_destruct(parsec_object_t *obj) {
    parsec_arena_datatype_t *adt = (parsec_arena_datatype_t *)obj;
    if(NULL != adt->arena) PARSEC_OBJ_RELEASE(adt->arena);
}

PARSEC_OBJ_CLASS_INSTANCE(parsec_arena_datatype_t, parsec_object_t,
                          parsec_arena_datatype_construct,
                          parsec_arena_datatype_destruct);

parsec_arena_datatype_t *parsec_arena_datatype_new(void)
{
    return PARSEC_OBJ_NEW(parsec_arena_datatype_t);
}

void parsec_arena_datatype_release(parsec_arena_datatype_t **adt) {
    PARSEC_OBJ_RELEASE(*adt);
}

void parsec_data_protect_cpu_mirror(parsec_data_t *data)
{
    parsec_data_copy_t *copy;

    if( NULL == data || NULL != data->dc ) {
        return;
    }

    parsec_atomic_lock(&data->lock);
    copy = data->device_copies[0];
    if( NULL != copy ) {
        assert(0 == copy->device_index);
        copy->flags |= PARSEC_DATA_FLAG_CPU_MIRROR_PROTECTED;
    }
    parsec_atomic_unlock(&data->lock);
}

int parsec_data_release_self_contained_data(parsec_data_t *data)
{
    if( NULL == data ) return 0;
    /* This caller holds no reference of its own on the data, and the _ext
     * variant needs one to keep the data alive until it has unlocked it. */
    PARSEC_OBJ_RETAIN(data);
    return parsec_data_release_self_contained_data_ext(data, 1);
}

int parsec_data_release_self_contained_data_ext(parsec_data_t *data, int32_t extra_refs)
{
    parsec_data_copy_t *copy = NULL;
    int32_t nb_copies;
    uint32_t claimed;
    int rc = 0;

    if( NULL == data ) return 0;

    /* The caller holds EXTRA_REFS references on the data, at least one. They
     * keep the data, and the lock inside it, alive until we have unlocked it,
     * even when the teardown below releases the last copy. They are given back
     * before the call returns (see below for when).
     */
    assert(extra_refs >= 1);

    /* Deciding that the data is self-contained and acting on that decision must
     * be a single atomic step: two threads that each dropp a reference
     * would otherwise both observe the condition below and both free every
     * copy. The lock covers the decision and the teardown.
     */
    parsec_atomic_lock(&data->lock);
    nb_copies = data->nb_copies;
    if( (0 == nb_copies) || (data->super.obj_reference_count != nb_copies + extra_refs) )
        goto unlock;
    /* this data is only referenced by it's own copies. If these copies are also only referenced by
     * data, then we can release them all.
     */
    /* Finding the copies unused and disposing of them has to hold as one step:
     * a reader appearing in between would be reading freed memory. So claim
     * every copy as we look at it, the same way an eviction claims the copy it
     * empties, and let go of the whole data if any copy resists. Nothing
     * reclaims a host copy but this, so the claim on device_copies[0] is a
     * statement of intent rather than a guarantee.
     */
    for( claimed = 0; claimed < parsec_nb_devices; claimed++ ) {
        if (NULL == (copy = data->device_copies[claimed])) continue;
        /* An orphaned copy has lost the reference the data held on it, so its
         * reference count no longer tells whether it is used. */
        if( (copy->super.super.obj_reference_count > 1)
         || (0 != (copy->flags & PARSEC_DATA_FLAG_ORPHAN)) )
            break;
        if( !parsec_atomic_cas_int32(&copy->readers, 0,
                                     -PARSEC_DEVICE_DATA_COPY_ATOMIC_SENTINEL) )
            break;
        /* A copy being filled counts as used, whatever its reader and reference
         * counts say. Whoever started the transfer comes back to it when the
         * transfer completes, to mark it complete and to hand the version over
         * to the data, and it reads the data through the copy to do so. Neither
         * count covers that window: a task takes its reader on the copy it
         * reads from, which for a copy being filled is the source, not this
         * one.
         */
        if( PARSEC_DATA_STATUS_UNDER_TRANSFER == copy->data_transfer_status ) {
            parsec_atomic_fetch_add_int32(&copy->readers,
                                          PARSEC_DEVICE_DATA_COPY_ATOMIC_SENTINEL);
            break;
        }
    }
    if( claimed != parsec_nb_devices ) {  /* hand back what we had claimed */
        for( uint32_t i = 0; i < claimed; i++) {
            if (NULL == (copy = data->device_copies[i])) continue;
            parsec_atomic_fetch_add_int32(&copy->readers,
                                          PARSEC_DEVICE_DATA_COPY_ATOMIC_SENTINEL);
        }
        goto unlock;
    }
    PARSEC_DEBUG_VERBOSE(90, parsec_debug_output, "Release copy %p from self-contained data %p", copy, data);
    for( uint32_t i = 0; i < parsec_nb_devices; i++) {
        if (NULL == (copy = data->device_copies[i])) continue;
        assert(1 == copy->super.super.obj_reference_count &&
               -PARSEC_DEVICE_DATA_COPY_ATOMIC_SENTINEL == copy->readers);
        copy->flags &= ~PARSEC_DATA_FLAG_CPU_MIRROR_PROTECTED;
#if defined(PARSEC_HAVE_DEV_CUDA_SUPPORT) || defined(PARSEC_HAVE_DEV_HIP_SUPPORT) || defined(PARSEC_HAVE_DEV_LEVEL_ZERO_SUPPORT)
        if (parsec_mca_device_is_gpu(copy->device_index) &&
            (copy->flags & PARSEC_DATA_FLAG_PARSEC_OWNED)) {
            /* These self-contained GPU copies are no longer managed through a
             * device LRU after this point. GPU-aware propagation can return them
             * to a device LRU before the protected CPU mirror is released, so
             * unlink the list item before freeing the backing allocation.
             *
             * A device's lists may only be touched by whoever holds its manager
             * token, and unlinking without it tears the LRU. If the device has a
             * manager, hand the copy over instead: it is gone as far as we are
             * concerned, and the manager disposes of it when it gets to it.
             */
            parsec_device_gpu_module_t *owner =
                (parsec_device_gpu_module_t*)parsec_mca_device_get(copy->device_index);
            if( !parsec_device_acquire_owner_token(owner) ) {
                parsec_data_copy_detach(data, copy, copy->device_index);
                parsec_device_send_release_copy_cmd_to_device(copy, owner);
                if (0 == --nb_copies) { /* every copy is gone; nothing left to walk */
                    rc = 1;
                    goto unlock;
                }
                continue;
            }
            parsec_list_item_ring_chop((parsec_list_item_t*)copy);
            PARSEC_LIST_ITEM_SINGLETON(copy);
            parsec_data_copy_detach(data, copy, copy->device_index);
            if( NULL != copy->device_private ) {
#if defined(PARSEC_GPU_ALLOC_PER_TILE)
                parsec_device_gpu_module_t *gpu_device =
                    (parsec_device_gpu_module_t*)parsec_mca_device_get(copy->device_index);
                assert(NULL != gpu_device);
                if( NULL != gpu_device ) {
                    gpu_device->memory_free(gpu_device, copy->device_private);
                }
#else
                zone_free((zone_malloc_t *)copy->arena_chunk, copy->device_private);
#endif
            }
            copy->device_private = NULL;
            copy->arena_chunk = NULL;
            /* Detaching removes the copy from the data_t ownership map but
             * does not release the copy object itself. Drop that final local
             * reference now that the device allocation has been returned.
             */
            PARSEC_DATA_COPY_RELEASE(copy);
            assert(NULL == copy);
            parsec_device_release_owner_token(owner);
        } else
#endif  /* defined(PARSEC_HAVE_DEV_CUDA_SUPPORT) || defined(PARSEC_HAVE_DEV_HIP_SUPPORT) || defined(PARSEC_HAVE_DEV_LEVEL_ZERO_SUPPORT) */
        {
            /* We are the ones looking for self-contained data, and hold its lock */
            PARSEC_DATA_COPY_RELEASE_NOCHECK(copy);
            assert(NULL == copy);
        }
        if (0 == --nb_copies) { /* every copy is gone; nothing left to walk */
            rc = 1;
            goto unlock;
        }
    }
    parsec_warning("Release copy %p from self-contained data %p had %d more copies than present in device_copies", copy, data, nb_copies);
  unlock:
    if( !rc && (0 != data->nb_copies) ) {
        /* The data stays. Give back the caller's references before
         * letting go of the lock, not after: a release that takes the lock
         * next counts every reference it finds, and finding these it would
         * conclude the data is still in use, while we have already concluded
         * the same because of its own. Neither would take the data down, and
         * the data and its copies, holding one another, would never go away.
         *
         * Copies are detached without the lock (parsec_data_copy_detach), so
         * the references that kept the data may all be gone by now. Never take
         * the count to zero here, where the destructor would not run: if ours
         * are the only references left, take the data down below instead.
         * Whoever drops the last reference after us cannot free the data
         * before we let go of the lock, since its destructor takes it first.
         */
        int32_t refs = data->super.obj_reference_count;
        while( refs > extra_refs ) {
            if( parsec_atomic_cas_int32(&data->super.obj_reference_count,
                                        refs, refs - extra_refs) ) {
                parsec_atomic_unlock(&data->lock);
                return rc;
            }
            refs = data->super.obj_reference_count;
        }
    }
    parsec_atomic_unlock(&data->lock);
    /* Nothing else holds the data, or it has no copy left to keep it alive:
     * the last of the caller's references may be its last one. */
    if( extra_refs > 1 )
        (void)parsec_atomic_fetch_add_int32(&data->super.obj_reference_count, -(extra_refs - 1));
    PARSEC_OBJ_RELEASE(data);
    return rc;
}
