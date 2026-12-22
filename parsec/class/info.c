/**
 * Copyright (c) 2020-2024 The University of Tennessee and The University
 *                         of Tennessee Research Foundation.  All rights
 *                         reserved.
 * Copyright (c) 2024      NVIDIA Corporation.  All rights reserved.
 */

#include "parsec/parsec_config.h"
#include "parsec/class/info.h"
#include "parsec/sys/atomic.h"

#include <string.h>

/* To create object of class parsec_info_t that inherits parsec_list_t
 * class
 */
static void parsec_info_constructor(parsec_object_t *obj)
{
    parsec_info_t *nfo = (parsec_info_t*)obj;
    nfo->max_id = -1;
    PARSEC_OBJ_CONSTRUCT(&nfo->ioa_list, parsec_list_t);
}

static void parsec_info_destructor(parsec_object_t *obj)
{
    parsec_info_t *nfo = (parsec_info_t*)obj;
    parsec_list_item_t *item, *next;
    for(item = PARSEC_LIST_ITERATOR_FIRST(&nfo->info_list);
        item != PARSEC_LIST_ITERATOR_END(&nfo->info_list);
        item = next) {
        next = PARSEC_LIST_ITERATOR_NEXT(item);
        parsec_info_entry_t *ie = (parsec_info_entry_t*)item;
        parsec_info_unregister(nfo, ie->iid, NULL);
    }
    /* Unregister destroyed the objects. Detach the arrays before the list
     * destructor, which requires the list to be empty. */
    parsec_list_lock(&nfo->ioa_list);
    for(item = PARSEC_LIST_ITERATOR_FIRST(&nfo->ioa_list);
        item != PARSEC_LIST_ITERATOR_END(&nfo->ioa_list);
        item = next) {
        parsec_info_object_array_t *ioa = (parsec_info_object_array_t*)item;
        next = PARSEC_LIST_ITERATOR_NEXT(item);
        ioa->infos = NULL;
        parsec_list_nolock_remove(&nfo->ioa_list, item);
    }
    parsec_list_unlock(&nfo->ioa_list);
    PARSEC_OBJ_DESTRUCT(&nfo->ioa_list);
    /* nfo->info_list is the parent and will be destructed at exit */
}

PARSEC_OBJ_CLASS_INSTANCE(parsec_info_t, parsec_list_t, parsec_info_constructor, parsec_info_destructor);

parsec_info_id_t parsec_info_register(parsec_info_t *nfo, const char *name,
                                      parsec_info_destructor_t destructor, void *des_data,
                                      parsec_info_constructor_t constructor, void *cons_data,
                                      void *cb_data)
{
    parsec_list_item_t *item, *next_item;
    parsec_info_entry_t *ie, *nie;
    parsec_info_id_t ret = 0;

    /* Assume that the info does not exist in the list yet,
     * and preemptively allocate the structure to hold it.
     * We do this now to avoid doing a malloc while holding
     * the lock on the list. Registering the same info twice
     * is an error, so useless malloc should not happen anyway. */
    nie = malloc(sizeof(parsec_info_entry_t));
    if(NULL == nie)
        return PARSEC_INFO_ID_UNDEFINED;
    PARSEC_OBJ_CONSTRUCT(nie, parsec_list_item_t);
    nie->info = nfo;
    nie->name = strdup(name);
    if(NULL == nie->name) {
        free(nie);
        return PARSEC_INFO_ID_UNDEFINED;
    }
    nie->destructor = destructor;
    nie->des_data = des_data;
    nie->constructor = constructor;
    nie->cons_data = cons_data;
    nie->cb_data = cb_data;

    parsec_list_lock(&nfo->info_list);
    /* By default, we assume we're going to append the
     * new element at the end of the list */
    next_item = PARSEC_LIST_ITERATOR_END(&nfo->info_list);
    /* we iterate over the list, and as long as we have not found
     * our position (next_item == END), we check that the iid
     * of each item is a contiguous index: 0, 1, 2, ...
     * If we find a hole for the first time
     *    (next_item == END && ret != item->iid)
     * then, we take this spot: we stop incrementing ret at each
     * step, and save next_item to be the current item (which will
     * thus become the successor of the item we will insert).
     * This keeps the list monotonously increasing, and the index
     * space as dense as possible.
     * We need to continue iterating over the list to check that the
     * info has not been previously registered, but we don't change
     * ret or next_item anymore. */
    for(item = PARSEC_LIST_ITERATOR_FIRST(&nfo->info_list);
        item != PARSEC_LIST_ITERATOR_END(&nfo->info_list);
        item = PARSEC_LIST_ITERATOR_NEXT(item)) {
        ie = (parsec_info_entry_t*)item;
        if( PARSEC_LIST_ITERATOR_END(&nfo->info_list) == next_item ) {
            if( ie->iid == ret ) {
                ret++;
            } else {
                next_item = item;
            }
        }
        if( 0 == strcmp(ie->name, name) ) {
            parsec_list_unlock(&nfo->info_list);
            free(nie->name);
            free(nie); /* This should not happen often */
            return PARSEC_INFO_ID_UNDEFINED;
        }
    }
    nie->iid = ret;
    parsec_list_nolock_add_before(&nfo->info_list, next_item, &nie->list_item);
    if(ret > nfo->max_id)
        nfo->max_id = ret;
    parsec_list_unlock(&nfo->info_list);
    return ret;
}

parsec_info_id_t parsec_info_unregister(parsec_info_t *nfo, parsec_info_id_t iid,
                                        void **pcb_data)
{
    parsec_list_item_t *item, *next, *item2;
    parsec_info_entry_t *ie, *found = NULL;
    parsec_info_object_array_t *ioa;
    void **pending = NULL;
    int pending_count = 0, pending_cap = 0;
    int max_id = -1;
    int index;

    parsec_list_lock(&nfo->info_list);
    for(item = PARSEC_LIST_ITERATOR_FIRST(&nfo->info_list);
        item != PARSEC_LIST_ITERATOR_END(&nfo->info_list);
        item = next) {
        next = PARSEC_LIST_ITERATOR_NEXT(item);
        ie = (parsec_info_entry_t*)item;
        if( ie->iid == iid ) {
            parsec_list_lock(&nfo->ioa_list);
            for(item2 = PARSEC_LIST_ITERATOR_FIRST(&nfo->ioa_list);
                item2 != PARSEC_LIST_ITERATOR_END(&nfo->ioa_list);
                item2 = PARSEC_LIST_ITERATOR_NEXT(item2)) {
                void *object = NULL;
                ioa = (parsec_info_object_array_t*)item2;
                parsec_atomic_rwlock_wrlock(&ioa->rw_lock);
                if(NULL != ioa->info_objects && iid < ioa->known_infos) {
                    object = ioa->info_objects[iid];
                    ioa->info_objects[iid] = NULL;
                }
                parsec_atomic_rwlock_wrunlock(&ioa->rw_lock);
                if(NULL == object || NULL == ie->destructor)
                    continue;
                if(pending_count == pending_cap) {
                    int cap = pending_cap ? pending_cap * 2 : 4;
                    void **grown = realloc(pending, (size_t)cap * sizeof(*pending));
                    if(NULL != grown) {
                        pending = grown;
                        pending_cap = cap;
                    }
                }
                if(pending_count < pending_cap)
                    pending[pending_count++] = object;
                else
                    ie->destructor(object, ie->des_data);
            }
            parsec_list_unlock(&nfo->ioa_list);
            parsec_list_nolock_remove(&nfo->info_list, item);
            assert(NULL == found);
            found = ie;
            if( iid != nfo->max_id ) /* We don't care to find the next max */
                break;
        } else {
            if(ie->iid > max_id)
                max_id = ie->iid;
        }
    }
    if(iid == nfo->max_id)
        nfo->max_id = max_id;
    parsec_list_unlock(&nfo->info_list);

    if( NULL == found ) {
        free(pending);
        return PARSEC_INFO_ID_UNDEFINED;
    }

    /* Callbacks run without either list lock, so they may re-enter. */
    for(index = 0; index < pending_count; index++)
        found->destructor(pending[index], found->des_data);
    free(pending);

    if(NULL != pcb_data)
        *pcb_data = found->cb_data;
    free(found->name);
    free(found);
    return iid;
}

parsec_info_id_t parsec_info_lookup(parsec_info_t *nfo, const char *name, void **pcb_data)
{
    parsec_list_item_t *item;
    parsec_info_entry_t *ie;
    int ret = PARSEC_INFO_ID_UNDEFINED;

    parsec_list_lock(&nfo->info_list);
    for(item = PARSEC_LIST_ITERATOR_FIRST(&nfo->info_list);
        item != PARSEC_LIST_ITERATOR_END(&nfo->info_list);
        item = PARSEC_LIST_ITERATOR_NEXT(item)) {
        ie = (parsec_info_entry_t*)item;
        if( !strcmp(ie->name, name) ) {
            ret = ie->iid;
            if(NULL != pcb_data)
                *pcb_data = ie->cb_data;
            break;
        }
    }
    parsec_list_unlock(&nfo->info_list);
    return ret;
}

/* Copy the callbacks out under the list lock. The entry itself may be freed
 * once the lock is released. NULL out-pointers are skipped. */
static int parsec_info_lookup_by_iid(parsec_info_t *nfo, parsec_info_id_t iid,
                                     parsec_info_constructor_t *constructor, void **cons_data,
                                     parsec_info_destructor_t *destructor, void **des_data)
{
    parsec_list_item_t *item;
    int found = 0;

    parsec_list_lock(&nfo->info_list);
    for(item = PARSEC_LIST_ITERATOR_FIRST(&nfo->info_list);
        item != PARSEC_LIST_ITERATOR_END(&nfo->info_list);
        item = PARSEC_LIST_ITERATOR_NEXT(item)) {
        parsec_info_entry_t *ie = (parsec_info_entry_t*)item;
        if( ie->iid == iid ) {
            if(NULL != constructor) *constructor = ie->constructor;
            if(NULL != cons_data)   *cons_data = ie->cons_data;
            if(NULL != destructor)  *destructor = ie->destructor;
            if(NULL != des_data)    *des_data = ie->des_data;
            found = 1;
            break;
        }
    }
    parsec_list_unlock(&nfo->info_list);
    return found;
}

static void parsec_info_object_array_constructor(parsec_object_t *obj)
{
    parsec_info_object_array_t *oa = (parsec_info_object_array_t*)obj;
    oa->known_infos = -1;
    oa->info_objects = NULL;
    oa->infos = NULL;
    parsec_atomic_rwlock_init(&oa->rw_lock);
    PARSEC_LIST_ITEM_SINGLETON(&oa->list_item);
}

/* The constructor cannot set the info, as it does not take additional
 * parameters. Thus, it is needed to call init after constructing the
 * info_object_array. */
void parsec_info_object_array_init(parsec_info_object_array_t *oa, parsec_info_t *nfo, void *cons_obj)
{
    int count;
    void **objects = NULL;

    parsec_list_lock(&nfo->info_list);
    count = nfo->max_id + 1;
    parsec_list_unlock(&nfo->info_list);
    if(count < 0)
        count = 0;
    if(count > 0) {
        objects = calloc((size_t)count, sizeof(*objects));
        if(NULL == objects)
            count = 0;
    }
    /* Link onto ioa_list only after the vector is installed. unregister
     * walks that list and indexes info_objects. */
    oa->info_objects = objects;
    oa->known_infos = count;
    oa->cons_obj = cons_obj;
    oa->infos = nfo;
    parsec_list_push_front(&nfo->ioa_list, &oa->list_item);
}

void parsec_info_object_array_fini(parsec_info_object_array_t *oa)
{
    parsec_list_item_t *next, *item;
    parsec_info_t *nfo;
    void **objects;
    int count, index;
    /* Removing the item below does not return it to a singleton state, so the
     * list links cannot say whether we are still registered. The info we were
     * attached to is the reliable marker: init() sets it and we clear it here,
     * which also makes a later call from the destructor a no-op. */
    nfo = oa->infos;
    if(NULL != nfo && oa->list_item.list_next != &oa->list_item) {
        parsec_list_lock(&nfo->ioa_list);
        for (item = PARSEC_LIST_ITERATOR_FIRST(&nfo->ioa_list);
             item != PARSEC_LIST_ITERATOR_END(&nfo->ioa_list);
             item = next) {
            next = PARSEC_LIST_ITERATOR_NEXT(item);
            if (item == &oa->list_item) {
                parsec_list_nolock_remove(&nfo->ioa_list, item);
                break;
            }
        }
        parsec_list_unlock(&nfo->ioa_list);
    }
    /* Steal the vector under the write lock so unregister cannot observe it
     * while it is being destroyed. Callbacks run with the lock released. */
    parsec_atomic_rwlock_wrlock(&oa->rw_lock);
    objects = oa->info_objects;
    count = oa->known_infos;
    oa->info_objects = NULL;
    oa->known_infos = -1;
    oa->infos = NULL;
    parsec_atomic_rwlock_wrunlock(&oa->rw_lock);
    if(NULL != nfo && NULL != objects && count > 0) {
        for(index = 0; index < count; index++) {
            parsec_info_destructor_t destructor = NULL;
            void *des_data = NULL;
            if(NULL == objects[index])
                continue;
            if(parsec_info_lookup_by_iid(nfo, index, NULL, NULL, &destructor, &des_data)
               && NULL != destructor)
                destructor(objects[index], des_data);
        }
    }
    free(objects);
}

static void parsec_info_object_array_destructor(parsec_object_t *obj)
{
    parsec_info_object_array_fini((parsec_info_object_array_t*)obj);
}

PARSEC_OBJ_CLASS_INSTANCE(parsec_info_object_array_t, parsec_list_item_t,
                          parsec_info_object_array_constructor,
                          parsec_info_object_array_destructor);

static void parsec_ioa_resize_and_rdlock(parsec_info_object_array_t *oa, parsec_info_id_t iid)
{
    parsec_atomic_rwlock_rdlock(&oa->rw_lock);
    if(iid >= oa->known_infos) {
        int ns = -1;
        parsec_atomic_rwlock_rdunlock(&oa->rw_lock);
        /* max_id is owned by info_list. Read it before the write lock:
         * unregister takes info_list and then this write lock. */
        if(NULL != oa->infos) {
            parsec_list_lock(&oa->infos->info_list);
            ns = oa->infos->max_id + 1;
            parsec_list_unlock(&oa->infos->info_list);
        }
        parsec_atomic_rwlock_wrlock(&oa->rw_lock);
        if(iid >= oa->known_infos && ns > iid) {
            void **grown;
            if(oa->known_infos > 0 && NULL != oa->info_objects) {
                grown = realloc(oa->info_objects, (size_t)ns * sizeof(*oa->info_objects));
                if(NULL != grown) {
                    memset(grown + oa->known_infos, 0,
                           (size_t)(ns - oa->known_infos) * sizeof(*grown));
                    oa->info_objects = grown;
                    oa->known_infos = ns;
                }
            } else {
                grown = calloc((size_t)ns, sizeof(*oa->info_objects));
                if(NULL != grown) {
                    oa->info_objects = grown;
                    oa->known_infos = ns;
                }
            }
        }
        parsec_atomic_rwlock_wrunlock(&oa->rw_lock);
        parsec_atomic_rwlock_rdlock(&oa->rw_lock);
    }
}

void *parsec_info_set(parsec_info_object_array_t *oa, parsec_info_id_t iid, void *info)
{
    void *ret;
    if(iid < 0 || NULL == oa->infos)
        return (void*)-1;
    parsec_ioa_resize_and_rdlock(oa, iid);
    if(NULL == oa->info_objects || iid >= oa->known_infos) {
        parsec_atomic_rwlock_rdunlock(&oa->rw_lock);
        return (void*)-1;
    }
    ret = oa->info_objects[iid];
    oa->info_objects[iid] = info;
    parsec_atomic_rwlock_rdunlock(&oa->rw_lock);
    return ret;
}

void *parsec_info_test_and_set(parsec_info_object_array_t *oa, parsec_info_id_t iid, void *info, void *old)
{
    void *ret;
    if(iid < 0 || NULL == oa->infos)
        return (void*)-1;
    parsec_ioa_resize_and_rdlock(oa, iid);
    if(NULL == oa->info_objects || iid >= oa->known_infos) {
        parsec_atomic_rwlock_rdunlock(&oa->rw_lock);
        return (void*)-1;
    }
    if( parsec_atomic_cas_ptr(&oa->info_objects[iid], old, info) ) {
        parsec_atomic_rwlock_rdunlock(&oa->rw_lock);
        return info;
    }
    ret = oa->info_objects[iid];
    parsec_atomic_rwlock_rdunlock(&oa->rw_lock);
    return ret;
}

void *parsec_info_get(parsec_info_object_array_t *oa, parsec_info_id_t iid)
{
    void *ret, *nio;
    parsec_info_constructor_t constructor = NULL;
    parsec_info_destructor_t destructor = NULL;
    void *cons_data = NULL, *des_data = NULL;

    if(iid < 0 || NULL == oa->infos) return NULL;
    parsec_ioa_resize_and_rdlock(oa, iid);
    if(NULL == oa->info_objects || iid >= oa->known_infos) {
        parsec_atomic_rwlock_rdunlock(&oa->rw_lock);
        return NULL;
    }
    ret = oa->info_objects[iid];
    parsec_atomic_rwlock_rdunlock(&oa->rw_lock);
    if(NULL != ret)
        return ret;
    if(!parsec_info_lookup_by_iid(oa->infos, iid, &constructor, &cons_data,
                                 &destructor, &des_data) ||
       NULL == constructor)
        return NULL;
    nio = constructor(oa->cons_obj, cons_data);
    if( NULL == nio )
        return NULL;
    ret = parsec_info_test_and_set(oa, iid, nio, NULL);
    if(ret != nio && NULL != destructor)
        destructor(nio, des_data);
    if((void*)-1 == ret)
        return NULL;
    return ret;
}
