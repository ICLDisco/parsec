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

BEGIN_C_DECLS

struct parsec_device_module_s;
struct parsec_device_memory_entry_s;
struct parsec_data_copy_ops_s;

/* Availability of the explicit data collection memory registration API. */
#define PARSEC_HAVE_DC_MEMORY_REGISTRATION 1

/* A mask of device indexes, bit i for the device of index i; all bits set (-1) selects every device */
#define PARSEC_DEVICES_ALL ((uint32_t)-1)
#define PARSEC_DEVICE_MASK_CONTAINS(mask, index) \
    (((index) < 32) && ((uint32_t)(mask) & (UINT32_C(1) << (index))))

typedef int (*parsec_memory_range_f)(parsec_data_collection_t*, void **ptr, size_t *length);

typedef uint64_t parsec_dc_key_t;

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

    /* Registration and unregistration need only the local base address.
     * Validation requests both the address and the required extent in bytes
     * (0 when empty). Collections without a single range leave both hooks NULL.
     */
    void *(*memory_base)(parsec_data_collection_t *dc);
    parsec_memory_range_f memory_range;

    char      *key_base;

    /* compute a string in 'buffer' meaningful for profiling about data, return the size of the string */
    int (*key_to_string)(parsec_data_collection_t *d, parsec_data_key_t key, char * buffer, uint32_t buffer_size);
    char      *key_dim;
    char      *key;

    parsec_datatype_t       default_dtt; /**< default datatype for the datacopies of this data collection*/

    /* How the devices move the data of this collection, NULL for the default
     * contiguous copies (see parsec_data_copy_ops_t in mca/device/device_gpu.h).
     * Consulted through the data, so it applies to the data created by this
     * collection, not to the copies of their values held by other data. */
    const struct parsec_data_copy_ops_s *copy_ops;
};

/**
 * Initialize/destroy the parsec_dc to default values.
 */
void
parsec_data_collection_init(parsec_data_collection_t *d,
                            int nodes, int myrank );

void
parsec_data_collection_destroy(parsec_data_collection_t *d);

/**
 * @brief Register the local memory of a data collection with the devices.
 *
 * @details A PTG taskpool only uses a device if the memory of each of its
 *   collections is registered with that device; it does not register the memory
 *   itself. The application calls this once the memory is allocated and first
 *   written (registering untouched pages places them all on the NUMA node of the
 *   calling thread), and before starting the taskpools that use the collection.
 *   Each process registers its own memory, including when it is shared between
 *   processes. The application supplies the allocation size; the collection
 *   supplies only the base address. One process-wide cache entry records the
 *   range and the mask of devices that registered it. An exact match can add
 *   devices; any other overlap is rejected, even on a different device.
 *   A submatrix shares the memory of its matrix: register the matrix, not the
 *   submatrix. Devices that already hold the range are skipped, and the others
 *   are tried: a call after a partial failure registers the devices that are
 *   missing. The memory stays registered with the devices that succeed, the
 *   taskpools use those, and parsec_data_collection_unregister_memory() undoes
 *   them.
 *
 * @param[in] dc the data collection
 * @param[in] length number of bytes allocated locally, including any padding;
 *   zero registers nothing
 * @param[in] devices_mask the devices to register with, by index;
 *   PARSEC_DEVICES_ALL (-1) for every device, the usual choice
 * @return PARSEC_SUCCESS if at least one device registered the memory, or if no
 *   selected device registers memory; PARSEC_ERR_NOT_SUPPORTED if the local data of the
 *   collection is not a single range; otherwise the error of the first device
 *   that failed, or PARSEC_ERR_EXISTS if every device already holds the range or
 *   a range overlapping it.
 */
PARSEC_DECLSPEC int
parsec_data_collection_register_memory(parsec_data_collection_t *dc, size_t length, uint32_t devices_mask);

/**
 * @brief Unregister the local memory of a data collection from the devices.
 *
 * @details Undoes parsec_data_collection_register_memory(). The application calls
 *   it once every taskpool using the collection is destroyed, and before freeing
 *   the memory. A PTG taskpool releases its references before its user
 *   destructor runs, so that destructor can unregister a collection it owns
 *   if no other taskpool retains it.
 *   This clears the selected bits from the entry starting at the
 *   collection's base address. A pointer inside the range does not match.
 *   The last bit removes the entry.
 *
 * @param[in] dc the data collection
 * @param[in] devices_mask the devices to unregister from, by index;
 *   PARSEC_DEVICES_ALL (-1) for every device, the usual choice
 * @return PARSEC_SUCCESS, also when no device registers memory;
 *   PARSEC_ERR_NOT_FOUND if no selected device has a registration starting
 *   at this address; PARSEC_ERR_BUSY, with nothing unregistered,
 *   if a taskpool or the application retains the entry; or the first device error.
 */
PARSEC_DECLSPEC int
parsec_data_collection_unregister_memory(parsec_data_collection_t *dc, uint32_t devices_mask);

/**
 * @brief Find the registration covering the collection's local memory, including
 *   a submatrix in its parent allocation. If @p device is not NULL, its bit
 *   must be set in the entry's device mask.
 *
 * @return the entry, not retained (see parsec_device_memory_entry_retain()), or
 *   NULL if the collection has no single range or the range is not in the cache.
 */
PARSEC_DECLSPEC struct parsec_device_memory_entry_s *
parsec_data_collection_memory_find(parsec_data_collection_t *dc,
                                   struct parsec_device_module_s *device);

/**
 * @brief Give the single range of the local memory of a data collection.
 *
 * @param[in] dc the data collection
 * @param[out] ptr base address of the local data
 * @param[out] length required extent in bytes
 *
 * @return PARSEC_SUCCESS, PARSEC_ERR_BAD_PARAM if either output is NULL,
 *   or PARSEC_ERR_NOT_SUPPORTED if the collection has no such range.
 */
PARSEC_DECLSPEC int
parsec_data_collection_memory_range(parsec_data_collection_t *dc, void **ptr, size_t *length);

/**
 * @brief Tell whether the local memory of a data collection is registered with a device.
 *
 * @details The registration must cover the full local extent reported by the
 *   collection. A larger allocation is valid. The cache's device mask is
 *   authoritative for overlapping ranges. Only for uncached memory can the
 *   driver confirm a registration made directly by the application.
 *
 * @return 1 if it is, or if the collection or the device has no way to tell; 0 if
 *   it is not; a negative error code if the device could not answer.
 */
PARSEC_DECLSPEC int
parsec_data_collection_memory_is_registered(parsec_data_collection_t *dc,
                                            struct parsec_device_module_s *device);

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

#if defined(PARSEC_PROF_TRACE)
void parsec_data_collection_set_key( parsec_data_collection_t* d, const char* name);
#else
#define parsec_data_collection_set_key(d, k) do {} while(0)
#endif

END_C_DECLS

#endif /* _DATA_DISTRIBUTION_H_ */

