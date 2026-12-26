/*
 * Copyright (c) 2013-2024 The University of Tennessee and The University
 *                         of Tennessee Research Foundation.  All rights
 *                         reserved.
 * Copyright (c) 2024-2026 NVIDIA Corporation.  All rights reserved.
 * Copyright (c) 2026      Stony Brook University. All rights reserved.
 */

/** @addtogroup parsec_device
 *  @{
 *
 * @file
 *
 * Computing devices framework component interface.
 *
 * Provides the API to add computational devices to the PaRSEC
 * runtime, including means to move the data between them and the
 * main memory.
 *
 * @section Device Initialization / Finalization
 *
 * All components are activated upon PaRSEC startup and are expected to either
 * complete the initialization with error (to be removed from any further uses
 * by the runtime) or return a correctly initialized module, able to execute the
 * runtime requests. In most cases, a module per hardware device should be the
 * preferred approach, but it is possible to return any combination of modules,
 * even hiding several hardware computing units behind a single module.
 *
 * During the component finalization, which is expected to be called after all
 * modules have been correctly turned off and properly removed, the component
 * complete the last stages of the shutdown, and releases all internal resources
 * binding the process to the hardware.
 *
 */
#ifndef PARSEC_DEVICE_H_HAS_BEEN_INCLUDED
#define PARSEC_DEVICE_H_HAS_BEEN_INCLUDED

#include "parsec/class/list_item.h"
#if defined(PARSEC_PROF_TRACE)
#include "parsec/profiling.h"
#endif  /* defined(PARSEC_PROF_TRACE) */
#include "parsec/runtime.h"
#include "parsec/data_distribution.h"
#include "parsec/mca/mca.h"
#include "parsec/class/info.h"

 #include <string.h>

BEGIN_C_DECLS

typedef struct parsec_device_module_s parsec_device_module_t;
typedef struct parsec_device_module_s parsec_device_base_module_1_0_0_t;
typedef struct parsec_device_module_s parsec_device_base_module_t;

struct parsec_device_base_component_2_0_0 {
    mca_base_component_2_0_0_t        base_version;
    mca_base_component_data_2_0_0_t   base_data;
    parsec_device_base_module_t     **modules;
};

typedef struct parsec_device_base_component_2_0_0 parsec_device_base_component_2_0_0_t;
typedef struct parsec_device_base_component_2_0_0 parsec_device_base_component_t;

#define PARSEC_DEV_NONE       ((uint8_t)    0x00)
#define PARSEC_DEV_CPU        ((uint8_t)(1 << 0))
#define PARSEC_DEV_RECURSIVE  ((uint8_t)(1 << 1))
#define PARSEC_DEV_CUDA       ((uint8_t)(1 << 2))
#define PARSEC_DEV_HIP        ((uint8_t)(1 << 3))
#define PARSEC_DEV_LEVEL_ZERO ((uint8_t)(1 << 4))
/* DPC++ is the language of the BODY, Level Zero the interface to the device:
 * both names designate the same device type. */
#define PARSEC_DEV_DPCPP      PARSEC_DEV_LEVEL_ZERO
#define PARSEC_DEV_TEMPLATE   ((uint8_t)(1 << 7))
#define PARSEC_DEV_ANY_TYPE   ((uint8_t)    0x3f)
#define PARSEC_DEV_ALL        ((uint8_t)    0x3f)
#define PARSEC_DEV_MAX_NB_TYPE                (7)
/* The following flags are extensions to the device type */
#define PARSEC_DEV_CHORE_ALLOW_BATCH  ((uint32_t)0x00000100)

#define PARSEC_DEV_GPU_MASK   (PARSEC_DEV_CUDA|PARSEC_DEV_HIP|PARSEC_DEV_LEVEL_ZERO)
#define PARSEC_DEV_IS_GPU(t)  (0 != ((t) & PARSEC_DEV_GPU_MASK))

/**
 * Translate a device type spelled out in a configuration string into the set
 * of types it stands for. Besides one name per type, "gpu" covers all the
 * accelerator types at once and "all" every type there is. The comparison
 * ignores case.
 *
 * @param[in] name
 *          The name to translate, which does not have to be nul terminated.
 *
 * @param[in] length
 *          How many characters of name to consider.
 *
 * @return The types the name stands for, or PARSEC_DEV_NONE if it stands for
 *         nothing known.
 */
uint8_t parsec_device_type_from_name(const char *name, size_t length);

/**
 * A buffer of this size holds the names of every device type at once, so a
 * caller of parsec_device_type_to_names() that uses it never truncates.
 */
#define MAX_DEVICE_TYPE_NAMES_LEN 64

/**
 * Spell out a set of device types as the comma-separated list of names that
 * parsec_device_type_from_name() reads back, naming each type on its own
 * rather than reaching for the "gpu" and "all" shorthands.
 *
 * @param[in] types
 *          The types to name.
 *
 * @param[out] buffer
 *          Where to write the list, always nul terminated, and truncated to
 *          fit. An empty set is written as "none".
 *
 * @param[in] length
 *          How many characters, including the nul, buffer holds.
 */
void parsec_device_type_to_names(uint8_t types, char *buffer, size_t length);

#define PARSEC_DEV_DATA_ADVICE_PREFETCH              ((int) 0x01)
#define PARSEC_DEV_DATA_ADVICE_PREFERRED_DEVICE      ((int) 0x02)
#define PARSEC_DEV_DATA_ADVICE_WARMUP                ((int) 0x03)

typedef int   (*parsec_device_attach_f)(parsec_device_module_t*, parsec_context_t*);
typedef int   (*parsec_device_detach_f)(parsec_device_module_t*, parsec_context_t*);
typedef int   (*parsec_device_taskpool_register_f)(parsec_device_module_t*, parsec_taskpool_t*);
typedef int   (*parsec_device_taskpool_unregister_f)(parsec_device_module_t*, parsec_taskpool_t*);
/**
 * The driver side of the registration of memory, called by the registration cache:
 * memory_register registers [ptr, ptr + length) with the device, and
 * memory_unregister undoes that registration. memory_is_registered returns 1 if
 * [ptr, ptr + length) lies within a single registration usable by the device,
 * whoever made it, 0 if not, and a negative error code if it cannot tell.
 */
typedef int   (*parsec_device_memory_register_f)(parsec_device_module_t*, void*, size_t);
typedef int   (*parsec_device_memory_unregister_f)(parsec_device_module_t*, void*, size_t);
typedef int   (*parsec_device_memory_is_registered_f)(parsec_device_module_t*, const void*, size_t);

/**
 * One process-wide entry per non-overlapping allocation. The registration
 * holds one reference, and each taskpool using the range holds one more,
 * regardless of how many devices or views use it.
 */
typedef struct parsec_device_memory_entry_s {
    struct parsec_device_memory_entry_s *next;
    void                                *ptr;
    size_t                               length;
    uint32_t                             devices_mask; /**< Logical registrations requested by the application */
    uint32_t                             owner_mask;   /**< Driver registrations made by PaRSEC, not the application */
    int32_t                              refcount;
} parsec_device_memory_entry_t;
typedef int   (*parsec_device_memory_release_f)(parsec_device_module_t*);

/**
 * @brief Provide hints for data management wrt a given device
 *
 * @details
 *    @param[INOUT] dev: a parsec device
 *    @param[INOUT] data: a parsec data
 *    @param[IN]    cmd: an advice command
 *
 *  All advice can be ignored by any device. They are used to optimize
 *   usage and performance.
 *
 *  cmd can be 
 *
 *    PARSEC_DEV_DATA_ADVICE_PREFETCH: a data copy of data should be
 *        sent to dev. If the device has an old copy of data, a fresh
 *        one should be downloaded. A prefetch that cannot be satisfied
 *        because the data does not fit in the memory of the device is
 *        dropped; one that fits but has to wait for room keeps waiting.
 *
 *    PARSEC_DEV_DATA_ADVICE_PREFERRED_DEVICE: mark that this device is
 *        the preferred device to operate Read-Write tasks on this data.
 *
 *    PARSEC_DEV_DATA_ADVICE_WARMUP: inform the device that the data
 *        is in the active set: if the device manages a LRU or another
 *        structure to compute the active set of data, this informs the
 *        device that the data should be considered as part of the active
 *        set, as if a task had just accessed this data.
 */
typedef int   (*parsec_device_data_advise_f)(parsec_device_module_t*, parsec_data_t*, int);
typedef void* (*parsec_device_find_function_f)(parsec_device_module_t*, char*);

/**
 * Schedules some kernel represented by @p task on the device @p module,
 * from the execution stream @p es.
 * 
 * @note: @p task is a void *parameter, because its actual type depends
 *   on the device type.
 */
typedef parsec_hook_return_t (*parsec_device_kernel_scheduler_function_t)( parsec_device_module_t *module, parsec_execution_stream_t *es, void *task);

/**
 * @brief Callback to complete initialization of a device after all
 *   other devices have done their initialization/attachment
 *   Typically used to compute the interconnect matrix between devices
 *
 * @param [INOUT]module: the module to complete the initialization
 * @return PARSEC_SUCCESS or an error code
 */
typedef int (*parsec_device_all_devices_attached_f)(parsec_device_module_t *module);

struct parsec_device_module_s {
    parsec_object_t                        super;
    const parsec_device_base_component_t  *component;
    /* Device Management Functions */
    parsec_device_attach_f                 attach;
    parsec_device_detach_f                 detach;
    parsec_device_taskpool_register_f      taskpool_register;
    parsec_device_taskpool_unregister_f    taskpool_unregister;
    parsec_device_memory_register_f        memory_register;
    parsec_device_memory_unregister_f      memory_unregister;
    parsec_device_memory_is_registered_f   memory_is_registered;
    uint32_t                              memory_registration_mask; /**< Devices served by one driver registration */
    parsec_device_memory_release_f         memory_release;
    parsec_device_data_advise_f            data_advise;
    parsec_device_find_function_f          find_function;
    parsec_device_kernel_scheduler_function_t  kernel_scheduler;
    parsec_device_all_devices_attached_f   all_devices_attached;

    parsec_info_object_array_t             infos; /**< Per-device info objects are stored here */
    struct parsec_context_s* context;  /**< The PaRSEC context this device belongs too */
    char* name;  /**< Simple identified for the device */
    uint64_t *data_in_from_device; /**< One counter per device: how many bytes have been copied from this device */
    uint64_t  data_out_to_host;    /**< When a device writes back to the host, it counts it here, to avoid the need for an atomic operation on the data_in_from_device of the host device */
    uint64_t  required_data_in;
    uint64_t  required_data_out;
    uint64_t  executed_tasks;
    uint64_t  nb_data_faults;
    uint64_t  nb_evictions;
    uint64_t  nb_rejected_tasks; /**< Tasks this device took in and then pushed back out without
                                  *   running them, to be tried again elsewhere. Unrelated to
                                  *   nb_evictions, which counts data copies, not tasks */
    /* We provide the compute capacity of the device in GFlop/s so that conversion to #nanosec in load estimates is straightforward */
    /* These compute capacities can be useful for users when providing their own
     * time_estimate functions: the user can divide the number of flops for the
     * operation with the device execution rate to produce the time estimate. */
    int64_t   gflops_fp16;  /**< Number of half precision operations per nanosecond (or gflops/s) */
    int64_t   gflops_fp32;  /**< Number of single precision operations per nanosecond (or gflops/s) */
    int64_t   gflops_fp64;  /**< Number of double precision operations per nanosecond (or gflops/s) */
    int64_t   gflops_tf32;  /**< Number of tensor operations per nanosecond (or gflops/s) */
    int64_t   time_estimate_default; /**< An estimate of the time to execute on that device a task that would take 1ns using the aggregate power of all devices. This is the default time_estimate if none is user-set. */
    int64_t   device_load;     /**< Number of nanoseconds of work submitted to the device, and not completed now. This variable is adjusted by the runtime using the time_estimate loads from the tasks. */
    uint8_t gflops_guess; /**< True if the device is not 'known' which entails that the 'gflops' rates have been populated with fallback (arbitrary) values. */
    uint8_t data_in_array_size; /**< Current size of the data_in_from_device array. Used for safety checking */
    uint8_t device_index;
    uint8_t type;
#if defined(PARSEC_PROF_TRACE)
    parsec_profiling_stream_t *profiling;
#endif  /* defined(PROFILING) */
};

PARSEC_OBJ_CLASS_DECLARATION(parsec_device_module_t);

extern uint32_t parsec_nb_devices;
extern int parsec_device_output;

/**
 * Whether to skip input and output stream events that are not strictly
 * necessary (enabled by default).
 */
extern int parsec_device_skip_empty_events;
/**
 * Whether the tasks waiting in the queues of a GPU stream are sorted by
 * priority (default), or kept in the order in which they arrived.
 */
extern int parsec_device_sort_stream_queues;
/**
 * The chore flags (PARSEC_CHORE_FLAG_*) every chore run by an accelerator has
 * on top of its own. The MCA parameter device_shift_completion sets
 * PARSEC_CHORE_FLAG_SHIFT_COMPLETION here, which makes all the tasks of all the
 * DSLs have their completion run by a worker thread rather than by the manager
 * of the device, instead of starting from PARSEC_CHORE_FLAG_NONE.
 */
extern int parsec_device_default_chore_flags;
/**
 * Whether some accelerator of this process is unable to read the memory of
 * another one. When that is the case, a copy that lives on a single
 * accelerator is not reachable from everywhere, and the host copy is the only
 * medium that all the devices have in common. Set once the devices are
 * attached, and read afterwards to decide whether a value has to be mirrored
 * on the host to remain universally available.
 */
extern int parsec_device_peer_mesh_incomplete;

/**
 * Announce that something which is not a task is reading a copy's memory, and
 * that the device owning it must not reclaim it until the reading is over.
 * Returns 0 if the copy cannot be read, which for a device copy means the
 * device is reclaiming it or has already done so.
 */
int  parsec_device_data_copy_pin_reader(parsec_data_copy_t *copy);
void parsec_device_data_copy_unpin_reader(parsec_data_copy_t *copy);

/**
 * Count one more reader on a host copy, unless a write-back took it. This is
 * what a pin amounts to on the host, with or without an accelerator: DSLs that
 * gate their writers on the reader count of a copy, like DTD, see it.
 *
 * Returns 1 on success, 0 while a write-back holds the copy.
 */
int  parsec_device_host_copy_take_reader(parsec_data_copy_t *copy);

/**
 * Same, for a caller that may not be kept waiting: a thread managing an
 * accelerator, which is the one that ends the write-back a host copy would
 * have it wait for. Returns 0 rather than waiting, and the caller is expected
 * to come back to the copy later.
 */
int  parsec_device_data_copy_try_pin_reader(parsec_data_copy_t *copy);

/**
 * Tell whether a task running on @p reader, which reads @p copy, would find its
 * value where it looks. A copy that lives on an accelerator and holds a value
 * the host has not seen is out of reach of the host, and of an accelerator
 * that cannot read the memory of the one that holds it: it needs to be written
 * back first.
 *
 * @return 1 if @p copy must be written back to the host before @p reader can
 *         read it, 0 if it can read it already (or nothing can be done).
 */
int parsec_device_copy_needs_writeback( const parsec_device_module_t *reader, const parsec_data_copy_t *copy );

/** Refresh permanent application buffers from a flushed host tile. Each
 * transfer is counted against the taskpool until the GPU event completes. */
void parsec_device_flush_user_copies(parsec_execution_stream_t *es, parsec_taskpool_t *taskpool,
                                     parsec_data_copy_t *host);

/**
 * Find a copy of the value of @p copy that @p reader reaches faster: its own,
 * then an accelerator it reads directly, then the host. A candidate holds the
 * same version, has memory, and is neither empty nor being written into.
 *
 * @return NULL if @p copy is the closest already (or is not known to its data),
 *         else the copy, with a reference taken for the caller.
 */
parsec_data_copy_t *parsec_device_closest_copy( const parsec_device_module_t *reader, parsec_data_copy_t *copy );

/**
 * Ask the device holding @p copy to write it back to its host mirror. The
 * request is carried out asynchronously, by the manager of that device: the
 * caller keeps polling parsec_device_copy_needs_writeback() until the host
 * mirror is current. Asking twice is harmless.
 *
 * @p reader and @p reader_flow name the flow that wants the value. When the
 * data has no host copy yet, the reader tells how it expects to find the value,
 * and the device makes a copy that matches.
 *
 * @return PARSEC_SUCCESS if the request was handed over (or was not needed),
 *         PARSEC_ERR_NOT_SUPPORTED if the data has no host copy and the reader
 *         cannot say how to make one, another error otherwise.
 */
int parsec_device_request_writeback( parsec_execution_stream_t *es, parsec_data_copy_t *copy,
                                     const parsec_task_t *reader, int reader_flow );

/**
 * Tell whether the communication engine would find nothing it can read where
 * @p copy is: the copy is on an accelerator whose memory the engine is not
 * handed, and the host does not have its value. Such a copy has to be written
 * back before it is sent.
 */
int parsec_device_copy_out_of_reach_of_comm( const parsec_data_copy_t *copy );

/**
 * Called once a value that was asked for with parsec_device_request_writeback_notify()
 * can be read from the host. @p host_copy is the host copy that holds it, with a
 * reader on it that the callee gives back to parsec_device_data_copy_unpin_reader(),
 * or NULL if there is none to read. It runs on the thread that manages the device
 * that had the value: it must not wait, and only has to hand the work over.
 */
typedef void (parsec_device_writeback_callback_t)( void *cookie, parsec_data_copy_t *host_copy );

/**
 * Make what @p copy holds readable by the communication engine without waiting
 * for it. A copy on an accelerator whose memory the engine is not handed, and
 * whose value the host does not have yet, has to be written back to the host
 * before it can be sent: the owner of the copy is asked, and @p callback is
 * called when it is done, from the thread that manages that device.
 *
 * @p reader and @p reader_flow name the flow that wants the value, as for
 * parsec_device_request_writeback().
 *
 * @return 1 if the value can be read already: @p callback will not be called.
 *         0 if @p callback will be called, exactly once, possibly before this
 *         function returns.
 *         An error code if the value cannot be brought back: @p callback will
 *         not be called.
 */
int parsec_device_request_writeback_notify( parsec_execution_stream_t *es, parsec_data_copy_t *copy,
                                            const parsec_task_t *reader, int reader_flow,
                                            parsec_device_writeback_callback_t *callback, void *cookie );

/**
 * Same, for a reader that wants the value rather than this particular copy of
 * it. A device only ever reclaims a copy that agrees with the host mirror, so
 * when the copy asked for cannot be read the mirror says the same thing and is
 * pinned instead.
 *
 * Returns the copy that was pinned, which the caller must read from and later
 * hand back to parsec_device_data_copy_unpin_reader(), or NULL if the value is
 * nowhere to be read, which leaves nothing pinned.
 */
parsec_data_copy_t *parsec_device_data_copy_pin_value(parsec_data_copy_t *copy);

#if defined(PARSEC_DEBUG) || defined(PARSEC_DEBUG_NOISIER)
/** Debug: make the Nth accelerator kernel submission decline the device. */
extern int parsec_device_inject_disable;
#endif  /* defined(PARSEC_DEBUG) || defined(PARSEC_DEBUG_NOISIER) */
#if defined(PARSEC_DEBUG_NOISIER)
/** Debug: when non-zero, every accelerator input staging decision is reported,
 *  together with the state of all the copies of the data. A value of 2 or more
 *  restricts the report to the decisions that pick a source that is not the
 *  most recent copy. */
extern int parsec_device_audit_stage_in;
#endif  /* defined(PARSEC_DEBUG_NOISIER) */

/**
 * @brief Find the best device to execute the kernel based on the compute
 * capability of the device.
 *
 * Returns:
 * PARSEC_SUCCESS - kernel must be executed by the device set in
 *                  this_task->selected_device (for convenience
 *                  this_task->selected_chore is also set)
 *                  this_task->load is set based on the selected device and
 *                  this_task->task_class->time_estimate function to compute
 *                  the load.
 * PARSEC_ERROR   - no device could be selected
 */
PARSEC_DECLSPEC extern int parsec_select_best_device( parsec_task_t* this_task);

/**
 * The device the data written by a task says the task should use: the preferred
 * device of the data, or the GPU that owns it. @p valid_types are the device types
 * that have a chore for the task. Returns NULL if the data has no opinion.
 */
PARSEC_DECLSPEC extern parsec_device_module_t *
parsec_select_device_for_write_data(const parsec_taskpool_t *tp, const parsec_data_t *original,
                                    unsigned int valid_types);

/**
 * Return true if batching is enabled globally and the provided non-empty
 * mask contains only batching-capable device types.
 */
PARSEC_DECLSPEC int parsec_mca_device_type_supports_batch(uint32_t device_type);

/**
 * Initialize the internal structures for managing external devices such as
 * accelerators and GPU. Memory nodes can as well be managed using the same
 * mechanism.
 */
extern int parsec_mca_device_init(parsec_context_t* context);

/**
 * The value of an integer MCA parameter for the devices of the context that is being
 * initialized: the key of its configuration if it has one, the parameter otherwise. For the
 * components of the devices, to call while they register their parameters and open, which
 * parsec_mca_device_init() does for the context it is given. Outside of that, the parameter.
 */
extern int parsec_mca_device_lookup_int(int index, int *value);

/**
 * The runtime will shutdown, all internal structures have to be destroyed.
 */
extern int parsec_mca_device_fini(void);

/**
 * Parse the list of potential devices and see which one would successfully load
 * and initialize in the current environment.
 */
extern int parsec_mca_device_attach(parsec_context_t*);

/**
 * This call mark the end of the configuration step, no devices can be registered
 * after this point. This gives a reference point regarding the number of available
 * (supported) devices.
 */
extern int parsec_mca_device_registration_complete(parsec_context_t*);
/**
 * Return a positive value if the devices configurations has been completed 
 * by a prior call to parsec_mca_device_registration_complete().
 */
extern int parsec_mca_device_registration_completed(parsec_context_t*);

/**
 * Reset the load of all the devices to force a reconsideration of the load balance
 */
PARSEC_DECLSPEC void parsec_devices_reset_load(parsec_context_t *context);

/**
 * Add a new device to the context. The device provides a list of supported
 * capabilities, and will later be checked to see it's compatibility with the
 * needs of each taskpool.
 *
 * Returns a positive value to signal the device was successfully registered under
 * that index, or a negative value to signal an error during the process.
 */
PARSEC_DECLSPEC int parsec_mca_device_add(parsec_context_t*, parsec_device_module_t*);

/**
 * Retrieve a pointer to the registered device using the provided index.
 */
PARSEC_DECLSPEC parsec_device_module_t* parsec_mca_device_get(uint32_t devindex);

/**
 * True if the device pointed by the index is a valid GPU device
 */
PARSEC_DECLSPEC int parsec_mca_device_is_gpu(uint32_t devindex);

/**
 * Remove the device from the list of enabled devices. All data residing on the
 * device will be copied back on the main memory (or the memory declared as the
 * originator of the data), and all tasks owned by the device will be discarded
 * and moved back into the main scheduling mechanism.
 */
PARSEC_DECLSPEC int parsec_mca_device_remove(parsec_device_module_t* device);

/**
 * Reset the current devices statistics.
 */
PARSEC_DECLSPEC void parsec_mca_device_reset_statistics(parsec_context_t* parsec_context);

/**
 * Dump and reset the current devices statistics.
 */
PARSEC_DECLSPEC void parsec_mca_device_dump_and_reset_statistics(parsec_context_t* parsec_context);

/**
 * Counters stored in an array filled by parsec_devices_save_statistics().
 * The array holds PARSEC_DEVICE_STAT_COUNT blocks of
 * parsec_mca_device_enabled() entries, so the counter @p stat of the device
 * with index @p dev is stats[stat * parsec_mca_device_enabled() + dev].
 */
typedef enum parsec_device_statistic_e {
    PARSEC_DEVICE_STAT_EXECUTED_TASKS = 0, /**< tasks executed */
    PARSEC_DEVICE_STAT_TRANSFER_IN,        /**< bytes transferred in from the host */
    PARSEC_DEVICE_STAT_TRANSFER_OUT,       /**< bytes transferred out to the host */
    PARSEC_DEVICE_STAT_REQUIRED_IN,        /**< bytes required in by tasks */
    PARSEC_DEVICE_STAT_REQUIRED_OUT,       /**< bytes required out by tasks */
    PARSEC_DEVICE_STAT_TRANSFER_D2D,       /**< bytes transferred in from other devices */
    PARSEC_DEVICE_STAT_EVICTIONS,          /**< data evictions */
    PARSEC_DEVICE_STAT_REJECTED_TASKS,     /**< tasks taken in, then pushed back out */
    PARSEC_DEVICE_STAT_COUNT               /**< number of counters per device */
} parsec_device_statistic_t;

/**
 * Save the current devices statistics in a (newly allocated in *pstats is
 * NULL) array of stats. If *pstat is not NULL, the same array is reused and
 * its values are overwritten. See parsec_device_statistic_t for the layout.
 *
 * Together with parsec_devices_print_statistics() and
 * parsec_devices_free_statistics(), this reports the statistics of any
 * region of the execution, and several such regions may overlap:
 *
 *   uint64_t *stats = NULL;
 *   parsec_devices_save_statistics(&stats);
 *   ... region of interest ...
 *   parsec_devices_print_statistics(context, stats);
 *   parsec_devices_free_statistics(&stats);
 *
 * Resetting the device statistics invalidates the arrays saved before the
 * reset.
 */
PARSEC_DECLSPEC void parsec_devices_save_statistics(uint64_t **pstats);

/**
 * Free a statistic array allocated by a prior call to
 * parsec_devices_save_statistics()
 */
PARSEC_DECLSPEC void parsec_devices_free_statistics(uint64_t **pstats);

/**
 * Print the current devices statistics; if start_stats is not NULL, the
 * procedure will subtract start_stats before printing.
 */
PARSEC_DECLSPEC void parsec_devices_print_statistics(parsec_context_t *parsec_context, uint64_t *start_stats);

/**
 * Returns the number of devices currently registered with the runtime. This
 * number can change until parsec_mca_device_registration_complete() is
 * called, fact that mark the end of the configuration stage.
 */
static inline int parsec_mca_device_enabled(void)
{
    return parsec_nb_devices;
}

/**
 * Restrict the device type that can be used to execute the taskpool
 */
PARSEC_DECLSPEC void parsec_mca_device_taskpool_restrict( parsec_taskpool_t *tp,
                                                          uint8_t            device_type );

/**
 * Check the full extent of @p dc and retain its registration once for @p tp.
 * The lookup and retain are atomic with respect to unregister. Memory pinned
 * directly by the application is checked with the driver on a cache miss.
 *
 * @param[in,out] devices_mask requested device indexes, reduced to the ones
 *   that can use this collection. Devices requiring no registration stay enabled.
 *   Pass the result to the next collection of the same taskpool.
 */
PARSEC_DECLSPEC void parsec_mca_device_taskpool_retain_dc( parsec_taskpool_t *tp,
                                                          parsec_data_collection_t *dc,
                                                          uint32_t *devices_mask );

/**
 * Release the cache entries retained by taskpool @p tp.
 */
PARSEC_DECLSPEC void parsec_mca_device_taskpool_release_memory( parsec_taskpool_t *tp );

/**
 * @brief Register a range on the requested devices. An exact match extends
 *   the existing mask. Any other overlap is rejected across all devices.
 *
 * @param[in,out] devices_mask requested devices, reduced to the requested
 *   registrations present on return, including those already in the cache.
 * @return PARSEC_SUCCESS if a registration was added or none was required;
 *   PARSEC_ERR_EXISTS for an overlap or a duplicate; otherwise the first error.
 */
PARSEC_DECLSPEC int parsec_device_memory_register_devices( void *ptr, size_t length, uint32_t *devices_mask );

/** Register [ptr, ptr + length) with a single device. */
PARSEC_DECLSPEC int parsec_device_memory_register( parsec_device_module_t *device,
                                                   void *ptr, size_t length );

/**
 * @brief Remove one device from an exact registered range. The driver
 *   registration stays until the last device using it is removed.
 */
PARSEC_DECLSPEC int parsec_device_memory_unregister( parsec_device_module_t *device,
                                                     void *ptr, size_t length );

/**
 * @brief Remove the selected device bits from the registration starting at
 *   @p ptr. An interior pointer does not match. A retained entry cannot be
 *   changed, even if only a subset of its devices is selected.
 *
 * @return PARSEC_SUCCESS, also when no selected device registers memory;
 *   PARSEC_ERR_NOT_FOUND if no selected device holds the range; PARSEC_ERR_BUSY;
 *   or the first error of the driver.
 */
PARSEC_DECLSPEC int parsec_device_memory_unregister_devices( void *ptr, uint32_t devices_mask );

/**
 * @brief Find the global entry containing [ptr, ptr + length). If a device
 *   is specified, it must be in the registration mask.
 *
 * @return the entry, or NULL. The entry is not retained: use
 *   parsec_device_memory_entry_retain() to keep it from being unregistered.
 */
PARSEC_DECLSPEC parsec_device_memory_entry_t *
parsec_device_memory_find( parsec_device_module_t *device, const void *ptr, size_t length );

/** Check the cached range and device bit, or query the driver for uncached memory. */
PARSEC_DECLSPEC int parsec_device_memory_is_registered( parsec_device_module_t *device,
                                                        const void *ptr, size_t length );

/**
 * @brief Intersect the requested mask with the registration mask and retain
 *   once if the result is nonempty. A release can only give back a retain:
 *   PARSEC_ERR_BAD_PARAM if the entry holds no retain.
 */
PARSEC_DECLSPEC void parsec_device_memory_entry_retain( parsec_device_memory_entry_t *entry, uint32_t *devices_mask );
PARSEC_DECLSPEC int  parsec_device_memory_entry_release( parsec_device_memory_entry_t *entry );

/**
 * Release all additional memory allocated on device.
 *
 * Device 0 (CPU) does not release the memory allocated on it,
 * only devices with local memory (e.g. GPUs) release temporary
 * buffers. This is used to start with an empty cache.
 *
 * A device that is busy running tasks keeps its memory: its copies are still
 * in play, and emptying them under the thread managing it is not possible.
 * Such a device is left untouched, and every other device is still asked.
 *
 * @return PARSEC_SUCCESS when every device gave its memory back,
 *         PARSEC_ERR_DEVICE when at least one was busy. The call is free of
 *         consequences for a busy device, so it can be tried again once the
 *         work it is running has drained.
 */
PARSEC_DECLSPEC int parsec_devices_release_memory(void);

/**
 * Provides hints to a device about data
 *
 * Possible advice values are PARSEC_DEV_DATA_ADVICE_*
 *   PREFETCH: a copy corresponding to the data should be prefetch
 *             on the device
 *   PREFERRED_DEVICE: this device is the preferred device to own
 *                     the data (may be used when selecting given
 *                     devices)
 *   WARMUP: if the device uses a cache policy, this tells that
 *           the data should be considered as recently used by
 *           the call.
 *
 * The advice may be ignored by the device. Each device sets their
 * policies wrt prefetching and caching through MCA parameters.
 */
PARSEC_DECLSPEC int parsec_advise_data_on_device(parsec_data_t *data, int device, int advice);

/**
 * Find a function is a set of shared libraries specified in paths. If a path
 * points to a directory, the libname is added to pinpoint to the expected shared
 * library. If no functions has been found on the paths the scope of the current
 * application is searched for the function_name. Upon success the pointer to the
 * function is returned, otherwise NULL.
 */
PARSEC_DECLSPEC void*
parsec_device_find_function(const char* function_name,
                            const char* libname,
                            const char* paths[]);

/**
 * Macro for use in components that are of type sched
 */
#define PARSEC_DEVICE_BASE_VERSION_2_0_0 \
    MCA_BASE_VERSION_2_0_0, \
        "device", 2, 0, 0

/** @} */

END_C_DECLS

#endif  /* PARSEC_DEVICE_H_HAS_BEEN_INCLUDED */
