/*
 * Copyright (c) 2013-2024 The University of Tennessee and The University
 *                         of Tennessee Research Foundation.  All rights
 *                         reserved.
 * Copyright (c) 2024-2026 NVIDIA Corporation.  All rights reserved.
 */

#include "parsec/parsec_config.h"
#include "parsec/mca/device/device.h"
#include "parsec/utils/mca_param.h"
#include "parsec/mca/mca_repository.h"
#include "parsec/constants.h"
#include "parsec/utils/debug.h"
#include "parsec/execution_stream.h"
#include "parsec/utils/argv.h"
#include "parsec/parsec_internal.h"

#include <stdlib.h>
#include <time.h>
#if defined(PARSEC_HAVE_ERRNO_H)
#include <errno.h>
#endif  /* PARSEC_HAVE_ERRNO_H */
#if defined(PARSEC_HAVE_DLFCN_H)
#include <dlfcn.h>
#endif  /* PARSEC_HAVE_DLFCN_H */
#include <sys/stat.h>
#if defined(PARSEC_HAVE_STRING_H)
#include <string.h>
#endif  /* defined(PARSEC_HAVE_STRING_H) */
#include <math.h>
#if defined(__WINDOWS__)
#include <windows.h>
#endif  /* defined(__WINDOWS__) */
int parsec_device_output = 0;
static int parsec_device_verbose = 0;
uint32_t parsec_nb_devices = 0;
static uint32_t parsec_nb_max_devices = 0;
static uint32_t parsec_mca_device_are_freezed = 0;
static parsec_atomic_lock_t parsec_devices_mutex = PARSEC_ATOMIC_UNLOCKED;
static void parsec_device_memory_cache_fini(void);
static uint32_t active_devices_mask = 0;
static uint32_t memory_registering_devices = 0;
static parsec_device_module_t** parsec_devices = NULL;

static parsec_device_module_t* parsec_device_cpus = NULL;
static parsec_device_module_t* parsec_device_recursive = NULL;

static int num_modules_activated = 0;
static parsec_device_module_t **modules_activated = NULL;

static mca_base_component_t **device_components = NULL;

static int parsec_device_enable_batching = !!PARSEC_HAVE_DEV_CAPABILITY_BATCH;

/**
 * Load balance skew we are willing to accept to favor RO data reuse
 * on GPU: a value of 20% means that we will schedule tasks on the preferred
 * GPU except if it is loaded 1.2 times as much as the best load balance option
 */
static int parsec_device_load_balance_skew = 20;
static float load_balance_skew;
/**
 * load balance allow scheduling tasks with GPU incarnations to CPU cores
 * 0 means that tasks execute on CPU **only if they cannot execute on GPUs**
 */
static int parsec_device_load_balance_allow_cpu = 0;

/**
 * Whether to skip input and output stream events that are not strictly
 * necessary (enabled by default).
 */
int parsec_device_skip_empty_events = 1;
int parsec_device_sort_stream_queues = 1;
int parsec_device_default_chore_flags = PARSEC_CHORE_FLAG_NONE;
int parsec_device_peer_mesh_incomplete = 0;

int parsec_device_host_copy_take_reader(parsec_data_copy_t *copy)
{
    int readers = parsec_atomic_fetch_inc_int32(&copy->readers);

    if( readers >= 0 ) return 1;
    (void)parsec_atomic_fetch_add_int32(&copy->readers, -1);
    return 0;
}

#if !defined(PARSEC_HAVE_DEV_CUDA_SUPPORT) && !defined(PARSEC_HAVE_DEV_HIP_SUPPORT) && \
    !defined(PARSEC_HAVE_DEV_LEVEL_ZERO_SUPPORT)
/* Without an accelerator no copy ever has memory that can be reclaimed under
 * its readers, but the announcement still has a reader to count: the count is
 * what the DSLs gate their writers on, and what keeps a self-contained data
 * from being released under a reader. Every copy is a host copy, so this is
 * the host half of what the accelerator build defines in the generic GPU
 * module. */
int parsec_device_data_copy_pin_reader(parsec_data_copy_t *copy)
{
    if( NULL == copy ) return 1;
    while( !parsec_device_host_copy_take_reader(copy) ) {
        struct timespec delay = { .tv_sec = 0, .tv_nsec = 100 };
        nanosleep(&delay, NULL);
    }
    return 1;
}
void parsec_device_data_copy_unpin_reader(parsec_data_copy_t *copy)
{
    if( NULL == copy ) return;
    int32_t previous_readers = parsec_atomic_fetch_dec_int32(&copy->readers);
    assert(previous_readers >= 1); (void)previous_readers;
}
int parsec_device_data_copy_try_pin_reader(parsec_data_copy_t *copy)
{
    return (NULL == copy) ? 1 : parsec_device_host_copy_take_reader(copy);
}
parsec_data_copy_t *parsec_device_data_copy_pin_value(parsec_data_copy_t *copy)
{
    return parsec_device_data_copy_pin_reader(copy) ? copy : NULL;
}
int parsec_device_copy_needs_writeback(const parsec_device_module_t *reader, const parsec_data_copy_t *copy) { (void)reader; (void)copy; return 0; }
parsec_data_copy_t *parsec_device_closest_copy(const parsec_device_module_t *reader, parsec_data_copy_t *copy) { (void)reader; (void)copy; return NULL; }
int parsec_device_request_writeback(parsec_execution_stream_t *es, parsec_data_copy_t *copy, const parsec_task_t *reader, int reader_flow) { (void)es; (void)copy; (void)reader; (void)reader_flow; return PARSEC_SUCCESS; }
int parsec_device_copy_out_of_reach_of_comm(const parsec_data_copy_t *copy) { (void)copy; return 0; }
int parsec_device_request_writeback_notify(parsec_execution_stream_t *es, parsec_data_copy_t *copy, const parsec_task_t *reader, int reader_flow, parsec_device_writeback_callback_t *callback, void *cookie) { (void)es; (void)copy; (void)reader; (void)reader_flow; (void)callback; (void)cookie; return 1; }
#endif
#if defined(PARSEC_DEBUG) || defined(PARSEC_DEBUG_NOISIER)
int parsec_device_inject_disable = 0;
#endif  /* defined(PARSEC_DEBUG) || defined(PARSEC_DEBUG_NOISIER) */
#if defined(PARSEC_DEBUG_NOISIER)
int parsec_device_audit_stage_in = 0;
#endif  /* defined(PARSEC_DEBUG_NOISIER) */

/**
 * Every name PaRSEC knows for a device type. A name is read back into the set
 * of types it stands for; it is written out only when it is the one name for
 * one type, which is what canonical says. The rest are the short spelling of
 * a type and the two names that stand for several at once.
 */
static const struct {
    const char *name;
    uint8_t     types;
    int         canonical;
} parsec_device_type_names[] = {
    { "cpu",        PARSEC_DEV_CPU,        1 },
    { "recursive",  PARSEC_DEV_RECURSIVE,  1 },
    { "cuda",       PARSEC_DEV_CUDA,       1 },
    { "hip",        PARSEC_DEV_HIP,        1 },
    { "rocm",       PARSEC_DEV_HIP,        0 },
    { "level_zero", PARSEC_DEV_LEVEL_ZERO, 1 },
    { "ze",         PARSEC_DEV_LEVEL_ZERO, 0 },
    { "dpcpp",      PARSEC_DEV_DPCPP,      0 },
    { "gpu",        PARSEC_DEV_GPU_MASK,   0 },
    { "all",        PARSEC_DEV_ANY_TYPE,   0 },
    { NULL,         PARSEC_DEV_NONE,       0 }
};

uint8_t parsec_device_type_from_name(const char *name, size_t length)
{
    for( int i = 0; NULL != parsec_device_type_names[i].name; i++ ) {
        if( (strlen(parsec_device_type_names[i].name) == length) &&
            (0 == strncasecmp(parsec_device_type_names[i].name, name, length)) ) {
            return parsec_device_type_names[i].types;
        }
    }
    return PARSEC_DEV_NONE;
}

void parsec_device_type_to_names(uint8_t types, char *buffer, size_t length)
{
    size_t written = 0;

    if( 0 == length ) return;
    buffer[0] = '\0';
    for( int i = 0; (NULL != parsec_device_type_names[i].name) && (written + 1 < length); i++ ) {
        if( !parsec_device_type_names[i].canonical ) continue;
        if( 0 == (types & parsec_device_type_names[i].types) ) continue;
        written += (size_t)snprintf(buffer + written, length - written, "%s%s",
                                    (0 == written) ? "" : ",", parsec_device_type_names[i].name);
    }
    if( 0 == written ) snprintf(buffer, length, "none");
}

/**
 * @brief Estimates how many nanoseconds this_task will run on devid
 *
 * @param this_task the task to run
 * @param dev the device that might run @p this_task
 * @return uint64_t an estimate of the number of nanoseconds @p this_task
 *   might run on the device @p dev
 */
static int64_t time_estimate(const parsec_task_t *this_task, parsec_device_module_t *dev)
{
    if( NULL != this_task->task_class->time_estimate ) {
        return this_task->task_class->time_estimate(this_task, dev);
    }
    /* No estimate given. we just return an arbitrary number based on the
     * double-precision floprate of the device: the weaker the device (w.r.t.
     * other available devices), the higher this number. */
    return dev->time_estimate_default;
}

/* The device the data says a task writing it should use (preferred device, else the owning GPU), or NULL.
 * Every WRITE flow goes through here, the ones not ordered with other writers included. */
parsec_device_module_t *
parsec_select_device_for_write_data(const parsec_taskpool_t *tp, const parsec_data_t *original,
                                    unsigned int valid_types)
{
    parsec_device_module_t *dev;

    dev = parsec_mca_device_get(original->preferred_device);
    if( NULL != dev && (dev->type & valid_types) && (tp->devices_index_mask & (1<<dev->device_index)) ) {
        return dev;
    }
    dev = parsec_mca_device_get(original->owner_device);
    if( NULL != dev && (dev->type & valid_types) && (tp->devices_index_mask & (1<<dev->device_index)) &&
        PARSEC_DEV_IS_GPU(dev->type) ) {
        return dev;
    }
    return NULL;
}

/**
 * Find the best device to execute the kernel based on the compute
 * capability of the device.
 *
 * Returns:
 * PARSEC_SUCCESS - kernel must be executed by the device set in
 *                  this_task->selected_device (for convenience
 *                  this_task->selected_chore is also set)
 *                  this_task->load is set based on the selected device
 * PARSEC_ERROR   - no device could be selected
 */
int parsec_select_best_device( parsec_task_t* this_task ) {
    parsec_data_copy_t* data_copy = NULL;
    parsec_taskpool_t* tp = this_task->taskpool;
    parsec_device_module_t *dev = NULL, *rdata_dev = NULL;

    const parsec_task_class_t* tc = this_task->task_class;
    parsec_evaluate_function_t* eval;
    int rc;
#if defined(PARSEC_DEBUG_NOISIER)
    char tmp[MAX_TASK_STRLEN];
    parsec_task_snprintf(tmp, MAX_TASK_STRLEN, this_task);
#endif
    unsigned int chore_id = 0, valid_types = 0;

    /* we did it before (this is a PARSEC_RETURN_AGAIN/ASYNC?) */
    if( this_task->selected_device ) {
        PARSEC_DEBUG_VERBOSE(30, parsec_device_output, "%s: Task %s a-priori selected_device %d:%s",
                             __func__, tmp, this_task->selected_device->device_index, this_task->selected_device->name);
        goto device_selected;
    }

    /* Run the evaluates for the incarnation types to determine if they can
     * execute this task */
    for(chore_id = 0; PARSEC_DEV_NONE != (tc->incarnations[chore_id].type & PARSEC_DEV_ANY_TYPE); chore_id++) {
        if( 0 == (this_task->chore_mask & (1<<chore_id)) ) continue;
        if( NULL == tc->incarnations[chore_id].hook ) continue; /* dyld hook not found during initialization */

        if( NULL != (eval = tc->incarnations[chore_id].evaluate) ) {
            rc = eval(this_task);
            if( PARSEC_HOOK_RETURN_DONE != rc ) {
                if( PARSEC_HOOK_RETURN_NEXT != rc ) {
                    PARSEC_DEBUG_VERBOSE(5, parsec_device_output, "Failed to evaluate %s[%d] chore %d",
                                         tmp, tc->incarnations[chore_id].type & PARSEC_DEV_ANY_TYPE,
                                         chore_id);
                }
                /* Mark this chore as tested */
                this_task->chore_mask &= ~( 1<<chore_id );
                continue;
            }
        }
        valid_types |= (tc->incarnations[chore_id].type & PARSEC_DEV_ANY_TYPE); /* the eval accepted the type, but no device specified yet */
        /* Evaluate may have picked a device, abide by it */
        if( NULL != this_task->selected_device ) {
            assert( (1<<this_task->selected_device->device_index) & tp->devices_index_mask /* only valid devices! */ );
            assert( this_task->selected_device->type & valid_types );
            PARSEC_DEBUG_VERBOSE(30, parsec_device_output, "%s: Task %s evaluate set selected_device %d:%s",
                                 __func__, tmp, this_task->selected_device->device_index, this_task->selected_device->name);
            goto device_selected;
        }
    }

    if (!valid_types)
        goto no_valid_device;

    if (PARSEC_DEV_CPU == valid_types) { /* shortcut for CPU only tasks */
        this_task->selected_device = dev = parsec_mca_device_get(0);
        this_task->load = 0;
        for(chore_id = 0; !(tc->incarnations[chore_id].type & PARSEC_DEV_CPU); chore_id++);
        this_task->selected_chore = chore_id;
        PARSEC_DEBUG_VERBOSE(80, parsec_device_output, "%s: Task %s cpu-only task set selected_device %d:%s",
                             __func__, tmp, dev->device_index, dev->name);
        return PARSEC_SUCCESS;
    }

    /* For all devices with matching incarnation type for the chore_id, which one is the best?
     * We try to minimize the data movements, so favor devices that already
     * hold the data:
     *   Select the location of the first data that is used with ACCESS_WRITE (first loop)
     *   or prefer the location of one of the READ data (second loop).
     */
    for( int i = 0; i < this_task->task_class->nb_flows; i++ ) { /* look for an ACCESS_WRITE data */
        if( NULL == this_task->task_class->out[i]
         || !(PARSEC_FLOW_ACCESS_WRITE & this_task->task_class->out[i]->flow_flags) ) continue; /* not ACCESS_WRITE, skip */

        data_copy = this_task->data[this_task->task_class->out[i]->flow_index].data_in;
        if( NULL == data_copy ) continue; /* possible for NULL flows */

        /* The preferred device of the WRITE data, or the GPU that owns it */
        dev = parsec_select_device_for_write_data(tp, data_copy->original, valid_types);
        if( NULL != dev ) {
            PARSEC_DEBUG_VERBOSE(30, parsec_device_output, "%s: Task %s set selected_device %d:%s because of data %p AWRITE flow out[%d]",
                                 __func__, tmp, dev->device_index, dev->name, data_copy->original, i);
            this_task->selected_device = dev;
            goto device_selected;
        }
    }
    /* If we reach here, we cannot yet decide which device to run on based on the task outputs */
    for( int i = 0; i < this_task->task_class->nb_flows; i++ ) { /* look for an ACCESS_READ data */
        if( NULL == this_task->task_class->in[i] ) continue; /* possible for WRITE (write-only) flows */

        data_copy = this_task->data[this_task->task_class->in[i]->flow_index].data_in;
        if( NULL == data_copy ) continue; /* possible for NULL flows */

        /* If the READ data has a preferred device, prefer it. */
        dev = parsec_mca_device_get(data_copy->original->preferred_device);
        if( NULL != dev && (dev->type & valid_types) && (tp->devices_index_mask & (1<<dev->device_index)) ) {
            PARSEC_DEBUG_VERBOSE(30, parsec_device_output, "%s: Task %s set selected_device %d:%s because preferred by data %p flow AREAD in[%d]",
                                 __func__, tmp, dev->device_index, dev->name, data_copy->original, i);
            this_task->selected_device = dev;
            goto device_selected;
        }
        /* READ data is already located on a GPU device, prefer it */
        dev = parsec_mca_device_get(data_copy->original->owner_device);
        if( NULL != dev && (dev->type & valid_types) && (tp->devices_index_mask & (1<<dev->device_index)) && PARSEC_DEV_IS_GPU(dev->type) /* no CPU or recursive, always true test would disable GPU execution */ ) {
            PARSEC_DEBUG_VERBOSE(30, parsec_device_output, "%s: Task %s favors device %d:%s because owner of data %p flow AREAD in[%d]",
                                 __func__, tmp, dev->device_index, dev->name, data_copy->original, i);
            rdata_dev = dev;
            break;
        }
    }

    assert( NULL == this_task->selected_device );
    { /* lets consider the time_estimates to select the best device */
        int best_index = -1;
        int64_t eta, best_eta = INT64_MAX;

        /* If we have a preferred device (from READ flows), start with it, but still consider
         * other options to have some load balance */
        if( NULL != rdata_dev ) {
            best_index = rdata_dev->device_index;
            best_eta = rdata_dev->device_load + time_estimate(this_task, rdata_dev);
            /* we still prefer this device, until it is load_balance_skew as loaded as the
             * real best eta device, lets scale the best_eta accordingly. */
            best_eta *= load_balance_skew;
        }

        /* Consider how adding the current task would change load balancing
         * between devices */
        valid_types &= ~PARSEC_DEV_RECURSIVE; /* Recursive device time estimates are computed on the associated CPU device */
        /* consider GPU devices first, and CPU device last, we will use the CPU only when, during last loop iteration,
         * no GPU device is valid/tp-enabled (dev_index == 0 and best_device == -1), or when load_balance_allow_cpu */
        for( int dev_index = parsec_mca_device_enabled() - 1; dev_index >= 0; dev_index-- ) {
            /* Skip the device if it is disabled for the taskpool */
            if(!(tp->devices_index_mask & (1 << dev_index))) continue;
            dev = parsec_mca_device_get(dev_index);
            /* Skip the device if no incarnations for its type */
            if(!(dev->type & valid_types)) continue;
            /* Skip recursive devices: time estimates are computed on the associated CPU device */
            if(dev->type & PARSEC_DEV_RECURSIVE) continue;

            eta = dev->device_load + time_estimate(this_task, dev);
            if( best_eta > eta ) {
                if(best_index == -1) {
                    PARSEC_DEBUG_VERBOSE(30, parsec_device_output, "%s: Task %s has eta %"PRIi64" on %d:%s (first pick)",
                                         __func__, tmp, eta, dev_index, dev->name);
                }
                else {
                    if(!PARSEC_DEV_IS_GPU(dev->type) && !parsec_device_load_balance_allow_cpu) continue; /* cpu load balancing not allowed */
                    PARSEC_DEBUG_VERBOSE(30, parsec_device_output, "%s: Task %s has eta %"PRIi64" on %d:%s (better than eta %"PRIi64" on device index %d)",
                                         __func__, tmp, eta, dev_index, dev->name, best_eta, best_index);
                }
                best_index = dev_index;
                best_eta = eta;
            }
        }
        if( -1 == best_index ) /* taskpool disabled all valid_types devices */
            goto no_valid_device;

        this_task->selected_device = parsec_mca_device_get(best_index);
        assert( !(this_task->selected_device->type & PARSEC_DEV_RECURSIVE) );
    }

device_selected:
    dev = this_task->selected_device;
    assert( NULL != dev );
    assert( tp->devices_index_mask & (1 << dev->device_index) );
    for(chore_id = 0; !(tc->incarnations[chore_id].type & dev->type); chore_id++)
        assert(PARSEC_DEV_NONE != tc->incarnations[chore_id].type /* we have selected this device, so there *must* be an incarnation that matches */);
    this_task->selected_chore = chore_id;
    this_task->load = time_estimate(this_task, dev);

    PARSEC_DEBUG_VERBOSE(20, parsec_device_output, "%s: Task %s set selected_device %d:%s (eta %"PRIi64")",
                         __func__, tmp, dev->device_index, dev->name, dev->device_load+this_task->load);

#if defined(PARSEC_DEBUG_PARANOID)
    /* An application GPU allocation can serve a different device: the
     * scheduler arranges a peer transfer or a write-back after selection. */
    for( int i = 0; i < this_task->task_class->nb_flows; i++ ) {
        /* Make sure data_in is not NULL */
        if (NULL == this_task->data[i].data_in) continue;
        if ((this_task->data[i].data_in->flags & PARSEC_DATA_FLAG_PARSEC_MANAGED) == 0 &&
            !parsec_mca_device_is_gpu(this_task->data[i].data_in->device_index) &&
            this_task->data[i].data_in->device_index != dev->device_index) {
            char task_str[MAX_TASK_STRLEN];
            parsec_fatal("*** User-Managed Copy Error: Task %s is selected to run on device %d:%s,\n"
                         "*** but flow %d is represented by a data copy not managed by PaRSEC,\n"
                         "*** and does not have a copy on that device\n",
                         parsec_task_snprintf(task_str, MAX_TASK_STRLEN, this_task), dev->device_index, dev->name, i);
        }
    }
#endif
    return PARSEC_SUCCESS;

no_valid_device: {
#if !defined(PARSEC_DEBUG_NOISIER)
    char tmp[MAX_TASK_STRLEN];
    parsec_task_snprintf(tmp, MAX_TASK_STRLEN, this_task);
#endif
    parsec_warning("Task %s ran out of valid incarnations. No device selected.",
                   tmp);
    return PARSEC_ERROR;
  }
}

PARSEC_OBJ_CLASS_INSTANCE(parsec_device_module_t, parsec_object_t,
                          NULL, NULL);

int
parsec_mca_device_type_supports_batch(uint32_t device_type)
{
#if PARSEC_HAVE_DEV_CAPABILITY_BATCH
    const uint32_t batch_capable_types = PARSEC_DEV_CUDA | PARSEC_DEV_HIP | PARSEC_DEV_LEVEL_ZERO;
    uint32_t type = device_type & PARSEC_DEV_ANY_TYPE;

    return parsec_device_enable_batching && (0 != type) &&
           (0 == (type & ~batch_capable_types));
#else
    (void)device_type;
    return 0;
#endif  /* PARSEC_HAVE_DEV_CAPABILITY_BATCH */
}

/* The overlay of the context whose devices are being initialized: they are opened for the
 * process, once, and the first context decides. */
static const parsec_mca_overlay_t *parsec_device_init_overlay = NULL;

int parsec_mca_device_lookup_int(int index, int *value)
{
    return parsec_mca_overlay_lookup_int(parsec_device_init_overlay, index, value);
}

int parsec_mca_device_init(parsec_context_t* context)
{
    char** parsec_device_list = NULL;
    parsec_device_module_t **modules = NULL;
#if defined(PARSEC_PROF_TRACE)
    char modules_activated_str[1024] = "";
#endif  /* defined(PARSEC_PROF_TRACE) */
    int i, j, rc, priority, shift_completion_index = -1, shift_completion = 0, sort_stream_queues_index;

    PARSEC_OBJ_CONSTRUCT(&parsec_per_device_infos, parsec_info_t);
    PARSEC_OBJ_CONSTRUCT(&parsec_per_stream_infos, parsec_info_t);

    (void)parsec_mca_param_reg_int_name("device", "show_capabilities",
                                        "Show the detailed devices capabilities",
                                        false, false, parsec_debug_verbose >= 4 || (parsec_debug_verbose >= 3 && parsec_debug_rank == 0), NULL);
    (void)parsec_mca_param_reg_int_name("device", "show_statistics",
                                        "Show the detailed devices statistics upon exit",
                                        false, false, 0, NULL);
    (void)parsec_mca_param_reg_int_name("device", "load_balance_skew",
                                        "Allow load balancing to skew by x%% to favor data reuse",
                                        false, false, parsec_device_load_balance_skew, NULL);
    (void)parsec_mca_param_reg_int_name("device", "skip_empty_events",
                                        "Skip recording events on input and output streams "
                                        "that are not strictly necessary (enabled)",
                                        false, false, parsec_device_skip_empty_events,
                                        &parsec_device_skip_empty_events);
    (void)parsec_mca_param_reg_int_name("device", "load_balance_allow_cpu",
                                        "Allow load balancing tasks with GPU incarnations to CPU cores",
                                        false, false, parsec_device_load_balance_allow_cpu, NULL);
#if defined(PARSEC_DEBUG) || defined(PARSEC_DEBUG_NOISIER)
    (void)parsec_mca_param_reg_int_name("device", "inject_disable",
                                        "Debug: make the Nth accelerator kernel submission decline the "
                                        "device, to exercise the fallback onto another incarnation "
                                        "(0 disables the injection)",
                                        false, false, parsec_device_inject_disable,
                                        &parsec_device_inject_disable);
#endif  /* defined(PARSEC_DEBUG) || defined(PARSEC_DEBUG_NOISIER) */
#if defined(PARSEC_DEBUG_NOISIER)
    (void)parsec_mca_param_reg_int_name("device", "audit_stage_in",
                                        "Debug: report the source copy selected for every accelerator "
                                        "input staging decision (1), or only the decisions that read a "
                                        "copy older than the most recent one (2)",
                                        false, false, parsec_device_audit_stage_in,
                                        &parsec_device_audit_stage_in);
#endif  /* defined(PARSEC_DEBUG_NOISIER) */
    (void)parsec_mca_param_reg_int_name("device", "enable_batching",
                                        "Boolean to allow batched task execution on all devices",
                                        false, !parsec_device_enable_batching,
                                        parsec_device_enable_batching,
                                        &parsec_device_enable_batching);
    shift_completion_index =
        parsec_mca_param_reg_int_name("device", "shift_completion",
                                      "Delegate accelerator task completion, including dependency release, "
                                      "to worker threads instead of the device manager (enabled by default)",
                                      false, false, 1, NULL);
    sort_stream_queues_index =
        parsec_mca_param_reg_int_name("device", "sort_stream_queues",
                                      "Sort the tasks waiting in the queues of the GPU streams by priority "
                                      "(1, default), or keep them in the order in which they arrived (0)",
                                      false, false, 1, NULL);
    if( 0 < (rc = parsec_mca_param_find("device", NULL, "load_balance_skew")) ) {
        parsec_mca_param_lookup_int(rc, &parsec_device_load_balance_skew);
    }
    load_balance_skew = 1.f/(parsec_device_load_balance_skew/100.f+1.f);
    if( 0 < (rc = parsec_mca_param_find("device", NULL, "load_balance_allow_cpu")) ) {
        parsec_mca_param_lookup_int(rc, &parsec_device_load_balance_allow_cpu);
    }
    if( 0 < (rc = parsec_mca_param_find("device", NULL, "verbose")) ) {
        parsec_mca_param_lookup_int(rc, &parsec_device_verbose);
    }
    if( 0 < parsec_device_verbose ) {
        parsec_device_output = parsec_output_open(NULL);
        parsec_output_set_verbosity(parsec_device_output, parsec_device_verbose);
    }
    /* The components register their parameters when they are opened, which is after the
     * overlay of the context was built: register them now, and build it again, so the keys
     * of the configuration of the context that name them are known when the components open. */
    mca_components_register_bytype_in(context->overlay, "device");
    parsec_mca_overlay_destroy(&context->overlay);
    (void)parsec_mca_overlay_create(context->user_config, "the context", 0, &context->overlay);
    parsec_device_init_overlay = context->overlay;
    (void)parsec_mca_device_lookup_int(sort_stream_queues_index, &parsec_device_sort_stream_queues);

    /* The flags every chore run by an accelerator has, on top of its own: the first context decides */
    if( (shift_completion_index >= 0) &&
        (PARSEC_SUCCESS == parsec_mca_device_lookup_int(shift_completion_index, &shift_completion)) &&
        shift_completion ) {
        parsec_device_default_chore_flags |= PARSEC_CHORE_FLAG_SHIFT_COMPLETION;
    }

    parsec_device_list = mca_components_get_user_selection_in(context->overlay, "device");

    device_components = mca_components_open_bytype_in(context->overlay, "device");
    for(i = 0; NULL != device_components[i]; i++); /* nothing just counting */
    if( 0 == i ) {  /* no devices */
        parsec_device_init_overlay = NULL;
        parsec_debug_verbose(10, parsec_device_output, "No devices found on %s\n", parsec_hostname);
        mca_components_free_user_list(parsec_device_list);
        return PARSEC_ERR_NOT_FOUND;
    }
    modules_activated = (parsec_device_module_t**)malloc(sizeof(parsec_device_module_t*) * i);
    modules_activated[0] = NULL;

    for(i = j = 0; NULL != device_components[i]; i++) {
        if( mca_components_belongs_to_user_list(parsec_device_list, device_components[i]->mca_component_name) ) {
            if (device_components[i]->mca_query_component != NULL) {
                rc = device_components[i]->mca_query_component((mca_base_module_t**)&modules, &priority);
                if( MCA_SUCCESS != rc ) {
                    parsec_debug_verbose(10, parsec_device_output, "query function for component %s return no module",
                                         device_components[i]->mca_component_name);
                    device_components[i]->mca_close_component();
                    device_components[i] = NULL;
                    continue;
                }
                parsec_debug_verbose(10, parsec_device_output, "query function for component %s[%d] returns priority %d",
                                     device_components[i]->mca_component_name, i, priority);
                if( (NULL == modules) || (NULL == modules[0]) ) {
                    parsec_debug_verbose(10, parsec_device_output, "query function for component %s returns no modules. Remove.",
                                         device_components[i]->mca_component_name);
                    device_components[i]->mca_close_component();
                    device_components[i] = NULL;
                    continue;
                }
                if( i != j ) {  /* compress the list of components */
                    device_components[j] = device_components[i];
                    device_components[i] = NULL;
                    j++;
                }
                modules_activated[num_modules_activated++] = modules[0];

#if defined(PARSEC_PROF_TRACE)
                strncat(modules_activated_str, device_components[i]->mca_component_name, 1023);
                strncat(modules_activated_str, ",", 1023);
#endif
            }
        }
    }
    mca_components_free_user_list(parsec_device_list);
    parsec_device_init_overlay = NULL;
    parsec_debug_verbose(5, parsec_device_output, "Found %d components, activated %d", i, num_modules_activated);

#if defined(PARSEC_PROF_TRACE)
    /* replace trailing comma with \0 */
    if ( strlen(modules_activated_str) > 1) {
        if( modules_activated_str[ strlen(modules_activated_str) - 1 ] == ',' ) {
            modules_activated_str[strlen(modules_activated_str) - 1] = '\0';
        }
    }
    parsec_profiling_add_information("DEVICE_MODULES", modules_activated_str);
#endif

    return PARSEC_SUCCESS;
}

void parsec_compute_best_unit( uint64_t length, float* updated_value, char** best_unit )
{
    float measure = (float)length;

    *best_unit = "B";
    if( measure > 1024.0f ) { /* 1KB */
        *best_unit = "KB";
        measure = measure / 1024.0f;
        if( measure > 1024.0f ) { /* 1MB */
            *best_unit = "MB";
            measure = measure / 1024.0f;
            if( measure > 1024.0f ) {
                *best_unit = "GB";
                measure = measure / 1024.0f;
            }
        }
    }
    *updated_value = measure;
    return;
}

void parsec_devices_save_statistics(uint64_t **pstats) {
    if(NULL == *pstats) {
        *pstats = (uint64_t*)calloc(parsec_nb_devices * PARSEC_DEVICE_STAT_COUNT, sizeof(uint64_t));
    }
    else {
        memset(*pstats, 0, parsec_nb_devices * sizeof(uint64_t) * PARSEC_DEVICE_STAT_COUNT);
    }
    uint64_t *stats = *pstats;
    uint64_t *executed_tasks = stats + PARSEC_DEVICE_STAT_EXECUTED_TASKS * parsec_nb_devices;
    uint64_t *transfer_in    = stats + PARSEC_DEVICE_STAT_TRANSFER_IN    * parsec_nb_devices;
    uint64_t *transfer_out   = stats + PARSEC_DEVICE_STAT_TRANSFER_OUT   * parsec_nb_devices;
    uint64_t *req_in         = stats + PARSEC_DEVICE_STAT_REQUIRED_IN    * parsec_nb_devices;
    uint64_t *req_out        = stats + PARSEC_DEVICE_STAT_REQUIRED_OUT   * parsec_nb_devices;
    uint64_t *transfer_d2d   = stats + PARSEC_DEVICE_STAT_TRANSFER_D2D   * parsec_nb_devices;
    uint64_t *nb_evictions   = stats + PARSEC_DEVICE_STAT_EVICTIONS      * parsec_nb_devices;
    uint64_t *rejected_tasks = stats + PARSEC_DEVICE_STAT_REJECTED_TASKS * parsec_nb_devices;

    for(uint32_t i = 0; i < parsec_nb_devices; i++) {
        parsec_device_module_t *device = parsec_devices[i];
        if(NULL == device) continue;
        assert( i == device->device_index );
        executed_tasks[i] = device->executed_tasks;
        nb_evictions[i]   = device->nb_evictions;
        rejected_tasks[i] = device->nb_rejected_tasks;
        transfer_in[i]    = device->data_in_from_device[0]; /* cpu-core device */
        transfer_out[i]   = device->data_out_to_host;
        req_in[i]         = device->required_data_in;
        req_out[i]        = device->required_data_out;
        for(unsigned int j = 1; j < device->data_in_array_size; j++) /* d2d */
            transfer_d2d[i] += device->data_in_from_device[j];
        /* don't compute global stats yet, do it during print */
    }
}

void parsec_devices_free_statistics(uint64_t **pstats) {
    assert(NULL != pstats && NULL != *pstats);
    free(*pstats);
    *pstats = NULL;
}

void parsec_devices_print_statistics(parsec_context_t *parsec_context, uint64_t *start_stats) {
    uint64_t *end_stats = NULL;
    uint64_t total_tasks = 0, total_data_in = 0, total_data_out = 0;
    uint64_t total_required_in = 0, total_required_out = 0, total_d2d = 0;
    uint64_t total_evicted = 0, total_rejected = 0;
    float gtotal = 0.0;
    float best_data_in, best_data_out, best_d2d;
    float best_required_in, best_required_out;
    char *data_in_unit, *data_out_unit, *d2d_unit;
    char *required_in_unit, *required_out_unit;
    parsec_device_module_t *device;
    uint32_t i;

    /* initialize the arrays */
    parsec_devices_save_statistics(&end_stats);
    if(NULL != start_stats) {
        for(i = 0; i < parsec_nb_devices * PARSEC_DEVICE_STAT_COUNT; i++) {
            assert(end_stats[i] >= start_stats[i]);
            end_stats[i] -= start_stats[i];
        }
    }
    uint64_t *executed_tasks    = end_stats + PARSEC_DEVICE_STAT_EXECUTED_TASKS * parsec_nb_devices;
    uint64_t *transferred_in    = end_stats + PARSEC_DEVICE_STAT_TRANSFER_IN    * parsec_nb_devices;
    uint64_t *transferred_out   = end_stats + PARSEC_DEVICE_STAT_TRANSFER_OUT   * parsec_nb_devices;
    uint64_t *required_in       = end_stats + PARSEC_DEVICE_STAT_REQUIRED_IN    * parsec_nb_devices;
    uint64_t *required_out      = end_stats + PARSEC_DEVICE_STAT_REQUIRED_OUT   * parsec_nb_devices;
    uint64_t *transferred_d2d   = end_stats + PARSEC_DEVICE_STAT_TRANSFER_D2D   * parsec_nb_devices;
    uint64_t *nb_evictions      = end_stats + PARSEC_DEVICE_STAT_EVICTIONS      * parsec_nb_devices;
    uint64_t *rejected_tasks    = end_stats + PARSEC_DEVICE_STAT_REJECTED_TASKS * parsec_nb_devices;

    /* Compute total statistics */
    for(i = 0; i < parsec_nb_devices; i++) {
        if( NULL == (device = parsec_devices[i]) ) continue;
        assert( i == device->device_index );
        total_tasks        += executed_tasks[i];
        total_data_in      += transferred_in[i];
        total_data_out     += transferred_out[i];
        total_required_in  += required_in[i];
        total_required_out += required_out[i];
        total_d2d          += transferred_d2d[i];
        total_evicted      += nb_evictions[i];
        total_rejected    += rejected_tasks[i];
    }

    /* Print statistics */
    gtotal = (float)total_tasks;
    double percent_in, percent_out, percent_d2d;

    printf("+------------------------------------------------------------------------------------------------------------------------------------------------------------+\n");
    printf("|         |                    |                       Data In                              |                    Data Out                                   |\n");
    printf("|Rank %3d |  # KERNEL |    %%   |  Required  |   Transferred H2D(%%)  |   Transferred D2D(%%)  |  Required  |     Transferred(%%)  |   Evictions  |   Rejected   |\n",
           (NULL == parsec_context ? parsec_debug_rank : parsec_context->my_rank));
    printf("|---------|-----------|--------|------------|-----------------------|-----------------------|------------|---------------------|--------------|--------------|\n");
    for( i = 0; i < parsec_nb_devices; i++ ) {
        if( NULL == (device = parsec_devices[i]) ) continue;

        parsec_compute_best_unit( required_in[i],     &best_required_in,  &required_in_unit  );
        parsec_compute_best_unit( required_out[i],    &best_required_out, &required_out_unit );
        parsec_compute_best_unit( transferred_in[i],  &best_data_in,      &data_in_unit      );
        parsec_compute_best_unit( transferred_out[i], &best_data_out,     &data_out_unit     );
        parsec_compute_best_unit( transferred_d2d[i], &best_d2d,          &d2d_unit          );

        percent_in  = (0 == required_in[i])? nan(""): (((double)transferred_in[i])  / (double)required_in[i] ) * 100.0;
        percent_d2d = (0 == required_in[i])? nan(""): (((double)transferred_d2d[i])  / (double)required_in[i] ) * 100.0;
        percent_out = (0 == required_out[i])? nan(""): (((double)transferred_out[i])  / (double)required_out[i] ) * 100.0;

        printf("|  Dev %2d |%10"PRIu64" | %6.2f | %8.2f%2s |   %8.2f%2s(%6.2f)  |   %8.2f%2s(%6.2f)  | %8.2f%2s | %8.2f%2s(%6.2f)  |  %10"PRIu64"  |  %10"PRIu64"  | %s\n",
               device->device_index, executed_tasks[i], (executed_tasks[i]/gtotal)*100.00,
               best_required_in,  required_in_unit,  best_data_in,  data_in_unit, percent_in,
               best_d2d, d2d_unit, percent_d2d,
               best_required_out, required_out_unit, best_data_out, data_out_unit, percent_out,
               nb_evictions[i], rejected_tasks[i],
               device->name );
    }

    printf("|---------|-----------|--------|------------|-----------------------|-----------------------|------------|---------------------|--------------|--------------|\n");

    parsec_compute_best_unit( total_required_in,  &best_required_in,  &required_in_unit  );
    parsec_compute_best_unit( total_required_out, &best_required_out, &required_out_unit );
    parsec_compute_best_unit( total_data_in,      &best_data_in,      &data_in_unit      );
    parsec_compute_best_unit( total_data_out,     &best_data_out,     &data_out_unit     );
    parsec_compute_best_unit( total_d2d,          &best_d2d,          &d2d_unit          );

    percent_in  = (0 == total_required_in)? nan(""): (((double)total_data_in)  / (double)total_required_in) * 100.0;
    percent_d2d = (0 == total_required_in)? nan(""): (((double)total_d2d)  / (double)total_required_in) * 100.0;
    percent_out = (0 == total_required_out)? nan(""): (((double)total_data_out)  / (double)total_required_out) * 100.0;

    printf("|All Devs |%10"PRIu64" | %6.2f | %8.2f%2s |   %8.2f%2s(%6.2f)  |   %8.2f%2s(%6.2f)  | %8.2f%2s | %8.2f%2s(%6.2f)  |  %10"PRIu64"  |  %10"PRIu64"  |\n",
           total_tasks, (total_tasks/gtotal)*100.00,
           best_required_in,  required_in_unit,  best_data_in,  data_in_unit, percent_in,
           best_d2d, d2d_unit, percent_d2d,
           best_required_out, required_out_unit, best_data_out, data_out_unit, percent_out,
           total_evicted, total_rejected);
    printf("+------------------------------------------------------------------------------------------------------------------------------------------------------------+\n");

    parsec_devices_free_statistics(&end_stats);
}

void parsec_mca_device_reset_statistics(parsec_context_t *parsec_context) {
    parsec_device_module_t *device;

    (void)parsec_context;
    for(uint32_t i = 0; i < parsec_nb_devices; i++) {
        if( NULL == (device = parsec_devices[i]) ) continue;
        assert( i == device->device_index );
        device->executed_tasks       = 0;
        memset(device->data_in_from_device, 0, sizeof(uint64_t)*device->data_in_array_size);
        device->data_out_to_host     = 0;
        device->required_data_in     = 0;
        device->required_data_out    = 0;
        device->nb_evictions         = 0;
        device->nb_rejected_tasks    = 0;
    }
}

void parsec_mca_device_dump_and_reset_statistics(parsec_context_t* parsec_context)
{
    parsec_devices_print_statistics(parsec_context, NULL);

    uint64_t d2dtmp; float best_d2d; char *d2d_unit;
    uint32_t i;
    parsec_device_module_t *device;
    printf("\n"
           "Full transfer matrix:\n"
           "dst\\src ");
    for(i = 0; i < parsec_nb_devices; i++) {
        if(NULL ==  parsec_devices[i]) continue;
        printf("%10d ", i);
    }
    printf("\n");
    // 0 is stored in the other devices, because they push to 0, 0 doesn't pull data.
    printf(" %3d        -     ", 0);
    for(i = 1; i < parsec_nb_devices; i++) {
        if( NULL == (device = parsec_devices[i]) ) continue;
        assert( i == device->device_index );
        parsec_compute_best_unit(device->data_out_to_host, &best_d2d, &d2d_unit);
        printf(" %8.2f%2s", best_d2d, d2d_unit);
    }
    printf("\n");
    // The other devices pull data, and they have counted locally how much
    for(i = 1; i < parsec_nb_devices; i++) {
        if( NULL == (device = parsec_devices[i]) ) continue;
        assert( i == device->device_index );
        printf(" %3d   ", i);
        for(unsigned int j = 0; j < parsec_nb_devices; j++) {
            if( device->data_in_array_size ) {
                d2dtmp = device->data_in_from_device[j];
            } else {
                d2dtmp = 0;
            }
            parsec_compute_best_unit( d2dtmp, &best_d2d, &d2d_unit);
            if(i!=j) printf(" %8.2f%2s", best_d2d, d2d_unit);
            else printf("     -     ");
        }
        printf("\n");
    }

    /**
     * Reset the statistics for next turn if there is one.
     */
    parsec_mca_device_reset_statistics(parsec_context);
}

int parsec_mca_device_fini(void)
{
    int show_stats_index, show_stats = 0;

    /* If no statistics are required */
    show_stats_index = parsec_mca_param_find("device", NULL, "show_statistics");
    if( 0 <= show_stats_index )
        parsec_mca_param_lookup_int(show_stats_index, &show_stats);
    if( show_stats ) {
        parsec_mca_device_dump_and_reset_statistics(NULL);
    }
    parsec_device_memory_cache_fini();

    parsec_device_module_t *module;
    mca_base_component_t *component;
    for(int i = 0; i < num_modules_activated; i++ ) {
        module = modules_activated[i];
        component = (mca_base_component_t*)module->component;
        component->mca_close_component();
        modules_activated[i] = NULL;
    }
    num_modules_activated = 0;
    free(modules_activated); modules_activated = NULL;
    free(device_components); device_components = NULL;

    if( NULL != parsec_device_recursive ) {  /* Release recursive device */
        parsec_mca_device_remove(parsec_device_recursive);
        free(parsec_device_recursive); parsec_device_recursive = NULL;
    }
    if( NULL != parsec_device_cpus ) {  /* Release the main CPU device */
        parsec_mca_device_remove(parsec_device_cpus);
        free(parsec_device_cpus); parsec_device_cpus = NULL;
    }

    free(parsec_devices); parsec_devices = NULL;

    if( 0 < parsec_device_verbose ) {
        parsec_output_close(parsec_device_output);
        parsec_device_output = parsec_debug_output;
    }

    PARSEC_OBJ_DESTRUCT(&parsec_per_device_infos);
    PARSEC_OBJ_DESTRUCT(&parsec_per_stream_infos);

    return PARSEC_SUCCESS;
}

void*
parsec_device_find_function(const char* function_name,
                            const char* libname,
                            const char* paths[])
{
    char library_name[FILENAME_MAX];
    const char **target;
    void *fn = NULL;

    for( target = paths; (NULL != target) && (NULL != *target); target++ ) {
        struct stat status;
        if( 0 != stat(*target, &status) ) {
            parsec_debug_verbose(80, parsec_device_output,
                                 "Could not stat the %s path (%s)", *target, strerror(errno));
            continue;
        }
        if( S_ISDIR(status.st_mode) ) {
            if( NULL == libname )
                continue;
            snprintf(library_name,  FILENAME_MAX, "%s/%s", *target, libname);
        } else {
            snprintf(library_name,  FILENAME_MAX, "%s", *target);
        }
#if defined(__WINDOWS__)
        wchar_t wlibrary_name[FILENAME_MAX];
        MultiByteToWideChar(CP_ACP, MB_COMPOSITE, library_name, strlen(library_name),
                            wlibrary_name, FILENAME_MAX);
        HMODULE dlh = LoadLibraryW(wlibrary_name);
        if(NULL == dlh) {
            parsec_debug_verbose(80, parsec_device_output,
                                 "Could not find %s dynamic library (%s)", library_name, GetLastError());
            continue;
        }
        fn = GetProcAddress(dlh, function_name);
        FreeLibrary(dlh);
#elif defined(PARSEC_HAVE_DLFCN_H)
        void* dlh = dlopen(library_name, RTLD_NOW | RTLD_NODELETE );
        if(NULL == dlh) {
            parsec_debug_verbose(80, parsec_device_output,
                                 "Could not find %s dynamic library (%s)", library_name, dlerror());
            continue;
        }
        fn = dlsym(dlh, function_name);
        dlclose(dlh);
#else
#error Lacking dynamic loading capabilities.
#endif
        if( NULL != fn ) {
            parsec_debug_verbose(4, parsec_device_output,
                                 "Function %s found in shared library %s",
                                 function_name, library_name);
            break;  /* we got one, stop here */
        }
    }
    /* Couldn't load from named dynamic libs, try linked/static */
    if(NULL == fn) {
        parsec_output_verbose(80, parsec_device_output,
                              "No dynamic function %s found, trying from compile time linked in\n",
                              function_name);
#if defined(__WINDOWS__)
        HMODULE dlh = GetModuleHandleA(NULL);
        if(NULL != dlh) {
            fn = GetProcAddress(dlh, function_name);
            FreeLibrary(dlh);
        }
#elif defined(PARSEC_HAVE_DLFCN_H)
        void* dlh = dlopen(NULL, RTLD_NOW | RTLD_NODELETE);
        if(NULL != dlh) {
            fn = dlsym(dlh, function_name);
            dlclose(dlh);
        }
#else
#error Lacking dynamic loading capabilities.
#endif
            if(NULL != fn) {
                parsec_debug_verbose(4, parsec_device_output,
                                     "Function %s found in the application symbols",
                                     function_name);
            }
    }
    if(NULL == fn) {
        parsec_debug_verbose(10, parsec_device_output,
                             "No function %s found", function_name);
    }
    return fn;
}

int parsec_mca_device_registration_complete(parsec_context_t* context)
{
    int64_t total_gflops_fp16 = 0, total_gflops_fp32 = 0, total_gflops_fp64 = 0, total_gflops_tf32 = 0, c;
    (void)context;

    if(parsec_mca_device_are_freezed)
        return PARSEC_ERR_NOT_SUPPORTED;
    parsec_mca_device_are_freezed = 1;

    for( uint32_t i = 0; i < parsec_nb_devices; i++ ) {
        parsec_device_module_t* device = parsec_devices[i];
        if( NULL == device ) continue;
        if( PARSEC_DEV_RECURSIVE & device->type ) continue;
        if( NULL != device->all_devices_attached )
            device->all_devices_attached(device);
        if( PARSEC_DEV_CPU & device->type ) {
            c = 0;
            for(int p = 0; p < context->nb_vp; p++)
                c += context->virtual_processes[p]->nb_cores;
        }
        else {
            c = 1;
        }
        total_gflops_fp16 += c * device->gflops_fp16;
        total_gflops_tf32 += c * device->gflops_tf32;
        total_gflops_fp32 += c * device->gflops_fp32;
        total_gflops_fp64 += c * device->gflops_fp64;
    }

    /* Compute the weight of each device including the cores */
    parsec_debug_verbose(6, parsec_device_output, "Global Theoretical performance:        double %-8"PRId64" single %-8"PRId64" tensor %-8"PRId64" half %-8"PRId64, total_gflops_fp64, total_gflops_fp32, total_gflops_tf32, total_gflops_fp16);
    for( uint32_t i = 0; i < parsec_nb_devices; i++ ) {
        parsec_device_module_t* device = parsec_devices[i];
        if( NULL == device ) continue;
        if( PARSEC_DEV_RECURSIVE & device->type ) continue;
        device->time_estimate_default = total_gflops_fp64/(double)device->gflops_fp64;
        parsec_debug_verbose(6, parsec_device_output, "  Dev[%d] default-time-estimate %-4"PRId64" <- double %-8"PRId64" single %-8"PRId64" tensor %-8"PRId64" half %-8"PRId64" %s",
                             i, device->time_estimate_default, device->gflops_fp64, device->gflops_fp32, device->gflops_tf32, device->gflops_fp16, device->gflops_guess? "GUESSED": "");
    }

    return PARSEC_SUCCESS;
}

int parsec_mca_device_registration_completed(parsec_context_t* context)
{
    (void)context;
    return parsec_mca_device_are_freezed;
}

#if defined(__APPLE__)
#include <sys/sysctl.h>
#endif

#include "parsec/parsec_hwloc.h"

static int cpu_weights(parsec_device_module_t* device, int nstreams)
{
    float freq = 0.f;
    float fp_ipc = 0.f;
    float dp_ipc = 0.f;
    char cpu_model[256]="Unknown";
    char *simd = NULL;

#if defined(__linux__)
    char *cpu_flags = NULL;
    FILE* procinfo = fopen("/proc/cpuinfo", "r");
    if( NULL == procinfo ) {
        parsec_warning("CPU Features cannot be autodetected on this machine: %s", strerror(errno));
        goto notfound;
    }
    cpu_flags = calloc(4096, sizeof(char));
    char str[4096];
    while( NULL != fgets(str, 4096, procinfo) ) {
#if defined(__x86_64__) || defined(__i386__)
        /* Intel/AMD */
        sscanf(str, "model name : %255[^\n]%*c", cpu_model);
        if( 0 != sscanf(str, "cpu MHz : %f", &freq) )
            freq *= 1e-3;
        if( 0 != sscanf(str, "flags : %4095[^\n]%*c", cpu_flags) )
            break; /* done reading for an x86 type CPU */
#elif defined(__PPC64__)
        /* IBM: Power */
        sscanf(str, "cpu : %255[^\n]%*c", cpu_model);
        if( 0 != sscanf(str, "clock : %fMHz", &freq) ) {
            freq *= 1e-3;
            break; /* done reading for a Power type CPU */
        }
#endif
    }
    fclose(procinfo);
    /* prefer base frequency from model name when available (e.g., Intel)
     * this avoids reading dynamic frequency during power saving or boost modes */
    sscanf(cpu_model, "%*[^@] @ %fGHz", &freq);

#if defined(__x86_64__) || defined(__i386__)
    if( strstr(cpu_flags, " avx512f") ) {
        fp_ipc = 64;
        dp_ipc = 32;
        simd = "avx512f";
    }
    else if( strstr(cpu_flags, " avx2") ) {
        fp_ipc = 32;
        dp_ipc = 16;
        simd = "avx2";
    }
    else if( strstr(cpu_flags, " avx") ) {
        fp_ipc = 16;
        dp_ipc = 8;
        simd = "avx";
    }
    else {
        fp_ipc = 8;
        dp_ipc = 4;
        simd = "sse";
    }
#elif defined(__PPC64__)
    fp_ipc = 16;
    dp_ipc = 8;
    simd = "altivec";
#endif  /* defined(__x86_64__) || defined(__i386__) || defined(__PPC64__) */
    free(cpu_flags);

#elif defined(__APPLE__)
    size_t len = sizeof(cpu_model);
    size_t val = 0;
    int rc = sysctlbyname("machdep.cpu.brand_string", cpu_model, &len, NULL, 0);
    if( rc ) {
        parsec_warning("CPU Name cannot be autodetected on this machine (OSX): %s", strerror(errno));
        goto notfound;
    }
    /* is it an arm64 mac? */
    rc = sysctlbyname("hw.optional.arm64", &val, &len, NULL, 0);
    if( 0 == rc && val ) {
        /* vector length */
        fp_ipc = 16;
        dp_ipc = 8;
        simd = "sve";
        // TODO: figure out a way to obtain cpu freq on arm64 macos
        freq = 0.0;
    }
    else { /* intel mac */
        /* vector length */
        int i;
        char *keys[4] = {
          "hw.optional.avx512f",
          "hw.optional.avx2_0",
          "hw.optional.avx1_0",
          NULL
        };
        for(i = 0; keys[i] != NULL; i++) {
            rc = sysctlbyname(keys[i], &val, &len, NULL, 0);
            if( 0 == rc && val )
                break;
        }
        fp_ipc = 8*(8>>i);
        dp_ipc = 4*(8>>i);
        simd = (NULL == keys[i])? "sse": strstr(keys[i], "avx");
        /* frequency */
        len = sizeof(size_t);
        rc = sysctlbyname("hw.cpufrequency", &val, &len, NULL, 0);
        if( rc ) {
            parsec_warning("CPU Frequency cannot be autodetected on this machine (OSX): %s", strerror(errno));
            goto notfound;
        }
        freq = val * 1e-9f;
    }
#endif

notfound:
    /* compute capacity is per-core, not per-device, so as to account for the
     * prevalent model where we use sequential, single threaded tasks on CPU devices.
     * Advanced users can use the time_estimate property to override if using
     * multi-core parallel tasks. */
    device->gflops_fp32 = fp_ipc * freq;
    device->gflops_fp64 = dp_ipc * freq;
    /* If unset, set to 1 to avoid dividing by 0 when computing the time Estimates
     * and mark that the time_estimates are guesses */
    if(device->gflops_fp32 == 0)
      device->gflops_fp32 = device->gflops_guess = 1;
    if(device->gflops_fp64 == 0)
      device->gflops_fp64 = device->gflops_guess = 1;
    /* CPUs emulate these using normal fp */
    device->gflops_fp16 = device->gflops_tf32 = device->gflops_fp32;

    {
      int show_caps = 0;
      int show_caps_index = parsec_mca_param_find("device", NULL, "show_capabilities");
      if(0 < show_caps_index) {
          parsec_mca_param_lookup_int(show_caps_index, &show_caps);
      }
      /* this may show unknown/0.0 if the cpu capabilities couldn't be determined */
      if( show_caps ) {
          int ncores = parsec_hwloc_nb_real_cores();
          parsec_inform("Dev %-2d %11s : %s\n"
                        "\tFrequency (GHz)    : %.2f\t[Cores: %d | SIMD: %s]\tPaRSEC EU: %d threads\n"
                        "\tPeak Tflop/s %-5s : fp64: %-8.3f fp32: %-8.3f",
                        device->device_index, device->name, cpu_model,
                        freq, ncores, simd, nstreams,
                        device->gflops_guess? "GUESS": "", (nstreams > ncores? ncores: nstreams)*freq*dp_ipc*1e-3, (nstreams > ncores? ncores: nstreams)*freq*fp_ipc*1e-3);
       }
    }

    return PARSEC_SUCCESS;
}

static int
device_taskpool_register_static(parsec_device_module_t* device, parsec_taskpool_t* tp)
{
    int32_t rc = PARSEC_ERR_NOT_FOUND;
    uint32_t i, j;

    /**
     * Detect if a particular chore has a dynamic load dependency and if yes
     * load the corresponding module and find the function.
     */
    assert(tp->devices_index_mask & (1 << device->device_index));

    for( i = 0; i < tp->nb_task_classes; i++ ) {
        const parsec_task_class_t* tc = tp->task_classes_array[i];
        if(NULL == tp->task_classes_array[i])
            continue;
        __parsec_chore_t* chores = (__parsec_chore_t*)tc->incarnations;
        for( j = 0; NULL != chores[j].hook; j++ ) {
            if( !(chores[j].type & device->type) )
                continue;
            if(  NULL != chores[j].dyld_fn ) {
                continue;  /* the function has been set for another device of the same type */
            }
            if ( NULL == chores[j].dyld ) {
                assert( NULL == chores[j].dyld_fn );  /* No dynamic support required for this kernel */
                rc = PARSEC_SUCCESS;
            } else {
                void* devf = parsec_device_find_function(chores[j].dyld, NULL, NULL);
                if( NULL != devf ) {
                    chores[j].dyld_fn = devf;
                    rc = PARSEC_SUCCESS;
                }
            }
        }
    }
    if( PARSEC_SUCCESS != rc ) {
        tp->devices_index_mask &= ~(1 << device->device_index);  /* discard this type */
        parsec_debug_verbose(10, parsec_device_output,
                             "Device %d:%s disabled for taskpool %s (%p)", device->device_index, device->name, tp->taskpool_name, tp);
    }

    return rc;
}

int parsec_mca_device_attach(parsec_context_t* context)
{
    parsec_device_base_component_t *component;
    parsec_device_module_t *module;
    int nb_total_comp_threads = 0, rc;

    for(int p = 0; p < context->nb_vp; p++) {
        nb_total_comp_threads += context->virtual_processes[p]->nb_cores;
    }

#if defined(PARSEC_HAVE_DEV_CPU_SUPPORT)
    /* Add the predefined devices: one device for the CPUs */
    {
        parsec_device_cpus = (parsec_device_module_t*)calloc(1, sizeof(parsec_device_module_t));
        parsec_device_cpus->name = "cpu-cores";
        parsec_device_cpus->type = PARSEC_DEV_CPU;
        parsec_device_cpus->data_in_array_size = 0;
        parsec_device_cpus->data_in_from_device = NULL;
        cpu_weights(parsec_device_cpus, nb_total_comp_threads);
        parsec_device_cpus->taskpool_register = device_taskpool_register_static;
        parsec_mca_device_add(context, parsec_device_cpus);
    }

#if defined(PARSEC_HAVE_DEV_RECURSIVE_SUPPORT)
    /* and one for the recursive kernels */
    {
        parsec_device_recursive = (parsec_device_module_t*)calloc(1, sizeof(parsec_device_module_t));
        parsec_device_recursive->name = "cpu-recursive";
        parsec_device_recursive->type = PARSEC_DEV_RECURSIVE;
        parsec_device_recursive->data_in_array_size = 0;
        parsec_device_recursive->data_in_from_device = NULL;
        parsec_device_recursive->gflops_fp16 = parsec_device_cpus->gflops_fp16;
        parsec_device_recursive->gflops_tf32 = parsec_device_cpus->gflops_tf32;
        parsec_device_recursive->gflops_fp32 = parsec_device_cpus->gflops_fp32;
        parsec_device_recursive->gflops_fp64 = parsec_device_cpus->gflops_fp64;
        parsec_device_recursive->taskpool_register = device_taskpool_register_static;
        parsec_mca_device_add(context, parsec_device_recursive);
    }
#endif  /* defined(PARSEC_HAVE_DEV_RECURSIVE_SUPPORT) */
#endif  /* defined(PARSEC_HAVE_DEV_CPU_SUPPORT) */

    for( int i = 0; NULL != (component = (parsec_device_base_component_t*)device_components[i]); i++ ) {
        for( int j = 0; NULL != (module = component->modules[j]); j++ ) {
            if (NULL == module->attach) {
                parsec_debug_verbose(10, parsec_device_output, "A device module MUST contain an attach function. Disqualifying component module %s/%s",
                                     component->base_version.mca_component_name, module->name);
                continue;
            }
            rc = module->attach(module, context);
            if( 0 > rc ) {
                parsec_debug_verbose(10, parsec_device_output, "Attach failed for device component module %s/%s on context %p.",
                                     component->base_version.mca_component_name, module->name, context);
                continue;
            }
            module->data_in_array_size = 0;
            module->data_in_from_device = NULL;
            parsec_debug_verbose(5, parsec_device_output, "Activated device component module %s/%s on context %p.",
                                 component->base_version.mca_component_name, module->name, context);
        }
    }
    /* Now that all the devices have been correctly attached, we can prepare the memory for
     * the transfer statistics.
     */
    for( int i = 0; i < (int)parsec_nb_devices; i++ ) {
        module = parsec_devices[i];
        module->data_in_array_size = parsec_nb_devices;
        module->data_in_from_device = (uint64_t*)calloc(module->data_in_array_size, sizeof(uint64_t));
    }
    return PARSEC_SUCCESS;
}

int parsec_mca_device_add(parsec_context_t* context, parsec_device_module_t* device)
{
    if( parsec_mca_device_are_freezed ) {
        return PARSEC_ERR_NOT_SUPPORTED;
    }
    if( NULL != device->context ) {
        /* This device already belong to a PaRSEC context */
        return PARSEC_ERR_BAD_PARAM;
    }
    parsec_atomic_lock(&parsec_devices_mutex);  /* CRITICAL SECTION: BEGIN */
    if( (parsec_nb_devices+1) > parsec_nb_max_devices ) {
        if( NULL == parsec_devices ) /* first time */
            parsec_nb_max_devices = 4;
        else
            parsec_nb_max_devices *= 2; /* every other time */
        parsec_devices = realloc(parsec_devices, parsec_nb_max_devices * sizeof(parsec_device_module_t*));
    }
    parsec_devices[parsec_nb_devices] = device;
    device->memory_registration_mask = (parsec_nb_devices < 32) ? UINT32_C(1) << parsec_nb_devices : 0;
    active_devices_mask |= device->memory_registration_mask;
    if( NULL != device->memory_register ) memory_registering_devices |= device->memory_registration_mask;
    device->device_index = parsec_nb_devices;
    parsec_nb_devices++;
    device->context = context;
    parsec_atomic_unlock(&parsec_devices_mutex);  /* CRITICAL SECTION: END */
    PARSEC_OBJ_CONSTRUCT(&device->infos, parsec_info_object_array_t);
    parsec_info_object_array_init(&device->infos, &parsec_per_device_infos, device);
    return device->device_index;
}

parsec_device_module_t* parsec_mca_device_get(uint32_t device_index)
{
    if( device_index >= parsec_nb_devices )
        return NULL;
    return parsec_devices[device_index];
}

int parsec_mca_device_is_gpu(uint32_t devindex) {
    parsec_device_module_t *dev = parsec_mca_device_get(devindex);
    if(NULL == dev) return false;
    return PARSEC_DEV_RECURSIVE < dev->type;
}

int parsec_mca_device_remove(parsec_device_module_t* device)
{
    int rc = PARSEC_SUCCESS;

    PARSEC_OBJ_DESTRUCT(&device->infos);
    parsec_atomic_lock(&parsec_devices_mutex);  /* CRITICAL SECTION: BEGIN */
    if( NULL == device->context ) {
        rc = PARSEC_ERR_BAD_PARAM;
        goto unlock_and_return_rc;
    }
    if(device != parsec_devices[device->device_index]) {
        rc = PARSEC_ERR_NOT_FOUND;
        goto unlock_and_return_rc;
    }
    if( device->device_index < 32 ) {
        active_devices_mask &= ~(UINT32_C(1) << device->device_index);
        memory_registering_devices &= active_devices_mask;
    }
    parsec_devices[device->device_index] = NULL;
    device->context = NULL;
    device->device_index = -1;
    if(NULL != device->data_in_from_device) {
        free(device->data_in_from_device);
        device->data_in_from_device = NULL;
        device->data_in_array_size = 0;
    }
  unlock_and_return_rc:
    parsec_atomic_unlock(&parsec_devices_mutex);  /* CRITICAL SECTION: END */
    return rc;
}


void parsec_mca_device_taskpool_restrict(parsec_taskpool_t *tp,
                                         uint8_t            device_type)
{
    parsec_device_module_t *device;
    uint32_t i;

    for (i = 0; i < parsec_nb_devices; i++) {
        device = parsec_mca_device_get(i);
        if ((NULL == device) || (device->type & device_type))
            continue;
        tp->devices_index_mask &= ~(1 << device->device_index);
    }
    return;
}

/* One bit per device index: the refusal of that device has been reported as a warning. */
static int32_t parsec_device_unregistered_memory_warned = 0;

/* One lock protects the list, device masks and reference counts. */
static parsec_atomic_lock_t memory_cache_lock = PARSEC_ATOMIC_UNLOCKED;
static parsec_device_memory_entry_t *memory_cache = NULL;

/* A partial overlap is not a miss: the driver's page-rounded range must not
 * turn a short registration into a valid one. Called with the lock held. */
static parsec_device_memory_entry_t *memory_cache_overlap(const void *ptr, size_t length)
{
    for( parsec_device_memory_entry_t *entry = memory_cache; NULL != entry; entry = entry->next ) {
        if( ((uintptr_t)ptr < (uintptr_t)entry->ptr + entry->length) &&
            ((uintptr_t)entry->ptr < (uintptr_t)ptr + length) )
            return entry;
    }
    return NULL;
}

static int memory_cache_contains(const parsec_device_memory_entry_t *entry, const void *ptr, size_t length)
{
    return ((uintptr_t)entry->ptr <= (uintptr_t)ptr) &&
           ((uintptr_t)ptr + length <= (uintptr_t)entry->ptr + entry->length);
}

/* A portable pin made by PaRSEC serves the entire driver group. An external
 * pin might not be portable: ask the driver on each requested device. */
static int memory_cache_register(parsec_device_memory_entry_t *entry, parsec_device_module_t *device)
{
    int rc;
    if( entry->owner_mask & device->memory_registration_mask ) return PARSEC_SUCCESS;
    if( NULL != device->memory_is_registered ) {
        rc = device->memory_is_registered(device, entry->ptr, entry->length);
        if( rc < 0 ) return rc;
        if( 1 == rc ) return PARSEC_SUCCESS;
    }
    rc = device->memory_register(device, entry->ptr, entry->length);
    if( PARSEC_SUCCESS == rc ) entry->owner_mask |= UINT32_C(1) << device->device_index;
    return rc;
}

int parsec_device_memory_register_devices(void *ptr, size_t length, uint32_t *devices_mask)
{
    parsec_device_memory_entry_t *entry;
    uint32_t requested = *devices_mask & memory_registering_devices;
    int rc = PARSEC_SUCCESS;

    *devices_mask = 0;
    if( 0 == requested ) return PARSEC_SUCCESS;
    if( (NULL == ptr) || (0 == length) || (length > UINTPTR_MAX - (uintptr_t)ptr) )
        return PARSEC_ERR_BAD_PARAM;

    parsec_atomic_lock(&memory_cache_lock);
    entry = memory_cache_overlap(ptr, length);
    if( NULL == entry ) {
        entry = (parsec_device_memory_entry_t*)calloc(1, sizeof(*entry));
        if( NULL == entry ) {
            rc = PARSEC_ERR_OUT_OF_RESOURCE;
            goto unlock;
        }
        entry->ptr = ptr;
        entry->length = length;
        entry->refcount = 1;
    } else if( (entry->ptr != ptr) || (entry->length != length) ) {
        rc = PARSEC_ERR_EXISTS;
        goto unlock;
    }

    uint32_t previous = entry->devices_mask;
    for( uint32_t i = 0; (i < parsec_nb_devices) && (i < 32); i++ ) {
        uint32_t bit = UINT32_C(1) << i;
        if( !(requested & ~previous & bit) ) continue;
        parsec_device_module_t *device = parsec_devices[i];
        int device_rc = memory_cache_register(entry, device);
        if( PARSEC_SUCCESS == device_rc ) {
            entry->devices_mask |= bit;
        } else {
            parsec_warning("Device %s failed to register memory at %p: %d", device->name, ptr, device_rc);
            if( PARSEC_SUCCESS == rc ) rc = device_rc;
        }
    }
    *devices_mask = entry->devices_mask & requested;
    if( entry->devices_mask != previous ) rc = PARSEC_SUCCESS;
    else if( PARSEC_SUCCESS == rc ) rc = PARSEC_ERR_EXISTS;
    if( 0 == entry->devices_mask ) {
        free(entry);
    } else if( 0 == previous ) {
        entry->next = memory_cache;
        memory_cache = entry;
    }
  unlock:
    parsec_atomic_unlock(&memory_cache_lock);
    return rc;
}

int parsec_device_memory_register(parsec_device_module_t *device, void *ptr, size_t length)
{
    if( (NULL == device->memory_register) || (device->device_index >= 32) ) return PARSEC_ERR_NOT_SUPPORTED;
    uint32_t mask = UINT32_C(1) << device->device_index;
    return parsec_device_memory_register_devices(ptr, length, &mask);
}

/* The original driver owner need not be among the remaining logical users.
 * Only the last user of that driver's pin triggers an unregister. */
static int memory_cache_unregister(parsec_device_memory_entry_t **link, uint32_t devices_mask)
{
    parsec_device_memory_entry_t *entry = *link;
    uint32_t remaining = entry->devices_mask & ~devices_mask;
    int rc = PARSEC_SUCCESS;

    if( remaining == entry->devices_mask ) return PARSEC_ERR_NOT_FOUND;
    if( entry->refcount > 1 ) return PARSEC_ERR_BUSY;
    for( uint32_t i = 0; (i < parsec_nb_devices) && (i < 32); i++ ) {
        uint32_t bit = UINT32_C(1) << i;
        if( !(entry->owner_mask & bit) ) continue;
        parsec_device_module_t *device = parsec_devices[i];
        if( remaining & device->memory_registration_mask ) continue;
        int device_rc = device->memory_unregister(device, entry->ptr, entry->length);
        if( PARSEC_SUCCESS == device_rc ) {
            entry->owner_mask &= ~bit;
        } else {
            remaining |= entry->devices_mask & device->memory_registration_mask;
            if( PARSEC_SUCCESS == rc ) rc = device_rc;
        }
    }
    entry->devices_mask = remaining;
    if( 0 == remaining ) {
        *link = entry->next;
        free(entry);
    }
    return rc;
}

static int memory_cache_remove(void *ptr, size_t length, uint32_t devices_mask)
{
    int rc = PARSEC_ERR_NOT_FOUND;
    parsec_atomic_lock(&memory_cache_lock);
    for( parsec_device_memory_entry_t **link = &memory_cache; NULL != *link; link = &(*link)->next ) {
        if( (*link)->ptr != ptr ) continue;
        if( (0 == length) || ((*link)->length == length) )
            rc = memory_cache_unregister(link, devices_mask);
        break;
    }
    parsec_atomic_unlock(&memory_cache_lock);
    return rc;
}

int parsec_device_memory_unregister(parsec_device_module_t *device, void *ptr, size_t length)
{
    if( (0 == length) || (device->device_index >= 32) ) return PARSEC_ERR_NOT_FOUND;
    return memory_cache_remove(ptr, length, UINT32_C(1) << device->device_index);
}

int parsec_device_memory_unregister_devices(void *ptr, uint32_t devices_mask)
{
    if( !(devices_mask & memory_registering_devices) ) return PARSEC_SUCCESS;
    return memory_cache_remove(ptr, 0, devices_mask);
}

parsec_device_memory_entry_t *
parsec_device_memory_find(parsec_device_module_t *device, const void *ptr, size_t length)
{
    parsec_device_memory_entry_t *entry;
    if( (0 == length) || (length > UINTPTR_MAX - (uintptr_t)ptr) ) return NULL;
    parsec_atomic_lock(&memory_cache_lock);
    entry = memory_cache_overlap(ptr, length);
    if( (NULL != entry) && (!memory_cache_contains(entry, ptr, length) ||
        ((NULL != device) && !PARSEC_DEVICE_MASK_CONTAINS(entry->devices_mask, device->device_index))) )
        entry = NULL;
    parsec_atomic_unlock(&memory_cache_lock);
    return entry;
}

void parsec_device_memory_entry_retain(parsec_device_memory_entry_t *entry, uint32_t *devices_mask)
{
    parsec_atomic_lock(&memory_cache_lock);
    *devices_mask &= entry->devices_mask;
    if( 0 != *devices_mask ) entry->refcount++;
    parsec_atomic_unlock(&memory_cache_lock);
}

int parsec_device_memory_entry_release(parsec_device_memory_entry_t *entry)
{
    int rc = PARSEC_SUCCESS;
    parsec_atomic_lock(&memory_cache_lock);
    if( entry->refcount > 1 ) entry->refcount--;
    else rc = PARSEC_ERR_BAD_PARAM;
    parsec_atomic_unlock(&memory_cache_lock);
    return rc;
}

/* Common validation for is_registered and taskpool startup. On a cache hit
 * the entire device check is one mask intersection, with no driver calls. */
static int memory_cache_check(const void *ptr, size_t length, uint32_t *mask,
                              parsec_device_memory_entry_t **entry)
{
    int rc = PARSEC_SUCCESS;
    if( (NULL == ptr) || (length > UINTPTR_MAX - (uintptr_t)ptr) ) {
        *mask = 0;
        *entry = NULL;
        return PARSEC_ERR_BAD_PARAM;
    }
    *entry = memory_cache_overlap(ptr, length);
    if( NULL != *entry ) {
        *mask &= memory_cache_contains(*entry, ptr, length) ? (*entry)->devices_mask : 0;
        return PARSEC_SUCCESS;
    }
    for( uint32_t i = 0; (i < parsec_nb_devices) && (i < 32); i++ ) {
        uint32_t bit = UINT32_C(1) << i;
        if( !(*mask & bit) ) continue;
        parsec_device_module_t *device = parsec_devices[i];
        int status = (NULL == device->memory_is_registered) ? 0 :
                     device->memory_is_registered(device, ptr, length);
        if( 1 != status ) *mask &= ~bit;
        if( (status < 0) && (PARSEC_SUCCESS == rc) ) rc = status;
    }
    return rc;
}

int parsec_device_memory_is_registered(parsec_device_module_t *device, const void *ptr, size_t length)
{
    parsec_device_memory_entry_t *entry;
    if( NULL == device->memory_is_registered ) return 1;
    if( device->device_index >= 32 ) return PARSEC_ERR_NOT_SUPPORTED;
    uint32_t mask = UINT32_C(1) << device->device_index;
    parsec_atomic_lock(&memory_cache_lock);
    int rc = memory_cache_check(ptr, length, &mask, &entry);
    parsec_atomic_unlock(&memory_cache_lock);
    return (PARSEC_SUCCESS == rc) ? (0 != mask) : rc;
}

/* Different collections (e.g. submatrices) may share one allocation. */
static int taskpool_retain_entry(parsec_taskpool_t *tp, parsec_device_memory_entry_t *entry)
{
    for( uint32_t i = 0; i < tp->nb_memory_entries; i++ )
        if( tp->memory_entries[i] == entry ) return PARSEC_SUCCESS;
    parsec_device_memory_entry_t **entries = (parsec_device_memory_entry_t**)realloc(
        tp->memory_entries, (tp->nb_memory_entries + 1) * sizeof(*entries));
    if( NULL == entries ) return PARSEC_ERR_OUT_OF_RESOURCE;
    tp->memory_entries = entries;
    tp->memory_entries[tp->nb_memory_entries++] = entry;
    entry->refcount++;
    return PARSEC_SUCCESS;
}

void parsec_mca_device_taskpool_retain_dc(parsec_taskpool_t *tp, parsec_data_collection_t *dc,
                                          uint32_t *devices_mask)
{
    uint32_t requested = *devices_mask & memory_registering_devices;
    uint32_t usable = requested;
    parsec_device_memory_entry_t *entry;
    void *ptr;
    size_t length;

    *devices_mask &= active_devices_mask;
    if( (0 == requested) || (PARSEC_SUCCESS != parsec_data_collection_memory_range(dc, &ptr, &length)) ||
        (0 == length) ) return;

    parsec_atomic_lock(&memory_cache_lock);
    int rc = memory_cache_check(ptr, length, &usable, &entry);
    if( (0 != usable) && (NULL != entry) ) {
        rc = taskpool_retain_entry(tp, entry);
        if( PARSEC_SUCCESS != rc ) usable = 0;
    }
    parsec_atomic_unlock(&memory_cache_lock);

    uint32_t rejected = requested & ~usable;
    *devices_mask &= ~rejected;
    if( 0 == rejected ) return;
    if( 0 == usable ) parsec_mca_device_taskpool_release_memory(tp);
    if( PARSEC_SUCCESS != rc )
        parsec_warning("Cannot check or retain the memory of data collection %p: %d", dc, rc);
    const char *dc_name = (NULL != dc->key_base) ? dc->key_base : "";
    const char *dc_sep = (NULL != dc->key_base) ? " " : "";
    const char *tp_name = (NULL != tp->taskpool_name) ? tp->taskpool_name : "";
    for( uint32_t i = 0; (i < parsec_nb_devices) && (i < 32); i++ ) {
        uint32_t bit = UINT32_C(1) << i;
        if( !(rejected & bit) ) continue;
        if( !(parsec_atomic_fetch_or_int32(&parsec_device_unregistered_memory_warned, bit) & bit) ) {
            parsec_warning("The memory of data collection %p%s%s is not registered with device %s, so taskpool %s"
                           " does not use that device. Call parsec_data_collection_register_memory() on the collection"
                           " to use it. Further refusals of this device are reported as debug output only.",
                           dc, dc_sep, dc_name, parsec_devices[i]->name, tp_name);
        } else {
            parsec_debug_verbose(3, parsec_device_output,
                                 "The memory of data collection %p%s%s is not registered with device %s:"
                                 " taskpool %s does not use that device",
                                 dc, dc_sep, dc_name, parsec_devices[i]->name, tp_name);
        }
    }
}

void parsec_mca_device_taskpool_release_memory(parsec_taskpool_t *tp)
{
    for( uint32_t i = 0; i < tp->nb_memory_entries; i++ )
        (void)parsec_device_memory_entry_release(tp->memory_entries[i]);
    free(tp->memory_entries);
    tp->memory_entries = NULL;
    tp->nb_memory_entries = 0;
}

static void parsec_device_memory_cache_fini(void)
{
    parsec_atomic_lock(&memory_cache_lock);
    while( NULL != memory_cache ) {
        if( PARSEC_SUCCESS == memory_cache_unregister(&memory_cache, PARSEC_DEVICES_ALL) ) continue;
        parsec_device_memory_entry_t *entry = memory_cache;
        parsec_warning("Memory at %p is still registered at shutdown", entry->ptr);
        memory_cache = entry->next;
        if( 1 == entry->refcount ) free(entry);
    }
    parsec_device_unregistered_memory_warned = 0;
    parsec_atomic_unlock(&memory_cache_lock);
}

int parsec_advise_data_on_device(parsec_data_t *data, int device, int advice)
{
    parsec_device_module_t *dev = parsec_mca_device_get(device);

    if( NULL == dev )
        return PARSEC_ERR_NOT_FOUND;
    if( NULL == dev->data_advise )
        return PARSEC_SUCCESS;
    return dev->data_advise(dev, data, advice);
}

void parsec_devices_reset_load(parsec_context_t *context)
{
    for(int i = 0; i < (int)parsec_nb_devices; i++) {
        parsec_device_module_t *dev = parsec_mca_device_get(i);
        dev->device_load = 0;
    }
    (void)context;
}

int parsec_devices_release_memory(void)
{
    parsec_device_module_t *dev;
    int rc = PARSEC_SUCCESS;

    for(int i = 1; i < (int)parsec_nb_devices; i++) {
        dev = parsec_mca_device_get(i);
        if((NULL != dev) && (NULL != dev->memory_release)) {
            /* Whether a device can give its memory back depends on that device
             * alone, so keep asking the others, and report at the end that not
             * everybody could.
             */
            if( PARSEC_SUCCESS != dev->memory_release(dev) )
                rc = PARSEC_ERR_DEVICE;
        }
    }
    return rc;
}
