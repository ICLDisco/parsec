/**
 * Copyright (c) 2009-2024 The University of Tennessee and The University
 *                         of Tennessee Research Foundation.  All rights
 *                         reserved.
 * Copyright (c) 2026      NVIDIA Corporation.  All rights reserved.
 */

#include "parsec/parsec_config.h"
#include "parsec/parsec_internal.h"
#include "parsec/parsec_build_info.h"

#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include <assert.h>
#include <pthread.h>
#include <errno.h>
#include <unistd.h>
#include <limits.h>
#include <inttypes.h>
#if defined(PARSEC_HAVE_GEN_H)
#include <libgen.h>
#endif  /* defined(PARSEC_HAVE_GEN_H) */
#if defined(PARSEC_HAVE_GETOPT_H)
#include <getopt.h>
#endif  /* defined(PARSEC_HAVE_GETOPT_H) */
#include "parsec/ayudame.h"

#include "parsec/mca/pins/pins.h"
#include "parsec/mca/sched/sched.h"
#include "parsec/mca/device/device.h"
#if defined(PARSEC_HAVE_DEV_CUDA_SUPPORT) || defined(PARSEC_HAVE_DEV_HIP_SUPPORT) || defined(PARSEC_HAVE_DEV_LEVEL_ZERO_SUPPORT)
#include "parsec/mca/device/device_gpu.h"
#endif
#include "parsec/utils/output.h"
#include "parsec/utils/show_help.h"
#include "parsec/data_internal.h"
#include "parsec/class/list.h"
#include "parsec/scheduling.h"
#include "parsec/class/barrier.h"
#include "parsec/remote_dep.h"
#include "parsec/datarepo.h"
#include "parsec/bindthread.h"
#include "parsec/parsec_prof_grapher.h"
#include "parsec/vpmap.h"
#include "parsec/class/info.h"
#include "parsec/utils/mca_param.h"
#include "parsec/utils/installdirs.h"
#include "parsec/utils/cmd_line.h"
#include "parsec/utils/process_name.h"
#include "parsec/utils/debug.h"
#include "parsec/utils/parsec_environ.h"
#include "parsec/utils/mca_param_cmd_line.h"
#include "parsec/utils/mca_overlay.h"
#include "parsec/interfaces/dtd/insert_function_internal.h"
#include "parsec/interfaces/interface.h"
#include "parsec/sys/tls.h"
#include "parsec/data_distribution.h"
#include "parsec/papi_sde.h"

#include "parsec/mca/mca_repository.h"

#ifdef PARSEC_PROF_TRACE
#include "parsec/profiling.h"
#endif
#if defined(PARSEC_PROF_TRACE)
#include "parsec/profiling_internal.h"
#endif

#include "parsec/parsec_hwloc.h"
#ifdef PARSEC_HAVE_HWLOC
#include "parsec/hbbuffer.h"
#endif

/*
 * Global variables.
 */

parsec_external_fini_t *external_fini_cbs = NULL;
int                     n_external_fini_cbs = 0;

char parsec_hostname_array[128] = "not yet initialized";
const char* parsec_hostname = parsec_hostname_array;

size_t parsec_task_startup_iter = 64;
size_t parsec_task_startup_chunk = 256;

parsec_data_allocate_t parsec_data_allocate = malloc;
parsec_data_free_t     parsec_data_free = free;
void (*parsec_weaksym_exit)(int status) = _Exit;

#if defined(PARSEC_PROF_TRACE)
#if defined(PARSEC_PROF_TRACE_SCHEDULING_EVENTS)
int MEMALLOC_start_key, MEMALLOC_end_key;
int schedule_poll_begin, schedule_poll_end;
int schedule_push_begin, schedule_push_end;
int schedule_sleep_begin, schedule_sleep_end;
int queue_remove_begin, queue_remove_end;
#endif  /* defined(PARSEC_PROF_TRACE_SCHEDULING_EVENTS) */
int device_delegate_begin, device_delegate_end;
int arena_memory_alloc_key, arena_memory_free_key;
int arena_memory_used_key, arena_memory_unused_key;
int task_memory_alloc_key, task_memory_free_key;
#endif  /* PARSEC_PROF_TRACE */

parsec_info_t parsec_per_device_infos;
parsec_info_t parsec_per_stream_infos;

int parsec_report_binding_issues = 128;
int parsec_report_bindings = 0;  /* dont show the bindings by default */
int parsec_runtime_ignore_bindings = 0;  /* ignore the bindings provided by the process manager */
int parsec_runtime_allow_ht = 0;  /* bind to cores by default */
int parsec_runtime_singlify_bindings = 0;

int parsec_want_rusage = 0;
#if defined(PARSEC_HAVE_GETRUSAGE) && !defined(__bgp__)
#include <sys/time.h>
#include <sys/resource.h>

static struct rusage _parsec_rusage;

static void parsec_rusage(bool print)
{
    struct rusage current;
    getrusage(RUSAGE_SELF, &current);
    if( print ) {
        double usr, sys;

        usr = ((current.ru_utime.tv_sec - _parsec_rusage.ru_utime.tv_sec) +
               (current.ru_utime.tv_usec - _parsec_rusage.ru_utime.tv_usec) / 1000000.0);
        sys = ((current.ru_stime.tv_sec - _parsec_rusage.ru_stime.tv_sec) +
               (current.ru_stime.tv_usec - _parsec_rusage.ru_stime.tv_usec) / 1000000.0);

        parsec_inform("==== Resource Usage Data...\n"
                     "-------------------------------------------------------------\n"
                     "User Time   (secs)          : %10.3f\n"
                     "System Time (secs)          : %10.3f\n"
                     "Total Time  (secs)          : %10.3f\n"
                     "Minor Page Faults           : %10ld\n"
                     "Major Page Faults           : %10ld\n"
                     "Swap Count                  : %10ld\n"
                     "Voluntary Context Switches  : %10ld\n"
                     "Involuntary Context Switches: %10ld\n"
                     "Block Input Operations      : %10ld\n"
                     "Block Output Operations     : %10ld\n"
                     "Maximum Resident set size   : %10ld\n"
                     "-------------------------------------------------------------\n",
                     usr, sys, usr + sys,
                     current.ru_minflt  - _parsec_rusage.ru_minflt, current.ru_majflt  - _parsec_rusage.ru_majflt,
                     current.ru_nswap   - _parsec_rusage.ru_nswap,
                     current.ru_nvcsw   - _parsec_rusage.ru_nvcsw, current.ru_nivcsw  - _parsec_rusage.ru_nivcsw,
                     current.ru_inblock - _parsec_rusage.ru_inblock, current.ru_oublock - _parsec_rusage.ru_oublock,
                     current.ru_maxrss);
    }
    _parsec_rusage = current;
}
#define parsec_rusage(b) do { if(parsec_want_rusage > 0) parsec_rusage(b); } while(0)
#else
#define parsec_rusage(b) do {} while(0)
#endif /* defined(PARSEC_HAVE_GETRUSAGE) */

static char *parsec_dot_file = NULL;
static char *parsec_app_name = NULL;

/* Print the statistics of the runtime when the context is finalized */
static int parsec_runtime_show_statistics = 0;
static int parsec_runtime_bind_main_thread = 1;
static int parsec_runtime_bind_threads     = 1;

int parsec_runtime_keep_highest_priority_task = 1;
static int parsec_runtime_nb_tasks_defer_max = PARSEC_NB_TASKS_DEFER_MAX_DEFAULT;

static PARSEC_TLS_DECLARE(parsec_tls_execution_stream);

#if defined(DISTRIBUTED) && defined(PARSEC_HAVE_MPI)
static void parsec_mpi_exit(int status) {
    MPI_Abort(MPI_COMM_WORLD, status);
}
#endif

/* Create the basic object of class parsec_taskpool_t that inherits parsec_list_t
 * class
 */
static void __parsec_taskpool_constructor(parsec_taskpool_t* tp)
{
    tp->taskpool_id = -1;
    tp->taskpool_name = NULL;
    tp->nb_tasks = 0;
    tp->taskpool_type = 0;
    tp->devices_index_mask = 0;  /* no support for any device. Requires initialization */
    tp->bcast_topology = PARSEC_BCAST_TOPOLOGY_DEFAULT;
    tp->flags = 0;
    tp->config = NULL;
    tp->overlay = NULL;
    tp->nb_task_classes = 0;
    tp->priority = 0;
    tp->nb_pending_actions = 0;
    tp->context = NULL;  /* not attached to any context */
    tp->startup_hook = NULL;
    tp->task_classes_array = NULL;
    tp->on_enqueue = NULL;
    tp->on_enqueue_data = NULL;
    tp->on_complete = NULL;
    tp->on_complete_data = NULL;
    tp->on_complete_flags = 0;
    tp->completion_pending = 0;
    tp->deferred_completion_next = NULL;
    tp->on_enter_wait = NULL;
    tp->on_leave_wait = NULL;
    tp->update_nb_runtime_task = NULL;
    tp->dependencies_array = NULL;
    tp->repo_array = NULL;
    tp->memory_entries = NULL;
    tp->nb_memory_entries = 0;
    tp->nb_task_mempools = 0;
    tp->task_mempools = NULL;
    tp->tdm.callback = NULL;
    tp->tdm.monitor = NULL;
    tp->tdm.module = NULL;
}

static void parsec_taskpool_task_mempools_destruct(parsec_taskpool_t *tp);

static void __parsec_taskpool_destructor(parsec_taskpool_t* tp)
{
    if( NULL != tp->context ) {
        parsec_context_remove_taskpool(tp);
    }
    if( NULL != tp->taskpool_name ) {
        free(tp->taskpool_name);
    }
    parsec_mca_device_taskpool_release_memory(tp);
    parsec_mca_overlay_destroy(&tp->overlay);
    (void)parsec_config_free(&tp->config);
    parsec_taskpool_task_mempools_destruct(tp);
}

/* To create object of class parsec_taskpool_t that inherits parsec_list_t
 * class
 */
PARSEC_OBJ_CLASS_INSTANCE(parsec_taskpool_t, parsec_list_item_t,
                          __parsec_taskpool_constructor, __parsec_taskpool_destructor);

static void __parsec_task_constructor(parsec_task_t* task) {
    /* no allocation here, only initializations: the task_t will be constructed
     * multiple times when push-popped from the mempool */
    task->selected_device = NULL;
    task->selected_chore = -1;
    task->load = 0;
    task->status = PARSEC_TASK_STATUS_NONE;
    task->pinned_input_mask = 0;
    task->held_output_mask = 0;
    /* locals and data are left alone: whoever owns the storage sets them */
}

/*
 * Taskpool based task definition (no specialized constructor and destructor) */
PARSEC_OBJ_CLASS_INSTANCE(parsec_task_t, parsec_list_item_t,
                   __parsec_task_constructor, NULL);

static void __parsec_full_task_constructor(parsec_full_task_t* task) {
    PARSEC_TASK_ATTACH_STORAGE(&task->super, &task->storage);
#if defined(PARSEC_DEBUG_NOISIER)
    /* used during task_snprintf for non-fully initialized task_t */
    memset(task->storage.data, 0, sizeof(task->storage.data));
#endif
}

PARSEC_OBJ_CLASS_INSTANCE(parsec_full_task_t, parsec_task_t,
                          __parsec_full_task_constructor, NULL);

/* The tasks of tc come from the task mempools of tp, in the storage of tc,
 * or else from the context mempool, in the storage of a parsec_full_task_t.
 * The thread-mempool used matches the context mempool of es. */
static inline parsec_task_t *
parsec_task_allocate_internal(parsec_execution_stream_t *es,
                              const parsec_taskpool_t *tp,
                              const parsec_task_class_t *tc,
                              int construct)
{
    parsec_vp_t *vp = es->virtual_process;
    parsec_thread_mempool_t *mempool = es->context_mempool;
    parsec_task_t *task;
    int class_storage = (0 != tc->task_size) && (NULL != tp->task_mempools);

    if( class_storage ) {
        assert(vp->vp_id < tp->nb_task_mempools);
        mempool = &tp->task_mempools[vp->vp_id].thread_mempools[es->context_mempool - vp->context_mempool.thread_mempools];
    }
    task = (parsec_task_t*)(construct ? parsec_thread_mempool_allocate(mempool)
                                      : parsec_thread_mempool_pop(mempool));
    if( class_storage ) {
        task->locals = (parsec_assignment_t*)((char*)task + tc->task_locals_offset);
        task->data   = (parsec_data_pair_t*)((char*)task + tc->task_data_offset);
    } else {
        PARSEC_TASK_ATTACH_STORAGE(task, &((parsec_full_task_t*)task)->storage);
    }
    return task;
}

parsec_task_t *
parsec_task_allocate_raw(parsec_execution_stream_t *es,
                         const parsec_taskpool_t *tp,
                         const parsec_task_class_t *tc)
{
    return parsec_task_allocate_internal(es, tp, tc, 0);
}

parsec_task_t *
parsec_task_allocate(parsec_execution_stream_t *es,
                     const parsec_taskpool_t *tp,
                     const parsec_task_class_t *tc)
{
    return parsec_task_allocate_internal(es, tp, tc, 1);
}

/* Called when tp is enqueued in context: one task mempool per virtual
 * process, sized for the largest task class of tp. */
void parsec_taskpool_task_mempools_construct(parsec_taskpool_t *tp, parsec_context_t *context)
{
    uint32_t task_size = 0;

    if( NULL != tp->task_mempools ) return;
    for( uint32_t i = 0; i < tp->nb_task_classes; i++ ) {
        const parsec_task_class_t *tc = tp->task_classes_array[i];
        if( (NULL != tc) && (tc->task_size > task_size) ) task_size = tc->task_size;
    }
    if( 0 == task_size ) return;

    tp->task_mempools = (parsec_mempool_t*)calloc(context->nb_vp, sizeof(parsec_mempool_t));
    for( int vpid = 0; vpid < context->nb_vp; vpid++ ) {
        parsec_mempool_construct(&tp->task_mempools[vpid],
                                 PARSEC_OBJ_CLASS(parsec_task_t), task_size,
                                 offsetof(parsec_task_t, mempool_owner),
                                 context->virtual_processes[vpid]->nb_cores);
    }
    tp->nb_task_mempools = context->nb_vp;
}

static void parsec_taskpool_task_mempools_destruct(parsec_taskpool_t *tp)
{
    if( NULL == tp->task_mempools ) return;
    for( int vpid = 0; vpid < tp->nb_task_mempools; vpid++ ) {
        parsec_mempool_destruct(&tp->task_mempools[vpid]);
    }
    free(tp->task_mempools);
    tp->task_mempools = NULL;
    tp->nb_task_mempools = 0;
}

static void parsec_taskpool_release_resources(void);

typedef struct __parsec_temporary_thread_initialization_t {
    parsec_vp_t *virtual_process;
    int th_id;
    int bindto;
    int bindto_ht;
    parsec_barrier_t*  barrier;       /*< the barrier used to synchronize for the
                                       *  local VP data construction. */
} __parsec_temporary_thread_initialization_t;

static int parsec_parse_binding_parameter(const char* option, parsec_context_t* context,
                                          __parsec_temporary_thread_initialization_t* startup);
static int parsec_parse_comm_binding_parameter(const char *option, parsec_context_t* context);
static int parsec_check_overlapping_binding(parsec_context_t *context);

static void* __parsec_thread_init( __parsec_temporary_thread_initialization_t* startup )
{
    parsec_execution_stream_t* es;
    struct timeval tv_now;
    int pi;

    /* don't use PARSEC_THREAD_IS_MASTER, it is too early and we cannot yet allocate the es struct */
    if( parsec_runtime_bind_threads &&
        ((parsec_runtime_bind_main_thread || 0 != startup->virtual_process->vp_id) || (0 != startup->th_id)) ) {
        /* Bind to the specified CORE */
        parsec_bindthread(startup->bindto, startup->bindto_ht);
        if(parsec_report_bindings) {
            parsec_inform(
                "Bind vp%it%i on core %i [HT %i]",
                startup->virtual_process->vp_id, startup->th_id,
                startup->bindto, startup->bindto_ht);
        }
        else {
            PARSEC_DEBUG_VERBOSE(10, parsec_debug_output,
                "Bind vp%it%i on core %i [HT %i]",
                startup->virtual_process->vp_id, startup->th_id,
                startup->bindto, startup->bindto_ht);
        }
    } else {
        if(parsec_report_bindings) {
            parsec_inform(
                "Binding disabled for thread vp%it%i",
                startup->virtual_process->vp_id, startup->th_id);
        }
        else {
            PARSEC_DEBUG_VERBOSE(10, parsec_debug_output,
                "Binding disabled for thread vp%it%i",
                startup->virtual_process->vp_id, startup->th_id);
        }
    }

    PARSEC_PAPI_SDE_THREAD_INIT();

    es = (parsec_execution_stream_t*)malloc(sizeof(parsec_execution_stream_t));
    if( NULL == es ) {
        return NULL;
    }
    gettimeofday(&tv_now, NULL);

    PARSEC_TLS_SET_SPECIFIC(parsec_tls_execution_stream, es);

    es->th_id            = startup->th_id;
    {   /* the hash tables count the readers per thread */
        int global_th_id = startup->th_id;
        for( int vp = 0; vp < startup->virtual_process->vp_id; vp++ )
            global_th_id += parsec_vpmap_get_vp_threads(vp);
        parsec_hash_tables_set_thread_id(global_th_id);
    }
    es->virtual_process  = startup->virtual_process;
    es->rand_seed        = tv_now.tv_usec + startup->th_id;
    es->scheduler_object = NULL;
    es->next_task        = NULL;
    es->nb_tasks_deferred_tp = NULL;
    es->nb_tasks_deferred    = 0;
    es->nb_tasks_defer_ok    = 0;
    es->runtime_critical     = 0;
    startup->virtual_process->execution_streams[startup->th_id] = es;
    es->core_id          = startup->bindto;
#if defined(PARSEC_HAVE_HWLOC)
    es->socket_id        = parsec_hwloc_socket_id(startup->bindto);
#else
    es->socket_id        = 0;
#endif  /* defined(PARSEC_HAVE_HWLOC) */

    /*
     * A single thread per VP has a little bit more responsibility: allocating
     * the memory pools.
     */
    if( startup->th_id == (startup->virtual_process->nb_cores - 1) ) {
        parsec_vp_t *vp = startup->virtual_process;

        parsec_mempool_construct( &vp->context_mempool,
                                  PARSEC_OBJ_CLASS(parsec_full_task_t), sizeof(parsec_full_task_t),
                                  offsetof(parsec_task_t, mempool_owner),
                                  vp->nb_cores );

        for(pi = 0; pi <= MAX_PARAM_COUNT; pi++) {
            parsec_mempool_construct( &vp->datarepo_mempools[pi],
                                      NULL, sizeof(data_repo_entry_t)+(pi-1)*sizeof(parsec_arena_chunk_t*),
                                      offsetof(data_repo_entry_t, data_repo_mempool_owner),
                                      vp->nb_cores);
        }
        parsec_mempool_construct( &vp->dependencies_mempool,
                                  NULL, sizeof(parsec_hashable_dependency_t),
                                  offsetof(parsec_hashable_dependency_t, mempool_owner),
                                  vp->nb_cores);
    }
    /* Synchronize with the other threads */
    parsec_barrier_wait(startup->barrier);

    if( NULL != parsec_current_scheduler->module.flow_init )
        parsec_current_scheduler->module.flow_init(es, startup->barrier);

    es->context_mempool = &(es->virtual_process->context_mempool.thread_mempools[es->th_id]);
    for(pi = 0; pi <= MAX_PARAM_COUNT; pi++) {
        es->datarepo_mempools[pi] = &(es->virtual_process->datarepo_mempools[pi].thread_mempools[es->th_id]);
    }
    es->dependencies_mempool = &(es->virtual_process->dependencies_mempool.thread_mempools[es->th_id]);

#ifdef PARSEC_PROF_TRACE
    {
        char *binding = parsec_hwloc_get_binding(NULL, HWLOC_CPUBIND_PROCESS);
        es->es_profile = parsec_profiling_stream_init( 2*1024*1024,
                                                       PARSEC_PROFILE_THREAD_STR,
                                                       es->th_id,
                                                       es->virtual_process->vp_id,
                                                       NULL == binding ? "(No Binding Information)" : binding);
        parsec_profiling_set_default_thread( es->es_profile );
        if(NULL != binding) free(binding);
    }
    if( NULL != es->es_profile ) {
        PROFILING_STREAM_SAVE_iINFO(es->es_profile, "boundto", startup->bindto);
        PROFILING_STREAM_SAVE_iINFO(es->es_profile, "th_id", es->th_id);
        PROFILING_STREAM_SAVE_iINFO(es->es_profile, "vp_id", es->virtual_process->vp_id );
    }
#endif /* PARSEC_PROF_TRACE */

    PARSEC_PINS_THREAD_INIT(es);

#if defined(PARSEC_SIM)
    es->largest_simulation_date = 0;
#endif

    /* The main thread of VP 0 will go back to the user level */
    if( PARSEC_THREAD_IS_MASTER(es) ) {
        return NULL;
    }

    void *ret = (void*)(long)__parsec_context_wait(es);
#if defined(PARSEC_PROF_TRACE)
    parsec_profiling_thread_fini();
#endif
    PARSEC_PAPI_SDE_THREAD_FINI();
    return ret;
}

static void parsec_vp_init( parsec_vp_t *vp,
                            int32_t vp_cores,
                            __parsec_temporary_thread_initialization_t *startup)
{
    parsec_barrier_t*  barrier;

    assert(vp_cores > 0);
    vp->nb_cores = vp_cores;

    barrier = (parsec_barrier_t*)malloc(sizeof(parsec_barrier_t));
    parsec_barrier_init(barrier, NULL, vp->nb_cores);

    /* Prepare the temporary storage for each thread startup */
    for( int t = 0; t < vp->nb_cores; t++ ) {
        startup[t].th_id = t;
        startup[t].virtual_process = vp;
        startup[t].bindto = -1;
        startup[t].bindto_ht = -1;
        startup[t].barrier = barrier;
        parsec_vpmap_get_vp_thread_affinity(vp->vp_id, t, &startup[t].bindto_ht);
    }
}

static parsec_context_t* parsec_init_internal( int nb_cores, int* pargc, char** pargv[],
                                               const parsec_config_t* config );

parsec_context_t* parsec_init_nb_cores( int nb_cores, int* pargc, char** pargv[] )
{
    return parsec_init_internal(nb_cores, pargc, pargv, NULL);
}

parsec_context_t* parsec_init_config( int* pargc, char** pargv[], parsec_config_t* config )
{
    /* No number of cores: the configuration, then the MCA parameter, decide */
    return parsec_init_internal(-1, pargc, pargv, config);
}

/* For callers that bind to the symbol: the macro of runtime.h calls the functions above */
parsec_context_t* (parsec_init)( int nb_cores, int* pargc, char** pargv[] )
{
    return parsec_init_internal(nb_cores, pargc, pargv, NULL);
}

static parsec_context_t* parsec_init_internal( int nb_cores, int* pargc, char** pargv[],
                                               const parsec_config_t* config )
{
    int ret, nb_vp, p, t, nb_total_comp_threads;
    char *comm_binding_parameter = NULL;
    char *binding_parameter = NULL;
    __parsec_temporary_thread_initialization_t *startup;
    parsec_context_t* context;
    parsec_cmd_line_t *cmd_line = NULL;
    char **ctx_environ = NULL;
    char **env_variable, *env_name, *env_value;
    char *parsec_enable_profiling = NULL;  /* profiling file prefix when PARSEC_PROF_TRACE is on */
    int parsec_argv_start = 0;
    int slow_option_used = 0;
#if defined(PARSEC_PROF_TRACE)
    int profiling_file_requested = 0;
    int profiling_initialized = 0;
    int profiling_enabled = 0;
#endif

    gethostname(parsec_hostname_array, sizeof(parsec_hostname_array));
    parsec_app_name = parsec_process_name();

    PARSEC_PAPI_SDE_INIT();

    parsec_installdirs_open();
    parsec_mca_param_init();
    parsec_output_init();
    parsec_show_help_init();

    /* Extract what we can from the arguments */
    cmd_line = PARSEC_OBJ_NEW(parsec_cmd_line_t);
    if( NULL == cmd_line ) {
        return NULL;
    }

    int show_help = false;
    parsec_mca_param_reg_int_name("show", "help", "Show the usage text (same as --parsec-help)", false, false, show_help, &show_help);
    parsec_cmd_line_make_opt3(cmd_line, '\0', NULL, "parsec-version", 0,
                             "Show the version text.");
    int show_version = false;
    parsec_mca_param_reg_int_name("show", "version", "Show the version text (same as --parsec-version)", false, false, show_version, &show_version);
    parsec_cmd_line_make_opt3(cmd_line, '\0', NULL, "parsec-help", 0,
                             "Show the usage text.");
    parsec_mca_cmd_line_setup(cmd_line);

    if( (NULL != pargc) && (NULL != pargv) && (NULL != *pargv) && (0 != *pargc) ) {
        int parsec_cmd_argc;
        char **parsec_cmd_argv;

        /* The public parsec_init() API takes a list of PaRSEC options, not a
         * process argv. The command-line parser follows the traditional argv
         * convention and skips argv[0], so build the small argv shape it needs
         * internally. Existing callers that pass main(argc, argv), or a slice
         * starting with "--", remain accepted for compatibility.
         */
        if( 0 == strcmp((*pargv)[0], "--") ||
            '-' != (*pargv)[0][0] ) {
            parsec_argv_start = 1;
        }
        parsec_cmd_argc = *pargc - parsec_argv_start + 1;
        parsec_cmd_argv = (char**)malloc((size_t)(parsec_cmd_argc + 1) * sizeof(char*));
        if( NULL == parsec_cmd_argv ) {
            PARSEC_OBJ_RELEASE(cmd_line);
            return NULL;
        }
        parsec_cmd_argv[0] = parsec_app_name;
        for(int i = parsec_argv_start; i < *pargc; i++) {
            parsec_cmd_argv[i - parsec_argv_start + 1] = (*pargv)[i];
        }
        parsec_cmd_argv[parsec_cmd_argc] = NULL;

        ret = parsec_cmd_line_parse(cmd_line, true, parsec_cmd_argc, parsec_cmd_argv);
        free(parsec_cmd_argv);
        if (PARSEC_SUCCESS != ret) {
            fprintf(stderr, "%s: command line error (%d)\n", parsec_app_name, ret);
        }
    }
    ret = parsec_mca_cmd_line_process_args(cmd_line, &ctx_environ, &environ);
    if( ctx_environ != NULL ) {
        for(env_variable = ctx_environ;
            *env_variable != NULL;
            env_variable++) {
            env_name = *env_variable;
            for(env_value = env_name; *env_value != '\0' && *env_value != '='; env_value++)
                /* nothing */;
            if(*env_value == '=') {
                *env_value = '\0';
                env_value++;
            }
            parsec_setenv(env_name, env_value, true, &environ);
            free(*env_variable);
        }
        free(ctx_environ);
    }

    /* direct command line overrides */
    if( parsec_cmd_line_is_taken(cmd_line, "parsec-help") ) show_help = true;
    if( parsec_cmd_line_is_taken(cmd_line, "parsec-version") ) show_version = true;

#if defined(DISTRIBUTED) && defined(PARSEC_HAVE_MPI)
    int mpi_is_up;
    MPI_Initialized(&mpi_is_up);
    if( mpi_is_up ) {
        /* The application brought MPI up, so we already know who we are. When
         * the backend brings it up instead, parsec_remote_dep_init() below is
         * what reveals our identity. */
        MPI_Comm_rank(MPI_COMM_WORLD, &parsec_debug_rank);
        parsec_weaksym_exit = parsec_mpi_exit;
    }
#endif
    parsec_debug_init();
    mca_components_repository_init();

    parsec_mca_param_reg_int_name("runtime", "warn_slow_binding",
                                  "Warn when the runtime detects binding configurations that may perform poorly. Distributed binding checks are enabled only when the number of PaRSEC nodes is no larger than this value (0 disables these warnings).",
                                  false, false, parsec_report_binding_issues, &parsec_report_binding_issues);
    parsec_mca_param_reg_int_name("runtime", "report_bindings",
                                  "Report the binding of all PaRSEC resources (main thread, worker threads, and communication thread).",
                                  false, false, parsec_report_bindings, &parsec_report_bindings);
    parsec_mca_param_reg_int_name("runtime", "ignore_bindings",
                                  "Ignore bindings inherited from the process manager (batch scheduler or MPI launcher) and use all resources visible on the node.",
                                  false, false, parsec_runtime_ignore_bindings, &parsec_runtime_ignore_bindings);
    int max_number_of_cores = -1;
    const int num_cores_index =
        parsec_mca_param_reg_int_name("runtime", "num_cores",
                                      "Maximum number of processing resources PaRSEC may use (-1 uses all available resources).",
                                      false, false, max_number_of_cores, &max_number_of_cores);
    parsec_mca_param_reg_intptr_name("runtime", "comm_ctx",
                                     "The communication context the runtime uses, instead of the default one: for the MPI"
                                     " communication engine, an MPI_Comm as an integer, which the engine duplicates"
                                     " (-1: the default communicator, a duplicate of MPI_COMM_WORLD).",
                                     false, false, -1, NULL);
    /* What the keys of the configuration give to the MCA parameters, for this context and its
     * taskpools. The components did not register their parameters yet: no warning, it is
     * built again once they did. The configuration of this context overrides the MCA value. */
    parsec_mca_overlay_t *overlay = NULL;
    (void)parsec_mca_overlay_create(config, "the context", 0, &overlay);
    if( num_cores_index >= 0 ) {
        (void)parsec_mca_overlay_lookup_int(overlay, num_cores_index, &max_number_of_cores);
    }
    parsec_mca_param_reg_int_name("runtime", "allow_pu",
                                  "Allow PaRSEC threads to bind to hardware PUs (processing units) instead of physical cores.",
                                  false, false, parsec_runtime_allow_ht, &parsec_runtime_allow_ht);
    parsec_mca_param_reg_int_name("runtime", "singlify_bindings",
                                  "Restrict each thread binding mask to one physical resource: negative values singlify before building the VP map (packed placement), 0 disables singlification, and positive values singlify after parsing the VP map (spread placement).",
                                  false, false, parsec_runtime_singlify_bindings, &parsec_runtime_singlify_bindings);
    if( parsec_cmd_line_is_taken(cmd_line, "ht") ) {
        parsec_fatal("Option ht (hyper-threading)"
            " is now obsolete and has been ignored. Use the MCA "
            "parsec_runtime_allow_pu"
            " instead.\n");
    }

    /* Whether runtime_num_cores was configured, as opposed to left to us. */
    const int configured_max_cores = max_number_of_cores;

#if defined(PARSEC_HAVE_HWLOC)
    parsec_hwloc_init();
    if( max_number_of_cores <= 0 ) {
        max_number_of_cores = parsec_hwloc_nb_real_cores();
    }
#endif  /* defined(HWLOC) */

    /* What the caller asked for takes precedence: runtime_num_cores supplies
     * the default, it does not overrule an explicit request. Clamping the
     * request down to it silently leaves a caller that needs a given number
     * of threads running on fewer, which deadlocks anything that expects two
     * of its tasks to be resident at once. */
    if( nb_cores <= 0 ) {
        nb_cores = max_number_of_cores;
    } else if( (configured_max_cores > 0) && (nb_cores > configured_max_cores) ) {
        parsec_warning("Requested %d threads while the `runtime_num_cores` "
                       "parameter allows %d. The request takes precedence.\n",
                       nb_cores, configured_max_cores);
    }
    if( (nb_cores > parsec_hwloc_nb_real_cores()) && parsec_report_binding_issues ) {
        parsec_warning("/!\\ PERFORMANCE MIGHT BE REDUCED /!\\: "
                       "Requested binding %d threads, which is more than the physical number of cores %d.\n"
                       "\tOversubscribing cores is often slow. You should change the value of the `runtime_num_cores` parameter.\n",
                       nb_cores, parsec_hwloc_nb_real_cores());
    }

    parsec_mca_param_reg_int_name("runtime", "bind_main_thread", "Force the binding of the thread calling parsec_init",
                                 false, false, parsec_runtime_bind_main_thread, &parsec_runtime_bind_main_thread);

    /* Virtual Processes (vpmap) */
    char *vpmap_parameter = NULL;
    parsec_mca_param_reg_string_name("runtime", "vpmap",
        "Select the virtual process map (default: flat map)\n"
        "flat  -- Flat Map: all cores defined with -c are under the same virtual process\n"
        "hwloc -- Hardware Locality based: threads up to -c are created and threads\n"
        "         bound on cores that are under the same socket are also under the same\n"
        "         virtual process\n"
        "rr:n:p:c -- create n virtual processes per real process, each virtual process with p threads\n"
        "            bound in a round-robin fashion on the number of cores c (overloads the -c flag)\n"
        "file:filename -- uses filename to load the virtual process map. Each entry details a virtual\n"
        "                 process mapping using the semantic  [mpi_rank]:nb_thread:binding  with:\n"
        "                 - mpi_rank : the mpi process rank (in MPI_COMM_WORLD; empty if not relevant)\n"
        "                 - nb_thread : the number of threads under the virtual process\n"
        "                               (overloads the -c flag)\n"
        "                 - binding : a set of cores for the thread binding. Accepted values are:\n"
        "                   -- a core list          (exp: 1,3,5-6)\n"
        "                   -- a hexadecimal mask   (exp: 0xff012)\n"
        "                   -- a binding range expression: [start];[end];[step] \n"
        "                      which defines a round-robin one thread per core distribution from start\n"
        "                      (default 0) to end (default physical core number) by step (default 1)",
        false, false, vpmap_parameter, &vpmap_parameter);
    parsec_vpmap_init(vpmap_parameter, nb_cores);
    nb_vp = parsec_vpmap_get_nb_vp();

    /* thread binding */
    parsec_mca_param_reg_int_name("bind", "threads", "Bind main and worker threads", false, false,
                                  parsec_runtime_bind_threads, &parsec_runtime_bind_threads);
    parsec_mca_param_reg_string_name("bind", "comm", "Bind the communication thread to physical core <int>. "
                                                     "Non-negative values are relative to the allowed cpuset. "
                                                     "Negative values force an absolute physical core selection. "
                                                     "Warning: binding relies on HWLOC, be careful when using with cgroups",
                                     false, false, comm_binding_parameter, &comm_binding_parameter);
    parsec_mca_param_reg_string_name("bind", "map", "Provide a map description of the binding.",
                                     false, false, binding_parameter, &binding_parameter);


    /* MCA param for retaining the highest priority task to be executed on the
     * same core as the one that made the task active (aka at least one of the
     * data is expected to be in the cache).
     */
    parsec_mca_param_reg_int_name("runtime", "keep_highest_priority_task", "Allow a compute thread to retain the highest priority task to be executed locally. This change makes the scheduling decision non-deterministic because some tasks will never be handled to the scheduler.", false, false,
                                  parsec_runtime_keep_highest_priority_task, &parsec_runtime_keep_highest_priority_task);

    /* MCA param for the task-count decrements an execution stream holds back
     * before it publishes them (see parsec/scheduling.h). */
    parsec_mca_param_reg_int_name("runtime", "nb_tasks_defer_max",
                                  "Most task-count decrements an execution stream holds back before it publishes them "
                                  "in one atomic operation (0 publishes every decrement at once, as without batching).",
                                  false, false,
                                  parsec_runtime_nb_tasks_defer_max, &parsec_runtime_nb_tasks_defer_max);

    /* end of vpmap init */

    parsec_hash_tables_set_nb_threads(parsec_vpmap_get_nb_total_threads());
    parsec_hash_tables_init();

#if defined(PARSEC_PROF_GRAPHER)
    char *dot_param = NULL;
    parsec_mca_param_reg_string_name("profile", "dot", "Prefix for the DOT file name containing the DAGs executed by parsec (one file per rank)",
                                     false, false, dot_param, &dot_param);
#endif
    nb_vp = parsec_vpmap_get_nb_vp();

    /*
     * Parameters defining the default ARENA behavior. Handle with care they can lead to
     * significant memory consumption or to a significant overhead in memory management
     * (allocation/deallocation). These values are only used by ARENAs constructed with
     * the default constructor (not the extended one).
     */
    parsec_mca_param_reg_sizet_name("arena", "max_used", "The maximum amount of memory each arena can"
                                   " allocate (default unlimited)",
                                   false, false, parsec_arena_max_allocated_memory, &parsec_arena_max_allocated_memory);
    parsec_mca_param_reg_sizet_name("arena", "max_cached", "The maximum amount of memory each arena can"
                                   " cache in a freelist (0=no caching)",
                                   false, false, parsec_arena_max_cached_memory, &parsec_arena_max_cached_memory);
    /* A receive declared AUTO takes its buffer from this arena: fail
     * here, before the context exists, rather than at such a receive. */
    if( PARSEC_SUCCESS != parsec_arena_auto_init() ) {
        parsec_warning("Unable to set up the arena of the buffers sized at runtime (AUTO)");
        parsec_arena_auto_fini();
        parsec_mca_overlay_destroy(&overlay);
        PARSEC_OBJ_RELEASE(cmd_line);
        return NULL;
    }

    /* the extra allocation will pertain to the virtual_processes array */
    context = (parsec_context_t*)malloc(sizeof(parsec_context_t) + (nb_vp-1) * sizeof(parsec_vp_t*));

    context->__parsec_internal_finalization_in_progress = 0;
    context->__parsec_internal_finalization_counter = 0;
    context->active_taskpools    = 0;
    parsec_atomic_lock_init(&context->deferred_completions.lock);
    context->deferred_completions.lifo_head = NULL;
    context->deferred_completions.count = 0;
    context->flags               = 0;
    context->nb_nodes            = 1;
    context->comm_ctx            = -1;
    context->my_rank             = 0;
    context->nb_vp               = nb_vp;
    /* Share the keys; failing is not fatal, the context then reports an empty configuration */
    context->user_config         = NULL;
    context->overlay             = overlay;
    if( NULL != config ) {
        if( PARSEC_SUCCESS != parsec_config_dup(config, &context->user_config) ) {
            parsec_warning("Unable to keep the configuration of the context.\n");
            context->user_config = NULL;
        }
    }
    context->taskpool_list       = PARSEC_OBJ_NEW(parsec_list_t);
    parsec_hash_table_init(&context->dtd_arena_datatypes_hash_table, offsetof(parsec_arena_datatype_t, ht_item),
                           8, parsec_hash_table_generic_key_fn, NULL);
    context->dtd_arena_datatypes_next_id = 0;
    context->config.nb_tasks_defer_max = parsec_runtime_nb_tasks_defer_max < 0 ? 0 : parsec_runtime_nb_tasks_defer_max;
#if defined(PARSEC_SIM)
    context->largest_simulation_date = 0;
#endif /* PARSEC_SIM */

#if defined(PARSEC_HAVE_HWLOC)
    context->cpuset_allowed_mask = hwloc_bitmap_alloc();
    hwloc_bitmap_copy(context->cpuset_allowed_mask, parsec_cpuset_restricted);
    context->comm_th_core        = -1;
#endif  /* defined(PARSEC_HAVE_HWLOC) */

    /* TODO: nb_cores should depend on the vp_id */
    nb_total_comp_threads = 0;
    for(p = 0; p < nb_vp; p++) {
        nb_total_comp_threads += parsec_vpmap_get_vp_threads(p);
    }

    if( nb_cores != nb_total_comp_threads ) {
        if( parsec_report_binding_issues )
            parsec_warning("/!\\ PERFORMANCE MIGHT BE REDUCED /!\\: "
                           "Your vpmap uses %d threads when %d cores where available\n",
                           nb_total_comp_threads, nb_cores);
        nb_cores = nb_total_comp_threads;
    }

    startup = (__parsec_temporary_thread_initialization_t*)
        malloc(nb_total_comp_threads * sizeof(__parsec_temporary_thread_initialization_t));

    t = 0;
    for( p = 0; p < nb_vp; p++ ) {
        parsec_vp_t *vp;
        vp = (parsec_vp_t *)malloc(sizeof(parsec_vp_t) + (parsec_vpmap_get_vp_threads(p)-1) * sizeof(parsec_execution_stream_t*));
        vp->parsec_context = context;
        vp->vp_id = p;
        context->virtual_processes[p] = vp;
        /*
         * Set the threads local variables from startup[t] -> startup[t+nb_cores].
         * Do not create or initialize any memory yet, or it will be automatically
         * bound to the allocation context of this thread.
         */
        parsec_vp_init(vp, parsec_vpmap_get_vp_threads(p), &(startup[t]));
        t += vp->nb_cores;
    }

    parsec_mca_param_reg_sizet_name("task", "startup_iter", "The number of ready tasks to be generated during the startup "
                                   "before allowing the scheduler to distribute them across the entire execution context.",
                                   false, false, parsec_task_startup_iter, &parsec_task_startup_iter);
    parsec_mca_param_reg_sizet_name("task", "startup_chunk", "The total number of tasks to be generated during the startup "
                                   "before delaying the remaining of the startup. The startup process will be "
                                   "continued at a later moment once the number of ready tasks decreases.",
                                   false, false, parsec_task_startup_chunk, &parsec_task_startup_chunk);

    parsec_mca_param_reg_string_name("profile", "filename",
#if defined(PARSEC_PROF_TRACE)
                                    "Path to the profiling file/archive for file-based profiling substrates (<none> to disable, <app> for app name, <*> otherwise). The formats written are selected with profile_format. NVTX and Score-P do not require this.",
                                    false, false,
#else
                                    "Path to the profiling file (unused due to profiling being turned off during building)",
                                    false, true,  /* profiling disabled: read-only */
#endif  /* defined(PARSEC_PROF_TRACE) */
                                    "<none>", &parsec_enable_profiling);
#if defined(PARSEC_PROF_TRACE)
    profiling_file_requested = (0 != strncasecmp(parsec_enable_profiling, "<none>", 6));
    /* Initialized early so that every component can register its dictionary
     * keywords as it starts. The mirror substrates (NVTX, Score-P) are
     * activated by the init when requested. The files are named after this
     * process, so the file substrates can only be started once the
     * communication engine has established our identity, at the end of
     * parsec_init(). Until then streams exist but are not traced into files. */
    if( 0 == parsec_profiling_init( parsec_debug_rank ) ) {
        if( profiling_file_requested || parsec_profiling_is_active() ) {
            profiling_initialized = 1;
        } else {
            /* No substrate requested, nothing would ever be traced */
            (void)parsec_profiling_fini();
        }
    }
    if( profiling_initialized ) {
        int i, l;
        char *cmdline_info = NULL;

        l = strlen(parsec_app_name);  /* use the known application name */
        if( (NULL != pargc) && (NULL != pargv) && (NULL != *pargv) ) {
            for(i = parsec_argv_start; i < *pargc; i++) {
                l += strlen( (*pargv)[i] ) + 1;
            }
        }
        cmdline_info = (char*)malloc(l + 1);
        sprintf(cmdline_info, "%s", parsec_app_name);
        l = strlen(parsec_app_name);
        if( (NULL != pargc) && (NULL != pargv) && (NULL != *pargv) ) {
            for(i = parsec_argv_start; i < *pargc; i++) {
                sprintf(cmdline_info + l, " %s", (*pargv)[i]);
                l += strlen( (*pargv)[i] ) + 1;
            }
        }
        cmdline_info[l] = '\0';
        parsec_profiling_add_information("CMDLINE", cmdline_info);

        /* we should be adding the PaRSEC options to the profile here
         * instead of in common.c/h as we do now. */
        PROFILING_SAVE_iINFO("nb_cores", nb_cores);
        PROFILING_SAVE_iINFO("nb_vps", nb_vp);
        PROFILING_SAVE_sINFO("GIT_BRANCH", PARSEC_GIT_BRANCH);
        PROFILING_SAVE_sINFO("GIT_HASH", PARSEC_GIT_HASH);
        free(cmdline_info);

#  if defined(PARSEC_PROF_TRACE_SCHEDULING_EVENTS)
        parsec_profiling_add_dictionary_keyword( "MEMALLOC", "fill:#FF00FF",
                                                0, NULL,
                                                &MEMALLOC_start_key, &MEMALLOC_end_key);
        parsec_profiling_add_dictionary_keyword( "Sched POLL", "fill:#8A0886",
                                                0, NULL,
                                                &schedule_poll_begin, &schedule_poll_end);
        parsec_profiling_add_dictionary_keyword( "Sched PUSH", "fill:#F781F3",
                                                0, NULL,
                                                &schedule_push_begin, &schedule_push_end);
        parsec_profiling_add_dictionary_keyword( "Sched SLEEP", "fill:#FA58F4",
                                                0, NULL,
                                                &schedule_sleep_begin, &schedule_sleep_end);
        parsec_profiling_add_dictionary_keyword( "Queue REMOVE", "fill:#B9B243",
                                                0, NULL,
                                                &queue_remove_begin, &queue_remove_end);
#  endif /* PARSEC_PROF_TRACE_SCHEDULING_EVENTS */
#if defined(PARSEC_PROF_TRACE_ACTIVE_ARENA_SET)
        parsec_profiling_add_dictionary_keyword( "ARENA_MEMORY", "fill:#B9B243",
                                                sizeof(size_t), "size{int64_t}",
                                                &arena_memory_alloc_key, &arena_memory_free_key);
        parsec_profiling_add_dictionary_keyword( "ARENA_ACTIVE_SET", "fill:#B9B243",
                                                sizeof(size_t), "size{int64_t}",
                                                &arena_memory_used_key, &arena_memory_unused_key);
#endif  /* defined(PARSEC_PROF_TRACE_ACTIVE_ARENA_SET) */
        parsec_profiling_add_dictionary_keyword( "TASK_MEMORY", "fill:#B9B243",
                                                sizeof(size_t), "size{int64_t}",
                                                &task_memory_alloc_key, &task_memory_free_key);
        parsec_profiling_add_dictionary_keyword( "Device delegate", "fill:#EAE7C6",
                                                0, NULL,
                                                &device_delegate_begin, &device_delegate_end);
    }
#endif  /* PARSEC_PROF_TRACE */

    /* Extract the expected thread placement */
    parsec_parse_comm_binding_parameter(comm_binding_parameter, context);
    parsec_parse_binding_parameter(binding_parameter, context, startup);

    /* Introduce communication engine */
    (void)parsec_remote_dep_init(context);
#if !defined(DISTRIBUTED)
    /* No remote dependencies in this build, but the process still needs the
     * engine that serves it on its own: it owns the datatypes and the copies
     * between two layouts. Everything that follows relies on it being there. */
    if( NULL == parsec_comm_engine_init(context) ) {
        parsec_fatal("No communication engine could be selected: this build needs the local one"
                     " (was it excluded with the mca parameter comm?)");
    }
#endif  /* !defined(DISTRIBUTED) */

    /* When the backend brought the distributed environment up, our rank was
     * unknown until now. Everything named after this process must follow. */
    parsec_debug_rank = context->my_rank;

#if defined(PARSEC_PROF_GRAPHER)
    if( NULL != dot_param ) {
        asprintf(&parsec_dot_file, "%s-%d.dot", dot_param, parsec_debug_rank);
    }
#endif  /* defined(PARSEC_PROF_GRAPHER) */

#if defined(PARSEC_PROF_TRACE)
    if( profiling_initialized && profiling_file_requested ) {
        char *profile_filename = NULL;

        parsec_profiling_set_process_id(parsec_debug_rank);
        /* Use either the app name (argv[0]) or the user provided filename */
        if( 0 == strncmp(parsec_enable_profiling, "<app>", 5) ) {
            /* Specialize the profiling filename to avoid collision with other instances */
            ret = asprintf( &profile_filename, "%s_%d", parsec_app_name, (int)getpid() );
            if (ret < 0) {
                profile_filename = strdup(parsec_app_name);
            }
            ret = parsec_profiling_dbp_start( profile_filename, parsec_app_name );
            free(profile_filename);
        } else {
            ret = parsec_profiling_dbp_start( parsec_enable_profiling, parsec_app_name );
        }
        if( ret != 0 ) {
            /* The profiling system stays initialized: without a backend file,
             * tracing into the existing streams is a no-op. */
            parsec_warning("Profiling file substrate deactivated because of error %s.", parsec_profiling_strerror());
        } else {
            profiling_enabled = 1;
        }
    }
#endif  /* PARSEC_PROF_TRACE */
    assert (NULL != parsec_enable_profiling);
    free(parsec_enable_profiling);

#if defined(PARSEC_HAVE_HWLOC)
    if( parsec_report_bindings) {
        char *str;
        HWLOC_ASPRINTF(&str, context->cpuset_allowed_mask);
        parsec_inform("Process binding [rank %d]: cpuset [ALLOWED  ]: %s\n", context->my_rank, str);
        free(str);
        HWLOC_ASPRINTF(&str, context->cpuset_used_mask);
        parsec_inform("Process binding [rank %d]: cpuset [USED     ]: %s\n", context->my_rank, str);
        free(str);
        HWLOC_ASPRINTF(&str, context->cpuset_free_mask);
        parsec_inform("Process binding [rank %d]: cpuset [FREE     ]: %s\n", context->my_rank, str);
        free(str);
    }
#endif  /* defined(PARSEC_HAVE_HWLOC) */

    /* print a warning if multiple ranks share the same PU/cores
     * note we do it only once during init, we don't recheck during
     * parsec_remote_dep_reconfigure() */
    parsec_check_overlapping_binding(context);

    PARSEC_PINS_INIT(context);
#if defined(PARSEC_PROF_TRACE)
    if(profiling_enabled && (0 == parsec_pins_nb_modules_enabled())) {
        if(parsec_debug_rank == 0)
            parsec_warning("*** PaRSEC Profiling warning: creating profile file as requested,\n"
                           "*** but no PINS module is enabled, so the file will probably be empty\n"
                           "*** Activate the MCA PINS Module task_profiler to get the previous behavior\n"
                           "***   ( --mca mca_pins task_profiler )\n");
    }
#endif  /* defined(PARSEC_PROF_TRACE) */

#if defined(PARSEC_PROF_GRAPHER)
    if(parsec_dot_file) {
        parsec_prof_grapher_init(context, parsec_dot_file);
        slow_option_used = 1;
    }
#endif  /* defined(PARSEC_PROF_GRAPHER) */

#if defined(PARSEC_DEBUG_NOISIER) || defined(PARSEC_DEBUG_PARANOID)
    slow_option_used = 1;
#endif
    if( slow_option_used && 0 == parsec_debug_rank ) {
        parsec_warning("/!\\ DEBUG LEVEL WILL PROBABLY REDUCE THE PERFORMANCE OF THIS RUN /!\\.\n");
        parsec_debug_verbose(4, parsec_debug_output, "--- compiled with DEBUG_NOISIER, DEBUG_PARANOID, or DOT generation requested.");
    }

    if(0 == parsec_debug_rank && (parsec_debug_verbose >= 3 || show_version)) {
        char version_info[4096];
        parsec_version_ex(4096, version_info);
        parsec_inform("== PaRSEC Runtime Compilation Configurations ===============================");
        parsec_output(parsec_debug_output, "%s", version_info);
        parsec_inform("============================================================================");
    }

    parsec_mca_device_init(context);
    /* Init data distribution structure */
    parsec_data_dist_init();

    parsec_mca_device_attach(context);
    parsec_mca_device_registration_complete(context);

    /* Init the data infrastructure. Must be done only after the freeze of the devices */
    parsec_data_init(context);

    /* Initialize the barriers */
    parsec_barrier_init( &(context->barrier), NULL, nb_total_comp_threads );

    /* Load the default scheduler. User can change it afterward,
     * but we need to ensure that one is loadable and here.
     */
    if( PARSEC_SUCCESS > parsec_set_scheduler( context ) ) {
        /* TODO: handle memory leak / thread leak here: this is a fatal
         * error for PaRSEC */
        parsec_fatal("Unable to load any scheduler in init function.");
        return NULL;
    }

    PARSEC_TLS_KEY_CREATE(parsec_tls_execution_stream);

    if( nb_total_comp_threads > 1 ) {
        pthread_attr_t thread_attr;

        pthread_attr_init(&thread_attr);
        pthread_attr_setscope(&thread_attr, PTHREAD_SCOPE_SYSTEM);
#ifdef __linux
        pthread_setconcurrency(nb_total_comp_threads);
#endif  /* __linux */

        context->pthreads = (pthread_t*)malloc(nb_total_comp_threads * sizeof(pthread_t));

        /* The first execution unit is for the master thread */
        for( t = 1; t < nb_total_comp_threads; t++ ) {
            pthread_create( &((context)->pthreads[t]),
                            &thread_attr,
                            (void* (*)(void*))__parsec_thread_init,
                            (void*)&(startup[t]));
        }
    } else {
        context->pthreads = NULL;
    }

    __parsec_thread_init( &startup[0] );

    /* Wait until all threads are done binding themselves */
    parsec_barrier_wait( &(context->barrier) );
    context->__parsec_internal_finalization_counter++;

    /* Release the temporary array used for starting up the threads */
    {
        parsec_barrier_t* barrier = startup[0].barrier;
        parsec_barrier_destroy(barrier);
        free(barrier);
        for(t = 0; t < nb_total_comp_threads; t++) {
            if(barrier != startup[t].barrier) {
                barrier = startup[t].barrier;
                parsec_barrier_destroy(barrier);
                free(barrier);
            }
        }
    }
    free(startup);

    parsec_vpmap_display_map();

    parsec_mca_param_reg_int_name("profile", "rusage", "Report 'getrusage' statistics.\n"
            "0: no report, 1: per process report, 2: per thread report (if available).\n",
            false, false, parsec_want_rusage, &parsec_want_rusage);
    parsec_rusage(false);

    parsec_mca_param_reg_int_name("runtime", "show_statistics",
                                  "Show the statistics of the runtime upon exit",
                                  false, false, parsec_runtime_show_statistics, &parsec_runtime_show_statistics);

    PARSEC_AYU_INIT();

    parsec_termdet_init();

    /* The DTD parameters are registered by the first DTD taskpool otherwise, too late for the
     * keys of a configuration to be compared with them below, and for --help to list them. */
    parsec_dtd_register_mca_params();

    if( show_help ) {
        if( 0 == context->my_rank ) {
            char* help_msg = parsec_cmd_line_get_usage_msg(cmd_line);
            parsec_list_t* l = NULL;

            parsec_output(0, "%s\n\nRegistered MCA parameters", help_msg);
            free(help_msg);

            parsec_mca_param_dump(&l, 1);
            parsec_mca_show_mca_params(l, "all", "all", 1);
            parsec_mca_param_dump_release(l);
        }
        parsec_fini(&context);
        return NULL;
    }

    /* Now that everything registered its parameters, build the overlay again, to know what the
     * keys are (the components may have registered a parameter after the first time), and warn
     * about the keys that are no parameter, and the values that do not fit */
    parsec_mca_overlay_destroy(&context->overlay);
    (void)parsec_mca_overlay_create(context->user_config, "the context", 1, &context->overlay);

    if( NULL != cmd_line )
        PARSEC_OBJ_RELEASE(cmd_line);
#if defined(PARSEC_PROF_TRACE)
    parsec_profiling_start();
#endif
    return context;
}

int parsec_version( int* version_major, int* version_minor, int* version_release) {
    *version_major = PARSEC_VERSION_MAJOR;
    *version_minor = PARSEC_VERSION_MINOR;
    *version_release = PARSEC_VERSION_RELEASE;
    return PARSEC_SUCCESS;
}

int parsec_version_ex( size_t len, char* version_string) {
    int ret;
    char comm_runtime[128] = "";
    char *comm_components = mca_components_list_compiled("comm");
    char *sched_components = mca_components_list_compiled("sched");
    char *device_components = mca_components_list_compiled("device");
    char *pins_components = mca_components_list_compiled("pins");

    /* How the distributed environment was brought up is runtime information,
     * so it comes from the engine and not from the component list. */
    if( NULL != parsec_ce.describe ) {
        char description[96];
        if( 0 < parsec_ce.describe(&parsec_ce, sizeof(description), description) ) {
            snprintf(comm_runtime, sizeof(comm_runtime), " (%s)", description);
        }
    }

    ret = snprintf(version_string, len,
        "version\t\t= %d.%d.%d\n"
        "git_hash\t= %s\n"
        "git_tag\t\t= %s\n"
        "git_dirty\t= %s\n"
        "git_date\t= %s\n"
        "configure_date\t= %s\n"
        "debug\t\t= %s\n"
        "profiling\t= %s\n"
#if defined(PARSEC_PROF_TRACE)
        "pins\t\t= %s\n"
#endif
        "comms\t\t= %s%s\n"
        "devices\t\t= %s\n"
        "scheds\t\t= %s\n"
        "hwloc\t\t= %s\n"
        "bits\t\t= %s\n"
        "atomics\t\t= %s\n"
        "c_compiler\t= %s\n"
        "c_flags\t\t= %s\n",
        PARSEC_VERSION_MAJOR,
        PARSEC_VERSION_MINOR,
        PARSEC_VERSION_RELEASE,
        PARSEC_GIT_HASH,
        PARSEC_GIT_BRANCH,
        PARSEC_GIT_DIRTY,
        PARSEC_GIT_DATE,
        PARSEC_CONFIGURE_DATE,
#if defined(PARSEC_DEBUG)
        "yes"
#if defined(PARSEC_DEBUG_PARANOID)
        "+paranoid"
#endif
#if defined(PARSEC_DEBUG_NOISIER)
        "+noisier"
#endif
#if defined(PARSEC_DEBUG_HISTORY)
        "+history"
#endif
#else
        "no"
#endif /*PARSEC_DEBUG*/
        ,
#if defined(PARSEC_PROF_TRACE)
        "yes"
#if defined(PARSEC_PROF_DRY_RUN)
        "+dryrun"
#endif
#if defined(PARSEC_PROF_DRY_BODY)
        "+drybody"
#endif
#if defined(PARSEC_PROF_DRY_DEP)
        "+drydep"
#endif
#if defined(PARSEC_PROF_GRAPHER)
        "+grapher"
#endif
#if defined(PARSEC_SIM)
        "+sim"
#endif
        ,
        pins_components
#else
        "no"
#endif /*PARSEC_PROF_TRACE*/
        ,
        /* An empty component list means no communication capability at all. */
        ('\0' == comm_components[0]) ? "single process only" : comm_components,
        comm_runtime,
        device_components,
        sched_components,
#if defined(PARSEC_HAVE_HWLOC)
        "yes"
#else
        "no"
#endif
        ,
#if 8 == PARSEC_SIZEOF_VOID_P
#if 0 == ULONG_MAX>>63
        "llp64"
#elif 0 == UINT_MAX>>63
        "lp64"
#else
        "ilp64"
#endif
#else
        "ilp32"
#endif
        ,
        /* these tests in the same order as in atomic.h */
#if defined(PARSEC_ATOMIC_USE_C11_ATOMICS)
        "c11"
#elif defined(PARSEC_ATOMIC_USE_XLC_32_BUILTINS)
        "xlc_builtins"
#elif defined(PARSEC_ATOMIC_USE_PPC_BGP)
        "ppc_bgp"
#elif defined(PARSEC_ATOMIC_USE_PPC)
        "ppc"
#elif defined(PARSEC_ATOMIC_USE_GCC_32_BUILTINS)
        "gcc_builtins"
#elif defined(PARSEC_ARCH_X86)
        "asm_x86_32"
#elif defined(PARSEC_ARCH_X86_64)
        "asm_x86_64"
#else
#error "No safe atomics available" /*should never happen due to similar check in atomic.h*/
#endif
#if defined(PARSEC_ATOMIC_HAS_ATOMIC_CAS_INT128)
        "+cas128"
#endif
#if defined(PARSEC_ATOMIC_HAS_ATOMIC_LLSC_PTR)
        "+llsc"
#endif
        ,
        CMAKE_PARSEC_C_COMPILER,
        CMAKE_PARSEC_C_FLAGS
    );
    free(comm_components);
    free(device_components);
    free(sched_components);
    free(pins_components);
    return len > (size_t)ret? PARSEC_SUCCESS: PARSEC_ERR_VALUE_OUT_OF_BOUNDS;
}

void parsec_abort(parsec_context_t* ctx, int status)
{
    /* ATM, MPI_Abort aborts the whole job, in the future it would be nice to
     * abort only the @ctx */
    parsec_weaksym_exit(status);
    (void)ctx;
}

#if defined(PARSEC_PROF_TRACE)
static void parsec_mempool_stats(parsec_context_t *context)
{
    int i, p;
    unsigned int t;
    size_t m_usage;
    char meminfo[128];
    parsec_vp_t *vp;
    parsec_mempool_t *mp;

    m_usage = 0;
    for(p = 0; p < context->nb_vp; p++) {
        vp = context->virtual_processes[p];
        mp = &vp->context_mempool;
        for(t = 0; t < mp->nb_thread_mempools; t++)
            m_usage += mp->thread_mempools[t].nb_elt * mp->elt_size;
    }
    snprintf(meminfo, 128, "MEMPOOL - Contexts - %zu bytes", m_usage);
    parsec_profiling_add_information("MEMORY_USAGE", meminfo);

    m_usage = 0;
    for(p = 0; p < context->nb_vp; p++) {
        vp = context->virtual_processes[p];
        for(i = 0; i <= MAX_PARAM_COUNT; i++) {
            mp = &vp->datarepo_mempools[i];
            for(t = 0; t < mp->nb_thread_mempools; t++)
                m_usage += mp->thread_mempools[t].nb_elt * mp->elt_size;
        }
    }
    snprintf(meminfo, 128, "MEMPOOL - DataRepos - %zu bytes", m_usage);
    parsec_profiling_add_information("MEMORY_USAGE", meminfo);

    m_usage = 0;
    for(p = 0; p < context->nb_vp; p++) {
        vp = context->virtual_processes[p];
        mp = &vp->dependencies_mempool;
        for(t = 0; t < mp->nb_thread_mempools; t++)
            m_usage += mp->thread_mempools[t].nb_elt * mp->elt_size;
    }
    snprintf(meminfo, 128, "MEMPOOL - Dependencies - %zu bytes", m_usage);
    parsec_profiling_add_information("MEMORY_USAGE", meminfo);
}
#endif

static void parsec_vp_fini( parsec_vp_t *vp )
{
    int i;

    parsec_mempool_destruct( &vp->context_mempool );
    parsec_mempool_destruct( &vp->dependencies_mempool );
    for(i = 0; i <= MAX_PARAM_COUNT; i++) {
        parsec_mempool_destruct( &vp->datarepo_mempools[i]);
    }

    for(i = 0; i < vp->nb_cores; i++) {
        free(vp->execution_streams[i]);
        vp->execution_streams[i] = NULL;
    }
}

void parsec_context_at_fini(parsec_external_fini_cb_t cb, void *data)
{
    n_external_fini_cbs++;
    external_fini_cbs = (parsec_external_fini_t *)realloc(
            external_fini_cbs, sizeof(parsec_external_fini_t)*n_external_fini_cbs);
    external_fini_cbs[n_external_fini_cbs-1].cb = cb;
    external_fini_cbs[n_external_fini_cbs-1].data = data;
}

static void parsec_clean_and_warn_dtd_arena_datatypes(void *elt, void *dta)
{
    void **params = (void **)dta;
    parsec_hash_table_t *ht = (parsec_hash_table_t*)params[0];
    parsec_arena_datatype_t *adt = (parsec_arena_datatype_t*)elt;
    int *count = (int*)params[1];
    (*count)++;
    parsec_hash_table_remove(ht, adt->ht_item.key);
}

int parsec_fini( parsec_context_t** pcontext )
{
    parsec_context_t* context = *pcontext;
    int nb_total_comp_threads, p, nb_items;
    void *params[2] = {&context->dtd_arena_datatypes_hash_table, &nb_items};

    /* if dtd environment is set-up, we clean */
    if( __parsec_dtd_is_initialized ) {
        parsec_dtd_fini();
    }
    PARSEC_OBJ_RELEASE(context->taskpool_list);
    context->taskpool_list = NULL;
    nb_items = 0;
    parsec_hash_table_for_all(&context->dtd_arena_datatypes_hash_table, parsec_clean_and_warn_dtd_arena_datatypes,
                              params);
    if(0 != nb_items) {
        parsec_warning("/!\\ Warning: %d DTD arena datatypes are still registered with this parsec context at "
                       "release time\n", nb_items);
    }
    parsec_hash_table_fini(&context->dtd_arena_datatypes_hash_table);

    /**
     * We need to force the main thread to drain all possible pending messages
     * on the communication layer. This is not an issue in a distributed run,
     * but on a single node run with MPI support, taskpools can be created (and
     * thus context_id additions might be pending on the communication layer).
     */
#if defined(DISTRIBUTED)
    if( (1 == parsec_communication_engine_up) &&  /* engine enabled */
        (context->nb_nodes == 1) &&  /* single node: otherwise the messages will
                                      * be drained by the communication thread */
        PARSEC_THREAD_IS_MASTER(context->virtual_processes[0]->execution_streams[0]) ) {
        /* check for remote deps completion */
        parsec_remote_dep_progress(context->virtual_processes[0]->execution_streams[0]);
    }
#endif /* defined(DISTRIBUTED) */

    /* Now wait until every thread is back */
    context->__parsec_internal_finalization_in_progress = 1;
    parsec_barrier_wait( &(context->barrier) );

    /**
     * The registered at_fini callbacks should be called as early as possible in the
     * context finalization, but not before any actions visible to the outside world
     * has been completed (aka. not until the communication engine is up).
     */
    if( NULL != external_fini_cbs ) {
        for(int i = 0; i < n_external_fini_cbs; i++){
            external_fini_cbs[i].cb( external_fini_cbs[i].data ) ;
        }
        free(external_fini_cbs); external_fini_cbs = NULL;
        n_external_fini_cbs = 0;
    }

    parsec_rusage(true);

    if( parsec_runtime_show_statistics ) {
        parsec_remote_dep_print_statistics(context);
    }

    PARSEC_PINS_THREAD_FINI(context->virtual_processes[0]->execution_streams[0]);

    nb_total_comp_threads = 0;
    for(p = 0; p < context->nb_vp; p++) {
        nb_total_comp_threads += context->virtual_processes[p]->nb_cores;
    }

    /* The first execution unit is for the master thread */
    if( nb_total_comp_threads > 1 ) {
        for(p = 1; p < nb_total_comp_threads; p++) {
            pthread_join( context->pthreads[p], NULL );
        }
        free(context->pthreads);
        context->pthreads = NULL;
    }
    /* From now on all the threads have been shut-off, and they are supposed to
     * have cleaned all their private memory. Unleash the global cleaning process.
     */

    PARSEC_PINS_FINI(context);

    PARSEC_AYU_FINI();
#ifdef PARSEC_PROF_TRACE
    (void)parsec_profiling_fini( );  /* we're leaving, ignore errors */
    parsec_mempool_stats(context);
#endif  /* PARSEC_PROF_TRACE */

    /* PAPI SDE needs to process the shutdown before resources exposed to it are freed.
     * This includes scheduling resources, so SDE needs to be finalized before the
     * computation threads leave */
    PARSEC_PAPI_SDE_FINI();

    (void) parsec_termdet_fini();

    (void)parsec_comm_engine_fini(&parsec_ce);

    parsec_remove_scheduler(context);

    parsec_data_fini(context);

    parsec_data_dist_fini();

    parsec_mca_device_fini();
    /* after the devices, which may still hold copies taken from it */
    parsec_arena_auto_fini();

    for(p = 0; p < context->nb_vp; p++) {
        parsec_vp_fini(context->virtual_processes[p]);
        free(context->virtual_processes[p]);
        context->virtual_processes[p] = NULL;
    }

    if(parsec_dot_file) {
#if defined(PARSEC_PROF_GRAPHER)
        parsec_prof_grapher_fini();
#endif  /* defined(PARSEC_PROF_GRAPHER) */
        free(parsec_dot_file);
        parsec_dot_file = NULL;
    }
    /* Destroy all resources allocated for the barrier */
    parsec_barrier_destroy( &(context->barrier) );

#if defined(PARSEC_HAVE_HWLOC_BITMAP)
    /* Release thread binding masks */
    hwloc_bitmap_free(context->cpuset_allowed_mask);
    hwloc_bitmap_free(context->cpuset_used_mask);
    hwloc_bitmap_free(context->cpuset_free_mask);

    parsec_hwloc_fini();
#endif  /* PARSEC_HAVE_HWLOC_BITMAP */

    if (parsec_app_name != NULL ) {
        free(parsec_app_name);
        parsec_app_name = NULL;
    }

    parsec_taskpool_release_resources();

    parsec_show_help_finalize();
    parsec_output_finalize();
    parsec_mca_param_finalize();
    parsec_installdirs_close();

    parsec_mca_overlay_destroy(&context->overlay);
    (void)parsec_config_free(&context->user_config);
    free(context);
    *pcontext = NULL;

    parsec_class_finalize();
    parsec_debug_fini();  /* Always last */
    return PARSEC_SUCCESS;
}

#define rop1          u_expr.range.op1
#define rop2          u_expr.range.op2
#define rcstinc       u_expr.range.increment.cst
#define rexprinc      u_expr.range.increment.expr
#define return_type   u_expr.v_func.type
#define inline_func32 u_expr.v_func.func.inline_func_int32
#define inline_func64 u_expr.v_func.func.inline_func_int64
#define inline_funcfl u_expr.v_func.func.inline_func_float
#define inline_funcdb u_expr.v_func.func.inline_func_double

/*
 * Resolve all IN() dependencies for this particular instance of execution.
 */
static parsec_dependency_t
parsec_check_IN_dependencies_with_mask(const parsec_taskpool_t *tp,
                                       const parsec_task_t* task)
{
    const parsec_task_class_t* tc = task->task_class;
    int i, j, active;
    const parsec_flow_t* flow;
    const parsec_dep_t* dep;
    parsec_dependency_t ret = 0;

    if( !(tc->flags & PARSEC_HAS_IN_IN_DEPENDENCIES) ) {
        return 0;
    }

    for( i = 0; (i < MAX_PARAM_COUNT) && (NULL != tc->in[i]); i++ ) {
        flow = tc->in[i];

        /*
         * Controls and data have different logic:
         * Flows can depend conditionally on multiple input or control.
         * It is assumed that in the data case, one input will always become true.
         *  So, the Input dependency is already solved if one is found with a true cond,
         *      and depend only on the data.
         *
         * On the other hand, if all conditions for the control are false,
         * it is assumed that no control should be expected.
         */
        if( PARSEC_FLOW_ACCESS_NONE == (flow->flow_flags & PARSEC_FLOW_ACCESS_MASK) ) {
            active = (1 << flow->flow_index);
            /* Control case: resolved unless we find at least one input control */
            for( j = 0; (j < MAX_DEP_IN_COUNT) && (NULL != flow->dep_in[j]); j++ ) {
                dep = flow->dep_in[j];
                if( NULL != dep->cond ) {
                    /* Check if the condition apply on the current setting */
                    assert( dep->cond->op == PARSEC_EXPR_OP_INLINE );
                    if( 0 == dep->cond->inline_func32(tp, task->locals) ) {
                        /* Cannot use control gather magic with the USE_DEPS_MASK */
                        assert( NULL == dep->ctl_gather_nb );
                        continue;
                    }
                }
                active = 0;
                break;
            }
        } else {
            if( !(flow->flow_flags & PARSEC_FLOW_HAS_IN_DEPS) ) continue;
            if( NULL == flow->dep_in[0] ) {
                /* As the flow is tagged with PARSEC_FLOW_HAS_IN_DEPS and there is no
                 * dep_in we are in the case where a write only dependency used
                 * an in dependency to specify the arena where the data should
                 * be allocated.
                 */
                active = (1 << flow->flow_index);
            } else {
                /* Data case: resolved only if we found a data already ready */
                for( active = 0, j = 0; (j < MAX_DEP_IN_COUNT) && (NULL != flow->dep_in[j]); j++ ) {
                    dep = flow->dep_in[j];
                    if( NULL != dep->cond ) {
                        /* Check if the condition apply on the current setting */
                        assert( dep->cond->op == PARSEC_EXPR_OP_INLINE );
                        if( 0 == dep->cond->inline_func32(tp, task->locals) )
                            continue;  /* doesn't match */
                        /* the condition triggered let's check if it's for a data */
                    }  /* otherwise we have an input flow without a condition, it MUST be final */
                    if( PARSEC_LOCAL_DATA_TASK_CLASS_ID == dep->task_class_id ) {
                        active = (1 << flow->flow_index);
                    }
                    break;
                }
            }
        }
        ret |= active;
    }
    return ret;
}

static parsec_ontask_iterate_t count_deps_fct(struct parsec_execution_stream_s* es,
                                              const parsec_task_t *newcontext,
                                              const parsec_task_t *oldcontext,
                                              const parsec_dep_t* dep,
                                              parsec_dep_data_description_t *data,
                                              int rank_src, int rank_dst, int vpid_dst,
                                              data_repo_t *successor_repo, parsec_key_t successor_repo_key,
                                              void *param)
{
    int *pactive = (int*)param;
    (void)es;
    (void)newcontext;
    (void)oldcontext;
    (void)dep;
    (void)data;
    (void)rank_src;
    (void)rank_dst;
    (void)vpid_dst;
    (void)successor_repo; (void) successor_repo_key;
    *pactive = *pactive+1;
    return PARSEC_ITERATE_CONTINUE;
}

static parsec_dependency_t
parsec_check_IN_dependencies_with_counter( const parsec_taskpool_t *tp,
                                           const parsec_task_t* task )
{
    const parsec_task_class_t* tc = task->task_class;
    int i, j, active;
    const parsec_flow_t* flow;
    const parsec_dep_t* dep;
    parsec_dependency_t ret = 0;

    if( !(tc->flags & PARSEC_HAS_CTL_GATHER) &&
        !(tc->flags & PARSEC_HAS_IN_IN_DEPENDENCIES) ) {
        /* If the number of goal does not depend on this particular task instance,
         * it is pre-computed by the parsec_ptgpp compiler
         */
        return tc->dependencies_goal;
    }

    for( i = 0; (i < MAX_PARAM_COUNT) && (NULL != tc->in[i]); i++ ) {
        flow = tc->in[i];

        /*
         * Controls and data have different logic:
         * Flows can depend conditionally on multiple input or control.
         * It is assumed that in the data case, one input will always become true.
         *  So, the Input dependency is already solved if one is found with a true cond,
         *      and depend only on the data.
         *
         * On the other hand, if all conditions for the control are false,
         *  it is assumed that no control should be expected.
         */
        active = 0;
        if( PARSEC_FLOW_ACCESS_NONE == (flow->flow_flags & PARSEC_FLOW_ACCESS_MASK) ) {
            /* Control case: just count how many must be resolved */
            for( j = 0; (j < MAX_DEP_IN_COUNT) && (NULL != flow->dep_in[j]); j++ ) {
                dep = flow->dep_in[j];
                if( NULL != dep->cond ) {
                    /* Check if the condition apply on the current setting */
                    if( dep->cond->op == PARSEC_EXPR_OP_INLINE ) {
                        if( dep->cond->inline_func32(tp, task->locals) ) {
                            if( NULL == dep->ctl_gather_nb)
                                active++;
                            else {
                                assert( dep->ctl_gather_nb->op == PARSEC_EXPR_OP_INLINE );
                                active += dep->ctl_gather_nb->inline_func32(tp, task->locals);
                            }
                        }
                    } else {
                        /* Complicated case: fall back to iterate_predecessors with a counter */
                        task->task_class->iterate_predecessors(NULL, task, 1 << flow->flow_index,  count_deps_fct, &active);
                    }
                } else {
                    if( NULL == dep->ctl_gather_nb)
                        active++;
                    else {
                        assert( dep->ctl_gather_nb->op == PARSEC_EXPR_OP_INLINE );
                        active += dep->ctl_gather_nb->inline_func32(tp, task->locals);
                    }
                }
            }
        } else {
            /* Data case: we count how many inputs we must have (the opposite
             * compared with the mask case). We iterate over all the input
             * dependencies of the flow to make sure the flow is expected to
             * hold a valid value.
             */
            for( j = 0; (j < MAX_DEP_IN_COUNT) && (NULL != flow->dep_in[j]); j++ ) {
                dep = flow->dep_in[j];
                if( NULL != dep->cond ) {
                    /* Check if the condition apply on the current setting */
                    assert( dep->cond->op == PARSEC_EXPR_OP_INLINE );
                    if( 0 == dep->cond->inline_func32(tp, task->locals) )
                        continue;  /* doesn't match */
                    /* the condition triggered let's check if it's for a data */
                } else {
                    /* we have an input flow without a condition, it MUST be final */
                }
                if( PARSEC_LOCAL_DATA_TASK_CLASS_ID != dep->task_class_id )  /* if not a data we must wait for the flow activation */
                    active++;
                break;
            }
        }
        ret += active;
    }
    return ret;
}

parsec_dependency_t*
parsec_default_find_deps(const parsec_taskpool_t *tp,
                         parsec_execution_stream_t *es,
                         const parsec_task_t* PARSEC_RESTRICT task)
{
    parsec_dependencies_t *deps;
    int p;

    (void)es;

    deps = tp->dependencies_array[task->task_class->task_class_id];
    assert( NULL != deps );

    for(p = 0; p < task->task_class->nb_parameters - 1; p++) {
        assert( (deps->flags & PARSEC_DEPENDENCIES_FLAG_NEXT) != 0 );
        deps = deps->u.next[task->locals[task->task_class->params[p]->context_index].value - deps->min];
        assert( NULL != deps );
    }

    return &(deps->u.dependencies[task->locals[task->task_class->params[p]->context_index].value - deps->min]);
}

parsec_dependency_t*
parsec_hash_find_deps(const parsec_taskpool_t *tp,
                      parsec_execution_stream_t *es,
                      const parsec_task_t* PARSEC_RESTRICT task)
{
    parsec_hashable_dependency_t *hd;
    parsec_key_handle_t kh;
    parsec_hash_table_t *ht = (parsec_hash_table_t*)tp->dependencies_array[task->task_class->task_class_id];

    if( NULL == es ) {
        /* This is a call for debugging purpose, but we cannot tell anything about this task,
         * and we certainly don't want to have a side effect on the hash table */
        return NULL;
    }
    parsec_key_t key = task->task_class->make_key(tp, task->locals);
    assert(NULL != ht);
    parsec_hash_table_lock_bucket_handle(ht, key, &kh);
    hd = parsec_hash_table_nolock_find_handle(ht, &kh);
    if( NULL == hd ) {
        hd = (parsec_hashable_dependency_t *) parsec_thread_mempool_allocate(es->dependencies_mempool);
        hd->dependency = (parsec_dependency_t)0;
        hd->mempool_owner = es->dependencies_mempool;
        hd->ht_item.key = task->task_class->make_key(tp, task->locals);
        parsec_hash_table_nolock_insert_handle(ht, &kh, &hd->ht_item);
    }
    parsec_hash_table_unlock_bucket_handle(ht, &kh);
    return &hd->dependency;
}

int
parsec_update_deps_with_counter(parsec_taskpool_t *tp,
                                const parsec_task_t* PARSEC_RESTRICT task,
                                parsec_dependency_t *deps,
                                const parsec_task_t* PARSEC_RESTRICT origin,
                                const parsec_flow_t* PARSEC_RESTRICT origin_flow,
                                const parsec_flow_t* PARSEC_RESTRICT dest_flow)
{
    parsec_dependency_t dep_new_value, dep_cur_value;
#if defined(PARSEC_DEBUG_PARANOID) || defined(PARSEC_DEBUG_NOISIER)
    char tmp[MAX_TASK_STRLEN];
    parsec_task_snprintf(tmp, MAX_TASK_STRLEN, task);
#endif

    (void)origin;
    (void)origin_flow;
    (void)dest_flow;

    if( 0 == *deps ) {
        dep_new_value = parsec_check_IN_dependencies_with_counter(tp, task) - 1;
        if( parsec_atomic_cas_int32( deps, 0, dep_new_value ) == 1 )
            dep_cur_value = dep_new_value;
        else
            dep_cur_value = parsec_atomic_fetch_dec_int32( deps ) - 1;
    } else {
        dep_cur_value = parsec_atomic_fetch_dec_int32( deps ) - 1;
    }
    PARSEC_DEBUG_VERBOSE(10, parsec_debug_output, "Activate counter dependency for %s leftover %d (excluding current)",
                         tmp, dep_cur_value);

#if defined(PARSEC_DEBUG_PARANOID)
    {
        char wtmp[MAX_TASK_STRLEN];
        if( dep_cur_value > INT_MAX-128) {
            parsec_fatal("task %s as reached an improbable dependency count of %u",
                  wtmp, dep_cur_value );
        }

        PARSEC_DEBUG_VERBOSE(20, parsec_debug_output, "Task %s has a current dependencies count of %d remaining. %s to go!",
                             tmp, dep_cur_value,
                             (dep_cur_value == 0) ? "Ready" : "Not ready");
    }
#endif /* PARSEC_DEBUG_PARANOID */

    return dep_cur_value == 0;
}

int
parsec_update_deps_with_mask(parsec_taskpool_t *tp,
                             const parsec_task_t* PARSEC_RESTRICT task,
                             parsec_dependency_t *deps,
                             const parsec_task_t* PARSEC_RESTRICT origin,
                             const parsec_flow_t* PARSEC_RESTRICT origin_flow,
                             const parsec_flow_t* PARSEC_RESTRICT dest_flow)
{
    parsec_dependency_t dep_new_value, dep_cur_value;
    const parsec_task_class_t* tc = task->task_class;
#if defined(PARSEC_DEBUG_NOISIER) || defined(PARSEC_DEBUG_PARANOID)
    char tmpo[MAX_TASK_STRLEN], tmpt[MAX_TASK_STRLEN];
    parsec_task_snprintf(tmpo, MAX_TASK_STRLEN, origin);
    parsec_task_snprintf(tmpt, MAX_TASK_STRLEN, task);
#endif

    PARSEC_DEBUG_VERBOSE(10, parsec_debug_output, "Activate mask dep for %s:%s (current 0x%x now 0x%x goal 0x%x) from %s:%s",
                         dest_flow->name, tmpt, *deps, (1 << dest_flow->flow_index), tc->dependencies_goal,
                         origin_flow->name, tmpo);
#if defined(PARSEC_DEBUG_PARANOID)
    if( (*deps) & (1 << dest_flow->flow_index) ) {
        parsec_fatal("Output dependencies 0x%x from %s (flow %s) activate an already existing dependency 0x%x on %s (flow %s)",
                     dest_flow->flow_index, tmpo,
                     origin_flow->name, *deps,
                     tmpt, dest_flow->name );
    }
#else
    (void) origin; (void) origin_flow;
#endif

    assert( 0 == (*deps & (1 << dest_flow->flow_index)) );

    dep_new_value = PARSEC_DEPENDENCIES_IN_DONE | (1 << dest_flow->flow_index);
    /* Mark the dependencies and check if this particular instance can be executed */
    if( !(PARSEC_DEPENDENCIES_IN_DONE & (*deps)) ) {
        dep_new_value |= parsec_check_IN_dependencies_with_mask(tp, task);
#if defined(PARSEC_DEBUG_NOISIER)
        if( dep_new_value != 0 ) {
            PARSEC_DEBUG_VERBOSE(20, parsec_debug_output, "Activate IN dependencies with mask 0x%x", dep_new_value);
        }
#endif
    }

    dep_cur_value = parsec_atomic_fetch_or_int32( deps, dep_new_value ) | dep_new_value;

#if defined(PARSEC_DEBUG_PARANOID)
    if( (dep_cur_value & tc->dependencies_goal) == tc->dependencies_goal ) {
        int success;
        parsec_dependency_t tmp_mask;
        tmp_mask = *deps;
        success = parsec_atomic_cas_int32(deps,
                                          tmp_mask, (tmp_mask | PARSEC_DEPENDENCIES_TASK_DONE));
        if( !success || (tmp_mask & PARSEC_DEPENDENCIES_TASK_DONE) ) {
            parsec_fatal("Task %s scheduled twice (second time by %s)!!!",
                   tmpt, tmpo);
        }
    }
#endif  /* defined(PARSEC_DEBUG_PARANOID) */

    PARSEC_DEBUG_VERBOSE(20, parsec_debug_output, "Task %s has a current dependencies of 0x%x and a goal of 0x%x. %s to go!",
                         tmpt, dep_cur_value, tc->dependencies_goal,
                         ((dep_cur_value & tc->dependencies_goal) == tc->dependencies_goal) ?
                         "Ready" : "Not ready");
    return (dep_cur_value & tc->dependencies_goal) == tc->dependencies_goal;
}

/*
 * Mark the task as having all it's dependencies satisfied. This is not
 * necessarily required for the startup process, but it leaves traces such that
 * all executed tasks will show consistently (no difference between the startup
 * tasks and later tasks).
 * Since data -> task grapher logging is detected during dependency resolving,
 * and startup tasks don't have an input dependency, we also resolve this here.
 */
void parsec_dependencies_mark_task_as_startup(parsec_task_t* PARSEC_RESTRICT task,
                                              parsec_execution_stream_t *es)
{
    const parsec_task_class_t* tc = task->task_class;
    parsec_taskpool_t *tp = task->taskpool;
    parsec_dependency_t *deps = tc->find_deps(tp, es, task);

    if( tc->flags & PARSEC_USE_DEPS_MASK ) {
        *deps = PARSEC_DEPENDENCIES_STARTUP_TASK | tc->dependencies_goal;
    } else {
        *deps = 0;
    }
}

/*
 * Release the OUT dependencies for a single instance of a task. No ranges are
 * supported and the task is supposed to be valid (no input/output tasks) and
 * local.
 */
int
parsec_release_local_OUT_dependencies(parsec_execution_stream_t* es,
                                      const parsec_task_t* PARSEC_RESTRICT origin,
                                      const parsec_flow_t* PARSEC_RESTRICT origin_flow,
                                      const parsec_task_t* PARSEC_RESTRICT task,
                                      const parsec_flow_t* PARSEC_RESTRICT dest_flow,
                                      parsec_dep_data_description_t* data,
                                      parsec_task_t** pready_ring,
                                      data_repo_t* target_repo,
                                      parsec_data_copy_t* target_dc,
                                      data_repo_entry_t* target_repo_entry)
{
    const parsec_task_class_t* tc = task->task_class;
    parsec_dependency_t *deps;
    int completed;
#if defined(PARSEC_DEBUG_NOISIER)
    char tmp1[MAX_TASK_STRLEN], tmp2[MAX_TASK_STRLEN];
    parsec_task_snprintf(tmp1, MAX_TASK_STRLEN, task);
#endif

    PARSEC_DEBUG_VERBOSE(10, parsec_debug_output, "Activate dependencies for %s flags = 0x%04x", tmp1, tc->flags);
    deps = tc->find_deps(origin->taskpool, es, task);

    completed = tc->update_deps(origin->taskpool, task, deps, origin, origin_flow, dest_flow);

#if defined(PARSEC_PROF_GRAPHER)
    parsec_prof_grapher_dep(origin, task, completed, origin_flow, dest_flow);
#endif  /* defined(PARSEC_PROF_GRAPHER) */

    if( completed ) {

        /* This task is ready to be executed as all dependencies are solved.
         * Queue it into the ready_list passed as an argument.
         */
        {
            /* raw storage: PARSEC_COPY_EXECUTION_CONTEXT constructs the task */
            parsec_task_t *new_context = parsec_task_allocate_raw(es, origin->taskpool, tc);

            PARSEC_COPY_EXECUTION_CONTEXT(new_context, task);
            PARSEC_AYU_ADD_TASK(new_context);

            PARSEC_DEBUG_VERBOSE(7, parsec_debug_output,
                   "%s becomes ready from %s on thread %d:%d, with mask 0x%04x",
                   tmp1,
                   parsec_task_snprintf(tmp2, MAX_TASK_STRLEN, origin),
                   es->th_id, es->virtual_process->vp_id,
                   *deps);

            assert( dest_flow->flow_index <= new_context->task_class->nb_flows);
            memset( new_context->data, 0, sizeof(parsec_data_pair_t) * new_context->task_class->nb_flows);
            new_context->repo_entry = NULL;
            /*
             * Save the data_repo and the pointer to the data for later use. This will prevent the
             * engine from atomically locking the hash table for at least one of the flow
             * for each execution context.
             */
            new_context->data[(int)dest_flow->flow_index].source_repo = target_repo;
            new_context->data[(int)dest_flow->flow_index].source_repo_entry = target_repo_entry;
            new_context->data[(int)dest_flow->flow_index].data_in   = target_dc;
            (void)data;
            PARSEC_AYU_ADD_TASK_DEP(new_context, (int)dest_flow->flow_index);

            if(task->task_class->flags & PARSEC_IMMEDIATE_TASK) {
                PARSEC_DEBUG_VERBOSE(20, parsec_debug_output, "  Task %s is immediate and will be executed ASAP", tmp1);
                __parsec_execute(es, new_context);
                __parsec_complete_execution(es, new_context);
#if 0 /* TODO */
                SET_HIGHEST_PRIORITY(new_context, parsec_execution_context_priority_comparator);
                PARSEC_LIST_ITEM_SINGLETON(&(new_context->list_item));
                if( NULL != (*pimmediate_ring) ) {
                    (void)parsec_list_item_ring_push( (parsec_list_item_t*)(*pimmediate_ring), &new_context->list_item );
                }
                *pimmediate_ring = new_context;
#endif
            } else {
                *pready_ring = (parsec_task_t*)
                    parsec_list_item_ring_push_sorted( (parsec_list_item_t*)(*pready_ring),
                                                       &new_context->super,
                                                       parsec_execution_context_priority_comparator );
            }
        }
    } else { /* Service not ready */
        PARSEC_DEBUG_VERBOSE(10, parsec_debug_output, "  => Service %s not yet ready", tmp1);
    }

    return PARSEC_SUCCESS;
}

parsec_ontask_iterate_t
parsec_release_dep_fct(parsec_execution_stream_t *es,
                      const parsec_task_t *newcontext,
                      const parsec_task_t *oldcontext,
                      const parsec_dep_t* dep,
                      parsec_dep_data_description_t* data,
                      int src_rank, int dst_rank, int dst_vpid,
                      data_repo_t *successor_repo, parsec_key_t successor_repo_key,
                      void *param)
{
    parsec_release_dep_fct_arg_t *arg = (parsec_release_dep_fct_arg_t *)param;
    const parsec_flow_t* src_flow = dep->belongs_to;
    const parsec_flow_t* dst_flow = dep->flow;


    data_repo_t        *target_repo = arg->output_repo;
    data_repo_entry_t  *target_repo_entry = arg->output_entry;
    /* A task class with control flows only has no repository entry */
    parsec_data_copy_t *target_dc = (NULL != target_repo_entry) ? target_repo_entry->data[src_flow->flow_index] : NULL;
    data_repo_entry_t  *entry_for_reshapping = NULL;
    /* A control dependency carries no data, so no reshape promise was set up
     * for it (see parsec_set_up_reshape_promise): skip the hash-table lookup. */
    if( PARSEC_FLOW_ACCESS_NONE != (dst_flow->flow_flags & PARSEC_FLOW_ACCESS_MASK) )
        entry_for_reshapping = data_repo_lookup_entry(successor_repo, successor_repo_key);
    /* If the successor repo has been advanced with a reshape promise,
     * that one is selected for release_deps, otherwise the one on the
     * predecessor repo is selected.
     * (On the predecessor repo there may be a fulfilled or unfulfilled future,
     * on the successor repo is always unfulfilled).
     */
    if( (entry_for_reshapping != NULL) && (entry_for_reshapping->data[dst_flow->flow_index] != NULL) ){
        target_repo = successor_repo;
        target_repo_entry = entry_for_reshapping;
        target_dc = entry_for_reshapping->data[dst_flow->flow_index];
    }

    /*
     * Check that we don't forward a NULL data to someone else. This
     * can be done only on the src node, since the dst node can
     * check for datatypes without knowing the data yet.
     * By checking now, we allow for the data to be created any time before we
     * actually try to transfer it.
     */
    if( PARSEC_UNLIKELY((data->data == NULL) &&
                       (es->virtual_process->parsec_context->my_rank == src_rank) &&
                       ((dep->belongs_to->flow_flags & PARSEC_FLOW_ACCESS_MASK) != PARSEC_FLOW_ACCESS_NONE)) ) {
        char tmp1[MAX_TASK_STRLEN], tmp2[MAX_TASK_STRLEN];
        parsec_fatal("A NULL is forwarded\n"
                    "\tfrom: %s flow %s\n"
                    "\tto:   %s flow %s",
                    parsec_task_snprintf(tmp1, MAX_TASK_STRLEN, oldcontext), dep->belongs_to->name,
                    parsec_task_snprintf(tmp2, MAX_TASK_STRLEN, newcontext), dep->flow->name);
    }

#if defined(DISTRIBUTED)
    if( dst_rank != src_rank ) {
        assert( 0 == (arg->action_mask & PARSEC_ACTION_RECV_INIT_REMOTE_DEPS) );

        if( arg->action_mask & PARSEC_ACTION_SEND_INIT_REMOTE_DEPS ){
            struct remote_dep_output_param_s* output;
            uint32_t _array_pos, _array_bit, _array_mask;

#if !defined(PARSEC_DIST_COLLECTIVES)
            assert(src_rank == es->virtual_process->parsec_context->my_rank);
#endif
            remote_dep_rank_to_bit(dst_rank, &_array_pos, &_array_bit, src_rank);
            _array_mask = 1 << _array_bit;
            PARSEC_ALLOCATE_REMOTE_DEPS_IF_NULL(arg->remote_deps, oldcontext, MAX_PARAM_COUNT);
            output = &arg->remote_deps->output[dep->dep_datatype_index];
            assert( (-1 == arg->remote_deps->root) || (arg->remote_deps->root == src_rank) );
            arg->remote_deps->root = src_rank;
            arg->remote_deps->outgoing_mask |= (1 << dep->dep_datatype_index);
            if( !(output->rank_bits[_array_pos] & _array_mask) ) {
                output->rank_bits[_array_pos] |= _array_mask;
                output->deps_mask |= (1 << dep->dep_index);
                if( 0 == output->count_bits ) {
                    output->data = *data;
                    assert(output->data.data_future == NULL);
#ifdef PARSEC_RESHAPE_BEFORE_SEND_TO_REMOTE
                    /* Now everything is a reshaping entry */
                    /* Check if we need to reshape before sending */
                    if(parsec_is_CTL_dep(output->data)) { /* CTL DEP */
                        output->data.data_future = NULL;
                        output->data.repo = NULL;
                        output->data.repo_key = -1;
                    } else {
                        /* Get reshape from whatever repo it has been set up into */
                        output->data.data_future = (parsec_datacopy_future_t*)target_dc;
                        output->data.repo = target_repo;
                        output->data.repo_key = target_repo_entry->ht_item.key;
                        PARSEC_DEBUG_VERBOSE(4, parsec_debug_output,
                                             "th%d RESHAPE_PROMISE SETUP FOR REMOTE DEPS [%p:%p] for INLINE REMOTE %s fut %p",
                                             es->th_id, output->data.data, (output->data.data)->dtt,
                                             (target_repo == successor_repo? "UNFULFILLED" : "FULFILLED"),
                                             output->data.data_future);
                    }
#endif
                } else {
                    assert(output->data.data == data->data);
#ifdef PARSEC_RESHAPE_BEFORE_SEND_TO_REMOTE
                    /* There's a reshape entry that is not being managed. */
                    assert( !((entry_for_reshapping != NULL) && (entry_for_reshapping->data[dst_flow->flow_index] != NULL)) );
#endif
                }
                output->count_bits++;
                if(newcontext->priority > output->priority) {
                    output->priority = newcontext->priority;
                    if(newcontext->priority > arg->remote_deps->max_priority)
                        arg->remote_deps->max_priority = newcontext->priority;
                }
            }  /* otherwise the bit is already flipped, the peer is already part of the propagation. */
            else{
                assert(output->data.data == data->data);
#ifdef PARSEC_RESHAPE_BEFORE_SEND_TO_REMOTE
                /* There's a reshape entry that is not being managed. */
                assert( !((entry_for_reshapping != NULL) && (entry_for_reshapping->data[dst_flow->flow_index] != NULL)) );
#endif
            }

        }
    }
#else
    (void)src_rank;
    (void)data;
#endif

    if( (arg->action_mask & PARSEC_ACTION_RELEASE_LOCAL_DEPS) &&
        (es->virtual_process->parsec_context->my_rank == dst_rank) ) {
        /* Copying data in data-repo if there is data .
         * We are doing this in order for dtd to be able to track control dependencies.
         * Usage count of the repo is dealt with when setting up reshape promises.
         */
        parsec_release_local_OUT_dependencies(es,
                                              oldcontext,
                                              src_flow,
                                              newcontext,
                                              dep->flow,
                                              data,
                                              &arg->ready_lists[dst_vpid],
                                              target_repo, target_dc, target_repo_entry);
    }

    return PARSEC_ITERATE_CONTINUE;
}

/*
 * Convert the execution context to a string.
 */
char*
parsec_task_snprintf( char* str, size_t size,
                      const parsec_task_t* task)
{
    const parsec_task_class_t* tc = task->task_class;
    unsigned int i, ip, index = 0, is_param;

    if(NULL != tc->task_snprintf && parsec_task_snprintf != tc->task_snprintf) {
        return tc->task_snprintf(str, size, task);
    }

    index += snprintf( str + index, size - index, "%s(", tc->name );
    if( index >= size ) return str;
    for( ip = 0; ip < tc->nb_parameters; ip++ ) {
        index += snprintf( str + index, size - index, "%s%d",
                           (ip == 0) ? "" : ", ",
                           task->locals[tc->params[ip]->context_index].value );
        if( index >= size ) return str;
    }
    index += snprintf(str + index, size - index, ")[");
    if( index >= size ) return str;

    for( i = 0; i < tc->nb_locals; i++ ) {
        is_param = 0;
        for( ip = 0; ip < tc->nb_parameters; ip++ ) {
            if(tc->params[ip]->context_index == tc->locals[i]->context_index) {
                is_param = 1;
                break;
            }
        }
        index += snprintf( str + index, size - index,
                           (is_param ? "%s%d" : "[%s%d]"),
                           (i == 0) ? "" : ", ",
                           task->locals[i].value );
        if( index >= size ) return str;
    }
    index += snprintf(str + index, size - index, "]<%d> keys = {", task->priority );
    if( index >= size ) return str;
    for( i = 0; i < tc->nb_flows; i++ ) {
        char *prefix = (i == 0) ? "" : ", ";
        if ((NULL == task->data[i].data_in) || (NULL == task->data[i].data_in->original))
            index += snprintf(str + index, size - index, "%s*", prefix);
        else
            index += snprintf(str + index, size - index, "%s%"PRIx64, prefix, task->data[i].data_in->original->key);
        if( index >= size ) return str;
    }
    index += snprintf(str + index, size - index, "}" );
    if( index >= size ) return str;
    if( NULL != task->taskpool ) {
        index += snprintf(str + index, size - index, " {tp: %u}", task->taskpool->taskpool_id );
        if( index >= size ) return str;
    }
    return str;
}
/*
 * Convert assignments to a string.
 */
char* parsec_snprintf_assignments( char* str, size_t size,
                                  const parsec_task_class_t* tc,
                                  const parsec_assignment_t* locals)
{
    unsigned int ip, index = 0;

    index += snprintf( str + index, size - index, "%s(", tc->name );
    if( index >= size ) return str;
    for( ip = 0; ip < tc->nb_parameters; ip++ ) {
        index += snprintf( str + index, size - index, "%s%d",
                           (ip == 0) ? "" : ", ",
                           locals[tc->params[ip]->context_index].value );
        if( index >= size ) return str;
    }
    index += snprintf(str + index, size - index, ")" );

    return str;
}

size_t parsec_destruct_dependencies(parsec_dependencies_t* d)
{
    int i;
    if( NULL == d ) return 0;
    size_t ret = sizeof(parsec_dependencies_t) + (d->max-d->min) * sizeof(parsec_dependencies_union_t);
    if( (d != NULL) && (d->flags & PARSEC_DEPENDENCIES_FLAG_NEXT) ) {
        for(i = d->min; i <= d->max; i++) {
            if( NULL != d->u.next[i - d->min] ) {
                ret += parsec_destruct_dependencies(d->u.next[i-d->min]);
            }
        }
    }
    free(d);
    return ret;
}

int
parsec_taskpool_set_complete_callback( parsec_taskpool_t* tp,
                                       parsec_event_cb_t complete_cb,
                                       void* complete_cb_data )
{
    return parsec_taskpool_set_complete_callback_ex(tp, complete_cb, complete_cb_data, 0);
}

int
parsec_taskpool_set_complete_callback_ex( parsec_taskpool_t* tp,
                                          parsec_event_cb_t complete_cb,
                                          void* complete_cb_data,
                                          uint32_t flags )
{
    tp->on_complete       = complete_cb;
    tp->on_complete_data  = complete_cb_data;
    tp->on_complete_flags = flags;
    return PARSEC_SUCCESS;
}

int
parsec_taskpool_get_complete_callback( const parsec_taskpool_t* tp,
                                       parsec_event_cb_t* complete_cb,
                                       void** complete_cb_data )
{
    *complete_cb      = tp->on_complete;
    *complete_cb_data = tp->on_complete_data;
    return PARSEC_SUCCESS;
}

int
parsec_taskpool_set_enqueue_callback( parsec_taskpool_t* tp,
                                      parsec_event_cb_t enqueue_cb,
                                      void* enqueue_cb_data )
{
    tp->on_enqueue      = enqueue_cb;
    tp->on_enqueue_data = enqueue_cb_data;
    return PARSEC_SUCCESS;
}

int
parsec_taskpool_get_enqueue_callback( const parsec_taskpool_t* tp,
                                      parsec_event_cb_t* enqueue_cb,
                                      void** enqueue_cb_data )
{
    *enqueue_cb      = tp->on_enqueue;
    *enqueue_cb_data = tp->on_enqueue_data;
    return PARSEC_SUCCESS;
}

int32_t
parsec_taskpool_set_priority( parsec_taskpool_t* tp, int32_t new_priority )
{
    int32_t old_priority = tp->priority;
    tp->priority = new_priority;
    return old_priority;
}

int parsec_context_get_comm_ctx_request( const parsec_context_t* context, intptr_t* comm_ctx )
{
    intptr_t requested = -1;
    int index = parsec_mca_param_find("runtime", NULL, "comm_ctx");

    if( (index < 0) ||
        (PARSEC_SUCCESS != parsec_mca_overlay_lookup_intptr(context->overlay, index, &requested)) ||
        (-1 == requested) ) {
        return PARSEC_ERR_NOT_FOUND;
    }
    *comm_ctx = requested;
    return PARSEC_SUCCESS;
}

const parsec_mca_overlay_t* parsec_taskpool_get_overlay( const parsec_taskpool_t* tp )
{
    if( NULL != tp->overlay ) {
        return tp->overlay;
    }
    return (NULL != tp->context) ? tp->context->overlay : NULL;
}

void parsec_taskpool_resolve_config( parsec_taskpool_t* tp, parsec_context_t* context )
{
    const parsec_mca_overlay_t* overlay;
    int bcast_index, bcast;

    /* The lookups of the taskpool go on in the context for what it does not set itself */
    parsec_mca_overlay_set_parent(tp->overlay, context->overlay);
    overlay = (NULL != tp->overlay) ? tp->overlay : context->overlay;

    /* The topology of the broadcasts: what the owner of the taskpool decided in the field wins,
     * then the keys, then the MCA parameter, which remote_dep.c reads for the default */
    bcast_index = parsec_mca_param_find_full_name("runtime_comm_coll_bcast", NULL);
    if( (PARSEC_BCAST_TOPOLOGY_DEFAULT == tp->bcast_topology) && (bcast_index >= 0) &&
        parsec_mca_overlay_is_set(overlay, bcast_index) &&
        (PARSEC_SUCCESS == parsec_mca_overlay_lookup_int(overlay, bcast_index, &bcast)) ) {
        switch( bcast ) {
        case 0: tp->bcast_topology = PARSEC_BCAST_TOPOLOGY_STAR; break;
        case 1: tp->bcast_topology = PARSEC_BCAST_TOPOLOGY_CHAIN; break;
        case 2: tp->bcast_topology = PARSEC_BCAST_TOPOLOGY_BINOMIAL; break;
        default:
            parsec_warning("The `runtime_comm_coll_bcast` key of the configuration of taskpool %s is not 0, 1 or 2: ignored.\n",
                           (NULL == tp->taskpool_name) ? "(unnamed)" : tp->taskpool_name);
        }
    }
}

int parsec_taskpool_set_config( parsec_taskpool_t* tp, const parsec_config_t* config )
{
    parsec_config_t* copy = NULL;
    parsec_mca_overlay_t* overlay = NULL;
    char owner[128];
    int rc;

    if( (NULL == tp) || (NULL == config) ) {
        return PARSEC_ERR_BAD_PARAM;
    }
    /* What the keys give is looked up when the taskpool is added to its context, and
     * not any more afterwards: it is too late once it was */
    if( tp->flags & PARSEC_TASKPOOL_FLAG_STARTED ) {
        return PARSEC_ERR_NOT_SUPPORTED;
    }
    if( PARSEC_SUCCESS != (rc = parsec_config_dup(config, &copy)) ) {
        return rc;
    }
    /* Every update is checked, the call is known to succeed once the overlay is built */
    snprintf(owner, sizeof(owner), "taskpool %s", (NULL == tp->taskpool_name) ? "(unnamed)" : tp->taskpool_name);
    if( PARSEC_SUCCESS != (rc = parsec_mca_overlay_create(copy, owner, 1, &overlay)) ) {
        (void)parsec_config_free(&copy);
        return rc;
    }
    /* A new configuration replaces the previous one as a whole: a key it does not have gives nothing */
    parsec_mca_overlay_destroy(&tp->overlay);
    tp->overlay = overlay;
    (void)parsec_config_free(&tp->config);
    tp->config = copy;
    return PARSEC_SUCCESS;
}

int parsec_taskpool_get_config( parsec_taskpool_t* tp, parsec_config_t** config )
{
    if( (NULL == tp) || (NULL == config) ) {
        return PARSEC_ERR_BAD_PARAM;
    }
    if( NULL == tp->config ) {
        return parsec_config_create(config);
    }
    return parsec_config_dup(tp->config, config);
}

/* TODO: Change this code to something better */
static parsec_atomic_lock_t taskpool_array_lock = PARSEC_ATOMIC_UNLOCKED;
static parsec_taskpool_t** taskpool_array = NULL;
static uint32_t taskpool_array_size = 1, taskpool_array_pos = 0;
#define NOTASKPOOL ((void*)-1)

static void parsec_taskpool_release_resources(void)
{
    parsec_atomic_lock( &taskpool_array_lock );
    free(taskpool_array);
    taskpool_array = NULL;
    taskpool_array_size = 1;
    taskpool_array_pos = 0;
    parsec_atomic_unlock( &taskpool_array_lock );
}

/* Retrieve the local taskpool attached to a unique taskpool id */
parsec_taskpool_t* parsec_taskpool_lookup( uint32_t taskpool_id )
{
    parsec_taskpool_t *r = NOTASKPOOL;
    parsec_atomic_lock( &taskpool_array_lock );
    if( taskpool_id <= taskpool_array_pos ) {
        r = taskpool_array[taskpool_id];
    }
    parsec_atomic_unlock( &taskpool_array_lock );
    return (NOTASKPOOL == r ? NULL : r);
}

/* Reverse an unique ID for the taskpool but without adding the taskpool to the management array.
 *   Beware that on a distributed environment the connected taskpools must have the same ID.
 */
int parsec_taskpool_reserve_id( parsec_taskpool_t* tp )
{
    uint32_t idx;

    parsec_atomic_lock( &taskpool_array_lock );
    idx = (uint32_t)++taskpool_array_pos;

    if( (NULL == taskpool_array) || (idx >= taskpool_array_size) ) {
        taskpool_array_size <<= 1;
        taskpool_array = (parsec_taskpool_t**)realloc(taskpool_array, taskpool_array_size * sizeof(parsec_taskpool_t*) );
        /* NULLify all the new elements */
        for( uint32_t i = (taskpool_array_size>>1); i < taskpool_array_size;
             taskpool_array[i++] = NOTASKPOOL );
    }
    tp->taskpool_id = idx;
    assert( NOTASKPOOL == taskpool_array[idx] );
    parsec_atomic_unlock( &taskpool_array_lock );
    PARSEC_DEBUG_VERBOSE(5, parsec_debug_output, "Taskpool %s received id %d", tp->taskpool_name, tp->taskpool_id);
    return idx;
}

/* Register a taskpool taskpool with the engine. Once enrolled the taskpool can be target
 * for other components of the runtime, such as communications.
 */
int parsec_taskpool_register( parsec_taskpool_t* tp )
{
    uint32_t idx = tp->taskpool_id;

    parsec_atomic_lock( &taskpool_array_lock );
    if( (NULL == taskpool_array) || (idx >= taskpool_array_size) ) {
        taskpool_array_size <<= 1;
        taskpool_array = (parsec_taskpool_t**)realloc(taskpool_array, taskpool_array_size * sizeof(parsec_taskpool_t*) );
        /* NULLify all the new elements */
        for( uint32_t i = (taskpool_array_size>>1); i < taskpool_array_size;
             taskpool_array[i++] = NOTASKPOOL );
    }
    taskpool_array[idx] = tp;
    parsec_atomic_unlock( &taskpool_array_lock );
    return idx;
}

/* globally synchronize taskpool id's so that next register generates the same
 * id at all ranks on a given communicator. */
void parsec_taskpool_sync_ids_context( intptr_t comm )
{
    uint32_t idx,msz;
    parsec_atomic_lock( &taskpool_array_lock );
    idx = (int)taskpool_array_pos;
    msz = (int)taskpool_array_size;
#if defined(DISTRIBUTED)
    /* Without a communication engine there is nobody to agree with, so the
     * local next id stands. */
    int rc = PARSEC_ERR_NOT_IMPLEMENTED;
    if( NULL != parsec_ce.taskpool_sync_ids ) {
        rc = parsec_ce.taskpool_sync_ids(&parsec_ce, comm, &idx);
    }
    while( (PARSEC_SUCCESS == rc) && (idx >= msz) ) {
        msz <<= 1;
    }
#else
    (void)comm;
#endif  /* defined(DISTRIBUTED) */
    if( msz > taskpool_array_size ) {
        taskpool_array = (parsec_taskpool_t**)realloc(taskpool_array, msz * sizeof(parsec_taskpool_t*) );
        /* NULLify all the new elements */
        for( uint32_t i = taskpool_array_size; i < msz;
             taskpool_array[i++] = NOTASKPOOL );
    }
    taskpool_array_size = msz;
    taskpool_array_pos = idx;
    parsec_atomic_unlock( &taskpool_array_lock );
}

/* globally synchronize taskpool id's so that next register generates the same
 * id at all ranks. */
void parsec_taskpool_sync_ids( void )
{
#if defined(DISTRIBUTED)
    /* The processes of the context, which are not always all of them */
    if( (NULL != parsec_ce.parsec_context) && (-1 != parsec_ce.parsec_context->comm_ctx) ) {
        parsec_taskpool_sync_ids_context( parsec_ce.parsec_context->comm_ctx );
        return;
    }
#endif  /* defined(DISTRIBUTED) */
#if defined(DISTRIBUTED) && defined(PARSEC_HAVE_MPI)
  parsec_taskpool_sync_ids_context( (intptr_t)MPI_COMM_WORLD );
#else
  parsec_taskpool_sync_ids_context( (intptr_t)0 );
#endif
}

/* Unregister the taskpool with the engine. This make the taskpool_id available for
 * future taskpools. Beware that in a distributed environment the connected taskpools
 * must have the same ID.
 *
 * A taskpool that only reserved its id (parsec_taskpool_reserve_id) and was then
 * freed without ever being added to a context was never registered: its slot still
 * reads NOTASKPOOL and its termination detector never left its initial state. There
 * is nothing to take out of the array, and since ids are handed out monotonically
 * the reservation needs no release either.
 */
void parsec_taskpool_unregister( parsec_taskpool_t* tp )
{
    parsec_atomic_lock( &taskpool_array_lock );
    assert( tp->taskpool_id < taskpool_array_size );
    if( NOTASKPOOL == taskpool_array[tp->taskpool_id] ) {
        assert( NULL == tp->context );
        parsec_atomic_unlock( &taskpool_array_lock );
        return;
    }
    assert( taskpool_array[tp->taskpool_id] == tp );
    assert( tp->tdm.module == NULL || PARSEC_TERM_TP_TERMINATED == tp->tdm.module->taskpool_state(tp) );
    taskpool_array[tp->taskpool_id] = NOTASKPOOL;
    parsec_atomic_unlock( &taskpool_array_lock );
}

void parsec_taskpool_free(parsec_taskpool_t *tp)
{
    assert(NULL != tp);
    /* Take the taskpool off its context before letting go of it. The context
     * list holds a borrowed pointer and only the destructor takes it off, so a
     * taskpool freed while a termination detector is still on its way to
     * dropping its own reference stays reachable, and the next wait on the
     * context finds it and makes it ready again. The application is done with
     * it, which is what the list has to reflect.
     */
    (void)parsec_context_remove_taskpool(tp);
    PARSEC_OBJ_RELEASE(tp);
}

uint8_t parsec_task_class_device_types(const parsec_task_class_t *tc)
{
    uint8_t types = PARSEC_DEV_NONE;

    for( int i = 0; PARSEC_DEV_NONE != (tc->incarnations[i].type & PARSEC_DEV_ANY_TYPE); i++ ) {
        types |= (tc->incarnations[i].type & PARSEC_DEV_ANY_TYPE);
    }
    return types;
}

int parsec_task_class_drop_chores(const parsec_task_class_t *tc, uint8_t drop_types)
{
    __parsec_chore_t *chores = (__parsec_chore_t*)tc->incarnations;
    int src, dst = 0, dropped = 0;

    /* Compact in place. dst trails src, so no entry is overwritten before it
     * has been read, and the PARSEC_DEV_NONE entry src stops on is carried
     * over to close the shortened array. */
    for( src = 0; PARSEC_DEV_NONE != (chores[src].type & PARSEC_DEV_ANY_TYPE); src++ ) {
        if( drop_types & chores[src].type ) {
            dropped++;
            continue;
        }
        if( 0 != dropped ) chores[dst] = chores[src];
        dst++;
    }
    if( 0 == dst ) {
        parsec_warning("Task class %s has no incarnation left once the device types 0x%x are taken away",
                       tc->name, drop_types);
        return PARSEC_ERR_BAD_PARAM;
    }
    if( 0 != dropped ) chores[dst] = chores[src];
    return dropped;
}

int parsec_taskpool_drop_chores(parsec_taskpool_t *tp, const char *tc_name, uint8_t drop_types)
{
    int dropped = 0, matched = 0, refused = 0;

    /* Only the task classes of the taskpool itself. The array is twice as
     * long, the upper half holding the startup tasks that generate them. */
    for( uint32_t i = 0; i < tp->nb_task_classes; i++ ) {
        const parsec_task_class_t *tc = tp->task_classes_array[i];
        int rc;

        if( NULL == tc ) continue;
        if( (NULL != tc_name) && (0 != strcasecmp(tc->name, tc_name)) ) continue;
        matched++;

        /* A task class that cannot give up what is asked of it keeps all of
         * its incarnations. Report that at the end rather than here, so that
         * one such class does not hide what the others would have said. */
        rc = parsec_task_class_drop_chores(tc, drop_types);
        if( 0 > rc ) refused++;
        else dropped += rc;
    }
    if( 0 != refused ) return PARSEC_ERR_BAD_PARAM;
    if( (NULL != tc_name) && (0 == matched) ) {
        parsec_debug_verbose(3, parsec_debug_output,
                             "Taskpool %s has no task class named %s to take device types away from",
                             (NULL == tp->taskpool_name) ? "(anonymous)" : tp->taskpool_name, tc_name);
    }
    return dropped;
}

void parsec_task_class_flows_by_index(const parsec_task_class_t *tc,
                                      const parsec_flow_t *flows[MAX_PARAM_COUNT])
{
    for( int i = 0; i < MAX_PARAM_COUNT; i++ ) flows[i] = NULL;
    for( int i = 0; (i < MAX_PARAM_COUNT) && (NULL != tc->in[i]); i++ )
        flows[tc->in[i]->flow_index] = tc->in[i];
    for( int i = 0; (i < MAX_PARAM_COUNT) && (NULL != tc->out[i]); i++ )
        flows[tc->out[i]->flow_index] = tc->out[i];
}

int parsec_taskpool_add_incarnation(parsec_taskpool_t *tp, const char *tc_name, int32_t type,
                                    parsec_evaluate_function_t *evaluate, parsec_task_fn_t *body,
                                    parsec_stage_in_function_t *stage_in,
                                    parsec_stage_out_function_t *stage_out)
{
    parsec_task_class_t *tc = NULL;
    __parsec_chore_t *chores;
    parsec_hook_t *hook;
    int nb_chores;

    if( (NULL == tp) || (NULL == tc_name) || (NULL == body) ) return PARSEC_ERR_BAD_PARAM;
    if( NULL != tp->context ) {
        parsec_warning("Taskpool %s is already running, incarnations can no longer be added to %s",
                       tp->taskpool_name, tc_name);
        return PARSEC_ERR_BAD_PARAM;
    }
    for( uint32_t i = 0; i < tp->nb_task_classes; i++ ) {
        if( (NULL != tp->task_classes_array[i]) &&
            (0 == strcasecmp(tp->task_classes_array[i]->name, tc_name)) ) {
            tc = (parsec_task_class_t*)tp->task_classes_array[i];
            break;
        }
    }
    if( NULL == tc ) {
        parsec_warning("Taskpool %s has no task class named %s", tp->taskpool_name, tc_name);
        return PARSEC_ERR_BAD_PARAM;
    }

    switch( type & PARSEC_DEV_ANY_TYPE ) {
    case PARSEC_DEV_CPU:
    case PARSEC_DEV_RECURSIVE:
        hook = parsec_generic_cpu_hook;
        break;
#if defined(PARSEC_HAVE_DEV_CUDA_SUPPORT) || defined(PARSEC_HAVE_DEV_HIP_SUPPORT) || defined(PARSEC_HAVE_DEV_LEVEL_ZERO_SUPPORT)
    case PARSEC_DEV_CUDA:
    case PARSEC_DEV_HIP:
    case PARSEC_DEV_LEVEL_ZERO:
        hook = parsec_generic_gpu_hook;
        break;
#endif
    default:
        parsec_warning("No generic hook for the device type 0x%x of the incarnation of %s",
                       type & PARSEC_DEV_ANY_TYPE, tc_name);
        return PARSEC_ERR_BAD_PARAM;
    }
    if( ((NULL != stage_in) || (NULL != stage_out)) && (parsec_generic_cpu_hook == hook) ) {
        parsec_warning("The incarnation 0x%x of %s does not run on a GPU, it cannot have stage functions",
                       type & PARSEC_DEV_ANY_TYPE, tc_name);
        return PARSEC_ERR_BAD_PARAM;
    }

    for( nb_chores = 0; PARSEC_DEV_NONE != (tc->incarnations[nb_chores].type & PARSEC_DEV_ANY_TYPE); nb_chores++ );
    /* A task selects its incarnations through the 8 bits of its chore_mask */
    if( nb_chores >= 8 ) {
        parsec_warning("Task class %s cannot hold more than 8 incarnations", tc_name);
        return PARSEC_ERR_BAD_PARAM;
    }
    chores = (__parsec_chore_t*)realloc((void*)tc->incarnations, (nb_chores + 2) * sizeof(__parsec_chore_t));
    if( NULL == chores ) return PARSEC_ERR_OUT_OF_RESOURCE;
    chores[nb_chores + 1] = chores[nb_chores];  /* the end marker */
    chores[nb_chores] = (__parsec_chore_t){ .type      = type,
                                            .flags     = PARSEC_CHORE_FLAG_NONE,
                                            .evaluate  = evaluate,
                                            .hook      = hook,
                                            .body      = body,
                                            .stage_in  = stage_in,
                                            .stage_out = stage_out };
    tc->incarnations = chores;
    return PARSEC_SUCCESS;
}

parsec_hook_return_t parsec_generic_cpu_hook(parsec_execution_stream_t *es, parsec_task_t *task)
{
    const parsec_task_class_t *tc = task->task_class;
    parsec_task_fn_t *body = tc->incarnations[task->selected_chore].body;
    parsec_task_exec_t exec = { .task = task, .flags = 0 };
    const parsec_flow_t *flows[MAX_PARAM_COUNT];

    parsec_task_class_flows_by_index(tc, flows);
    for( int i = 0; i < tc->nb_flows; i++ ) {
        uint8_t access;
        parsec_data_copy_t *copy;

        assert(NULL != flows[i]);
        access = flows[i]->flow_flags & PARSEC_FLOW_ACCESS_MASK;
        if( PARSEC_FLOW_ACCESS_NONE == access ) continue;  /* control flow */
        copy = task->data[i].data_out = task->data[i].data_in;
        if( !(access & PARSEC_FLOW_ACCESS_WRITE) || (NULL == copy) ) continue;
#if defined(PARSEC_HAVE_DEV_CUDA_SUPPORT) || defined(PARSEC_HAVE_DEV_HIP_SUPPORT) || defined(PARSEC_HAVE_DEV_LEVEL_ZERO_SUPPORT)
        parsec_data_transfer_ownership_to_copy(copy->original, 0 /* device */, access);
#endif
        copy->version++;
    }
#if defined(PARSEC_PROF_DRY_BODY)
    (void)es; (void)body; (void)exec;
    return PARSEC_HOOK_RETURN_DONE;
#else
    return body(es, &exec);
#endif
}

/**
 * Read one entry of a chore specification, of the form
 * task_class ':' type[,type]*, and report where the next one starts.
 *
 * @return PARSEC_SUCCESS, or PARSEC_ERR_BAD_PARAM if the entry is malformed.
 */
static int
parsec_chore_spec_entry(const char *spec, const char *entry,
                        char *tc_name, size_t tc_name_size,
                        uint8_t *drop_types, const char **next)
{
    const char *colon = strchr(entry, ':');
    const char *end = strchr(entry, ';');
    const char *type;
    size_t name_length;

    if( NULL == end ) end = entry + strlen(entry);
    *next = ('\0' == *end) ? end : end + 1;
    *drop_types = PARSEC_DEV_NONE;

    if( (NULL == colon) || (colon > end) ) {
        parsec_warning("Chore specification \"%s\" expects a task class and a device type separated by a colon", spec);
        return PARSEC_ERR_BAD_PARAM;
    }
    name_length = (size_t)(colon - entry);
    if( (0 == name_length) || (name_length >= tc_name_size) ) {
        parsec_warning("Chore specification \"%s\" names a task class of an unusable length", spec);
        return PARSEC_ERR_BAD_PARAM;
    }
    memcpy(tc_name, entry, name_length);
    tc_name[name_length] = '\0';

    for( type = colon + 1; type < end; ) {
        const char *comma = strchr(type, ',');
        const char *type_end = ((NULL == comma) || (comma > end)) ? end : comma;
        uint8_t types = parsec_device_type_from_name(type, (size_t)(type_end - type));

        if( PARSEC_DEV_NONE == types ) {
            parsec_warning("Chore specification \"%s\" names a device type that does not exist", spec);
            return PARSEC_ERR_BAD_PARAM;
        }
        *drop_types |= types;
        type = (type_end < end) ? type_end + 1 : end;
    }
    if( PARSEC_DEV_NONE == *drop_types ) {
        parsec_warning("Chore specification \"%s\" names no device type for task class %s", spec, tc_name);
        return PARSEC_ERR_BAD_PARAM;
    }
    return PARSEC_SUCCESS;
}

int parsec_taskpool_trim_chores(parsec_taskpool_t *tp, const char *spec)
{
    char tc_name[MAX_TASK_STRLEN];
    const char *entry;
    uint8_t drop_types;
    int dropped = 0;

    if( (NULL == tp) || (NULL == spec) ) return PARSEC_ERR_BAD_PARAM;

    /* Read the whole specification before touching anything, so that one
     * entry that does not parse leaves the taskpool as it was rather than
     * part way through. */
    for( entry = spec; '\0' != *entry; ) {
        if( PARSEC_SUCCESS != parsec_chore_spec_entry(spec, entry, tc_name, sizeof(tc_name),
                                                      &drop_types, &entry) ) {
            return PARSEC_ERR_BAD_PARAM;
        }
    }

    for( entry = spec; '\0' != *entry; ) {
        int rc;

        (void)parsec_chore_spec_entry(spec, entry, tc_name, sizeof(tc_name), &drop_types, &entry);
        rc = parsec_taskpool_drop_chores(tp, (0 == strcmp(tc_name, "*")) ? NULL : tc_name, drop_types);
        if( 0 > rc ) return rc;
        dropped += rc;
    }
    return dropped;
}

/*
 * The final step of a taskpool activation. At this point we assume that all the local
 * initializations have been successfully completed for all components, and that the
 * taskpool is ready to be registered with the system, and any potential pending tasks
 * ready to go. If distributed is non 0, then the runtime assumes that the taskpool has
 * a distributed scope and should be registered with the communication engine.
 *
 * The local_task allows for concurrent management of the startup_queue, and provide a way
 * to prevent a task from being added to the scheduler. As the different tasks classes are
 * initialized concurrently, we need a way to prevent the beginning of the tasks generation until
 * all the tasks classes associated with a DAG are completed. Thus, until the synchronization
 * is complete, the task generators are put on hold in the startup_queue. Once the taskpool
 * is ready to advance, and this is the same moment as when the taskpool is ready to be enabled,
 * we reactivate all pending tasks, starting the tasks generation step for all type classes.
 */
int parsec_taskpool_enable(parsec_taskpool_t* tp,
                           parsec_task_t** startup_queue,
                           parsec_task_t* local_task,
                           parsec_execution_stream_t * es,
                           int distributed)
{
    /* Always register the taskpool. This allows the taskpool destructor to unregister it in all cases. */
    parsec_taskpool_register(tp);
    PARSEC_DEBUG_VERBOSE(10, parsec_debug_output, "Register a new taskpool %p: %d", tp, tp->taskpool_id);

    if( NULL != startup_queue ) {
        parsec_list_item_t *ring = NULL;
        parsec_task_t* ttask = (parsec_task_t*)*startup_queue;

        while( NULL != (ttask = (parsec_task_t*)*startup_queue) ) {
            /* Transform the single linked list into a ring */
            *startup_queue = (parsec_task_t*)ttask->super.list_next;
            if(ttask != local_task) {
                ttask->status = PARSEC_TASK_STATUS_HOOK;
                PARSEC_LIST_ITEM_SINGLETON(ttask);
                if(NULL == ring) ring = (parsec_list_item_t *)ttask;
                else parsec_list_item_ring_push(ring, &ttask->super);
            }
        }
        if( NULL != ring ) __parsec_schedule(es, (parsec_task_t *)ring, 0);
    }

    if( 0 != distributed ) {
        PARSEC_DEBUG_VERBOSE(10, parsec_debug_output, "Register a new taskpool %s: %d with the comm engine", tp->taskpool_name, tp->taskpool_id);
        (void)parsec_remote_dep_new_taskpool(tp);
    }
    return PARSEC_HOOK_RETURN_DONE;
}

/* Print PaRSEC usage message */
void parsec_usage(void)
{
    parsec_output(0,"\n"
            "A PaRSEC argument sequence prefixed by \"--\" can end the command line\n\n"
            "    --parsec-help         : this message\n"
            "    --parsec-version      : version details\n"
            "\n"
            );
}




/* Parse --mca bind_map parameter (define a set of cores for the thread binding)
 * The parameter can be
 * - a file containing the parameters (list, mask or expression) for each processes
 * - or a comma separated list of
 *   - a core
 *   - a hexadecimal mask
 *   - a range expression (a:[b[:c]])
 *
 * The function rely on a version of hwloc which support for bitmap.
 * It redefines the fields "bindto" of the startup structure used to initialize the threads
 *
 * We use the topology core indexes to define the binding, not the core numbers.
 * The index upper/lower bounds are 0 and (number_of_cores - 1).
 * The core_index_mask stores core indexes and will be converted into a core_number_mask
 * for the hwloc binding.
 */

#if defined(PARSEC_HAVE_HWLOC) && defined(PARSEC_HAVE_HWLOC_BITMAP)

/* Return the logical core id of the desired binding based on the context allowed
 * resources (as defined by the execution environment (batch scheduler or process manager).
 * Negative indices bypass the allowed mask and select an absolute physical core.
 */
static inline int
parsec_find_core_by_idx(parsec_context_t* context, int idx)
{
    int pos = -1;

    if( idx < 0 ) {
        return (INT_MIN == idx ? INT_MAX : -idx);
    }

    do {
        pos = hwloc_bitmap_next(context->cpuset_allowed_mask, pos);
        if(pos >= 0 ) {
            if( 0 == idx )
                return pos;
            idx--;
        }
    } while(pos >= 0);

    return -1;
}

/* Record the selected binding target for one startup slot and keep the used
 * cpuset in sync. A negative core means the thread remains unbound.
 */
static inline void
parsec_set_thread_location(parsec_context_t* context,
                           __parsec_temporary_thread_initialization_t* startup,
                           int thr_idx,
                           int core_idx)
{
    startup[thr_idx].bindto = core_idx;
    if( core_idx < 0 ) {
        return;
    }
    if( hwloc_bitmap_isset(context->cpuset_used_mask, core_idx) ) {
        parsec_warning("Local oversubscription for thread %d on core %d detected\n", thr_idx, core_idx);
    }
    hwloc_bitmap_set(context->cpuset_used_mask, core_idx);  /* update the mask */
}

/* Pick one concrete binding resource from a VP-map candidate mask. The VP map
 * can expose several acceptable resources for a thread, while the startup path
 * still binds each thread to a single core/PU. Prefer an allowed resource that
 * has not been used yet; fall back to the first allowed candidate so intentional
 * oversubscription is still honored and reported by parsec_set_thread_location().
 */
static inline int
parsec_select_vpmap_thread_core(parsec_context_t* context, hwloc_cpuset_t candidates)
{
    int where = -1, first = -1;

    if( NULL == candidates ) {
        return -1;
    }

    /* parsec_find_core_by_idx() indexes into the allowed mask, so no candidate
     * at or beyond its weight can ever resolve. Stopping there also keeps an
     * infinitely-set candidate mask from turning this scan into a live lock.
     */
    int nb_allowed = hwloc_bitmap_weight(context->cpuset_allowed_mask);

    while( (-1 != (where = hwloc_bitmap_next(candidates, where))) && (where < nb_allowed) ) {
        int core_idx = parsec_find_core_by_idx(context, where);
        if( core_idx < 0 ) {
            continue;
        }
        if( first < 0 ) {
            first = core_idx;
        }
        if( !hwloc_bitmap_isset(context->cpuset_used_mask, core_idx) ) {
            return core_idx;
        }
    }
    return first;
}

static inline int
parsec_apply_vpmap_thread_locations(parsec_context_t* context,
                                    __parsec_temporary_thread_initialization_t* startup)
{
    int thr_idx = 0;

    for(int p = 0; p < context->nb_vp; p++) {
        for(int t = 0; t < context->virtual_processes[p]->nb_cores; t++, thr_idx++) {
            int ht = -1;
            hwloc_cpuset_t cpuset = parsec_vpmap_get_vp_thread_affinity(p, t, &ht);
            int core_idx = parsec_select_vpmap_thread_core(context, cpuset);

            startup[thr_idx].bindto_ht = ht;
            parsec_set_thread_location(context, startup, thr_idx, core_idx);
            if( core_idx < 0 ) {
                parsec_warning("No valid binding resource found for VP %d thread %d; leaving it unbound", p, t);
            }
        }
    }
    return thr_idx;
}

#define PARSEC_SET_THREAD_LOCATION(THR, WHERE)                          \
    do {                                                                \
        int idx = parsec_find_core_by_idx(context, WHERE);              \
        parsec_set_thread_location(context, startup, (THR), idx);       \
        if( idx < 0 ) {                                                 \
            parsec_warning("binding resource #%i is not available; thread %d will remain unbound\n", (WHERE), (THR)); \
        }                                                               \
    } while (0)
#endif  /* defined(PARSEC_HAVE_HWLOC) && defined(PARSEC_HAVE_HWLOC_BITMAP) */

int parsec_parse_binding_parameter(const char * option, parsec_context_t* context,
                                  __parsec_temporary_thread_initialization_t* startup)
{
#if defined(PARSEC_HAVE_HWLOC) && defined(PARSEC_HAVE_HWLOC_BITMAP)
    char *position, *endptr;
    int i, thr_idx = 0, nb_total_comp_threads = 0, where;
    int nb_real_cores = parsec_hwloc_nb_real_cores();
    context->cpuset_used_mask = hwloc_bitmap_alloc();

    for(i = 0; i < context->nb_vp; i++)
        nb_total_comp_threads += context->virtual_processes[i]->nb_cores;
    if( NULL == option ) {
        /* With no explicit bind_map, the VP map owns the default placement.
         * Each VP thread cpuset is treated as a candidate set, and the runtime
         * picks one allowed, preferably unused, resource for the actual binding.
         */
        thr_idx = parsec_apply_vpmap_thread_locations(context, startup);
        goto compute_free_mask;
    }
    /* The parameter is a file */
    if( NULL != (position = strstr(option, "file:")) ) {
        /* Read from the file the binding parameter set for the local process and parse it
         (recursive call). */

        char *filename = position + strlen("file:");
        FILE *f;
        char *line = NULL;
        size_t line_len = 0;

        f = fopen(filename, "r");
        if( NULL == f ) {
            parsec_warning("invalid binding file %s.", filename);
            return PARSEC_ERR_NOT_FOUND;
        }

        int rank = parsec_debug_rank, line_num = 0;
        while (getline(&line, &line_len, f) != -1) {
            if(line_num == rank) {
                PARSEC_DEBUG_VERBOSE(10, parsec_debug_output, "MPI_process %i uses the binding parameters: %s", rank, line);
                parsec_parse_binding_parameter(line, context, startup);
                break;
            }
            line_num++;
        }
        if( NULL != line )
            free(line);

        fclose(f);
        return PARSEC_SUCCESS;
    }

    if( (option[0] == '+') && (context->comm_th_core == -1)) {
        /* The parameter starts with "+" and no specific binding is (yet) defined
         * for the communication thread. The communication thread is then included
         * in the thread mapping. */
        context->comm_th_core = -2;
        option++;  /* skip the + */
    }

    /* From now on the option is a comma separated list of entities that can be
     * either single numbers, hexadecimal masks or [::] ranges with steps.
     */
    while( NULL != option ) {
        if( NULL != (position = strchr(option, 'x')) ) {
            option = position + 1;  /* skip the x */
            /* find the end of the hexa mask and parse it in reverse */
            position = strchr(option, ',');
            if( NULL == position )  /* we reached the end of the string, the last char is the one right in front */
                position = (char*)option + strlen(option);
            position--; /* Start with the last character, not the '\0' or the ',' */
            where = 0;
            while( 1 ) {
                long int mask;
                if( *position >= '0' && *position <= '9') mask = *position - '0';
                else if( *position >= 'a' && *position <= 'f') mask = *position + 10 - 'a';
                else if( *position >= 'A' && *position <= 'F') mask = *position + 10 - 'A';
                else {
                    parsec_warning("binding: invalid char (%c) in hexadecimal mask. skip\n", *position);
                    goto next_iteration;
                }
                for( i = 0; i < 4; i++ ) {
                    if( mask & (1<<i) ) {  /* bit is set */
                        PARSEC_SET_THREAD_LOCATION(thr_idx, where);
                        thr_idx++;
                    }
                    where++;
                }
                if( position == option )
                    break;
                position--;       /* reverse parsing to maintain the natural order of bits */
            }
            goto next_iteration;
        }

        if( NULL != (position = strchr(option, ':'))) {
            /* The parameter is a range expression such as [start]:[end]:[step] */
            int start = 0, step, end = nb_real_cores;
            if( position != option ) {
                /* we have a starting position */
                start = strtol(option, NULL, 10);
                if( (start >= nb_real_cores) || (start < 0) ) {
                    start = 0;
                    parsec_warning("binding start core not valid (restored to %d)", start);
                }
            }
            position++;  /* skip the : */
            if( '\0' != position[0] ) {
                /* check for the ending position */
                if( ':' != position[0] ) {
                    end = strtol(position, &position, 10);
                    if( (end >= nb_real_cores) || (end < 0) ) {
                        end = nb_real_cores;
                        parsec_warning("binding end core not valid (restored to default %d)", end);
                    }
                }
                position = strchr(position, ':');  /* find the step */
            }
            step = (start < end ? 1 : -1);
            if( NULL != position ) {
                position++;  /* skip the : directly into the step */
                if( '\0' != position[0] ) {
                    step = strtol(position, &endptr, 10); /* allow all numbers but 0 */
                    if( (0 == step) && (position == endptr) ) {
                        step = (start < end ? 1 : -1);
                    }
                }
            }
            if( (0 == step) || ((step > 0) && (start > end)) || ((step < 0) && (start < end)) ) {
                parsec_warning("user provided binding step (%d) invalid. corrected\n", step);
                step = (start < end ? 1 : -1);
            }
            PARSEC_DEBUG_VERBOSE(20, parsec_debug_output, "binding defined by core range [%d:%d:%d]",
                                start, end, step);

            /* redefine the core according to the trio start/end/step */
            where = start;
            while( ((step > 0) && (where <= end)) || ((step < 0) && (where >= end)) ) {
                PARSEC_SET_THREAD_LOCATION(thr_idx, where);
                thr_idx++;
                where += step;
            }
        }

        else {  /* List of cores */
            where = strtol(option, (char**)&option, 10);
            if( !((where < nb_real_cores) && (where > -1)) ) {
                parsec_warning("binding core #%i not valid (must be between 0 and %i (nb_core-1)\n",
                              where, nb_real_cores-1);
                goto next_iteration;
            }
            PARSEC_SET_THREAD_LOCATION(thr_idx, where);
            thr_idx++;
        }
      next_iteration:
        option = strchr(option, ',');  /* skip to the next comma */
        if( NULL != option ) option++;
    }
    /* All not-bounded threads will be unleashed */
    for( ; thr_idx < nb_total_comp_threads; thr_idx++ )
        startup[thr_idx].bindto = -1;

  compute_free_mask:
    if(!hwloc_bitmap_isincluded(context->cpuset_used_mask,
                                context->cpuset_allowed_mask)) {
        parsec_warning("Incorrect computation of the thread binding in parsec resulted in a used mask outside the allowed cores\n");
    }
    /*
     * Compute the cpuset_free_mask bitmap, by excluding all the cores with
     * bound threads from the cpuset_allowed_mask.
     */
    context->cpuset_free_mask = hwloc_bitmap_alloc();
    hwloc_bitmap_xor(context->cpuset_free_mask,
                     context->cpuset_allowed_mask,
                     context->cpuset_used_mask);

    return PARSEC_SUCCESS;
#else
    (void)option;
    (void)context;
    (void)startup;
    if( 0 == parsec_debug_rank )
        parsec_warning("/!\\ PERFORMANCE MIGHT BE REDUCED /!\\: "
                       "The binding defined by --mca bind_map has been ignored!\n"
                       "\tThis option requires a build with HWLOC with bitmap support.");
    return PARSEC_ERR_NOT_IMPLEMENTED;
#endif /* PARSEC_HAVE_HWLOC && PARSEC_HAVE_HWLOC_BITMAP */
}

/**
 * @brief Check that the binding is correct. However, this operation is extremely expensive
 *        and highly unscalable so we should only do this operation when really necessary.
 *
 * @param context
 * @return int SUCCESS if the global bindings are OK, error otherwise.
 */
static int parsec_check_overlapping_binding(parsec_context_t *context)
{
#if defined(DISTRIBUTED) && defined(PARSEC_HAVE_HWLOC) && defined(PARSEC_HAVE_HWLOC_BITMAP)
    if( (context->nb_nodes <= parsec_report_binding_issues) &&
        (NULL != parsec_ce.node_reduce) ) {
        hwloc_cpuset_t proc_global_mask;
        int idx, last_pu, nl = 1;

        if( PARSEC_SUCCESS != parsec_ce.node_reduce(&parsec_ce, NULL, 0, PARSEC_DATATYPE_NULL,
                                                    PARSEC_CE_REDUCE_OP_MAX, &nl) ) {
            return PARSEC_ERROR;
        }
        if( 1 >= nl ) return PARSEC_SUCCESS;  /* alone on this node, nothing to conflict with */

        /* double check that our binding is not conflicting with other local procs */
        proc_global_mask = parsec_hwloc_cpuset_convert_to_system(context->cpuset_used_mask);
        last_pu = hwloc_bitmap_last(proc_global_mask);  /* find the highest PU for this process */
        parsec_ce.node_reduce(&parsec_ce, &last_pu, 1, parsec_datatype_int_t,
                              PARSEC_CE_REDUCE_OP_MAX, NULL);  /* find the highest PU for this node */
        /* An index, so one slot per PU means last_pu+1 entries. It stays at -1
         * when no PU is bound anywhere on this node. */
        if( 0 <= last_pu ) {
            int length = last_pu + 1;
            uint8_t *proc_mask = alloca(length);
            memset(proc_mask, 0, length);

            hwloc_bitmap_foreach_begin(idx, proc_global_mask)
                proc_mask[idx]++;
            hwloc_bitmap_foreach_end();

            parsec_ce.node_reduce(&parsec_ce, proc_mask, length, parsec_datatype_uint8_t,
                                  PARSEC_CE_REDUCE_OP_SUM, NULL);
            for( int i = 0; i < length; i++ ) {
                if( 1 < proc_mask[i] ) {
                    parsec_warning("/!\\ PERFORMANCE MIGHT BE REDUCED /!\\: "
                                   "Multiple PaRSEC processes on the same node may share the same physical core(s);\n"
                                    "\tThis is often unintentional, and will perform poorly.\n"
                                   "\tNote that in managed environments (e.g., ALPS, jsrun), the launcher may set `cgroups`\n"
                                   "\tand hide the real binding from PaRSEC; if you verified that the binding is correct,\n"
                                   "\tthis message can be silenced using the MCA argument `runtime_warn_slow_binding`.\n");
                    break;
                }
            }
        }
        hwloc_bitmap_free(proc_global_mask);
    }
    return PARSEC_SUCCESS;
#else
    (void)context;
    return PARSEC_ERR_NOT_IMPLEMENTED;
#endif
}

static int parsec_parse_comm_binding_parameter(const char *option, parsec_context_t* context)
{
#if defined(PARSEC_HAVE_HWLOC)
    if( NULL != option && option[0] != '\0' ) {
        int core = atoi(option);
        /* Negative cores bypass the allowed cpuset and force an absolute core selection. */
        if( core < parsec_hwloc_nb_real_cores() )
            context->comm_th_core = parsec_find_core_by_idx(context, core);
        else
            parsec_warning("the binding defined by --mca bind_comm has been ignored (illegal core number)");
    } else {
        PARSEC_DEBUG_VERBOSE(20, parsec_debug_output, "default binding for the communication thread");
    }
    return PARSEC_SUCCESS;
#else
    (void)option; (void)context;
    if( 0 == parsec_debug_rank )
        parsec_warning("/!\\ PERFORMANCE MIGHT BE REDUCED /!\\: "
                       "The binding defined by --mca bind_comm has been ignored!\n"
                       "\tThis option requires a build with HWLOC with bitmap support.");
    return PARSEC_ERR_NOT_IMPLEMENTED;
#endif  /* PARSEC_HAVE_HWLOC */
}

#if defined(PARSEC_SIM)
int parsec_getsimulationdate( parsec_context_t *parsec_context ){
    return parsec_context->largest_simulation_date;
}
#endif

static int32_t parsec_expr_eval32(const parsec_expr_t *expr, parsec_task_t *context)
{
    parsec_taskpool_t *tp = context->taskpool;

    assert( expr->op == PARSEC_EXPR_OP_INLINE );
    return expr->inline_func32(tp, context->locals);
}

static int parsec_debug_enumerate_next_in_execution_space(parsec_task_t *context,
                                                         int init, int li)
{
    const parsec_task_class_t *tc = context->task_class;
    int cur, max, incr, min;

    if( li == tc->nb_locals )
        return init; /* We did not find a new context */

    min = parsec_expr_eval32(tc->locals[li]->min, context);

    max = parsec_expr_eval32(tc->locals[li]->max, context);
    if ( min > max ) {
        return 0; /* There is no context starting with these locals */
    }

    if( init ) {
        context->locals[li].value = min;
    }

    do {
        if( parsec_debug_enumerate_next_in_execution_space(context, init, li+1) )
            return 1; /* We did find a new context */

        if( min == max )
            return 0; /* We can't change this local */

        cur = context->locals[li].value;
        if( tc->locals[li]->expr_inc == NULL ) {
            incr = tc->locals[li]->cst_inc;
        } else {
            incr = parsec_expr_eval32(tc->locals[li]->expr_inc, context);
        }

        if( cur + incr > max ) {
            return 0;
        }
        context->locals[li].value = cur + incr;
        init = 1;
    } while(1);
}

/**
 * @brief Debugging helper
 *
 * @details
 *  This function is intended to be called at runtime from a debugger (e.g. gdb)
 *
 *    @param[IN] tp: the taskpool to explore
 *    @param[IN] tc: the taskclass of taskpool to explore
 *    @param[IN] show_remote: boolean, to decide if we show information about remote tasks (progress is not accurate)
 *    @param[IN] show_startup: boolean, to decide if startup tasks should be treated as normal tasks or not when
 *                             displaying the tasks
 *    @param[IN] show_complete: boolean, to decide if completed tasks are shown or not
 */
static void
parsec_debug_taskpool_count_local_tasks( parsec_taskpool_t *tp,
                                         const parsec_task_class_t *tc,
                                         int show_remote,
                                         int show_startup,
                                         int show_complete,
                                         int *nlocal,
                                         int *nreleased,
                                         int *ntotal)
{
    parsec_task_t task;
    parsec_task_storage_t storage;
    parsec_dependency_t *dep;
    parsec_data_ref_t ref;
    int li, init;

    PARSEC_OBJ_CONSTRUCT(&task, parsec_task_t);
    PARSEC_TASK_ATTACH_STORAGE(&task, &storage);
    PARSEC_LIST_ITEM_SINGLETON( &task.super );
    task.mempool_owner = NULL;
    task.taskpool = tp;
    task.task_class = tc;
    task.priority = -1;
    memset( task.data, 0, MAX_PARAM_COUNT * sizeof(parsec_data_pair_t) );

    *nlocal = 0;
    *nreleased = 0;
    *ntotal = 0;

    /* For debugging purposes */
    for(li = 0; li < MAX_LOCAL_COUNT; li++) {
        task.locals[li].value = -1;
    }

    init = 1;
    while( parsec_debug_enumerate_next_in_execution_space(&task, init, 0) ) {
        char tmp[MAX_TASK_STRLEN];
        init = 0;

        (*ntotal)++;
        tc->data_affinity(&task, &ref);
        if( ref.dc->rank_of_key(ref.dc, ref.key) == ref.dc->myrank ) {
            (*nlocal)++;
            dep = tc->find_deps(tp, NULL, &task);
            if( NULL == dep ) {
                parsec_debug_verbose(0, parsec_debug_output,
                                     "  Task %s uses a dependency lookup mechanism that does not allow it to remember executed / waiting / ready tasks\n",
                                     parsec_task_snprintf(tmp, MAX_TASK_STRLEN, &task));
                (*nlocal)--;
                continue;
            }
            if( tc->flags & PARSEC_USE_DEPS_MASK ) {
                if( *dep & PARSEC_DEPENDENCIES_STARTUP_TASK ) {
                    (*nreleased)++;
                    if( show_startup )
                        parsec_debug_verbose(0, parsec_debug_output, "  Task %s is a local startup task",
                                            parsec_task_snprintf(tmp, MAX_TASK_STRLEN, &task));
                } else {
                    if((*dep & PARSEC_DEPENDENCIES_BITMASK) == tc->dependencies_goal) {
                        (*nreleased)++;
                    }
                    if( show_complete ||
                        ((*dep & PARSEC_DEPENDENCIES_BITMASK) != tc->dependencies_goal) ) {
                        parsec_debug_verbose(0, parsec_debug_output, "  Task %s is a local task with dependency 0x%08x (goal is 0x%08x) -- Flags: %s %s",
                                            parsec_task_snprintf(tmp, MAX_TASK_STRLEN, &task),
                                            *dep & PARSEC_DEPENDENCIES_BITMASK,
                                            tc->dependencies_goal,
                                            *dep & PARSEC_DEPENDENCIES_TASK_DONE ? "TASK_DONE" : "",
                                            *dep & PARSEC_DEPENDENCIES_IN_DONE ? "IN_DONE" : "");
                    }
                }
            } else {
                if( *dep == 0 )
                    (*nreleased)++;

                if( (*dep != 0) || show_complete )
                    parsec_debug_verbose(0, parsec_debug_output, "  Task %s is a local task that must wait for %d more dependencies to complete -- using count method for this task (CTL gather)",
                                        parsec_task_snprintf(tmp, MAX_TASK_STRLEN, &task),
                                        *dep);
            }
        } else {
            if( show_remote )
                parsec_debug_verbose(0, parsec_debug_output, "  Task %s is a remote task",
                                    parsec_task_snprintf(tmp, MAX_TASK_STRLEN, &task));
        }
    }
}

/**
 * @brief Debugging helper
 *
 * @details
 *  This function is intended to be called at runtime from a debugger (e.g. gdb)
 *  It is called by parsec_debug_taskpool_local_tasks on each taskpool
 *
 *  See help for parsec_debug_taskpool_local_tasks. Only additional parameter
 *  is which taskpool to use.
 *
 *    @param[IN] taskpool: the taskpool to explore
 *    @param[IN] show_remote: boolean, to decide if we show information about remote tasks (progress is not accurate)
 *    @param[IN] show_startup: boolean, to decide if startup tasks should be treated as normal tasks or not when
 *                             displaying the tasks
 *    @param[IN] show_complete: boolean, to decide if completed tasks are shown or not
 */
void parsec_debug_taskpool_local_tasks( parsec_taskpool_t *tp,
                                        int show_remote, int show_startup, int show_complete)
{
    uint32_t fi;
    int nlocal, ntotal, nreleased;
    /* The taskpool has not been initialized yet, or it has been completed */
    if( tp->dependencies_array == NULL )
        return;

    for(fi = 0; fi < tp->nb_task_classes; fi++) {
        parsec_debug_verbose(0, parsec_debug_output, " Tasks of Class %u (%s):\n", fi, tp->task_classes_array[fi]->name);
        parsec_debug_taskpool_count_local_tasks( tp, tp->task_classes_array[fi],
                                                 show_remote, show_startup, show_complete,
                                                 &nlocal, &nreleased, &ntotal );
        parsec_debug_verbose(0, parsec_debug_output, " Total number of Tasks of Class %s: %d\n", tp->task_classes_array[fi]->name, ntotal);
        parsec_debug_verbose(0, parsec_debug_output, " Local number of Tasks of Class %s: %d\n", tp->task_classes_array[fi]->name, nlocal);
        parsec_debug_verbose(0, parsec_debug_output, " Number of Tasks of Class %s that have been released: %d\n", tp->task_classes_array[fi]->name, nreleased);
    }
}

/**
 * @brief Debugging helper
 *
 * @details
 *  This function is intended to be called at runtime from a debugger (e.g. gdb)
 *  It is completely unsafe and should never be used directly in the code. Instead
 *  it provides a nice facility to dump all tasks from a debugger attached to the
 *  process.
 *
 *  This function prints on the debug output information on the current progress:
 *  it will show tasks that executed, tasks that are known to be ready, or that have
 *  been discovered. Depending on the interface used (e.g. PTG or dtd), and the
 *  dependency tracking mechanism (e.g. hash tables, multi dimensional arrays, user-defined
 *  dependency tracking), information printed might be complete or partial.
 *
 *    @param[IN] show_remote: boolean, to decide if we show information about remote tasks (progress is not accurate)
 *    @param[IN] show_startup: boolean, to decide if startup tasks should be treated as normal tasks or not when
 *                             displaying the tasks
 *    @param[IN] show_complete: boolean, to decide if completed tasks are shown or not
 */
void parsec_debug_all_taskpools_local_tasks( int show_remote, int show_startup, int show_complete )
{
    parsec_taskpool_t *tp;
    uint32_t oi;

    parsec_atomic_lock( &taskpool_array_lock );
    for( oi = 1; oi <= taskpool_array_pos; oi++) {
        tp = taskpool_array[ oi ];
        if( tp == NOTASKPOOL )
            continue;
        if( tp == NULL )
            continue;
        parsec_debug_verbose(0, parsec_debug_output, "Tasks of Taskpool %u:\n", oi);
        parsec_debug_taskpool_local_tasks(tp, show_remote,
                                          show_startup,
                                          show_complete);
    }
    parsec_atomic_unlock( &taskpool_array_lock );
}

/* deps is an array of size MAX_PARAM_COUNT
 *  Returns the number of output deps on which there is a final output
 */
int parsec_task_deps_with_final_output(const parsec_task_t *task,
                                       const parsec_dep_t **deps)
{
    const parsec_task_class_t *tc = task->task_class;
    const parsec_flow_t *flow;
    const parsec_dep_t *dep;
    int fi, di, nbout = 0;

    for(fi = 0; fi < tc->nb_flows && tc->out[fi] != NULL; fi++) {
        flow = tc->out[fi];
        if( ! (PARSEC_SYM_OUT & flow->sym_type ) )
            continue;
        for(di = 0; di < MAX_DEP_OUT_COUNT && flow->dep_out[di] != NULL; di++) {
            dep = flow->dep_out[di];
            if( dep->task_class_id != PARSEC_LOCAL_DATA_TASK_CLASS_ID )
                continue;
            if( NULL != dep->cond ) {
                assert( PARSEC_EXPR_OP_INLINE == dep->cond->op );
                if( dep->cond->inline_func32(task->taskpool, task->locals) )
                    continue;
            }
            deps[nbout] = dep;
            nbout++;
        }
    }

    return nbout;
}

int parsec_add_fetch_runtime_task( parsec_taskpool_t *tp, int32_t nb_tasks )
{
    return tp->tdm.module->taskpool_addto_runtime_actions(tp, nb_tasks);
}

/**
 * The following two accessors are necessary to provide access to the
 * static TLS parsec_tls_execution_stream outside this file. This access
 * includes user code (which should however not be allowed to change it).
 */
parsec_execution_stream_t *parsec_my_execution_stream(void)
{
    return (parsec_execution_stream_t*)PARSEC_TLS_GET_SPECIFIC(parsec_tls_execution_stream);
}

void parsec_set_my_execution_stream(parsec_execution_stream_t *es)
{
    PARSEC_TLS_SET_SPECIFIC(parsec_tls_execution_stream, es);
}


int parsec_context_get_config(parsec_context_t *context, parsec_config_t **config)
{
    if( (NULL == context) || (NULL == config) ) {
        return PARSEC_ERR_BAD_PARAM;
    }
    if( NULL == context->user_config ) {
        return parsec_config_create(config);
    }
    return parsec_config_dup(context->user_config, config);
}

/**
 * Query the number of devices of the requested type available in the
 * PaRSEC context.
 */
int parsec_context_query(parsec_context_t *context, parsec_context_query_cmd_t cmd, ...)
{
    parsec_device_module_t* dev;
    va_list args;
    va_start(args, cmd);

    switch(cmd) {
        case PARSEC_CONTEXT_QUERY_NODES:
            switch (parsec_communication_engine_up) {
                case -1: return 1;  /* no communication capabilities, this process is the entire world */
                case 0: return PARSEC_ERR_NOT_FOUND;  /* the communication engine is not initialized yet, so nb_nodes is unknown */
                case 1: return context->nb_nodes;  /* communication engine initialized, but not necessarily awake */
                case 2: return PARSEC_ERR_NOT_FOUND; /* we are in a distributed run, but the MPI engine is not yet ready, so the nb_nodes might not be accurate */
                case 3: return context->nb_nodes;
            }
            return PARSEC_ERROR;

        case PARSEC_CONTEXT_QUERY_RANK:
            return context->my_rank;

        case PARSEC_CONTEXT_QUERY_DEVICES:
            {
                int device_type = va_arg(args, int), count = 0;
                for( uint32_t i = 0; i < parsec_nb_devices; i++ ) {
                    dev = parsec_mca_device_get(i);
                    if( dev->type & device_type ) count++;
                }
                return count;
            }

        case PARSEC_CONTEXT_QUERY_DEVICES_FULL_PEER_ACCESS:
            {
                int device_type = va_arg(args, int);
                uint16_t mask = 0;
                if(!PARSEC_DEV_IS_GPU(device_type)) return PARSEC_ERR_BAD_PARAM;
                for( uint32_t i = 0; i < parsec_nb_devices; i++ ) {
                    dev = parsec_mca_device_get(i);
                    if( !(dev->type & device_type ) ) continue;
                    parsec_device_gpu_module_t* gdev = (parsec_device_gpu_module_t*)dev;
                    if( (gdev->peer_access_mask ^ (mask = (0 == mask)? gdev->peer_access_mask: mask)) || (0 == mask) ) return 0;
                }
                return 1;
            }

        case PARSEC_CONTEXT_QUERY_CORES:
            {
                int nb_total_comp_threads = 0;
                for (int idx = 0; idx < context->nb_vp; idx++) {
                    nb_total_comp_threads += context->virtual_processes[idx]->nb_cores;
                }
                return nb_total_comp_threads;
            }

        case PARSEC_CONTEXT_QUERY_ACTIVE_TASKPOOLS:
            return context->active_taskpools;
        /* no default */
    }
    return PARSEC_ERR_NOT_SUPPORTED;  /* unknown command */
}
