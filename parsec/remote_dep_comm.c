/*
 * Copyright (c) 2009-2025 The University of Tennessee and The University
 *                         of Tennessee Research Foundation.  All rights
 *                         reserved.
 * Copyright (c) 2023-2026 NVIDIA Corporation.  All rights reserved.
 */
/**
 * @file
 *
 * Transport-neutral remote-dependency protocol.
 *
 * This file owns the remote-dependency command queues, activation-message
 * protocol, eager payload handling, rendezvous GET/PUT sequence, delayed DTD
 * activation, and local reshape requests.  It intentionally talks to the
 * selected communication backend only through parsec_comm_engine_t callbacks.
 * Backend-specific bootstrap and transport mechanics belong in mca/comm.
 */

#include "parsec/parsec_config.h"

#include <limits.h>

#include "profiling.h"
#if defined(PARSEC_PROF_TRACE)
#include "parsec/profiling_internal.h"
#endif
#include "parsec/class/list.h"
#include "parsec/utils/output.h"
#include "parsec/utils/mca_param.h"
#include "parsec/utils/debug.h"
#include "parsec/debug_marks.h"
#include "parsec/data_internal.h"
#include "parsec/mca/device/device.h"
#include "parsec/papi_sde.h"
#include "parsec/interfaces/dtd/insert_function_internal.h"
#include "parsec/remote_dep.h"
#include "parsec/scheduling.h"
#include "parsec/class/dequeue.h"

#include "parsec/parsec_binary_profile.h"

#include "parsec/parsec_internal.h"

#if defined(PARSEC_DEBUG_NOISIER)
static int64_t count_reshaping = 0;
#endif

#define PARSEC_DTD_SKIP_SAVING -1

int parsec_comm_gets_max  = DEP_NB_CONCURRENT * MAX_PARAM_COUNT;
int parsec_comm_gets      = 0;
int parsec_comm_puts_max  = DEP_NB_CONCURRENT * MAX_PARAM_COUNT;
int parsec_comm_puts      = 0;

/**
 * Number of data movements to be extracted at each step. Bigger the number
 * larger the amount spent in ordering the tasks, but greater the potential
 * benefits of doing things in the right order.
 */
static void remote_dep_comm_params(parsec_context_t* context);
static int parsec_param_nb_tasks_extracted = 20;
/* For the meaning of aggregate, short and eager, refer to the
 * param register help text for comm_aggregate, and
 * comm_short_limit respectively.
 */
static size_t parsec_param_short_limit = RDEP_MSG_SHORT_LIMIT;
static int parsec_param_enable_aggregate = 0;

parsec_mempool_t *parsec_remote_dep_cb_data_mempool = NULL;

typedef struct remote_dep_cb_data_s {
    parsec_list_item_t        super;
    parsec_thread_mempool_t *mempool_owner;
    parsec_remote_deps_t *deps; /* always local */
    parsec_ce_mem_reg_handle_t memory_handle;
#if defined(PARSEC_PROF_TRACE)
    uint64_t event_id;
#endif /* PARSEC_PROF_TRACE */
    int k;
} remote_dep_cb_data_t;

PARSEC_DECLSPEC PARSEC_OBJ_CLASS_DECLARATION(remote_dep_cb_data_t);

PARSEC_OBJ_CLASS_INSTANCE(remote_dep_cb_data_t, parsec_list_item_t,
                   NULL, NULL);

char*
remote_dep_cmd_to_string(const remote_dep_wire_activate_t* origin,
                         char* str,
                         size_t len)
{
    parsec_taskpool_t *tp = parsec_taskpool_lookup( origin->taskpool_id );
    if( NULL == tp ) return snprintf(str, len, "UNKNOWN_of_TASKPOOL_%d", origin->taskpool_id), str;
    const parsec_task_class_t *tc = tp->task_classes_array[origin->task_class_id];
    if( NULL == tc ) return snprintf(str, len, "UNKNOWN_of_TASKCLASS_%d", origin->task_class_id), str;

    /* An activation message carries the task class and its locals, and that is
     * what names the task in the same way parsec_task_snprintf does. */
    return parsec_snprintf_assignments(str, len, tc, origin->locals);
}

#if defined(PARSEC_DEBUG_WIRE_CHECKSUM)
/**
 * Fingerprint the bytes a dependency moves, on the sending side just before
 * they are handed to the transport and on the receiving side once they have
 * landed, so a transfer that delivers something other than what was sent is
 * caught at the transfer rather than at the wrong answer it leads to.
 *
 * Records are identified two ways, for two different comparisons, and
 * neither identifier can do the other's job.
 *
 * Within one run a send is paired with its receive by the task that emitted
 * it, qualified by the taskpool it belongs to. A DTD task is numbered by an
 * atomic counter as it is inserted, so that pair is unique for the length of
 * a run, and the activation message carries both fields to the receiver
 * already. The sender's deps pointer would be the obvious choice and is
 * wrong: those structures come from a free list and one address names many
 * different transfers over a run.
 *
 * Across two runs the task is worthless for the same reason it is useful
 * within one, that the counter is handed out in insertion order: under
 * untied insertion several threads insert at once and the same task wears a
 * different number every time. What survives is the tile, the data
 * collection and the key within it being the algorithm's own coordinates.
 * The seed is a fixed constant and the generator is a function of those
 * coordinates, so every run moves the same bytes for the same tile and a
 * good log can be diffed against a bad one.
 *
 * Strided layouts are skipped, their holes being nobody's data, and so are
 * reshaping transfers, where the bytes sent are not meant to equal the bytes
 * received.
 *
 * This has its own CMake option rather than riding along with
 * PARSEC_DEBUG_PARANOID because it is not a check: there is nothing to turn
 * it down to, it reads every byte of every payload and prints a line per
 * transfer, and what it produces is only useful to someone who is going to
 * diff two logs with tools/wire_checksum_join.py. Nobody who enabled
 * paranoid checks for some other reason asked for that.
 */
static uint64_t remote_dep_fingerprint(const void *buf, size_t len)
{
    const uint8_t *p = (const uint8_t*)buf;
    uint64_t h = 14695981039346656037ULL;
    size_t i;
    for( i = 0; i < len; i++ ) {
        h ^= (uint64_t)p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

/**
 * Name the tile a copy belongs to, in the coordinates the algorithm uses.
 *
 * Naming the collection matters as much as naming the tile: a run holds
 * several matrices at once, and tiles of A, of the copy of A kept for
 * checking and of the right hand side would otherwise be indistinguishable.
 * key_base carries the name the application gave it, but is only filled in
 * when profiling is compiled in; failing that fall back on dc_id, and
 * failing that say so rather than pretending the tiles are the same.
 */
static const char *remote_dep_tile_name(parsec_data_copy_t *copy, char *str, size_t len)
{
    parsec_data_t *data = (NULL == copy) ? NULL : copy->original;
    char coords[64];
    char owner[64];

    if( NULL == data || NULL == data->dc ) {
        snprintf(str, len, "anonymous");
        return str;
    }
    if( NULL != data->dc->key_base ) {
        snprintf(owner, sizeof(owner), "%s", data->dc->key_base);
    } else if( 0 != data->dc->dc_id ) {
        snprintf(owner, sizeof(owner), "dc%" PRIu64, (uint64_t)data->dc->dc_id);
    } else {
        /* Build with PARSEC_PROF_TRACE to get the application's own names. */
        snprintf(owner, sizeof(owner), "unnamed");
    }

    if( NULL != data->dc->key_to_string &&
        0 < data->dc->key_to_string(data->dc, data->key, coords, sizeof(coords)) ) {
        /* key_to_string already parenthesises the coordinates. */
        snprintf(str, len, "%s%s", owner, coords);
    } else {
        snprintf(str, len, "%s#%" PRIu64, owner, (uint64_t)data->key);
    }
    return str;
}

static void remote_dep_log_payload(const char *what, int src, int dst,
                                   remote_dep_wire_activate_t *msg,
                                   parsec_data_copy_t *copy, ptrdiff_t displ, int k,
                                   parsec_datatype_t dtt, uint64_t count)
{
    char tile[MAX_TASK_STRLEN], task[MAX_TASK_STRLEN];
    void *ptr = (NULL == copy) ? NULL : (char*)PARSEC_DATA_COPY_GET_PTR(copy) + displ;
    int size;
    ptrdiff_t lb, extent;
    size_t len;

    if( NULL == ptr || PARSEC_DATATYPE_NULL == dtt || 0 == count ) return;
    if( 0 != parsec_type_size(dtt, &size) || size <= 0 ) return;
    if( 0 != parsec_type_extent(dtt, &lb, &extent) || extent != (ptrdiff_t)size ) return;

    len = (size_t)size * (size_t)count;
    parsec_inform("WIRE %s src=%d dst=%d tile=%s k=%d len=%zu hash=%016" PRIx64
                  " tp=%u task=%s",
                  what, src, dst, remote_dep_tile_name(copy, tile, MAX_TASK_STRLEN),
                  k, len, remote_dep_fingerprint(ptr, len),
                  msg->taskpool_id,
                  remote_dep_cmd_to_string(msg, task, MAX_TASK_STRLEN));
}
#endif  /* defined(PARSEC_DEBUG_WIRE_CHECKSUM) */

/* TODO: fix heterogeneous restriction by using transport-neutral datatypes. */
#define dep_dtt parsec_datatype_int8_t
#define dep_count sizeof(remote_dep_wire_activate_t)
#define dep_extent dep_count
#define DEP_SHORT_BUFFER_SIZE (dep_extent+REMOTE_DEP_BCAST_SET_WINDOW+(1+MAX_DEP_IN_COUNT)*sizeof(uint32_t))
#if PARSEC_SIZEOF_VOID_P == 4
#define datakey_dtt parsec_datatype_int32_t
#else
#define datakey_dtt parsec_datatype_int64_t
#endif
#define datakey_count 3

static pthread_t dep_thread_id;
parsec_dequeue_t dep_cmd_queue;
parsec_list_t    dep_cmd_fifo;             /* ordered non threaded fifo */
parsec_list_t    dep_activates_fifo;       /* ordered non threaded fifo */
parsec_list_t    dep_activates_noobj_fifo; /* non threaded fifo of dep activates related to taskpools not actually known */
parsec_list_t    dep_put_fifo;             /* ordered non threaded fifo */

/* help manage the messages in the same category, where a category is either messages
 * to the same destination, or with the same action key.
 */
static dep_cmd_item_t** remote_dep_same_pos_items;
static int remote_dep_same_pos_items_size = 0;

static int remote_dep_initialized = 0;
#if defined(PARSEC_REMOTE_DEP_USE_THREADS)
static pthread_mutex_t comm_thread_mutex;
static pthread_cond_t comm_thread_condition;
#endif

parsec_execution_stream_t parsec_comm_es = {
    .th_id = 0,
    .core_id = -1,
    .socket_id = -1,
#if defined(PARSEC_PROF_TRACE)
    .es_profile = NULL,
#endif /* PARSEC_PROF_TRACE */
    .scheduler_object = NULL,
    .next_task = NULL,
#if defined(PARSEC_SIM)
    .largest_simulation_date = 0,
#endif
#if defined(PARSEC_PROF_PINS)
    .pins_events_cb = {{0}},
#endif  /* defined(PARSEC_PROF_PINS) */
#if defined(PARSEC_PROF_RUSAGE_EU)
#if defined(PARSEC_HAVE_GETRUSAGE) || !defined(__bgp__)
    ._es_rusage = {{0}},
#endif /* PARSEC_HAVE_GETRUSAGE */
#endif
    .virtual_process = NULL,
    .context_mempool = NULL,
    .datarepo_mempools = {0}
};

static void remote_dep_comm_put_start(parsec_execution_stream_t* es, dep_cmd_item_t* item);
static void remote_dep_comm_get_start(parsec_execution_stream_t* es, parsec_remote_deps_t* deps);

static void remote_dep_comm_get_end(parsec_execution_stream_t* es,
                                   int idx,
                                   parsec_remote_deps_t* deps);

static int
remote_dep_comm_get_end_cb(parsec_comm_engine_t *ce,
                          parsec_ce_tag_t tag,
                          void *msg,
                          size_t msg_size,
                          int src,
                          void *cb_data);

static int
remote_dep_comm_put_end_cb(parsec_comm_engine_t *ce,
                       parsec_ce_mem_reg_handle_t lreg,
                       ptrdiff_t ldispl,
                       parsec_ce_mem_reg_handle_t rreg,
                       ptrdiff_t rdispl,
                       size_t size,
                       int remote,
                       void *cb_data);

static parsec_remote_deps_t*
remote_dep_release_incoming(parsec_execution_stream_t* es,
                            parsec_remote_deps_t* origin,
                            remote_dep_datakey_t complete_mask);

static int remote_dep_nothread_send(parsec_execution_stream_t* es,
                                    dep_cmd_item_t **head_item);
int remote_dep_ce_init(parsec_context_t* context);

static int local_dep_nothread_reshape(parsec_execution_stream_t* es,
                                      dep_cmd_item_t *item);

static int remote_dep_comm_progress(parsec_execution_stream_t* es);

static void remote_dep_comm_new_taskpool(parsec_execution_stream_t* es,
                                        dep_cmd_item_t *dep_cmd_item);

static void remote_dep_comm_release_delayed_deps(parsec_execution_stream_t* es,
                                                dep_cmd_item_t *item);

/* Perform a memcpy with datatypes by doing a local sendrecv */
static int remote_dep_nothread_memcpy(parsec_execution_stream_t* es,
                                      dep_cmd_item_t *item);

int remote_dep_ce_reconfigure(parsec_context_t* context);

#ifdef PARSEC_PROF_TRACE
static void remote_dep_comm_profiling_init(void);
#else
#define remote_dep_comm_profiling_init() do {} while(0)
#endif // PARSEC_PROF_TRACE


static void remote_dep_comm_params(parsec_context_t* context) {
    (void)context;
#if RDEP_MSG_SHORT_LIMIT != 0
    parsec_mca_param_reg_sizet_name("runtime", "comm_short_limit", "Controls the maximum size of a short message. Short messages contain both the control message notifying the completion of a task and the associated data that fit completely in that buffer length. The maximum size of a short message should be lower than the network MTU.",
                                  false, false, parsec_param_short_limit, &parsec_param_short_limit);
    if(parsec_param_short_limit > RDEP_MSG_SHORT_LIMIT) {
        parsec_warning("User requested a short message limit of %d which is greater than compiled in limit %d; value reset to compiled limit %d", parsec_param_short_limit, RDEP_MSG_SHORT_LIMIT, RDEP_MSG_SHORT_LIMIT);
        parsec_param_short_limit = RDEP_MSG_SHORT_LIMIT;
    }
#endif
    parsec_mca_param_reg_int_name("runtime", "comm_aggregate", "Aggregate multiple dependencies in the same short message (1=true,0=false).",
                                  false, false, parsec_param_enable_aggregate, &parsec_param_enable_aggregate);
}

int
remote_dep_dequeue_init(parsec_context_t* context)
{
    pthread_attr_t thread_attr;
    assert(remote_dep_initialized == 0);

    remote_dep_comm_params(context);
    parsec_communication_engine_up = 0;  /* we have communication capabilities */

    /* Do this first to give a chance to the communication engine to define
     * who this process is by setting the corresponding info in the
     * parsec_context.
     */
    if( NULL == parsec_comm_engine_init(context) ) {
        parsec_communication_engine_up = -1;
        parsec_warning("Communication engine failed to start. Additional information might be available in the corresponding error message");
        return PARSEC_ERR_NOT_FOUND;
    }

    if(parsec_param_comm_thread_multiple) {
        if( parsec_ce.capabilites.multithreaded ) {
            context->flags |= PARSEC_CONTEXT_FLAG_COMM_MT;
        }
        else if(parsec_param_comm_thread_multiple != -1) {
            parsec_warning("Requested multithreaded access to the communication engine, but the selected backend does not support it.\n"
                           "\t* PaRSEC will continue with the funneled communication engine model.\n");
        }
    }

    PARSEC_OBJ_CONSTRUCT(&dep_cmd_queue, parsec_dequeue_t);
    PARSEC_OBJ_CONSTRUCT(&dep_cmd_fifo, parsec_list_t);

    /* Build the condition used to drive the communication thread. */
    pthread_mutex_init( &comm_thread_mutex, NULL );
    pthread_cond_init( &comm_thread_condition, NULL );

    pthread_attr_init(&thread_attr);
    pthread_attr_setscope(&thread_attr, PTHREAD_SCOPE_SYSTEM);

    remote_dep_comm_profiling_init();

    /* From now on the communication capabilities are enabled */
    parsec_communication_engine_up = 1;
    if(context->nb_nodes == 1) {
        goto up_and_running;
    }

   /**
    * We need to synchronize with the newly spawned thread. We will use the
    * condition for this. If we lock the mutex prior to spawning the
    * communication thread, and then go in a condition wait, the communication
    * thread can lock the mutex, and then call condition signal. This ensures
    * proper synchronization. A similar mechanism will be used to turn the
    * communication thread on and off.
    */
    pthread_mutex_lock(&comm_thread_mutex);

    pthread_create(&dep_thread_id,
                   &thread_attr,
                   (void* (*)(void*))remote_dep_dequeue_main,
                   (void*)context);

    /* Wait until the communication thread signals it is awake. */
    pthread_cond_wait( &comm_thread_condition, &comm_thread_mutex );
  up_and_running:
    remote_dep_initialized = 1;  /* up and running */
    remote_dep_ce_init(context);

    return PARSEC_SUCCESS;
}

int
remote_dep_dequeue_fini(parsec_context_t* context)
{
    if( 0 == remote_dep_initialized ) return 0;

    /**
     * We suppose the disable function was called before. Then we will append a
     * shutdown command in the communication thread queue, and wake the
     * communication thread. Upon processing of the pending command the
     * communication thread will exit, we will be able to catch this by locking
     * the mutex. Once we know the communication thread is gone, cleaning up
     * will be straightforward.
     */
    if( 1 < parsec_communication_engine_up ) {
        dep_cmd_item_t* item = (dep_cmd_item_t*) calloc(1, sizeof(dep_cmd_item_t));
        PARSEC_OBJ_CONSTRUCT(item, parsec_list_item_t);
        void *ret;

        item->action = DEP_CTL;
        item->cmd.ctl.enable = -1;  /* turn off and return from the communication thread */
        item->priority = 0;
        parsec_dequeue_push_back(&dep_cmd_queue, (parsec_list_item_t*) item);

        /* I am supposed to own the lock. Wake the communication thread. */
        pthread_cond_signal(&comm_thread_condition);
        pthread_mutex_unlock(&comm_thread_mutex);
        pthread_join(dep_thread_id, &ret);
        assert((parsec_context_t*)ret == context);
    }

    assert(NULL == parsec_dequeue_pop_front(&dep_cmd_queue));
    PARSEC_OBJ_DESTRUCT(&dep_cmd_queue);
    assert(NULL == parsec_dequeue_pop_front(&dep_cmd_fifo));
    PARSEC_OBJ_DESTRUCT(&dep_cmd_fifo);
    remote_dep_initialized = 0;

    PARSEC_DEBUG_VERBOSE(10, parsec_debug_output, "Process has reshaped %zu tiles.", count_reshaping);
    (void)context;
    return 0;
}

/* The possible values for parsec_communication_engine_up are: 0 if no
 * communication capabilities are enabled, 1 if we are in a single node scenario
 * and the main thread will check the communications on a regular basis, 2 if
 * the order is enqueued but the thread is not yet on, and 3 if the thread is
 * running.
 */
int
remote_dep_dequeue_on(parsec_context_t* context)
{
    /* If we are the only participant in this execution, we should not have to
     * communicate with any other process. However, we might have to execute all
     * local data copies, which require the selected communication backend.
     */
    if( 0 >= parsec_communication_engine_up ) return -1;
    if( context->nb_nodes == 1 ) {
        /* There is no communication thread to wake up: whichever wait or test
         * call comes next drives the command queue from the main thread. Get
         * the engine ready here, the same way the communication thread does
         * when it is turned on, so that a parsec_taskpool_wait() or
         * parsec_taskpool_test() issued before any parsec_context_wait() finds
         * it ready too.
         */
        parsec_ce.enable(&parsec_ce);
        remote_dep_ce_reconfigure(context);
        parsec_remote_dep_reconfigure(context);
        return 1;
    }

    PARSEC_DEBUG_VERBOSE(20, parsec_comm_output_stream, "RDEP: comm engine signalled ON on process %d/%d",
                         context->my_rank, context->nb_nodes);

    /* At this point I am supposed to own the mutex */
    parsec_communication_engine_up = 2;
    pthread_cond_signal(&comm_thread_condition);
    pthread_mutex_unlock(&comm_thread_mutex);

    /* The waking up of the communication thread happen asynchronously, once the thread
     * receives the signal. At that point it acquires the comm_thread_mutex and set the
     * global variable parsec_communication_engine_up to 3.
     */

    /**
     * We need to wait for the communication thread to perform the backend setup
     * as it will fill-up my_rank on the context.
     */
    while( 3 != parsec_communication_engine_up ) sched_yield();

    (void)context;
    return 1;
}

int
remote_dep_dequeue_off(parsec_context_t* context)
{
    if(parsec_communication_engine_up < 2) return -1;  /* The start order has not been issued */

    dep_cmd_item_t* item = (dep_cmd_item_t*) calloc(1, sizeof(dep_cmd_item_t));
    PARSEC_OBJ_CONSTRUCT(item, parsec_list_item_t);
    item->action = DEP_CTL;
    item->cmd.ctl.enable = 0;  /* turn OFF the communication thread */
    item->priority = 0;
    /* wait until the communication thread is up and running */
    while( 3 != parsec_communication_engine_up ) sched_yield();
    PARSEC_DEBUG_VERBOSE(20, parsec_comm_output_stream, "RDEP: comm engine signalled OFF on process %d/%d",
                         context->my_rank, context->nb_nodes);
    parsec_dequeue_push_back(&dep_cmd_queue, (parsec_list_item_t*) item);

    /* wait until we own the PaRSEC communication synchronization mutex */
    pthread_mutex_lock(&comm_thread_mutex);
    assert( 1 == parsec_communication_engine_up );
    (void)context;  /* silence warning */

    return 0;
}

static void
remote_dep_comm_initialize_execution_stream(parsec_context_t *context)
{
    parsec_comm_es.th_id            = 0;  /* Pretend to be the master thread */
    parsec_comm_es.virtual_process  = context->virtual_processes[0];
    parsec_comm_es.rand_seed        = 0;  /* not random but not used either */
    parsec_comm_es.scheduler_object = NULL;
    parsec_comm_es.core_id          = -1;
    parsec_comm_es.socket_id        = -1;
    parsec_comm_es.next_task        = (parsec_task_t*)0xdeadbeef;  /* should not be NULL, but it should also never be used */
}

void* remote_dep_dequeue_main(parsec_context_t* context)
{
    int whatsup = 0;

    remote_dep_bind_thread(context);
    PARSEC_PAPI_SDE_THREAD_INIT();

    /* Now synchronize with the main thread */
    pthread_mutex_lock(&comm_thread_mutex);
    pthread_cond_signal(&comm_thread_condition);

#ifdef PARSEC_PROF_TRACE
    parsec_comm_es.es_profile = parsec_profiling_stream_init( 2*1024*1024, "Comm thread");
    parsec_profiling_set_default_thread(parsec_comm_es.es_profile);
#endif // PARSEC_PROF_TRACE

    /* This is the main loop. Wait until being woken up by the main thread, do
     * the communication engine until we get the OFF or FINI commands. Then
     * react to them.
     * However, the first time do the delayed initialization that could not have
     * been done before due to the lack of other component initialization.
     */

    while( -1 != whatsup ) {
        /* Let's wait until we are awaken */
        pthread_cond_wait(&comm_thread_condition, &comm_thread_mutex);

        PARSEC_DEBUG_VERBOSE(20, parsec_comm_output_stream, "RDEP: comm engine ON on process %d/%d",
                             context->my_rank, context->nb_nodes);

        /* The communication thread is owning the lock. */
        assert( parsec_communication_engine_up == 2 );

        parsec_ce.enable(&parsec_ce);
        remote_dep_ce_reconfigure(context);
        parsec_remote_dep_reconfigure(context);

        /* acknowledge the activation */
        parsec_communication_engine_up = 3;

        /* Check that we have the right memory pool pointers and update them if needed */
        if( parsec_comm_es.context_mempool != &(parsec_comm_es.virtual_process->context_mempool.thread_mempools[0]) ) {
            parsec_comm_es.context_mempool = &(parsec_comm_es.virtual_process->context_mempool.thread_mempools[0]);
            for(int pi = 0; pi <= MAX_PARAM_COUNT; pi++) {
                parsec_comm_es.datarepo_mempools[pi] = &(parsec_comm_es.virtual_process->datarepo_mempools[pi].thread_mempools[0]);
            }
            parsec_comm_es.dependencies_mempool = &(parsec_comm_es.virtual_process->dependencies_mempool.thread_mempools[0]);
        }

        whatsup = remote_dep_dequeue_nothread_progress(&parsec_comm_es, -1 /* loop till explicitly asked to return */);
        PARSEC_DEBUG_VERBOSE(20, parsec_comm_output_stream, "RDEP: comm engine OFF on process %d/%d",
                             context->my_rank, context->nb_nodes);
        parsec_communication_engine_up = 1;  /* went to sleep */
    }

    /* Release resources */
#if defined(PARSEC_PROF_TRACE)
    parsec_profiling_thread_fini();
#endif
    PARSEC_PAPI_SDE_THREAD_FINI();

    return (void*)context;
}

int remote_dep_dequeue_new_taskpool(parsec_taskpool_t* tp)
{
    if(!remote_dep_initialized) return 0;
    remote_dep_inc_flying_messages(tp);
    dep_cmd_item_t* item = (dep_cmd_item_t*)calloc(1, sizeof(dep_cmd_item_t));
    PARSEC_OBJ_CONSTRUCT(item, parsec_list_item_t);
    item->action = DEP_NEW_TASKPOOL;
    item->priority = 0;
    item->cmd.new_taskpool.tp = tp;
    parsec_dequeue_push_back(&dep_cmd_queue, (parsec_list_item_t*)item);
    return 1;
}

int
remote_dep_dequeue_delayed_dep_release(parsec_remote_deps_t *deps)
{
    if(!remote_dep_initialized) return 0;
    dep_cmd_item_t* item = (dep_cmd_item_t*)calloc(1, sizeof(dep_cmd_item_t));
    PARSEC_OBJ_CONSTRUCT(item, parsec_list_item_t);
    item->action = DEP_DTD_DELAYED_RELEASE;
    item->priority = 0;
    item->cmd.release.deps = deps;
    parsec_dequeue_push_back(&dep_cmd_queue, (parsec_list_item_t*)item);
    return 1;
}

int
remote_dep_dequeue_send(parsec_execution_stream_t* es, int rank,
                        parsec_remote_deps_t* deps)
{
    dep_cmd_item_t* item = (dep_cmd_item_t*) calloc(1, sizeof(dep_cmd_item_t));
    PARSEC_OBJ_CONSTRUCT(item, parsec_list_item_t);
    item->action   = DEP_ACTIVATE;
    item->priority = deps->max_priority;
    item->cmd.activate.peer             = rank;
    item->cmd.activate.task.source_deps = (remote_dep_datakey_t)deps;
    item->cmd.activate.task.output_mask = 0;
    item->cmd.activate.task.callback_fn = 0;
    item->cmd.activate.task.remote_memory_handle = NULL; /* we don't have it yet */
    item->cmd.activate.task.remote_callback_data = (remote_dep_datakey_t)NULL;

    /* if MPI is multithreaded do not thread-shift the send activate */
    if( parsec_comm_es.virtual_process->parsec_context->flags & PARSEC_CONTEXT_FLAG_COMM_MT ) {
        parsec_list_item_singleton(&item->pos_list); /* NOTE: this disables aggregation in MT cases. */
        remote_dep_nothread_send(es, &item);
    }
    else {
        parsec_dequeue_push_back(&dep_cmd_queue, (parsec_list_item_t*)item);
    }
    return 1;
}

/**
 * Make a local copy in the calling thread, from the value a copy holds.
 *
 * The source may live in device memory the engine cannot read, so the copy is
 * made from the one that holds the same value and is readable, pinned for the
 * duration, as remote_dep_nothread_memcpy() does.
 *
 * When @p pin_dst is set the destination is an existing host tile, which a
 * write-back may be overwriting. This thread may manage that accelerator, so it
 * does not wait for the transfer: it returns an error and the caller leaves the
 * copy to the communication thread. A destination nobody else sees yet needs no
 * pin.
 *
 * @return the return code of the engine's reshape, or an error if the copy was
 *         not made.
 */
static int remote_dep_inline_reshape(parsec_execution_stream_t *es,
                                     parsec_data_copy_t *dst, int pin_dst,
                                     const parsec_dep_type_description_t *layout,
                                     parsec_data_copy_t *src)
{
    int rc;

    if( pin_dst && !parsec_device_data_copy_try_pin_reader(dst) ) {
        return PARSEC_ERR_OUT_OF_RESOURCE;  /* an accelerator is writing back to it */
    }
    /* The source is held and read by the reshape, which looks for the copy that
     * holds its value where the engine can read it. */
    rc = parsec_reshape_copy(es, dst, src, layout);
    if( pin_dst ) {
        /* An existing tile was written: a new version of it (a new copy has its own, set by the caller) */
        if( 0 == rc ) parsec_data_mark_modified_from_copy(dst, src);
        parsec_device_data_copy_unpin_reader(dst);
    }
    return rc;
}

void parsec_remote_dep_memcpy(parsec_execution_stream_t* es,
                              parsec_taskpool_t* tp,
                              parsec_data_copy_t *dst,
                              parsec_data_copy_t *src,
                              parsec_dep_data_description_t* data)
{
    (void)parsec_remote_dep_memcpy_and_resume(es, tp, dst, src, data, NULL);
}

int parsec_remote_dep_memcpy_and_resume(parsec_execution_stream_t *es, parsec_taskpool_t *tp,
                                        parsec_data_copy_t *dst, parsec_data_copy_t *src,
                                        parsec_dep_data_description_t *data, parsec_task_t *task)
{
    assert( dst );
    /* if the communication engine supports multithread do the reshaping in place */
    if( parsec_ce.parsec_context->flags & PARSEC_CONTEXT_FLAG_COMM_MT ) {
        if( 0 == remote_dep_inline_reshape(es, dst, 1 /* a tile that may be written back to */,
                                           &data->local, src) ) {
            return PARSEC_HOOK_RETURN_DONE;
        }
    }

    PARSEC_DEBUG_VERBOSE(20, parsec_comm_output_stream,
                         "create MEMCPY request from %p to %p count %d",
                         PARSEC_DATA_COPY_GET_PTR(src) + data->local.from.displ,
                         PARSEC_DATA_COPY_GET_PTR(dst) + data->local.to.displ,
                         data->local.from.count);
    dep_cmd_item_t* item = (dep_cmd_item_t*)calloc(1, sizeof(dep_cmd_item_t));
    PARSEC_OBJ_CONSTRUCT(item, parsec_list_item_t);
    item->action = DEP_MEMCPY;
    item->priority = 0;
    item->cmd.memcpy.taskpool     = tp;
    item->cmd.memcpy.source       = src;
    item->cmd.memcpy.destination  = dst;
    item->cmd.memcpy.layout       = data->local;
    item->cmd.memcpy.resume       = task;

    PARSEC_DATA_COPY_RETAIN(src);
    remote_dep_inc_flying_messages(tp);

    parsec_dequeue_push_back(&dep_cmd_queue, (parsec_list_item_t*) item);
    return PARSEC_HOOK_RETURN_ASYNC;
}

/**
 * Allocate the buffer a remote dependency is received into.
 *
 * @param[in] arena the arena the buffer is allocated from.
 * @param[in] layout the declared receive. It sizes the buffer: local
 *            successors read the copy as this type, and the packed fallback
 *            is unpacked from it at its full packed size, however little the
 *            sender put on the wire.
 * @param[in] received the receive actually unpacked into the buffer when it
 *            differs from layout (the eager path takes a short or odd-sized
 *            payload as fewer elements, or as bytes), or NULL. The buffer
 *            holds it too, and the copy takes its datatype.
 * @param[in] preferred_device where to allocate, if possible.
 * @param[out] pinned 1 if the copy holds a reader the caller must hand back
 */
static inline parsec_data_copy_t*
remote_dep_copy_allocate(struct parsec_arena_s *arena, const parsec_dep_layout_t* layout,
                         const parsec_dep_layout_t* received,
                         int preferred_device, int *pinned)
{
    parsec_data_copy_t* dc;
    parsec_datatype_t dtt = layout->datatype;
    uint64_t arena_count, received_count;
    *pinned = 0;
    if( NULL == arena ) {
        assert(0 == layout->count);
        return NULL;
    }
    arena_count = parsec_dep_type_arena_count(arena, layout);
    if( NULL != received ) {
        received_count = parsec_dep_type_arena_count(arena, received);
        if( received_count > arena_count ) arena_count = received_count;
        dtt = received->datatype;
    }
    /* Go and allocate on the preferred device. If that fails, fall back and allocate a
     * copy on the main memory (device 0), and parsec will transfer the data as needed
     * for all tasks executing on acclerators.
     */
    dc = parsec_arena_get_new_copy(arena, arena_count, preferred_device, dtt);
    if( NULL == dc ) {
        return NULL;
    }
    if( PARSEC_DATATYPE_PACKED == layout->datatype ) {
        /* Packed bytes are not elements of the arena they are stored in: the
         * data is the bytes, which is how the unpack tells the successors the
         * size of what they receive (parsec_set_up_reshape_promise). */
        dc->original->span = layout->count;
    } else if( PARSEC_ARENA_AUTO == arena ) {
        /* AUTO: the arena counts in grains (and counts the displacement, see
         * parsec_dep_type_arena_count), the data spans the displacement it lands at,
         * then what it receives (count elements of their extent). A negative
         * displacement is not supported: it would put the data before the buffer. */
        ptrdiff_t lb = 0, extent = 0;
        if( (PARSEC_SUCCESS == parsec_type_extent(layout->datatype, &lb, &extent)) && (extent > 0) ) {
            const size_t displ = (layout->displ > 0) ? (size_t)layout->displ : 0;
            assert(layout->displ >= 0);
            dc->original->span = displ + layout->count * (size_t)extent;
            dc->original->auto_displ = displ;  /* where it lands, and where a forward of it starts */
            dc->original->auto_sized = 1;  /* sizes a forward of it: parsec_dep_type_complete */
        }
    }
    /* The network writes straight into this buffer, so it is being read from
     * the device's point of view for as long as the message is outstanding. */
    if( parsec_device_data_copy_pin_reader(dc) ) {
        *pinned = 1;
    } else {
        parsec_warning("Freshly allocated receive buffer %p has no memory to receive into.", dc);
    }
    /* don't use preferred_device, it might not be the location where the data copy resides */
    parsec_data_start_transfer_ownership_to_copy(dc->original, dc->device_index, PARSEC_FLOW_ACCESS_WRITE);
    if (dc->device_index != preferred_device) {
        PARSEC_DEBUG_VERBOSE(5, parsec_comm_output_stream, "RDEP:\tFail to allocate tile on device %d and instead allocate on device %d\n",
                             preferred_device, dc->device_index);
    }
    PARSEC_DEBUG_VERBOSE(5, parsec_comm_output_stream, "RDEP:\tMalloc new temporary tile [dev %d] copy %p size %" PRIu64 " arena count = %" PRIu64 " receive count = %" PRIu64 " span %zu displ = %" PRIi64 " %p",
                         dc->device_index, dc, arena->elem_size, arena_count, layout->count, dc->original->span, layout->displ, arena);
    return dc;
}

/**
 *
 * Allocate a new datacopy for a reshape.
 *
 * @param[in] data parsec_dep_type_description_t.
 * @param[in] source the copy that is reshaped, whose version the new one takes.
 * @return new datatcopy.
 */
static inline parsec_data_copy_t*
reshape_copy_allocate(parsec_dep_type_description_t* data, const parsec_data_copy_t *source)
{
    parsec_data_copy_t* dc;
    int pinned;

    dc = remote_dep_copy_allocate(data->arena, &data->to, NULL, 0  /* default device */, &pinned);
    /* The reshaped copy holds the value of the one it comes from, so it has
     * its version: whoever compares versions (or sends this one on) must not
     * see a value that went back in time. */
    if( (NULL != dc) && (NULL != source) ) dc->version = source->version;
    /* No message reads this one: it is filled and only then published to the
     * future, so nothing can observe it mid-fill. Whoever takes it over pins it
     * again, and a pin nobody hands back would keep the copy from ever being
     * reclaimed. */
    if( pinned ) parsec_device_data_copy_unpin_reader(dc);

    /* The copy is the valid one from the start, so that a consumer that runs
     * on an accelerator stages it in from the host once it is published. */
    parsec_data_transfer_ownership_to_copy(dc->original, 0, PARSEC_FLOW_ACCESS_WRITE);
    return dc;
}

/**
 * Allocate the buffer the data of output k of a remote dependency is received
 * into: a new copy, or for DTD the memory of the data collection when the
 * owner of the data can take the new version there
 * (parsec_dtd_recv_inplace_target). Either way the caller owns a reference
 * and, if pinned is set, the reader of the receive.
 */
static inline parsec_data_copy_t*
remote_dep_receive_allocate(parsec_remote_deps_t* deps, int k,
                            const parsec_dep_layout_t* received,
                            int preferred_device, int *pinned)
{
    parsec_dep_wire_description_t *wire = &deps->output[k].data.wire;
    parsec_data_copy_t *copy = NULL;

    *pinned = 0;
    if( PARSEC_TASKPOOL_TYPE_DTD == deps->taskpool->taskpool_type ) {
        uint64_t key = (uint64_t)deps->msg.locals[0].value<<32 | (1U<<k);
        copy = parsec_dtd_recv_inplace_target((parsec_dtd_taskpool_t*)deps->taskpool, key, k, wire, received,
                                              remote_dep_msg_version_get(&deps->msg, k), pinned);
    }
    parsec_remote_dep_count_statistic(NULL != copy ? PARSEC_REMOTE_DEP_STAT_RECV_IN_PLACE
                                                   : PARSEC_REMOTE_DEP_STAT_RECV_COPIED);
    if( NULL == copy ) {
        copy = remote_dep_copy_allocate(wire->arena, &wire->layout, received, preferred_device, pinned);
    }
    return copy;
}

/**
 *
 * Routine to fulfilled a reshape promise by the current thread when the
 * selected backend supports multithreaded access, or delegate the reshaping to
 * the communication thread otherwise.
 * Routine set as callback when initializing a future.
 *
 * @param[inout] future future for the reshaping, may be fulfilled by this call or
 * later on by the communication thread.
 * @param[in] in_data input arguments for the reshaping.
 * @param[in] es parsec_execution_stream_t.
 * @param[in] tp parsec_taskpool_t.
 * @param[in] task parsec_task_t.
 */
void parsec_local_reshape_cb(parsec_base_future_t *future, ... )
{
    void **in_data;
    parsec_execution_stream_t *es;
    parsec_task_t *task;

    va_list ap;
    va_start(ap, future);
    in_data = va_arg(ap, void**);
    es = va_arg(ap, parsec_execution_stream_t*);
    task = va_arg(ap, parsec_task_t*);
    va_end(ap);

    parsec_reshape_promise_description_t *dt = (parsec_reshape_promise_description_t*)*in_data;
    parsec_taskpool_t* tp = (task != NULL) ? task->taskpool: NULL;

#if defined(PARSEC_DEBUG) || defined(PARSEC_DEBUG_NOISIER)
    char task_string[MAX_TASK_STRLEN]="INLINE REMOTE";
    if(task != NULL)
        (void)parsec_task_snprintf(task_string, MAX_TASK_STRLEN, task);
#endif

#if defined(PARSEC_DEBUG) || defined(PARSEC_DEBUG_NOISIER)
    uintptr_t type_id_src = 0;
    uintptr_t type_id_dst = 0;
    int src_pack_size=0, dst_pack_size=0;
    if(dt->local->from.datatype != PARSEC_DATATYPE_NULL) {
        type_id_src = (uintptr_t)dt->local->from.datatype;
        if( NULL != parsec_ce.pack_size ) {
            parsec_ce.pack_size(&parsec_ce, dt->local->from.count, dt->local->from.datatype, &src_pack_size);
        }
    }
    if(dt->local->to.datatype != PARSEC_DATATYPE_NULL) {
        type_id_dst = (uintptr_t)dt->local->to.datatype;
        if( NULL != parsec_ce.pack_size ) {
            parsec_ce.pack_size(&parsec_ce, dt->local->to.count, dt->local->to.datatype, &dst_pack_size);
        }
    }
    /* Unpacking fewer bytes than the receiver declares is a padded receive
     * (see parsec_set_up_reshape_promise), not a mismatch */
    if( (src_pack_size != dst_pack_size) &&
        !((PARSEC_DATATYPE_PACKED == dt->local->from.datatype) && (src_pack_size < dst_pack_size)) ) {
        parsec_warning("parsec_local_reshape: reshape requested between dtt with different packed size fut %p dtt [0x%" PRIxPTR " = sz(%d) -> 0x%" PRIxPTR " = sz(%d)]",
                         future,
                         type_id_src, src_pack_size,
                         type_id_dst, dst_pack_size);
    }
#endif


    /* If the selected backend is multithreaded, do not thread-shift the reshape. */
    if( (es->virtual_process->parsec_context->flags & PARSEC_CONTEXT_FLAG_COMM_MT)
            || (tp == NULL && task == NULL)/* || I AM COMM THREAD */)
    {
        parsec_data_copy_t *reshape_data = reshape_copy_allocate(dt->local, dt->data);

        PARSEC_DEBUG_VERBOSE(2, parsec_debug_output,
                             "th%d RESHAPE_PROMISE COMPLETED COMP-THREAD to [%p:0x%" PRIxPTR " -> %p:0x%" PRIxPTR "] for %s fut %p",
                             es->th_id, dt->data, type_id_src,
                             reshape_data, type_id_dst, task_string, future);

        /* Nobody else sees reshape_data before the future is set */
        if( 0 != remote_dep_inline_reshape(es, reshape_data, 0, dt->local, dt->data) ) {
            parsec_fatal("Data reshaping failed: the source and destination layouts do not hold the same data");
        }
        /* A reshaped copy holds the value of its source in another layout, so it
         * is the same version of it. It lives in a data of its own, so its
         * version is only ever compared with the other copies of that data. */
        reshape_data->version = dt->data->version;

        parsec_future_set(future, reshape_data);

#if defined(PARSEC_DEBUG_NOISIER)
        parsec_atomic_fetch_add_int64(&count_reshaping,1);
#endif
        return;
    }

    PARSEC_DEBUG_VERBOSE(4, parsec_debug_output,
                         "th%d RESHAPE_PROMISE TRIGGERED to [%p:0x%" PRIxPTR " -> ...:0x%" PRIxPTR "] for %s fut %p",
                         es->th_id, dt->data, type_id_src,
                         type_id_dst, task_string, future);

    dep_cmd_item_t* item = (dep_cmd_item_t*)calloc(1, sizeof(dep_cmd_item_t));
    PARSEC_OBJ_CONSTRUCT(item, parsec_list_item_t);
    item->action = DEP_MEMCPY_RESHAPE;
    item->priority = 0;
    item->cmd.memcpy.taskpool    = tp;
    item->cmd.memcpy.source      = dt->data;
    item->cmd.memcpy.destination = NULL;
    item->cmd.memcpy.layout      = *(dt->local);

    item->cmd.memcpy_reshape.future = (parsec_datacopy_future_t *)future;
    item->cmd.memcpy_reshape.dt = dt;
    item->cmd.memcpy_reshape.task = task;

    remote_dep_inc_flying_messages(tp);
    parsec_dequeue_push_back(&dep_cmd_queue, (parsec_list_item_t*) item);
}

/**
 * The wire is one per payload, and every local successor that reads it has its
 * own idea of what it receives: this joins what a successor receives to what
 * the successors seen so far receive.
 *
 * It would not make sense to receive different amounts, but it is legal to
 * receive them with different type signatures. The join is:
 * - the same datatype: the longest receive, whatever the order the successors
 *   come in (a successor with fewer elements reads the head of what the others
 *   receive);
 * - different datatypes: the type signature is ignored, and the data is
 *   received as bytes (PARSEC_DATATYPE_PACKED) of the entire length of the
 *   incoming data, each successor unpacking what it declares from them. An
 *   AUTO receive spans exactly the payload while the others span what their
 *   arena gives, so those two cannot share one copy either, whatever their
 *   datatypes. Nor can successors that want the data at different places in
 *   their buffer (different displacements).
 *
 * @param[inout] wire what this successor receives; what all of them receive on return
 * @param[in] seen what the previous successors receive; a NULL layout datatype if none
 * @param[in] incoming_bytes the size of the payload when the sender told it, 0 if not
 * @return 1 if the join is the packed bytes: there is no need to look at the other successors
 */
static inline int
remote_dep_wire_join(parsec_dep_wire_description_t *wire,
                     const parsec_dep_wire_description_t *seen,
                     uint64_t incoming_bytes)
{
    if( PARSEC_DATATYPE_NULL == seen->layout.datatype ) return 0;  /* the first one */

    if( (seen->layout.datatype != wire->layout.datatype) ||
        ((PARSEC_ARENA_AUTO == seen->arena) != (PARSEC_ARENA_AUTO == wire->arena)) ||
        (seen->layout.displ != wire->layout.displ) ) {
        int dsize = 0;
        if( 0 != incoming_bytes ) {
            dsize = (int)incoming_bytes;
        } else {
            parsec_ce.pack_size(&parsec_ce, wire->layout.count, wire->layout.datatype, &dsize);
        }
        wire->forward.count = wire->layout.count = dsize;
        wire->forward.datatype = wire->layout.datatype = PARSEC_DATATYPE_PACKED;
        /* The packed bytes start the buffer: each successor's displacement
         * is where its unpack puts them (parsec_set_up_reshape_promise). */
        wire->forward.displ = wire->layout.displ = 0;
        return 1;
    }
    if( seen->layout.count > wire->layout.count ) {
        *wire = *seen;
    }
    return 0;
}

#define is_inplace(ctx,dep) NULL
#define is_read_only(ctx,dep) NULL

/**
 * This function is called from the task successors iterator. It exists for a
 * single purpose: to retrieve the datatype involved with the operation. Thus,
 * once a datatype has been successfully retrieved it must cancel the iterator
 * progress in order to return ASAP the datatype to the communication engine.
 */
static parsec_ontask_iterate_t
remote_dep_comm_retrieve_datatype(parsec_execution_stream_t *eu,
                                 const parsec_task_t *newcontext,
                                 const parsec_task_t *oldcontext,
                                 const parsec_dep_t* dep,
                                 parsec_dep_data_description_t* out_data,
                                 int src_rank, int dst_rank, int dst_vpid,
                                 data_repo_t *successor_repo, parsec_key_t successor_repo_key,
                                 void *param)
{
    (void)eu; (void)oldcontext; (void)dst_vpid; (void)newcontext; (void)out_data;
    (void)successor_repo; (void) successor_repo_key;
    if( dst_rank != eu->virtual_process->parsec_context->my_rank )
        return PARSEC_ITERATE_CONTINUE;

    parsec_remote_deps_t *deps               = (parsec_remote_deps_t*)param;
    struct remote_dep_output_param_s* output = &deps->output[dep->dep_datatype_index];
    const parsec_task_class_t* fct           = newcontext->task_class;
    uint32_t flow_mask                       = (1U << dep->flow->flow_index) | 0x80000000;  /* in flow */

    /* what the successors seen so far receive */
    parsec_dep_wire_description_t old_wire = output->data.wire;

    /* A successor with no accelerator incarnation reads this data in main
     * memory whatever its affinity says, and once one of them has asked for it
     * there, none of the others gets to move it onto a device: they can all
     * stage it in from main memory, while none of them can read it back out of
     * an accelerator this one cannot address. Where a task class can run is a
     * property of the class alone, so settle it as soon as the successor is
     * known, ahead of every path below that leaves early.
     */
    if( !PARSEC_DEV_IS_GPU(parsec_task_class_device_types(fct)) ) {
        output->data.preferred_device = -1;
    }

    /* Extract the datatype, count and displacement from the target task. Its
     * get_datatype() reads the size of the incoming payload, which the
     * properties of the dependency can use (dep_ctx->incoming_bytes), in
     * output->data.incoming_bytes, set by remote_dep_get_datatypes(). */
    fct->get_datatype(eu, newcontext, oldcontext, &flow_mask, &output->data);
#if defined(PARSEC_DEBUG_NOISIER)
    if( (0 != output->data.incoming_bytes) && (0 != output->data.wire.layout.count) ) {
        /* A successor may read only the head of the payload, whatever datatype
         * it reads it with (a multi-size broadcast sends every receiver the
         * longest version). A receiver that declares more than the sender
         * packed gets a buffer larger than the data: this is how applications
         * pad receives for data whose size is only known at run time (and
         * what a count computed from dep_ctx->incoming_bytes avoids), but it
         * can also be a mistake in the dependency. Report it at debug level only: a warning per receive
         * is costly and noisy for the intended use. */
        int dsize = 0;
        if( (PARSEC_SUCCESS == parsec_ce.pack_size(&parsec_ce, output->data.wire.layout.count,
                                                   output->data.wire.layout.datatype, &dsize)) &&
            (dsize > 0) && ((size_t)dsize > output->data.incoming_bytes) ) {
            char tmp[MAX_TASK_STRLEN];
            PARSEC_DEBUG_VERBOSE(10, parsec_comm_output_stream,
                                 "RDEP: %s declares %d bytes (%" PRIu64 " elements) on flow %s, but the sender packed only %zu bytes:"
                                 " the receive buffer is larger than the data",
                                 parsec_task_snprintf(tmp, MAX_TASK_STRLEN, newcontext), dsize,
                                 output->data.wire.layout.count, dep->flow->name, output->data.incoming_bytes);
        }
    }
#endif  /* defined(PARSEC_DEBUG_NOISIER) */
    /* Checking PARSEC_HOOK_RETURN_DONE == fct->get_datatype and setting
     * output->data to *out_data is no longer valid.
     * Now, send operation can rely on the datacopy dtt,
     * thus, the send data (which would be contained on out_data)
     * can not be retrieved during iterate successors.
     * In PARSEC_HOOK_RETURN_DONE != fct->get_datatype,
     * most probably this is a CTL flow, and when returning PARSEC_HOOK_RETURN_DONE
     * output->data is set to the appropriate parameters (CTL info).
     * Otherwise, we should assert but can't distinguish if it was CTL or error.
     */
//    if( PARSEC_HOOK_RETURN_DONE == fct->get_datatype(eu, newcontext, &flow_mask, &output->data) ) {
//        /* something is wrong, we are unable to extract the expected datatype
//         from the receiver task. At this point it is difficult to stop the
//         algorithm, so let's assume the send datatype is to be used instead.*/
//         output->data = *out_data;
//    }


    parsec_data_t* data_arena = is_read_only(oldcontext, dep);
    if(NULL == data_arena) {
        output->deps_mask &= ~(1U << dep->dep_index); /* unmark all data that are RO we already hold from previous tasks */
    } else {
        output->deps_mask |= (1U << dep->dep_index); /* mark all data that are not RO */
        data_arena = is_inplace(oldcontext, dep);  /* Can we do it inplace */
    }
    output->data.data = NULL;

    if( deps->max_priority < newcontext->priority ) deps->max_priority = newcontext->priority;
    deps->incoming_mask |= (1U << dep->dep_datatype_index);
    deps->root           = src_rank;

    if(output->data.wire.layout.count == 0) {
        /* control dep */
        return PARSEC_ITERATE_STOP;
    }
    if(PARSEC_DATATYPE_NULL == output->data.wire.layout.datatype) {
        parsec_fatal("Retrieving the datatype for flow %s of task class %s [dep_datatype_index %x] "
                     "found count=%d, but the datatype is NULL. Forgetting to set the "
                     "arena_datatypes in a PTG taskpool is usually the root cause.",
                     (NULL != dep->flow->name) ? dep->flow->name : "<unnamed>",
                     newcontext->task_class->name, dep->dep_datatype_index,
                     output->data.wire.layout.count);
    }
    /* The wire is one per payload: what this successor receives is joined to
     * what the previous ones receive. */
    if( remote_dep_wire_join(&output->data.wire, &old_wire, output->data.incoming_bytes) ) {
#if defined(PARSEC_DEBUG_NOISIER)
        PARSEC_DEBUG_VERBOSE(30, parsec_comm_output_stream,
            "RDEP: retrieve dtt for %s [dep_datatype_index %x] DTT: old 0x%" PRIxPTR " new 0x%" PRIxPTR " --> PACKED",
            newcontext->task_class->name, dep->dep_datatype_index,
            (uintptr_t)old_wire.layout.datatype, (uintptr_t)output->data.wire.layout.datatype);
#endif
        /* Packed bytes are unpacked into a copy in main memory whoever
         * reads them (see reshape_copy_allocate), so that is where they
         * have to land. Settling it for the whole dependency here also
         * speaks for the successors this return leaves unvisited.
         */
        output->data.preferred_device = -1;
        return PARSEC_ITERATE_STOP;
    }
#if defined(PARSEC_DEBUG_NOISIER)
    {
        PARSEC_DEBUG_VERBOSE(30, parsec_comm_output_stream,
                "RDEP: retrieve dtt for %s [dep_datatype_index %x] DTT: old 0x%" PRIxPTR " new 0x%" PRIxPTR " --> CONTINUE",
                newcontext->task_class->name, dep->dep_datatype_index,
                (uintptr_t)old_wire.layout.datatype, (uintptr_t)output->data.wire.layout.datatype);
    }
#endif
    /* Predict where the incoming temporary should be located, by using the data_affinity.
     * This only works is the task affinity is linked to the output location of the task, which
     * is mostly true for owner-compute type of algorithms.
     */
    if( -1 != output->data.preferred_device ) {
        output->data.preferred_device = 0;
        if( NULL != fct->data_affinity ) {
            parsec_data_ref_t dref;
            fct->data_affinity(newcontext, &dref);
            if(NULL != dref.dc->data_of_key) {
                parsec_data_t* data = dref.dc->data_of_key(dref.dc, dref.key);
                output->data.preferred_device = (-1 != data->preferred_device) ?
                                                data->preferred_device : data->owner_device;
            }
        }
    }
    return PARSEC_ITERATE_CONTINUE;
}

/**
 * Whether count elements of dtt are contiguous in order: each element is (see
 * parsec_type_contiguous_in_order()) and, when there are several, the next
 * one starts where the previous one ends (extent == size). The first N bytes
 * of a message received as (count, dtt) are then the first N bytes of the
 * buffer, and int8 x N describes them. A backend that cannot tell gives "no".
 */
static int
remote_dep_type_contiguous_in_order(parsec_datatype_t dtt, uint64_t count)
{
    int size;
    ptrdiff_t lb, extent;

    if( PARSEC_SUCCESS != parsec_type_contiguous_in_order(dtt) ) return 0;
    if( count <= 1 ) return 1;
    return (PARSEC_SUCCESS == parsec_type_size(dtt, &size)) &&
           (PARSEC_SUCCESS == parsec_type_extent(dtt, &lb, &extent)) &&
           ((ptrdiff_t)size == extent);
}

/**
 * Describe the message that actually arrived, so a broadcast hop can forward
 * that and nothing else.
 *
 * layout stays the declared receive: the buffer is sized from it and local
 * successors read the copy as that type. forward becomes the message to
 * forward (it is layout until this adapts it). A payload as long as the declared
 * receive, or longer, is not adapted: by rendezvous a longer one is illegal
 * MPI, and the eager path (remote_dep_comm_recv_activate()) truncates it to
 * the declared receive.
 *
 * A shorter payload is described as follows.
 * - If the declared receive is contiguous in order, the payload is the first
 *   received_bytes of the buffer, and the message is int8 of that length,
 *   whether or not it ends on an element boundary.
 *   remote_dep_comm_get_start() posts the matching int8 receive over the
 *   whole declared span when the parent is a forwarder, so both ends of a
 *   forwarded hop use int8. Each end decides from its own receive type and
 *   the payload size alone, so two ranks that declare different types for
 *   the flow agree as long as both types are contiguous in order and the
 *   payload fills neither. A receive
 *   straight from the root keeps the declared type, since the root's type is
 *   not known here.
 * - Otherwise, when it is a whole number of elements, the message is that
 *   many elements of the declared datatype (a shorter count, not a new type):
 *   the receive filled exactly its first elements, and a child that declared
 *   the same type receives them as a prefix of its own receive.
 * - Otherwise the typemap scattered the payload over the buffer, no
 *   (datatype, count) pair describes just those bytes, and forward is left as
 *   the full declared receive.
 *
 * Left as it was: a payload that ends inside an element of a type that is not
 * contiguous in order is laid out differently by eager and by rendezvous, and
 * ranks that declared different types can still pair int8 with a typed receive.
 * Forwards read the buffer at forward.displ, where the payload landed.
 *
 * @return 1 if forward was adapted, 0 if it is left as it was.
 */
static inline int
remote_dep_adapt_to_received(parsec_dep_wire_description_t* wire, uint64_t received_bytes)
{
    int elem_pack = 0;
    uint64_t declared_bytes;

    if( 0 == received_bytes || 0 == wire->layout.count ) return 0;  /* control flow */
    /* Without MPI this is also PACKED, which no size query knows: keep the
     * full forward. */
    if( PARSEC_DATATYPE_NULL == wire->layout.datatype ) return 0;
    if( (PARSEC_SUCCESS != parsec_ce.pack_size(&parsec_ce, 1, wire->layout.datatype, &elem_pack))
        || (elem_pack <= 0) ) return 0;

    declared_bytes = (uint64_t)elem_pack * wire->layout.count;
    if( received_bytes >= declared_bytes ) return 0;

    if( remote_dep_type_contiguous_in_order(wire->layout.datatype, wire->layout.count) ) {
        wire->forward.datatype = parsec_datatype_int8_t;
        wire->forward.count    = received_bytes;
        return 1;
    }
    if( 0 == (received_bytes % (uint64_t)elem_pack) ) {
        wire->forward.datatype = wire->layout.datatype;
        wire->forward.count    = received_bytes / (uint64_t)elem_pack;
        return 1;
    }
    return 0;
}

/**
 * Retrieve the datatypes involved in this communication. In addition the flag
 * PARSEC_ACTION_RECV_INIT_REMOTE_DEPS set the priority to the maximum priority
 * of all the children.
 */
static int
remote_dep_get_datatypes(parsec_execution_stream_t* es,
                         parsec_remote_deps_t* origin,
                         int storage_id, int *position)
{
    uint32_t i, j, k, local_mask = 0;

    assert(NULL == origin->taskpool);
    origin->taskpool = parsec_taskpool_lookup(origin->msg.taskpool_id);
    if( NULL == origin->taskpool )
        return -1; /* the taskpool doesn't exist yet locally */

    /* This function is divided into DTD and PTG's logic */
    if( PARSEC_TASKPOOL_TYPE_DTD == origin->taskpool->taskpool_type ) {
        parsec_dtd_taskpool_t *dtd_tp = NULL;
        parsec_dtd_task_t *dtd_task = NULL;

        dtd_tp = (parsec_dtd_taskpool_t *)origin->taskpool;

        /* if( NULL == task.task_class ), this case will be taken care of automatically */

        /* We need to convert from a dep_datatype_index mask into a dep_index
         * mask. However, in order to be able to use the above iterator we need to
         * be able to identify the dep_index for each particular datatype index, and
         * call the iterate_successors on each of the dep_index sets.
         */
        int return_defer = 0;
        for(k = 0; origin->msg.output_mask>>k; k++) {
            if(!(origin->msg.output_mask & (1U<<k))) continue;

            uint64_t key = (uint64_t)origin->msg.locals[0].value<<32 | (1U<<k);

            parsec_key_handle_t kh;
            parsec_hash_table_lock_bucket_handle(dtd_tp->task_hash_table, (parsec_key_t)key, &kh);
            dtd_task = parsec_dtd_find_task( dtd_tp, key );

            if( NULL == dtd_task ) {
                return_defer = 1;

                /* AM buffers are reused by the comm engine once the activation
                 * has been conveyed to upper layer. In case of DTD we might receive msg to
                 * activate a task that the local node (the recipient of the activation)
                 * have not discovered yet. In that case we need to store the buffer,
                 * but note, we only need to store it the first time we are receiving this
                 * activation. PARSEC_DTD_SKIP_SAVING indicates whether this is the first
                 * time or not. Since, this function is called from other places (when
                 * we later try to activate a task for which we have already received
                 * an activation for) we do not need to store the buffer and we send
                 * PARSEC_DTD_SKIP_SAVING as an indicator of that.
                 */
                if( storage_id != PARSEC_DTD_SKIP_SAVING) {
                    char* packed_buffer;
                    /* Copy the short data to some temp storage */
                    packed_buffer = malloc(origin->msg.length);
                    /* the caller already added the *position input to eager_msg */
                    memcpy(packed_buffer, origin->eager_msg, origin->msg.length);
                    *position += origin->msg.length;  /* move to the next order */
                    origin->taskpool = (parsec_taskpool_t*)packed_buffer;  /* temporary storage */
                }
                parsec_dtd_track_remote_dep( dtd_tp, key, origin );
            }

            parsec_hash_table_unlock_bucket_handle(dtd_tp->task_hash_table, &kh);

            if(return_defer) {
                return -2;
            }
            PARSEC_DEBUG_VERBOSE(20, parsec_comm_output_stream, "RDEP:\tRetrieve datatype with mask 0x%x (remote_dep_get_datatypes)", (1U<<k));
            origin->msg.task_class_id = dtd_task->super.task_class->task_class_id;
            origin->output[k].data.wire.forward.datatype = origin->output[k].data.wire.layout.datatype = PARSEC_DATATYPE_NULL;
            origin->output[k].data.incoming_bytes = 0;
            /* Default incoming temporaries to main memory. Some paths in the
             * iterator below return early, notably the packed fallback for
             * mixed receive datatypes, and must not inherit a stale placement
             * hint from a recycled remote_deps item. */
            origin->output[k].data.preferred_device = 0;
            dtd_task->super.task_class->iterate_successors(es, (parsec_task_t *)dtd_task,
                                               (1U<<k),
                                               remote_dep_comm_retrieve_datatype,
                                               origin);
        }
    } else {
        parsec_task_t task;
        uint32_t idx;
        uint32_t *data_sizes = (uint32_t*)origin->eager_msg;

        task.taskpool   = origin->taskpool;
        task.priority = 0;  /* unknown yet */
        task.task_class = task.taskpool->task_classes_array[origin->msg.task_class_id];
        for(i = 0; i < task.task_class->nb_flows;
            task.data[i].data_in = task.data[i].data_out = NULL,
            task.data[i].source_repo_entry = NULL,
            task.data[i].source_repo = NULL, i++);

        for(i = 0; i < task.task_class->nb_locals; i++)
            task.locals[i] = origin->msg.locals[i];

        /* We need to convert from a dep_datatype_index mask into a dep_index
         * mask. However, in order to be able to use the above iterator we need to
         * be able to identify the dep_index for each particular datatype index, and
         * call the iterate_successors on each of the dep_index sets.
         *
         * The activation output_mask is a propagation mask, not a compact list of
         * payloads for this rank. It can contain bits for dependencies that must
         * continue through the remote-dependency tree but that this process will
         * not consume locally. The eager header, on the other hand, carries byte
         * sizes in payload order: data_sizes[0] is the number of reserved slots
         * and data_sizes[1..] contains meaningful sizes only for non-control data
         * actually sent to this rank.
         *
         * This means data_sizes[] must not be indexed by the output_mask bits. We
         * still have to set data.incoming_bytes before iterate_successors(), because
         * get_datatype() may need the remote size to build the local receive
         * datatype. When no payload entry remains, incoming_bytes is set to zero for
         * this propagation-only candidate. A non-zero size is consumed only if
         * the iterator finds a local non-control dependency.
         * remote_dep_comm_retrieve_datatype() records that by adding the dependency
         * bit to incoming_mask, while a control dependency is identified by a zero
         * layout.count. Only then can idx advance to the next payload size.
         */
        for(k = idx = 0; origin->msg.output_mask>>k; k++) {
            remote_dep_datakey_t incoming_mask;

            if(!(origin->msg.output_mask & (1U<<k))) continue;
            for(local_mask = i = 0; NULL != task.task_class->out[i]; i++ ) {
                if(!(task.task_class->out[i]->flow_datatype_mask & (1U<<k))) continue;
                for(j = 0; NULL != task.task_class->out[i]->dep_out[j]; j++ )
                    if(k == task.task_class->out[i]->dep_out[j]->dep_datatype_index)
                        local_mask |= (1U << task.task_class->out[i]->dep_out[j]->dep_index);
                if( 0 != local_mask ) break;  /* we have our local mask, go get the datatype */
            }

            origin->output[k].data.wire.forward.datatype = origin->output[k].data.wire.layout.datatype = PARSEC_DATATYPE_NULL;
            origin->output[k].data.wire.forward.count = origin->output[k].data.wire.layout.count = 0;
            /* Default incoming temporaries to main memory. Some paths in the
             * iterator below return early, notably the packed fallback for
             * mixed receive datatypes, and must not inherit a stale placement
             * hint from a recycled remote_deps item. */
            origin->output[k].data.preferred_device = 0;
            assert(idx <= data_sizes[0]);
            /* The size of the payload is an input of get_datatype() (its own
             * field, which no successor overwrites); keep it also for
             * remote_dep_adapt_to_received() below. */
            uint32_t received_bytes = (idx < data_sizes[0]) ? data_sizes[idx+1] : 0;
            origin->output[k].data.incoming_bytes = received_bytes;
            PARSEC_DEBUG_VERBOSE(20, parsec_comm_output_stream,
                                 "RDEP:\tRetrieve datatype with mask 0x%x (remote_dep_get_datatypes) remote size %u",
                                 local_mask, received_bytes);
            incoming_mask = origin->incoming_mask;
            task.task_class->iterate_successors(es, &task,
                                                local_mask,
                                                remote_dep_comm_retrieve_datatype,
                                                origin);
            if( (origin->incoming_mask & ~incoming_mask & (1U<<k)) &&
                (0 != origin->output[k].data.wire.layout.count) ) {
                assert(idx < data_sizes[0]);
                remote_dep_adapt_to_received(&origin->output[k].data.wire, received_bytes);
                /* The data lands at layout.displ: forward from there. */
                origin->output[k].data.wire.forward.displ = origin->output[k].data.wire.layout.displ;
                idx++;
            } else {
                origin->output[k].data.wire.forward.count = 0;
                origin->output[k].data.incoming_bytes = 0;
            }
        }
        assert(idx <= data_sizes[0]);
    }

    /**
     * At this point the msg->output_mask contains the root mask, and should be
     * keep as is and be propagated down the communication pattern. On the
     * origin->incoming_mask we have the mask of all local data to be retrieved
     * from the predecessor.
     */
    origin->outgoing_mask = origin->incoming_mask;  /* safekeeper */
    return 0;
}

/**
 * Trigger the local reception of a remote task data. Upon completion of all
 * pending receives related to a remote task completion, we call the
 * release_deps to enable all local tasks and then start the activation
 * propagation.
 */
static parsec_remote_deps_t*
remote_dep_release_incoming(parsec_execution_stream_t* es,
                            parsec_remote_deps_t* origin,
                            remote_dep_datakey_t complete_mask)
{
    parsec_task_t task;
    const parsec_flow_t* target;
    int i, pidx;
    uint32_t action_mask = 0;

    /* The successors of all the outputs of a flow read the one copy the task
     * holds for that flow (task.data[] below). A flow whose dependencies to
     * this process declare different remote types sends one payload per type.
     * When several of them complete together (in the activation message),
     * release them in turns of at most one output per flow, as they would be
     * one by one after a rendezvous. */
    {
        const parsec_task_class_t* tc = origin->taskpool->task_classes_array[origin->msg.task_class_id];
        remote_dep_datakey_t first_mask = 0;
        uint32_t flows = 0;
        for(i = 0; complete_mask>>i; i++) {
            if( !((1U<<i) & complete_mask) ) continue;
            pidx = 0;
            while( !((1U<<i) & tc->out[pidx]->flow_datatype_mask) ) {
                pidx++;
                assert(NULL != tc->out[pidx]);
            }
            if( flows & (1U<<pidx) ) continue;  /* this flow has an output in this turn already */
            flows |= (1U<<pidx);
            first_mask |= (1U<<i);
        }
        if( first_mask != complete_mask ) {
            origin = remote_dep_release_incoming(es, origin, first_mask);
            assert(NULL != origin);  /* the outputs of the next turns are still incoming */
            return remote_dep_release_incoming(es, origin, complete_mask ^ first_mask);
        }
    }

    /* Update the mask of remaining dependencies to avoid releasing the same outputs twice */
    assert((origin->incoming_mask & complete_mask) == complete_mask);
    origin->incoming_mask ^= complete_mask;

    /* Once everything is received, release_deps() below hands the data to the
     * local successors, and they may run and complete, taking the last pending
     * action of the taskpool with them, before this thread gets to give back
     * the references the engine holds on the data it received (at the end of
     * this function). parsec_taskpool_wait() would then return while a copy
     * received for the taskpool is still held, and its memory would go back to
     * its arena only after. Keep the taskpool busy until then. */
    parsec_taskpool_t *held_taskpool = NULL;
    if( 0 == origin->incoming_mask ) {
        held_taskpool = origin->taskpool;
        remote_dep_inc_flying_messages(held_taskpool);
    }

    task.taskpool = origin->taskpool;
    task.task_class = task.taskpool->task_classes_array[origin->msg.task_class_id];
    task.priority = origin->priority;
    for(i = 0; i < task.task_class->nb_locals;
        task.locals[i] = origin->msg.locals[i], i++);
    for(i = 0; i < task.task_class->nb_flows;
        task.data[i].data_in = task.data[i].data_out = NULL, task.data[i].source_repo_entry = NULL, task.data[i].source_repo = NULL, i++);
    task.repo_entry = NULL;
    /* Nothing but the fields above is set: say so to whoever looks at the task */
    task.status = PARSEC_TASK_STATUS_PARTIAL;

    for(i = 0; complete_mask>>i; i++) {
        assert(i < MAX_PARAM_COUNT);
        if( !((1U<<i) & complete_mask) ) continue;
        pidx = 0;
        target = task.task_class->out[pidx];
        while( !((1U<<i) & target->flow_datatype_mask) ) {
            target = task.task_class->out[++pidx];
            assert(NULL != target);
        }
        PARSEC_DEBUG_VERBOSE(20, parsec_debug_output, "RDEP:\tDATA %p(%s) released from %p[%d] flow idx %d",
                origin->output[i].data.data, target->name, origin, i, target->flow_index);
        task.data[target->flow_index].source_repo = NULL;
        task.data[target->flow_index].source_repo_entry = NULL;
        task.data[target->flow_index].data_in   = origin->output[i].data.data;
        task.data[target->flow_index].data_out  = origin->output[i].data.data;
        if( NULL != origin->output[i].data.data ) {  /* nothing for control flows */
            /* The data has been fully received, mark the copy accordingly */
            task.data[target->flow_index].data_in->coherency_state = PARSEC_DATA_COHERENCY_OWNED;
            task.data[target->flow_index].data_in->flags &= ~PARSEC_DATA_FLAG_TRANSIT;  /* not in transit anymore */
            task.data[target->flow_index].data_in->data_transfer_status = PARSEC_DATA_STATUS_COMPLETE_TRANSFER;
            /* The copy holds the value the sender had, at the version it had. */
            if( PARSEC_TASKPOOL_TYPE_DTD == origin->taskpool->taskpool_type ) {
                uint32_t version = remote_dep_msg_version_get(&origin->msg, i);
                if( REMOTE_DEP_VERSION_UNKNOWN != version )
                    task.data[target->flow_index].data_in->version = version;
            }
        }
    }

#ifdef PARSEC_DIST_COLLECTIVES
    /* A PTG activation rebuilds the propagation tree out of the task's
     * successors; a DTD one cannot, and instead forwards the destination set it
     * was handed. Either way we owe the peers below us an activation. */
    int propagates = (PARSEC_TASKPOOL_TYPE_PTG == origin->taskpool->taskpool_type)
                  || (0 != origin->msg.bcast_mask);

    /* Corresponding comment below on the propagation part */
    if(0 == origin->incoming_mask && propagates) {
        remote_dep_inc_flying_messages(task.taskpool);
        (void)parsec_atomic_fetch_inc_int32(&origin->pending_ack);
        /* A DTD forwarder serves its peers out of the copy it just received, so
         * it must be a reader of that copy before release_deps hands it to the
         * local tasks: a local writer only waits for the readers it can see, and
         * would otherwise overwrite the copy before or while it is forwarded.
         * remote_dep_complete_and_cleanup returns this reference once the sends
         * are done. */
        for(i = 0; origin->msg.bcast_mask >> i; i++) {
            if( !((1U << i) & origin->msg.bcast_mask) ) continue;
            if( NULL != origin->output[i].data.data ) {
                parsec_dtd_data_copy_reader_retain(origin->output[i].data.data);
                origin->dtd_reader_mask |= (1U << i);
            }
        }
    }
#endif  /* PARSEC_DIST_COLLECTIVES */

    if(PARSEC_TASKPOOL_TYPE_PTG == origin->taskpool->taskpool_type) {
        /* We need to convert from a dep_datatype_index mask into a dep_index mask */
        for(int i = 0; NULL != task.task_class->out[i]; i++ ) {
            target = task.task_class->out[i];
            if( !(complete_mask & target->flow_datatype_mask) ) continue;
            for(int j = 0; NULL != target->dep_out[j]; j++ )
                if(complete_mask & (1U << target->dep_out[j]->dep_datatype_index))
                    action_mask |= (1U << target->dep_out[j]->dep_index);
        }
    } else if(PARSEC_TASKPOOL_TYPE_DTD == origin->taskpool->taskpool_type) {
        action_mask = complete_mask;
    } else {
        assert(0);
    }
    PARSEC_DEBUG_VERBOSE(20, parsec_debug_output, "RDEP:\tTranslate mask from 0x%lx to 0x%x (remote_dep_release_incoming)",
            complete_mask, action_mask);
    (void)task.task_class->release_deps(es, &task,
                                        action_mask | PARSEC_ACTION_RELEASE_LOCAL_DEPS | PARSEC_ACTION_RESHAPE_REMOTE_ON_RELEASE,
                                        NULL);
    assert(0 == (origin->incoming_mask & complete_mask));

    if(0 != origin->incoming_mask) {  /* not done receiving */
        assert(NULL == held_taskpool);
        return origin;
    }

    origin->taskpool->tdm.module->incoming_message_end(origin->taskpool, origin);

    /**
     * All incoming data are now received, start the propagation. We first
     * release the local dependencies, thus we must ensure the communication
     * engine is not prevented from completing the propagation (the code few
     * lines above). Once the propagation is started we can release the
     * references on the allocated data and on the dependency.
     */
    uint32_t mask = origin->outgoing_mask;
    origin->outgoing_mask = 0;

#if defined(PARSEC_DIST_COLLECTIVES)
    if( propagates ) {
        /* A PTG activation rebuilds the destinations out of the successors of the
         * task, a DTD one was handed them: either way the peers below us are the
         * ones the topology picks out of them. An activation served here is only
         * handled once this rank has inserted the local task it is for (see the
         * -2 deferral in remote_dep_get_datatypes). */
        parsec_remote_dep_propagate(es, &task, origin);
    }
#endif  /* PARSEC_DIST_COLLECTIVES */
    /**
     * Release the dependency owned by the communication engine for all data
     * internally allocated by the engine.
     */
    for(i = 0; mask>>i; i++) {
        assert(i < MAX_PARAM_COUNT);
        if( !((1U<<i) & mask) ) continue;
        if( NULL != origin->output[i].data.data ) {  /* except CONTROLs */
            /* An output the propagation above decided to forward is still being
             * read by this message, from the very copy the receive handed over,
             * so the reader taken for the receive stays and becomes the one the
             * forwarding holds. remote_dep_complete_and_cleanup() gives it back
             * once the sends are done. Giving it back here and taking it again
             * would leave the copy reclaimable in between.
             */
            if( ((1U << i) & origin->pinned_mask) && !((1U << i) & origin->outgoing_mask) ) {
                origin->pinned_mask ^= (1U << i);
                parsec_device_data_copy_unpin_reader(origin->output[i].data.data);
            }
            PARSEC_DATA_COPY_RELEASE(origin->output[i].data.data);
        }
    }
#if defined(PARSEC_DIST_COLLECTIVES)
    if( propagates ) {
        remote_dep_complete_and_cleanup(&origin, 1);
    } else {
        remote_deps_free(origin);
    }
#else
    remote_deps_free(origin);
#endif  /* PARSEC_DIST_COLLECTIVES */
    /* The engine holds nothing received for the taskpool anymore: let it
     * terminate. It may be gone once this returns. */
    remote_dep_dec_flying_messages(held_taskpool);

    return NULL;
}

static int
remote_dep_dequeue_nothread_progress_impl(parsec_execution_stream_t* es,
                                          int cycles);

/* The progress of the communication engine is a runtime-critical section: what
 * is user code, and may block or wait for the progress to go on, must not be
 * called from it (see parsec_taskpool_termination_detected()). */
int
remote_dep_dequeue_nothread_progress(parsec_execution_stream_t* es,
                                     int cycles)
{
    int ret;
    es->runtime_critical++;
    ret = remote_dep_dequeue_nothread_progress_impl(es, cycles);
    es->runtime_critical--;
    return ret;
}

static int
remote_dep_dequeue_nothread_progress_impl(parsec_execution_stream_t* es,
                                          int cycles)
{
    parsec_context_t* context = es->virtual_process->parsec_context;
    parsec_list_item_t *items;
    dep_cmd_item_t *item, *same_pos = NULL;
    parsec_list_t temp_list;
    int ret = 0, how_many, position, executed_tasks = 0;

    PARSEC_OBJ_CONSTRUCT(&temp_list, parsec_list_t);
 check_pending_queues:
    if( cycles >= 0 )
        if( 0 == cycles--) return executed_tasks;  /* report how many events were progressed */

    /* Move a number of transfers from the shared dequeue into our ordered lifo. */
    how_many = 0;
    while( NULL != (item = (dep_cmd_item_t*) parsec_dequeue_try_pop_front(&dep_cmd_queue)) ) {
        if( DEP_CTL == item->action ) {
            /* A DEP_CTL is a barrier that must not be crossed, flush the
             * ordered fifo and don't add anything until it is consumed */
            if( parsec_list_nolock_is_empty(&dep_cmd_fifo) && parsec_list_nolock_is_empty(&temp_list) )
                goto handle_now;
            parsec_dequeue_push_front(&dep_cmd_queue, (parsec_list_item_t*)item);
            break;
        }
        how_many++;
        same_pos = NULL;
        /* Find the position in the array of the first possible item in the same category */
        position = (DEP_ACTIVATE == item->action) ? item->cmd.activate.peer : (context->nb_nodes + item->action);

        parsec_list_item_singleton(&item->pos_list);
        same_pos = remote_dep_same_pos_items[position];
        if((NULL != same_pos) && (same_pos->priority >= item->priority)) {
            /* insert the item in the peer list */
            parsec_list_item_ring_push_sorted(&same_pos->pos_list, &item->pos_list, dep_cmd_pos_list);
        } else {
            if(NULL != same_pos) {
                /* this is the new head of the list. */
                parsec_list_item_ring_push(&same_pos->pos_list, &item->pos_list);
                /* Remove previous elem from the priority list. The element
                 might be either in the dep_cmd_fifo if it is old enough to be
                 pushed there, or in the temp_list waiting to be moved
                 upstream. Pay attention from which queue it is removed. */
#if defined(PARSEC_DEBUG_PARANOID)
                parsec_list_nolock_remove((struct parsec_list_t*)same_pos->super.belong_to, (parsec_list_item_t*)same_pos);
#else
                parsec_list_nolock_remove(NULL, (parsec_list_item_t*)same_pos);
#endif
                parsec_list_item_singleton((parsec_list_item_t*)same_pos);
            }
            remote_dep_same_pos_items[position] = item;
            /* And add ourselves in the temp list */
            parsec_list_nolock_push_front(&temp_list, (parsec_list_item_t*)item);
        }
        if(how_many > parsec_param_nb_tasks_extracted)
            break;
    }
    if( !parsec_list_nolock_is_empty(&temp_list) ) {
        /* Sort the temporary list */
        parsec_list_nolock_sort(&temp_list, dep_cmd_prio);
        /* Remove the ordered items from the list, and clean the list */
        items = parsec_list_nolock_unchain(&temp_list);
        /* Insert them into the locally ordered cmd_fifo */
        parsec_list_nolock_chain_sorted(&dep_cmd_fifo, items, dep_cmd_prio);
    }
    /* Extract the head of the list and point the array to the correct value */
    if(NULL == (item = (dep_cmd_item_t*)parsec_list_nolock_pop_front(&dep_cmd_fifo)) ) {
        /* only progress MPI if necessary */
        if (context->nb_nodes > 1) {
            ret = remote_dep_comm_progress(es);
            if( 0 == ret
                && ((comm_yield == 2)
                    || (comm_yield == 1  /* communication list is full, we need to forcefully drain the network */
                        && parsec_list_nolock_is_empty(&dep_activates_fifo)
                        && parsec_list_nolock_is_empty(&dep_put_fifo))) ) {
                struct timespec ts;
                ts.tv_sec = 0; ts.tv_nsec = comm_yield_ns;
                nanosleep(&ts, NULL);
            }
        }
        goto check_pending_queues;
    }
    assert(DEP_CTL != item->action);
    executed_tasks++;  /* count all the tasks executed during this call */
  handle_now:
    position = (DEP_ACTIVATE == item->action) ? item->cmd.activate.peer : (context->nb_nodes + item->action);
    switch(item->action) {
    case DEP_CTL:
        ret = item->cmd.ctl.enable;
        PARSEC_OBJ_DESTRUCT(&temp_list);
        PARSEC_DEBUG_VERBOSE(10, parsec_comm_output_stream, "rank %d DISABLE MPI communication engine", parsec_debug_rank);
        free(item);
        return ret;  /* FINI or OFF */
    case DEP_NEW_TASKPOOL:
        remote_dep_comm_new_taskpool(es, item);
        break;
    case DEP_DTD_DELAYED_RELEASE:
        remote_dep_comm_release_delayed_deps(es, item);
        break;
    case DEP_ACTIVATE:
        remote_dep_nothread_send(es, &item);
        same_pos = item;
        goto have_same_pos;
    case DEP_MEMCPY:
        remote_dep_nothread_memcpy(es, item);
        break;
    case DEP_MEMCPY_RESHAPE:
        local_dep_nothread_reshape(es, item);
        break;
    default:
        assert(0 && item->action); /* Not a valid action */
        break;
    }

    /* Correct the other structures */
    same_pos = (dep_cmd_item_t*)parsec_list_item_ring_chop(&item->pos_list);
    if( NULL != same_pos)
        same_pos = container_of(same_pos, dep_cmd_item_t, pos_list);
    free(item);
  have_same_pos:
    if( NULL != same_pos) {
        parsec_list_nolock_push_front(&temp_list, (parsec_list_item_t*)same_pos);
        /* if we still have pending messages of the same type, stay here for an extra loop */
        if( cycles >= 0 ) cycles++;
    }
    remote_dep_same_pos_items[position] = same_pos;

    goto check_pending_queues;
}


#ifdef PARSEC_PROF_TRACE
static int RDEP_Activate_sk, RDEP_Activate_ek;
static int RDEP_Data_ctl_sk, RDEP_Data_ctl_ek;
static int RDEP_Data_plds_sk, RDEP_Data_plds_ek;
static int RDEP_Data_pldr_sk, RDEP_Data_pldr_ek;

/**
 * Description of the remote-dependency events saved into the profiling stream.
 * The following string lets external tools decode the binary event payload.
 */

static const char *parsec_profile_remote_dep_comm_info_to_string = "src{int32_t};"
                                                                  "dst{int32_t};"
                                                                  "tid{uint64_t};"
                                                                  "tpid{uint32_t};"
                                                                  "tcid{uint32_t};"
                                                                  "msg_size{int32_t};"
                                                                  "dep{int32_t}";

static void remote_dep_comm_profiling_init(void)
{
    parsec_profiling_add_dictionary_keyword( "RDEP_ACTIVATE", "fill:#FF0000",
                                            sizeof(parsec_profile_remote_dep_comm_info_t),
                                            parsec_profile_remote_dep_comm_info_to_string,
                                            &RDEP_Activate_sk, &RDEP_Activate_ek);
    parsec_profiling_add_dictionary_keyword( "RDEP_DATA_CTL", "fill:#000077",
                                            sizeof(parsec_profile_remote_dep_comm_info_t),
                                            parsec_profile_remote_dep_comm_info_to_string,
                                            &RDEP_Data_ctl_sk, &RDEP_Data_ctl_ek);
    parsec_profiling_add_dictionary_keyword( "RDEP_DATA_PLD_SND", "fill:#B08080",
                                            sizeof(parsec_profile_remote_dep_comm_info_t),
                                            parsec_profile_remote_dep_comm_info_to_string,
                                            &RDEP_Data_plds_sk, &RDEP_Data_plds_ek);
    parsec_profiling_add_dictionary_keyword( "RDEP_DATA_PLD_RCV", "fill:#80B080",
                                            sizeof(parsec_profile_remote_dep_comm_info_t),
                                            parsec_profile_remote_dep_comm_info_to_string,
                                            &RDEP_Data_pldr_sk, &RDEP_Data_pldr_ek);
}

static void remote_dep_comm_profiling_fini(void)
{
    /* Nothing to do, the thread_profiling structures will be automatically
     * released when the master profiling system is shut down.
     */
}

static inline uint64_t remote_dep_comm_profiling_event_id(void)
{
    static uint64_t event_id = 0;
    /* we only need distinct event ids for events triggered by the comm thread,
     * so I think this doesn't need to be atomic
     * return parsec_atomic_fetch_inc_int64(&event_id); */
    return event_id++;
}
#else

#define remote_dep_comm_profiling_fini() do {} while(0)
#define remote_dep_comm_profiling_event_id() (0UL)

#endif  /* PARSEC_PROF_TRACE */


#if defined(PARSEC_DIST_COLLECTIVES)
/**
 * Write the destinations in positions first .. first+count-1 (starting at 1) of
 * a root-relative rank set, either as a list of ranks or as a bitmask of
 * bits_length words, in the order the topologies visit them.
 */
static uint32_t *remote_dep_bcast_write_set(uint32_t *out, const uint32_t *rank_bits, uint32_t bits_length,
                                            int first, int count, int as_list)
{
    int position = 0, last = first + count - 1;

    if( !as_list ) {
        memset(out, 0, bits_length * sizeof(uint32_t));
    }
    for(uint32_t bank = 0; (bank < bits_length) && (position < last); bank++) {
        uint32_t word = rank_bits[bank];

        if( position + remote_dep_popcount(word) < first ) {  /* nothing for us in this bank */
            position += remote_dep_popcount(word);
            continue;
        }
        for(uint32_t bit = 0; (0 != word) && (position < last); bit++) {
            if( !((word >> bit) & 1U) ) continue;
            word ^= (1U << bit);
            if( ++position < first ) continue;
            if( as_list ) {
                *out++ = bank * 32 + bit;
            } else {
                out[bank] |= (1U << bit);
            }
        }
    }
    return as_list ? out : out + bits_length;
}
#endif  /* PARSEC_DIST_COLLECTIVES */

/**
 * Given a remote_dep_wire_activate message it packs as much as possible
 * into the provided buffer. If possible (short allowed and enough room
 * in the buffer) some of the arguments will also be packed. Beware, the
 * remote_dep_wire_activate message itself must be updated with the
 * correct length before packing.
 *
 * @returns 1 if the message can't be packed due to lack of space, or 0
 * otherwise.
 */
static int remote_dep_comm_pack_dep(int peer,
                                   dep_cmd_item_t* item,
                                   char* packed_buffer,
                                   int length,
                                   int* position)
{
    parsec_remote_deps_t *deps = (parsec_remote_deps_t*)item->cmd.activate.task.source_deps;
    remote_dep_wire_activate_t* msg = &deps->msg;
    int k, dsize, data_idx, saved_position = *position;
    uint32_t peer_bank, peer_bit, peer_mask, expected = 0, *data_sizes;
    uint32_t bcast_words = 0, bcast_bits = remote_dep_rank_bits_length(), bcast_size;
    int bcast_first[MAX_PARAM_COUNT], bcast_count[MAX_PARAM_COUNT];
#if defined(PARSEC_DEBUG) || defined(PARSEC_DEBUG_NOISIER)
    char tmp[MAX_TASK_STRLEN];
    tmp[0] = '\0';
    PARSEC_DEBUG_VERBOSE_ENABLED(10, parsec_comm_output_stream,
                                 remote_dep_cmd_to_string(&deps->msg, tmp, MAX_TASK_STRLEN));
#endif

    remote_dep_rank_to_bit(peer, &peer_bank, &peer_bit, deps->root);
    peer_mask = 1U << peer_bit;

    /* size of the handshake header */
    parsec_ce.pack_size(&parsec_ce, dep_count, dep_dtt, &dsize);
    /* reserve space for the termination detection piggybacked message */
    dsize += deps->taskpool->tdm.module->outgoing_message_piggyback_size;
    /* count the number of data to prepare the space for their length */
    for(k = 0, data_idx = 0; deps->outgoing_mask >> k; k++) {
        if( !((1U << k) & deps->outgoing_mask )) continue;
        if( !(deps->output[k].rank_bits[peer_bank] & peer_mask) ) continue;
        data_idx++;
    }
    /* A PTG peer replays the task's successors to rebuild the propagation tree,
     * but a DTD peer only ever inserted the tasks touching its own data, so it
     * cannot know who else is waiting for this output. Append the destination
     * set to the message to let it forward the activation down the tree. Every
     * destination gets the complete set (of its group, when the root had to
     * split a very large broadcast), the same one all the way down, so that all
     * of them can place themselves in it. In a star nobody forwards, so the set
     * would only cost bytes on every message; and with a single destination
     * there is nobody to forward to.
     */
    msg->bcast_mask = 0;
    bcast_size = 0;
#if defined(PARSEC_DIST_COLLECTIVES)
    if( (PARSEC_TASKPOOL_TYPE_DTD == deps->taskpool->taskpool_type) && !remote_dep_bcast_is_star(deps->taskpool) ) {
        int group_size = remote_dep_bcast_group_size(remote_dep_popcount(msg->output_mask));

        for(k = 0; deps->outgoing_mask >> k; k++) {
            if( !((1U << k) & deps->outgoing_mask )) continue;
            if( !(deps->output[k].rank_bits[peer_bank] & peer_mask) ) continue;
            if( deps->output[k].count_bits < 2 ) continue;  /* nothing left to forward */
            /* the group this peer belongs to: all the destinations, or one slice of them */
            int group = (remote_dep_rank_position(deps->output[k].rank_bits, peer_bank, peer_bit) - 1) / group_size;
            bcast_first[k] = group * group_size + 1;
            bcast_count[k] = (int)deps->output[k].count_bits - group * group_size;
            if( bcast_count[k] > group_size ) bcast_count[k] = group_size;
            if( bcast_count[k] < 2 ) continue;  /* alone in its group: nobody to forward to either */
            msg->bcast_mask |= (1U << k);
            bcast_words += 1 + (((uint32_t)bcast_count[k] < bcast_bits) ? (uint32_t)bcast_count[k] : bcast_bits);
        }
    }
#endif  /* PARSEC_DIST_COLLECTIVES */
    bcast_size = bcast_words * (uint32_t)sizeof(uint32_t);
    if( (length - (*position)) < (dsize + (int)bcast_size + (data_idx + 1) * (int)sizeof(uint32_t)) ) {  /* no room. bail out */
        PARSEC_DEBUG_VERBOSE(20, parsec_comm_output_stream, "Can't pack at %d/%d. Bail out!", *position, length);
        if( length < (dsize + (int)bcast_size + (data_idx + 1) * (int)sizeof(uint32_t)) ) {
            parsec_fatal("The header plus data cannot be sent on a single message "
                         "(need %zu but have %d: header and data %d, destination sets %u, data sizes %zu)\n",
                         (size_t)(dsize + (int)bcast_size + (data_idx + 1) * (int)sizeof(uint32_t)), length,
                         dsize, bcast_size, (data_idx + 1) * sizeof(uint32_t));
        }
        return 1;
    }
    /* Don't pack yet, we need to update the length field before packing */
    *position += dsize;
    data_sizes = (uint32_t*)(packed_buffer + *position);
    assert(0 == (((uintptr_t)data_sizes) & (sizeof(uint32_t)-1)));
    data_sizes[0] = data_idx;  /* save the total number of data */
    assert((0 != msg->output_mask) &&   /* this should be preset */
           (msg->output_mask & deps->outgoing_mask) == deps->outgoing_mask);
    /* The destination sets follow the data sizes. They are root-relative, and
     * the peer agrees with us on the root, so they travel as they are. */
#if defined(PARSEC_DIST_COLLECTIVES)
    if( 0 != msg->bcast_mask ) {
        uint32_t *bcast = data_sizes + data_idx + 1;

        for(k = 0; msg->bcast_mask >> k; k++) {
            if( !((1U << k) & msg->bcast_mask) ) continue;
            int as_list = ((uint32_t)bcast_count[k] < bcast_bits);

            *bcast++ = (uint32_t)bcast_count[k] | (as_list ? REMOTE_DEP_BCAST_SET_LIST : 0);
            if( !as_list && (bcast_count[k] == (int)deps->output[k].count_bits) ) {
                /* all of it, as a bitmask */
                memcpy(bcast, deps->output[k].rank_bits, bcast_bits * sizeof(uint32_t));
                bcast += bcast_bits;
            } else {
                bcast = remote_dep_bcast_write_set(bcast, deps->output[k].rank_bits, bcast_bits,
                                                   bcast_first[k], bcast_count[k], as_list);
            }
        }
        assert((uint32_t)((bcast - (data_sizes + data_idx + 1)) * sizeof(uint32_t)) == bcast_size);
    }
#endif  /* PARSEC_DIST_COLLECTIVES */
    /* update the length of the message */
    msg->length  = deps->taskpool->tdm.module->outgoing_message_piggyback_size;
    msg->length += (data_idx + 1) * (uint32_t)sizeof(uint32_t) + bcast_size;
    *position += msg->length;
    item->cmd.activate.task.output_mask = 0;  /* clean start */
    /* Treat for special cases: CTL, Short, etc... */
    for(k = 0, data_idx = 1; deps->outgoing_mask >> k; k++) {
        if( !((1U << k) & deps->outgoing_mask )) continue;
        if( !(deps->output[k].rank_bits[peer_bank] & peer_mask) ) continue;

        parsec_dep_data_description_t *data_desc = &deps->output[k].data;
        parsec_dep_wire_description_t *type_desc = &data_desc->wire;
        /* Remove CTL from the message we expect to send */
#if defined(PARSEC_PROF_DRY_DEP)
        parsec_set_CTL_dep(data_desc);
#endif
        if( parsec_is_CTL_dep(data_desc) ) {
            PARSEC_DEBUG_VERBOSE(10, parsec_comm_output_stream, " CTL\t%s\tparam %d\tdemoted to be a control", tmp, k);
            continue;
        }
#if defined(PARSEC_DEBUG) || defined(PARSEC_DEBUG_NOISIER)
        if(PARSEC_DATATYPE_NULL == type_desc->forward.datatype) {
            parsec_fatal("Output %d of %s has not defined a datatype: check that the data collection does"
                         " define a datatype for each data it provides",
                         k, tmp);
        }
#endif
        assert(type_desc->forward.count > 0);
        /* Embed data (up to short size) with the activate msg */
        parsec_ce.pack_size( &parsec_ce, type_desc->forward.count, type_desc->forward.datatype, &dsize);
        data_sizes[data_idx++] = dsize;
#ifdef PARSEC_RESHAPE_BEFORE_SEND_TO_REMOTE
        /* If we want to reshape before sending, we don't do short messages. */
        if( (deps->output[k].data.data_future == NULL) && (parsec_param_short_limit) ) {
#else
        if( parsec_param_short_limit ) {
#endif
            if((length - (*position)) >= dsize) {
                parsec_ce.pack(&parsec_ce, ((char*)PARSEC_DATA_COPY_GET_PTR(data_desc->data)) + type_desc->forward.displ,
                               type_desc->forward.count, type_desc->forward.datatype,
                               packed_buffer, length, position);
                PARSEC_DEBUG_VERBOSE(10, parsec_comm_output_stream, " EGR\t%s\tparam %d\tshort piggyback in the activate msg (%d/%d)",
                                     tmp, k, *position, length);
                msg->length += dsize;
                continue;  /* go to the next */
            } else if( 0 != saved_position ) {
                PARSEC_DEBUG_VERBOSE(20, parsec_comm_output_stream, "DATA\t%s\tparam %d\texceed buffer length. Start again from here next iteration",
                        tmp, k);
                *position = saved_position;
                return 1;
            }
            /* the data doesn't fit in the buffer. */
        }
        expected++;
        item->cmd.activate.task.output_mask |= (1U<<k);
        PARSEC_DEBUG_VERBOSE(10, parsec_comm_output_stream, "DATA\t%s\tparam %d\tdeps %p send on demand (increase deps counter by %d [%d])",
                             tmp, k, deps, expected, deps->pending_ack);
    }
    if(expected)
        (void)parsec_atomic_fetch_add_int32(&deps->pending_ack, expected);  /* Keep track of the inflight data */

#if defined(PARSEC_DEBUG) || defined(PARSEC_DEBUG_NOISIER)
    parsec_debug_verbose(6, parsec_comm_output_stream, "RDEP:\tTO\t%d\tActivate\t% -8s\n"
                         "    \t\t\twith datakey %lx\tmask %lx short mask %lu length %d",
                         peer, tmp, msg->deps, msg->output_mask,
                         msg->output_mask ^ item->cmd.activate.task.output_mask, msg->length);
#endif
    /* And now pack the updated message (msg->length and msg->output_mask) itself. */
    parsec_ce.pack(&parsec_ce, msg, dep_count, dep_dtt, packed_buffer, length, &saved_position);
    msg->length = dsize + deps->taskpool->tdm.module->outgoing_message_piggyback_size;
    deps->taskpool->tdm.module->outgoing_message_pack(deps->taskpool, peer, packed_buffer, &saved_position, length);
    return 0;
}

/**
 * Perform a memcpy with datatypes by doing a local sendrecv.
 */
static int remote_dep_nothread_memcpy(parsec_execution_stream_t* es,
                                      dep_cmd_item_t *item)
{
    dep_cmd_t* cmd = &item->cmd;
    PARSEC_DEBUG_VERBOSE(20, parsec_comm_output_stream,
                         "COPY LOCAL DATA from %p[%p] to %p[%p] count %d",
                         (char*)PARSEC_DATA_COPY_GET_PTR(cmd->memcpy.source     ) + cmd->memcpy.layout.from.displ, cmd->memcpy.layout.from.datatype,
                         (char*)PARSEC_DATA_COPY_GET_PTR(cmd->memcpy.destination) + cmd->memcpy.layout.to.displ, cmd->memcpy.layout.to.datatype,
                         cmd->memcpy.layout.to.count);

    /* The destination is written directly here, so hold it for the duration
     * rather than for the lifetime of the command. It is a host copy, which
     * pinning waits for rather than refuses; a device copy would need to be held
     * differently, its memory being free to go away under the write. The source
     * is held and read by the reshape, which looks for the copy that holds its
     * value where the engine can read it. */
    int pinned_dst = parsec_device_data_copy_pin_reader(cmd->memcpy.destination);
    assert(pinned_dst);

    int rc = parsec_reshape_copy(es, cmd->memcpy.destination, cmd->memcpy.source, &cmd->memcpy.layout);

    /* A write-back to an existing tile (parsec_remote_dep_memcpy) made a new version
     * of it. The copy of a reshape is a new one, and gets its version from the caller. */
    if( (DEP_MEMCPY == item->action) && (0 == rc) ) {
        parsec_data_mark_modified_from_copy(cmd->memcpy.destination, cmd->memcpy.source);
    }
    if( pinned_dst ) parsec_device_data_copy_unpin_reader(cmd->memcpy.destination);

    PARSEC_DATA_COPY_RELEASE(cmd->memcpy.source);
    if( DEP_MEMCPY == item->action && NULL != cmd->memcpy.resume ) {
        /* A flush may need to start a GPU manager. Never do that on the
         * communication thread, or before the host write is published. */
        if( 0 != rc ) parsec_fatal("Failed to copy a flushed tile to its host storage");
        parsec_task_t *task = cmd->memcpy.resume;
        task->status = PARSEC_TASK_STATUS_COMPLETE;
        PARSEC_LIST_ITEM_SINGLETON(task);
        __parsec_schedule(es->virtual_process->execution_streams[0], task, 0);
    }
    remote_dep_dec_flying_messages(item->cmd.memcpy.taskpool);
    (void)es;
    return rc;
}

/**
 *
 * Routine to fulfill a reshape promise by the communication thread.
 *
 * @param[in] es parsec_execution_stream_t
 * @param[in] item dep_cmd_item_t
 */
static int local_dep_nothread_reshape(parsec_execution_stream_t* es,
                                      dep_cmd_item_t *item)
{

    dep_cmd_t* cmd = &item->cmd;
    cmd->memcpy.destination = reshape_copy_allocate(item->cmd.memcpy_reshape.dt->local,
                                                  item->cmd.memcpy_reshape.dt->data);

#if defined(PARSEC_DEBUG) || defined(PARSEC_DEBUG_NOISIER)
    char task_string[MAX_TASK_STRLEN]="NULL TASK";
    if(item->cmd.memcpy_reshape.task != NULL)
        (void)parsec_task_snprintf(task_string, MAX_TASK_STRLEN, item->cmd.memcpy_reshape.task);
#endif
    PARSEC_DEBUG_VERBOSE(4, parsec_debug_output,
                         "th%d RESHAPE_PROMISE COMPLETED COMM-THREAD to [%p:%p -> %p:%p] for %s fut %p",
                         es->th_id, item->cmd.memcpy_reshape.dt->data, item->cmd.memcpy_reshape.dt->data->dtt,
                         cmd->memcpy.destination, item->cmd.memcpy_reshape.dt->local->to.datatype, task_string, item->cmd.memcpy_reshape.future);

    /* Source datacopy needs to be retained again, it will only be release
     * once all successors have consumed the future, in case it is needed
     * as an input for nested futures.
     */
    PARSEC_DATA_COPY_RETAIN(cmd->memcpy.source);

    int rc = remote_dep_nothread_memcpy(es, item);
    assert(PARSEC_SUCCESS == rc);

    /* A reshaped copy holds the value of its source in another layout, so it
     * is the same version of it. It lives in a data of its own, so its
     * version is only ever compared with the other copies of that data. */
    cmd->memcpy.destination->version = item->cmd.memcpy_reshape.dt->data->version;

    parsec_future_set(item->cmd.memcpy_reshape.future, cmd->memcpy.destination);

    /*Not working if rescheduled by commthread, thus future trigger routines return ASYNC */
    /*__parsec_schedule(es, item->cmd.memcpy_reshape.task, 0);*/

#if defined(PARSEC_DEBUG_NOISIER)
    parsec_atomic_fetch_add_int64(&count_reshaping,1);
#endif

    (void)es;
    return (PARSEC_SUCCESS == rc ? 0 : -1);
}

/**
 * Starting with a particular item pack as many remote_dep_wire_activate
 * messages with the same destination (from the item ring associated with
 * pos_list) into a buffer. Upon completion the entire buffer is send to the
 * remote peer, the completed messages are released and the header is updated to
 * the next unsent message.
 */
static int remote_dep_nothread_send(parsec_execution_stream_t* es,
                                    dep_cmd_item_t **head_item)
{
    (void)es;
    parsec_remote_deps_t *deps;
    dep_cmd_item_t *item = *head_item;
    parsec_list_item_t* ring = NULL;
    char packed_buffer[DEP_SHORT_BUFFER_SIZE];
    int peer, position = 0;

    peer = item->cmd.activate.peer;  /* this doesn't change */

  pack_more:
    assert(peer == item->cmd.activate.peer);
    deps = (parsec_remote_deps_t*)item->cmd.activate.task.source_deps;

    parsec_list_item_singleton((parsec_list_item_t*)item);
    if( 0 == remote_dep_comm_pack_dep(peer, item, packed_buffer,
                                     DEP_SHORT_BUFFER_SIZE, &position) ) {
        /* space left on the buffer. Move to the next item with the same destination */
        dep_cmd_item_t* next = (dep_cmd_item_t*)parsec_list_item_ring_chop(&item->pos_list);
        if( NULL == ring ) ring = (parsec_list_item_t*)item;
        else parsec_list_item_ring_push(ring, (parsec_list_item_t*)item);
        if( NULL != next ) {
            item = container_of(next, dep_cmd_item_t, pos_list);
            assert(DEP_ACTIVATE == item->action);
            if( parsec_param_enable_aggregate )
                goto pack_more;
        } else item = NULL;
    }
    *head_item = item;
    assert(NULL != ring);

    /* dep index is meaningless in this context, set to -1 */
    TAKE_TIME_WITH_INFO(es->es_profile, RDEP_Activate_sk, 0, -1,
                        es->virtual_process->parsec_context->my_rank, peer,
                        deps->msg, position, PARSEC_DATATYPE_PACKED);
    parsec_ce.send_am(&parsec_ce, PARSEC_CE_REMOTE_DEP_ACTIVATE_TAG, peer, packed_buffer, position);
    TAKE_TIME(es->es_profile, RDEP_Activate_ek, 0);
    DEBUG_MARK_CTL_MSG_ACTIVATE_SENT(peer, (void*)&deps->msg, &deps->msg);

    do {
        item = (dep_cmd_item_t*)ring;
        ring = parsec_list_item_ring_chop(ring);
        deps = (parsec_remote_deps_t*)item->cmd.activate.task.source_deps;

        free(item);  /* only large messages are left */

        remote_dep_complete_and_cleanup(&deps, 1);
    } while( NULL != ring );
    return 0;
}

/**
 * Progress the network pushing as many of the pending commands as possible.
 * First, extract actions from the cmd queue, and rearrange them (priority and
 * target) before draining the network and pushing out the highest priority
 * actions.
 */
static int remote_dep_comm_progress(parsec_execution_stream_t* es)
{
    int ret = 0;

    if( !PARSEC_THREAD_IS_MASTER(es) ) return 0;

    ret = parsec_ce.progress(&parsec_ce);

    if(parsec_ce.can_serve(&parsec_ce) && !parsec_list_nolock_is_empty(&dep_activates_fifo)) {
            parsec_remote_deps_t* deps = (parsec_remote_deps_t*)parsec_list_nolock_pop_front(&dep_activates_fifo);
        remote_dep_comm_get_start(es, deps);
        ret++;
    }
    if(parsec_ce.can_serve(&parsec_ce) && !parsec_list_nolock_is_empty(&dep_put_fifo)) {
            dep_cmd_item_t* item = (dep_cmd_item_t*)parsec_list_nolock_pop_front(&dep_put_fifo);
        remote_dep_comm_put_start(es, item);
        ret++;
    }

    return ret;
}

static int
remote_dep_comm_save_put_cb(parsec_comm_engine_t *ce,
                           parsec_ce_tag_t tag,
                           void *msg,
                           size_t msg_size,
                           int src,
                           void *cb_data)
{
    (void) ce; (void) tag; (void) cb_data; (void) msg_size;
    remote_dep_wire_get_t* task;
    parsec_remote_deps_t *deps;
    dep_cmd_item_t* item;
#if defined(PARSEC_DEBUG_NOISIER)
    char tmp[MAX_TASK_STRLEN];
#endif
    parsec_execution_stream_t* es = &parsec_comm_es;

    item = (dep_cmd_item_t*) malloc(sizeof(dep_cmd_item_t));
    PARSEC_OBJ_CONSTRUCT(&item->super, parsec_list_item_t);
    item->action = DEP_GET_DATA;
    item->cmd.activate.peer = src;

    task = &(item->cmd.activate.task);
    /* copy the static part of the message, the part after this contains the memory_handle
     * of the other side.
     */
    memcpy(task, msg, sizeof(remote_dep_wire_get_t));

    /* we are expecting exactly one wire_get_t + remote memory handle */
    assert(msg_size == sizeof(remote_dep_wire_get_t) + ce->get_mem_handle_size());

    item->cmd.activate.remote_memory_handle = malloc(ce->get_mem_handle_size());
    memcpy( item->cmd.activate.remote_memory_handle,
            ((char*)msg) + sizeof(remote_dep_wire_get_t),
            ce->get_mem_handle_size() );

    deps = (parsec_remote_deps_t*)(remote_dep_datakey_t)task->source_deps; /* get our deps back */
    assert(0 != deps->pending_ack);
    assert(0 != deps->outgoing_mask);
    item->priority = deps->max_priority;

    PARSEC_DEBUG_VERBOSE(6, parsec_debug_output, "RDEP: Put cb_received for %s from %d tag %u which 0x%x (deps %p)",
                remote_dep_cmd_to_string(&deps->msg, tmp, MAX_TASK_STRLEN), item->cmd.activate.peer,
                -1, task->output_mask, (void*)deps);

    /* Get the highest priority PUT operation */
    parsec_list_nolock_push_sorted(&dep_put_fifo, (parsec_list_item_t*)item, dep_cmd_prio);
    if( parsec_ce.can_serve(&parsec_ce) ) {
        item = (dep_cmd_item_t*)parsec_list_nolock_pop_front(&dep_put_fifo);
        remote_dep_comm_put_start(es, item);
    } else {
        PARSEC_DEBUG_VERBOSE(6, parsec_debug_output, "RDEP: Put DELAYED for %s from %d tag %u which 0x%x (deps %p)",
                remote_dep_cmd_to_string(&deps->msg, tmp, MAX_TASK_STRLEN), item->cmd.activate.peer,
                -1, task->output_mask, (void*)deps);
    }
    return 1;
}

static void
remote_dep_comm_put_start(parsec_execution_stream_t* es,
                         dep_cmd_item_t* item)
{
    remote_dep_wire_get_t* task = &(item->cmd.activate.task);
#if !defined(PARSEC_PROF_DRY_DEP)
    parsec_remote_deps_t* deps = (parsec_remote_deps_t*) (uintptr_t) task->source_deps;
    int k, nbdtt;
    void* dataptr;
    parsec_datatype_t dtt;
#endif  /* !defined(PARSEC_PROF_DRY_DEP) */

    (void)es;
    DEBUG_MARK_CTL_MSG_GET_RECV(item->cmd.activate.peer, (void*)task, task);

#if !defined(PARSEC_PROF_DRY_DEP)
    assert(task->output_mask);
    PARSEC_DEBUG_VERBOSE(6, parsec_debug_output, "RDEP:\tPUT mask=%lx deps 0x%lx", task->output_mask, task->source_deps);

#ifdef PARSEC_RESHAPE_BEFORE_SEND_TO_REMOTE
    int all_completed = 1;
    parsec_data_copy_t *old_data;
    parsec_data_copy_t *reshape_data;
    /* Check all reshape promises have been fulfill if any */
    for(k = 0; task->output_mask>>k; k++) {
        if(!((1U<<k) & task->output_mask)) continue;
        if( deps->output[k].data.data_future != NULL ){
            data_repo_t *repo = deps->output[k].data.repo;
            parsec_key_t repo_key = deps->output[k].data.repo_key;

            old_data = deps->output[k].data.data;

            reshape_data = parsec_future_get_or_trigger(deps->output[k].data.data_future, NULL, NULL, es, NULL, NULL);

            if(reshape_data == NULL){
                all_completed = 0;
                continue;
            }

            PARSEC_DEBUG_VERBOSE(4, parsec_debug_output,
                                 "th%d RESHAPE_PROMISE OBTAINED DEPS-REMOTE [%p:%p] for %s fut %p",
                                 es->th_id, deps->output[k].data.data, (deps->output[k].data.data)->dtt, "INLINE REMOTE", deps->output[k].data.data_future);

            deps->output[k].data.data = reshape_data;

            PARSEC_DATA_COPY_RETAIN(reshape_data);
            /* The pin moves to the reshape result, each side only if granted. */
            int old_pinned = (0 != (deps->pinned_mask & (1U << k)));
            if( parsec_device_data_copy_pin_reader(reshape_data) ) {
                deps->pinned_mask |= (1U << k);
            } else {
                deps->pinned_mask &= ~(1U << k);
                parsec_warning("Reshape promise %p produced data copy %p whose memory the device owning "
                               "it had already reclaimed.", deps->output[k].data_future, reshape_data);
            }
            if( old_pinned ) parsec_device_data_copy_unpin_reader(old_data);
            PARSEC_DATA_COPY_RELEASE(old_data);/*old data has been retained for remote communication*/

            PARSEC_OBJ_RELEASE(deps->output[k].data.data_future);
            deps->output[k].data.data_future = NULL;

            /* consume from the repo that contains the reshape promise */
            if( repo != NULL ) data_repo_entry_used_once(repo, repo_key);

        }
    }
    if( ! all_completed ) {
        PARSEC_DEBUG_VERBOSE(4, parsec_comm_output_stream, "RDEP:\tReshaping promises not yet completed for deps 0x%lx. Reschedule.", deps);
        parsec_list_nolock_push_front(&dep_put_fifo, (parsec_list_item_t*)item);
        return;
    }
#endif

    for(k = 0; task->output_mask>>k; k++) {
        assert(k < MAX_PARAM_COUNT);
        if(!((1U<<k) & task->output_mask)) continue;

        PARSEC_DEBUG_VERBOSE(20, parsec_debug_output, "RDEP:\t[idx %d mask(0x%x / 0x%x)] %p, %p", k, (1U<<k), task->output_mask,
                deps->output[k].data.data, PARSEC_DATA_COPY_GET_PTR(deps->output[k].data.data));
        /* Send from forward.displ, where the eager path packs from */
        dataptr = (char*)PARSEC_DATA_COPY_GET_PTR(deps->output[k].data.data) +
                  deps->output[k].data.wire.forward.displ;
        dtt     = deps->output[k].data.wire.forward.datatype;
        nbdtt   = deps->output[k].data.wire.forward.count;
        (void) nbdtt;

        task->output_mask ^= (1U<<k);

        parsec_ce_mem_reg_handle_t source_memory_handle;
        size_t source_memory_handle_size;

        if(parsec_ce.capabilites.supports_noncontiguous_datatype) {
            parsec_ce.mem_register(dataptr, PARSEC_MEM_TYPE_NONCONTIGUOUS,
                                   nbdtt, dtt,
                                   -1,
                                   &source_memory_handle, &source_memory_handle_size);
        } else {
            /* TODO: Implement converter to pack and unpack
             * register the whole region including the holes because we don't support sparse
             * registration. */
            ptrdiff_t extent, lb;
            parsec_type_extent(dtt, &lb, &extent); (void)lb;
            parsec_ce.mem_register(dataptr, PARSEC_MEM_TYPE_CONTIGUOUS,
                                   -1, parsec_datatype_uint8_t,
                                   nbdtt * extent,
                                   &source_memory_handle, &source_memory_handle_size);

        }

        parsec_ce_mem_reg_handle_t remote_memory_handle = item->cmd.activate.remote_memory_handle;

        PARSEC_DEBUG_VERBOSE(10, parsec_comm_output_stream,
                             "RDEP:\tTO\t%d\tPut START\tunknown \tk=%d\twith deps 0x%lx at %p type 0x%" PRIxPTR "\t(src_mem_handle = %p, dst_mem_handle = %p)",
                             item->cmd.activate.peer, k, task->source_deps, dataptr,
                             (uintptr_t)dtt, source_memory_handle, remote_memory_handle);

        remote_dep_cb_data_t *cb_data = (remote_dep_cb_data_t *) parsec_thread_mempool_allocate
                                            (parsec_remote_dep_cb_data_mempool->thread_mempools);
        cb_data->deps  = deps;
        cb_data->k     = k;

#if defined(PARSEC_PROF_TRACE)
        uint64_t event_id = remote_dep_comm_profiling_event_id();
        cb_data->event_id = event_id;
#endif /* PARSEC_PROF_TRACE */
        TAKE_TIME_WITH_INFO(es->es_profile, RDEP_Data_plds_sk, event_id, k,
                            es->virtual_process->parsec_context->my_rank,
                            item->cmd.activate.peer, deps->msg, nbdtt, dtt);

#if defined(PARSEC_DEBUG_WIRE_CHECKSUM)
        remote_dep_log_payload("SEND", es->virtual_process->parsec_context->my_rank,
                               item->cmd.activate.peer, &deps->msg,
                               deps->output[k].data.data,
                               deps->output[k].data.wire.forward.displ, k,
                               dtt, deps->output[k].data.wire.forward.count);
#endif

        /* the remote side should send us 8 bytes as the callback data to be passed back to them */
        parsec_ce.put(&parsec_ce, source_memory_handle, 0,
                      remote_memory_handle, 0,
                      0, item->cmd.activate.peer,
                      remote_dep_comm_put_end_cb, cb_data,
                      (parsec_ce_tag_t)task->callback_fn, &task->remote_callback_data, sizeof(uintptr_t));

        parsec_comm_puts++;
    }
#endif  /* !defined(PARSEC_PROF_DRY_DEP) */
    if(0 == task->output_mask) {
        if(NULL != item->cmd.activate.remote_memory_handle) {
            free(item->cmd.activate.remote_memory_handle);
            item->cmd.activate.remote_memory_handle = NULL;
        }
        free(item);
    }
}

static int
remote_dep_comm_put_end_cb(parsec_comm_engine_t *ce,
                       parsec_ce_mem_reg_handle_t lreg,
                       ptrdiff_t ldispl,
                       parsec_ce_mem_reg_handle_t rreg,
                       ptrdiff_t rdispl,
                       size_t size,
                       int remote,
                       void *cb_data)
{
    (void) ldispl; (void) rdispl; (void) size; (void) remote; (void) rreg;
    /* Retrieve deps from callback_data */
    parsec_remote_deps_t* deps = ((remote_dep_cb_data_t *)cb_data)->deps;

    PARSEC_DEBUG_VERBOSE(6, parsec_debug_output, "RDEP:\tTO\tna\tPut END  \tunknown \tk=%d\twith deps %p\tparams bla\t(src_mem_handle = %p, dst_mem_handle=%p",
            ((remote_dep_cb_data_t *)cb_data)->k, deps, lreg, rreg);

#if defined(PARSEC_PROF_TRACE)
    TAKE_TIME(parsec_comm_es.es_profile, RDEP_Data_plds_ek,
              ((remote_dep_cb_data_t *)cb_data)->event_id);
#endif /* PARSEC_PROF_TRACE */

    remote_dep_complete_and_cleanup(&deps, 1);

    ce->mem_unregister(&lreg);
    parsec_thread_mempool_free(parsec_remote_dep_cb_data_mempool->thread_mempools, cb_data);

    parsec_comm_puts--;
    return 1;
}


/**
 * An activation message has been received, and the remote_dep_wire_activate_t
 * part has already been extracted into the deps->msg. This function handles the
 * rest of the receiver logic, extract the possible eager and control data from
 * the buffer, post all the control messages to initiate RGET, and all other local
 * cleanups.
 */
static void remote_dep_comm_recv_activate(parsec_execution_stream_t* es,
                                         parsec_remote_deps_t* deps,
                                         char* packed_buffer,
                                         int length,
                                         int* position)
{
    (void) length; (void) position;
    (void) packed_buffer;
    remote_dep_datakey_t complete_mask = 0;
    int k, dsize, ds_idx;
    uint32_t *data_sizes = (uint32_t*)(packed_buffer + *position);
#if defined(PARSEC_DEBUG) || defined(PARSEC_DEBUG_NOISIER)
    char tmp[MAX_TASK_STRLEN];
    tmp[0] = '\0';
    PARSEC_DEBUG_VERBOSE_ENABLED(6, parsec_comm_output_stream,
                                 remote_dep_cmd_to_string(&deps->msg, tmp, MAX_TASK_STRLEN));
#endif

#if defined(PARSEC_DEBUG) || defined(PARSEC_DEBUG_NOISIER)
    parsec_debug_verbose(6, parsec_comm_output_stream, "RDEP:\tFROM\t%d\tActivate\t% -8s\n"
                         "\twith datakey %lx\tparams %lx length %d (pack buf %d/%d) prio %d",
                          deps->from, tmp, deps->msg.deps, deps->incoming_mask,
                          deps->msg.length, *position, length, deps->max_priority);
#endif

    deps->taskpool->tdm.module->incoming_message_start(deps->taskpool, deps->from, packed_buffer, position,
                                                       length, deps);

    /* move the position after the data sizes */
    *position += (data_sizes[0] + 1) * (uint32_t)sizeof(uint32_t);
    /* Adopt the destination sets the sender appended, see the matching pack.
     * They put us in the same position as the root, so that the topology can
     * tell us which peers are ours to activate. */
    if( 0 != deps->msg.bcast_mask ) {
        uint32_t bcast_bits = remote_dep_rank_bits_length();
        uint32_t *bcast = data_sizes + data_sizes[0] + 1;

        for(k = 0; deps->msg.bcast_mask >> k; k++) {
            if( !(deps->msg.bcast_mask & (1U << k)) ) continue;
            uint32_t header = *bcast++, count = header & ~REMOTE_DEP_BCAST_SET_LIST;

            deps->output[k].count_bits = count;
            if( header & REMOTE_DEP_BCAST_SET_LIST ) {
                memset(deps->output[k].rank_bits, 0, bcast_bits * sizeof(uint32_t));
                for(uint32_t r = 0; r < count; r++, bcast++) {
                    if( *bcast >= bcast_bits * 32 ) {
                        parsec_fatal("A broadcast destination (%u) is out of the range of ranks of the process group (%u)",
                                     *bcast, bcast_bits * 32);
                    }
                    deps->output[k].rank_bits[*bcast / 32] |= (1U << (*bcast % 32));
                }
            } else {
                memcpy(deps->output[k].rank_bits, bcast, bcast_bits * sizeof(uint32_t));
                bcast += bcast_bits;
            }
        }
        *position += (int)((bcast - (data_sizes + data_sizes[0] + 1)) * sizeof(uint32_t));
    }
    ds_idx = 0;

    for(k = 0; deps->incoming_mask>>k; k++) {
        if(!(deps->incoming_mask & (1U<<k))) continue;

        parsec_dep_data_description_t *data_desc = &deps->output[k].data;
        parsec_dep_wire_description_t *type_desc = &data_desc->wire;
        /* Check for CTL and data that do not carry payload */
        if( parsec_is_CTL_dep(data_desc) ) {
            PARSEC_DEBUG_VERBOSE(10, parsec_comm_output_stream, "RDEP:\tHERE\t%d\tGet NONE\t% -8s\tk=%d\twith datakey %lx at <NA> type CONTROL",
                                 deps->from, tmp, k, deps->msg.deps);
            /* deps->output[k].data.data = NULL; This is unnecessary*/
            complete_mask |= (1U<<k);
            continue;
        }

        ds_idx++;

        if( parsec_param_short_limit && (length > *position) ) {
            /* The receive actually unpacked from the activate message: the
             * minimum between expected and sent, potentially converted to
             * bytes. type_desc stays the declared receive: the buffer must
             * hold it, as local successors read the copy as that type, and a
             * rendezvous of this data posts it. */
            parsec_dep_layout_t received = type_desc->layout;
            dsize = 0;
            parsec_ce.pack_size( &parsec_ce, 1, received.datatype, &dsize);  /* for a single type */
            if( (dsize > 0) && ((received.count * dsize) != data_sizes[ds_idx]) ) {
                uint64_t count_in_msg = data_sizes[ds_idx] / dsize;
                if( (dsize * received.count) > data_sizes[ds_idx] ) {
                    if( data_sizes[ds_idx] % dsize ) {
                        received.datatype = parsec_datatype_int8_t;
                        count_in_msg = data_sizes[ds_idx];
                    }
                } else {
                    count_in_msg = received.count;
                    if( data_sizes[ds_idx] % dsize ) {
                        received.datatype = parsec_datatype_int8_t;
                        count_in_msg = dsize * received.count;
                    }
                }
                received.count = count_in_msg;  /* update the count */
                PARSEC_DEBUG_VERBOSE(0, parsec_comm_output_stream,
                                     " EGR\t%s\tparam %d\treceive does not match the expected type and count (leftover %d)."
                                     " Convert to byte and receive as much as possible.\n",
                                     tmp, k, data_sizes[ds_idx] % dsize);
            }

            /* Check if the data is short-embedded in the activate */
            if((length - (*position)) >= (int)data_sizes[ds_idx]) {
                assert(NULL == data_desc->data); /* we do not support in-place tiles now, make sure it doesn't happen yet */
                if(NULL == data_desc->data) {
                    /* if we have to unpack the data onto this new copy we might want to allocated it on the CPU */
                    int pinned;
                    data_desc->data = remote_dep_receive_allocate(deps, k, &received, 0, &pinned);
                    if( pinned ) deps->pinned_mask |= (1U << k);
                }
#ifndef PARSEC_PROF_DRY_DEP
                PARSEC_DEBUG_VERBOSE(10, parsec_comm_output_stream,
                                     " EGR\t%s\tparam %d\tshort from the activate msg (exp/rcv/avail) (%d/%d/%d)",
                                     tmp, k, (int)(type_desc->layout.count * dsize), data_sizes[ds_idx], length - *position);
                int save_position = *position;  /* save the position */
                parsec_ce.unpack(&parsec_ce, packed_buffer, *position + data_sizes[ds_idx], position,
                                 (char*)PARSEC_DATA_COPY_GET_PTR(data_desc->data) + received.displ,
                                 received.count, received.datatype);
                *position = save_position + data_sizes[ds_idx];  /* jump the entire short data */
#endif  /* PARSEC_PROF_DRY_DEP */
                /* Forward what arrived: the shorter message
                 * remote_dep_adapt_to_received() describes, or else the
                 * bytes as they were unpacked. An empty payload would be
                 * forwarded empty, but no sender produces one:
                 * remote_dep_comm_pack_dep() requires a non-zero count. */
                type_desc->forward = type_desc->layout;
                if( !remote_dep_adapt_to_received(type_desc, data_sizes[ds_idx]) ) {
                    type_desc->forward.datatype = received.datatype;
                    type_desc->forward.count    = received.count;
                }
                type_desc->forward.displ = received.displ;
                complete_mask |= (1U<<k);
                continue;
            }
        }
        PARSEC_DEBUG_VERBOSE(10, parsec_comm_output_stream, "RDEP:\tFROM\t%d\tGet DATA\t% -8s\tk=%d\twith datakey %lx (to be posted)",
                             deps->from, tmp, k, deps->msg.deps);
    }

    assert(length == *position);

    /* Release all the already satisfied deps without posting the RDV */
    if(complete_mask) {
#if defined(PARSEC_DEBUG_NOISIER)
        for(int k = 0; complete_mask>>k; k++)
            if((1U<<k) & complete_mask)
                PARSEC_DEBUG_VERBOSE(10, parsec_comm_output_stream, "RDEP:\tHERE\t%d\tGet PREEND\t% -8s\tk=%d\twith datakey %lx at %p ALREADY SATISFIED\t",
                                     deps->from, tmp, k, deps->msg.deps, deps->output[k].data.data);
#endif
        /* If this is the only call then force the remote deps propagation */
        deps = remote_dep_release_incoming(es, deps, complete_mask);
    }

    /* Store the request in the rdv queue if any unsatisfied dep exist at this point */
    if(NULL != deps) {
        assert(0 != deps->incoming_mask);
        assert(0 != deps->msg.output_mask);
        parsec_list_nolock_push_sorted(&dep_activates_fifo, (parsec_list_item_t*)deps, rdep_prio);
    }

    /* Check if we have any pending GET orders */
    if(parsec_ce.can_serve(&parsec_ce) && !parsec_list_nolock_is_empty(&dep_activates_fifo)) {
        deps = (parsec_remote_deps_t*)parsec_list_nolock_pop_front(&dep_activates_fifo);
        remote_dep_comm_get_start(es, deps);
    }
}

static int
remote_dep_comm_save_activate_cb(parsec_comm_engine_t *ce, parsec_ce_tag_t tag,
                                void *msg, size_t msg_size, int src,
                                void *cb_data)
{
    (void) tag; (void) cb_data;
    parsec_execution_stream_t* es = &parsec_comm_es;

    PARSEC_PINS(es, ACTIVATE_CB_BEGIN, NULL);
#if defined(PARSEC_DEBUG_NOISIER)
    char tmp[MAX_TASK_STRLEN];
#endif
    int position = 0, length = msg_size, rc;
    parsec_remote_deps_t* deps = NULL;

    while(position < length) {
        deps = remote_deps_allocate(&parsec_remote_dep_context.freelist);

        ce->unpack(ce, msg, length, &position, &deps->msg, dep_count, dep_dtt);
        deps->from = src;
        deps->eager_msg = (char*)msg + position;

        /* Retrieve the data arenas and update the msg.incoming_mask to reflect
         * the data we should be receiving from the predecessor.
         */
        rc = remote_dep_get_datatypes(es, deps, 0, &position);
        /* Only remote_dep_get_datatypes() reads eager_msg, and msg is reused once
         * this callback returns. Past this point deps is either stored for later
         * or handed to remote_dep_comm_recv_activate(), which may release it to
         * the freelist, where another thread can take it at once: deps must not
         * be touched after that call. */
        deps->eager_msg = NULL;

        if( -1 == rc ) {
            /* the corresponding tp doesn't exist, yet. Put it in unexpected */
            char* packed_buffer;
            PARSEC_DEBUG_VERBOSE(10, parsec_debug_output, "RDEP:\tFROM\t%d\tActivate NoTPool\t% -8s\tk=%d\twith datakey %lx\tparams %lx",
                    deps->from, remote_dep_cmd_to_string(&deps->msg, tmp, MAX_TASK_STRLEN),
                    0, deps->msg.deps, deps->msg.output_mask);
            /* Copy the eager data to some temp storage */
            packed_buffer = malloc(deps->msg.length);
            memcpy(packed_buffer, msg + position, deps->msg.length);
            position += deps->msg.length;  /* move to the next order */
            deps->taskpool = (parsec_taskpool_t*)packed_buffer;  /* temporary storage */
            parsec_list_nolock_push_back(&dep_activates_noobj_fifo, (parsec_list_item_t*)deps);
            continue;
        } else {
            assert(deps->taskpool != NULL);
            if( -2 == rc ) { /* DTD problems, defer activating this remote dep */
                assert(deps->incoming_mask != deps->msg.output_mask);
                continue;
            }
        }

        PARSEC_DEBUG_VERBOSE(20, parsec_debug_output, "RDEP:\tFROM\t%d\tActivate\t% -8s\tk=%d\twith datakey %lx\tparams %lx",
               src, remote_dep_cmd_to_string(&deps->msg, tmp, MAX_TASK_STRLEN),
               0, deps->msg.deps, deps->msg.output_mask);
        /* Import the activation message and prepare for the reception */
        remote_dep_comm_recv_activate(es, deps, msg,
                                     position + deps->msg.length, &position);
        assert( parsec_param_enable_aggregate || (position == length));
    }
    assert(position == length);
    PARSEC_PINS(es, ACTIVATE_CB_END, NULL);
    return 1;
}

void
remote_dep_comm_new_taskpool(parsec_execution_stream_t* es,
                            dep_cmd_item_t *dep_cmd_item)
{
    parsec_taskpool_t* obj = dep_cmd_item->cmd.new_taskpool.tp;
    parsec_list_item_t *item;
#if defined(PARSEC_DEBUG_NOISIER)
    char tmp[MAX_TASK_STRLEN];
#endif
    PARSEC_DEBUG_VERBOSE(10, parsec_debug_output, "OPAQUE_RDEP: ThreadID %"PRIxPTR"\tNew taskpool %d registered",
                         (intptr_t)pthread_self(), obj->taskpool_id);
    for(item = PARSEC_LIST_ITERATOR_FIRST(&dep_activates_noobj_fifo);
        item != PARSEC_LIST_ITERATOR_END(&dep_activates_noobj_fifo);
        item = PARSEC_LIST_ITERATOR_NEXT(item) ) {
        parsec_remote_deps_t* deps = (parsec_remote_deps_t*)item;
        if( deps->msg.taskpool_id == obj->taskpool_id ) {
            char* buffer = (char*)deps->taskpool;  /* get back the buffer from the "temporary" storage */
            int rc, position = 0;
            deps->taskpool = NULL;
            deps->eager_msg = buffer;  /* provide get_datatype with access to the remote sizes */
            rc = remote_dep_get_datatypes(es, deps, PARSEC_DTD_SKIP_SAVING, &position); assert( -1 != rc );
            /* back to NULL: no one else reads it, and deps may be released by
             * remote_dep_comm_recv_activate() below */
            deps->eager_msg = NULL;
            assert(deps->taskpool != NULL);
            PARSEC_DEBUG_VERBOSE(10, parsec_comm_output_stream, "RDEP:\tFROM\t%d\tActivate NEWOBJ\t% -8s\twith datakey %lx\tparams %lx",
                    deps->from, remote_dep_cmd_to_string(&deps->msg, tmp, MAX_TASK_STRLEN),
                    deps->msg.deps, deps->msg.output_mask);

            item = parsec_list_nolock_remove(&dep_activates_noobj_fifo, item);

            /* In case of DTD execution, receiving rank might not have discovered
             * the task responsible for this message. We save this activation message
             * in a hash table for deferred activation, when the task is locally discovered.
             */
            if( -2 == rc ) { /* DTD problems, defer activating this remote dep */
                deps->taskpool = (parsec_taskpool_t*) buffer;
                continue;
            }

            remote_dep_comm_recv_activate(es, deps, buffer, deps->msg.length, &position);
            free(buffer);
            (void)rc;
        }
    }
    remote_dep_dec_flying_messages(obj);
}

/* In DTD runs, remote nodes might ask us to activate tasks that has not been
 * discovered in the local node yet. We delay activation of those tasks and
 * push the dep in a hash table. As soon as we discover the remote task, for
 * which an activation is already pending, we issue a command to activate that
 * dep, This function does the necessary steps to continue the activation of
 * the remote task.
 */
static void
remote_dep_comm_release_delayed_deps(parsec_execution_stream_t* es,
                                    dep_cmd_item_t *item)
{
    PARSEC_PINS(es, ACTIVATE_CB_BEGIN, NULL);
    parsec_remote_deps_t *deps = item->cmd.release.deps;
    int rc, position = 0;
    char* buffer = (char*)deps->taskpool;  /* get back the buffer from the "temporary" storage */
    deps->taskpool = NULL;  /* get_datatype require no taskpool to be set. */

    rc = remote_dep_get_datatypes(es, deps, 1, &position);

    assert(rc != -2);
    (void)rc;

    assert(deps != NULL);
    remote_dep_comm_recv_activate(es, deps, buffer, deps->msg.length, &position);
    free(buffer);
    PARSEC_PINS(es, ACTIVATE_CB_END, NULL);
}

static void remote_dep_comm_get_start(parsec_execution_stream_t* es,
                                     parsec_remote_deps_t* deps)
{
    remote_dep_wire_activate_t* task = &(deps->msg);
    int from = deps->from, k, count, nbdtt;
    remote_dep_wire_get_t msg;
    parsec_datatype_t dtt;
#if defined(PARSEC_DEBUG_NOISIER)
    char tmp[MAX_TASK_STRLEN];
    tmp[0] = '\0';
    PARSEC_DEBUG_VERBOSE_ENABLED(10, parsec_debug_output,
                                 remote_dep_cmd_to_string(task, tmp, MAX_TASK_STRLEN));
#endif
    for(k = count = 0; deps->incoming_mask >> k; k++)
        if( ((1U<<k) & deps->incoming_mask) ) count++;

    (void)es;
    DEBUG_MARK_CTL_MSG_ACTIVATE_RECV(from, (void*)task, task);

    msg.source_deps = task->deps; /* the deps copied from activate message from source */
    msg.callback_fn = (uintptr_t)remote_dep_comm_get_end_cb; /* We let the source know to call this
                                                             * function when the PUT is over, in a true
                                                             * one sided case the (integer) value of this
                                                             * function pointer will be registered as the
                                                             * TAG to receive the same notification. */

    for(k = 0; deps->incoming_mask >> k; k++) {
        if( !((1U<<k) & deps->incoming_mask) ) continue;
        msg.output_mask = 0;  /* Only get what I need */
        msg.output_mask |= (1U<<k);

        /* We pack the callback data that should be passed to us when the other side
         * notifies us to invoke the callback_fn we have assigned above
         */
        remote_dep_cb_data_t *callback_data = (remote_dep_cb_data_t *) parsec_thread_mempool_allocate
                                                    (parsec_remote_dep_cb_data_mempool->thread_mempools);
        callback_data->deps = deps;
        callback_data->k    = k;

        /* prepare the local receiving data */
        assert(NULL == deps->output[k].data.data); /* we do not support in-place tiles now, make sure it doesn't happen yet */
        if(NULL == deps->output[k].data.data) {
            /* Receiving straight into accelerator memory picks a device before
             * the placement of the successors that will read the data is
             * known. Should one of them land on an accelerator that cannot
             * read the one chosen here, it would have no reachable source at
             * all, as nothing mirrors an incoming value back to the host. Take
             * the host detour whenever the devices do not all reach each other.
             */
            int preferred_device = deps->output[k].data.preferred_device;
            parsec_device_module_t *preferred_module =
                (0 < preferred_device) ? parsec_mca_device_get(preferred_device) : NULL;
            int best_device = ((NULL != preferred_module) &&
                               (0 != (parsec_comm_buffer_device_types & preferred_module->type)) &&
                               !parsec_device_peer_mesh_incomplete) ?
                              preferred_device : 0;
            int pinned;
            deps->output[k].data.data = remote_dep_receive_allocate(deps, k, NULL, best_device, &pinned);
            if( pinned ) deps->pinned_mask |= (1U << k);
        }
        /* Mark the data under transfer */
        deps->output[k].data.data->data_transfer_status = PARSEC_DATA_STATUS_UNDER_TRANSFER;
        deps->output[k].data.data->flags |= PARSEC_DATA_FLAG_TRANSIT;
        dtt = deps->output[k].data.wire.layout.datatype;
        nbdtt = deps->output[k].data.wire.layout.count;
        /* A forwarding parent (deps->from is not the root) sends what
         * remote_dep_adapt_to_received() described from its own receive. When
         * this rank's description of the same payload is int8 (a payload
         * shorter than a receive that is contiguous in order), post int8 over
         * the whole declared span: the parent sends int8 too, unless it
         * declared another type for the flow, one that is not contiguous in
         * order or that the payload fills. The root sends its own type, which
         * this rank cannot know, so a receive straight from the root keeps the
         * declared type as it always did. A span that does not fit an int
         * count also keeps the declared receive.
         *
         * Only remote_dep_adapt_to_received() makes src int8 while dst is
         * another type. */
        if( (deps->from != deps->root) &&
            (deps->output[k].data.wire.forward.datatype == parsec_datatype_int8_t) &&
            (dtt != parsec_datatype_int8_t) ) {
            int elem_pack = 0;
            if( (PARSEC_SUCCESS == parsec_ce.pack_size(&parsec_ce, 1, dtt, &elem_pack)) &&
                (elem_pack > 0) &&
                ((uint64_t)elem_pack * deps->output[k].data.wire.layout.count <= (uint64_t)INT_MAX) ) {
                dtt = parsec_datatype_int8_t;
                nbdtt = (int)((uint64_t)elem_pack * deps->output[k].data.wire.layout.count);
            }
        }

        /* We have the remote mem_handle.
         * Let's allocate our mem_reg_handle
         * and let the source know.
         */
        parsec_ce_mem_reg_handle_t receiver_memory_handle;
        size_t receiver_memory_handle_size;
        /* Receive at layout.displ, where the eager path unpacks to */
        void *recvptr = (char*)PARSEC_DATA_COPY_GET_PTR(deps->output[k].data.data) +
                        deps->output[k].data.wire.layout.displ;

        if(parsec_ce.capabilites.supports_noncontiguous_datatype) {
            parsec_ce.mem_register(recvptr, PARSEC_MEM_TYPE_NONCONTIGUOUS,
                                   nbdtt, dtt,
                                   -1,
                                   &receiver_memory_handle, &receiver_memory_handle_size);
        } else {
            /* TODO: Implement converter to pack and unpack
             * register the whole region including the holes because we don't support sparse
             * registration. */
            ptrdiff_t extent, lb;
            parsec_type_extent(dtt, &lb, &extent); (void)lb;
            parsec_ce.mem_register(recvptr, PARSEC_MEM_TYPE_CONTIGUOUS,
                                   -1, parsec_datatype_uint8_t,
                                   nbdtt * extent,
                                   &receiver_memory_handle, &receiver_memory_handle_size);

        }

#if defined(PARSEC_DEBUG_NOISIER)
        int _size;
        parsec_type_size(dtt, &_size);
        PARSEC_DEBUG_VERBOSE(10, parsec_debug_output,
                             "RDEP:\tTO\t%d\tGet START\t% -8s\tk=%d\twith datakey %lx at %p type 0x%" PRIxPTR " size %d count %d displ %ld \t(k=%d, dst_mem_handle=%p)",
                             from, tmp, k, task->deps,
                             PARSEC_DATA_COPY_GET_PTR(deps->output[k].data.data),
                             (uintptr_t)dtt, _size, nbdtt,
                             deps->output[k].data.wire.layout.displ, k, receiver_memory_handle);
#endif

        callback_data->memory_handle = receiver_memory_handle;

        /* We need multiple information to be passed to the callback_fn we have assigned above.
         * We pack the pointer to this callback_data and pass to the other side so we can complete
         * cleanup and take necessary action when the data is available on our side */
        msg.remote_callback_data = (remote_dep_datakey_t)callback_data;

        /* We pack the static message(remote_dep_wire_get_t) and our memory_handle and send this message
         * to the source. Source is anticipating this exact configuration.
         */
        int buf_size = sizeof(remote_dep_wire_get_t) + receiver_memory_handle_size;
        void *buf = malloc(buf_size);
        memcpy( buf,
                &msg,
                sizeof(remote_dep_wire_get_t) );
        memcpy( ((char*)buf) +  sizeof(remote_dep_wire_get_t),
                receiver_memory_handle,
                receiver_memory_handle_size );

#if defined(PARSEC_PROF_TRACE)
        uint64_t event_id = remote_dep_comm_profiling_event_id();
        callback_data->event_id = event_id;
#endif /* PARSEC_PROF_TRACE */

        /* Send AM */
        TAKE_TIME_WITH_INFO(es->es_profile, RDEP_Data_pldr_sk, event_id, k,
                            from, es->virtual_process->parsec_context->my_rank,
                            *task, nbdtt, dtt);
        TAKE_TIME_WITH_INFO(es->es_profile, RDEP_Data_ctl_sk, event_id, k,
                            from, es->virtual_process->parsec_context->my_rank,
                            *task, nbdtt, dtt);
        parsec_ce.send_am(&parsec_ce, PARSEC_CE_REMOTE_DEP_GET_DATA_TAG, from, buf, buf_size);
        TAKE_TIME(es->es_profile, RDEP_Data_ctl_ek, event_id);

        free(buf);

        parsec_comm_gets++;
    }
}

static void remote_dep_comm_get_end(parsec_execution_stream_t* es,
                                   int idx,
                                   parsec_remote_deps_t* deps)
{
    /* The ref on the data will be released below */
    remote_dep_release_incoming(es, deps, (1U<<idx));
}

static int
remote_dep_comm_get_end_cb(parsec_comm_engine_t *ce,
                          parsec_ce_tag_t tag,
                          void *msg,
                          size_t msg_size,
                          int src,
                          void *cb_data)
{
    (void) ce; (void) tag; (void) msg_size; (void) cb_data; (void) src;
    parsec_execution_stream_t* es = &parsec_comm_es;

    /* We send 8 bytes to the source to give it back to us when the PUT is completed,
     * let's retrieve that
     */
    uintptr_t *retrieve_pointer_to_callback = (uintptr_t *)msg;
    remote_dep_cb_data_t *callback_data = (remote_dep_cb_data_t *)*retrieve_pointer_to_callback;
    parsec_remote_deps_t *deps = (parsec_remote_deps_t *)callback_data->deps;

#if defined(PARSEC_DEBUG_NOISIER)
    char tmp[MAX_TASK_STRLEN];
#endif

    PARSEC_DEBUG_VERBOSE(6, parsec_debug_output, "RDEP:\tFROM\t%d\tGet END  \t% -8s\tk=%d\twith datakey na\tparams %lx\t(tag=%d)",
            src, remote_dep_cmd_to_string(&deps->msg, tmp, MAX_TASK_STRLEN),
            callback_data->k, deps->incoming_mask, src);


#if defined(PARSEC_PROF_TRACE)
    TAKE_TIME(es->es_profile, RDEP_Data_pldr_ek, callback_data->event_id);
#endif /* PARSEC_PROF_TRACE */

#if defined(PARSEC_DEBUG_WIRE_CHECKSUM)
    /* Hash what arrived, as the sender hashed what it sent: src is the
     * received message (see remote_dep_adapt_to_received()), dst the
     * possibly longer declared receive. */
    remote_dep_log_payload("RECV", deps->from, deps->taskpool->context->my_rank,
                           &deps->msg,
                           deps->output[callback_data->k].data.data,
                           deps->output[callback_data->k].data.wire.layout.displ, callback_data->k,
                           deps->output[callback_data->k].data.wire.forward.datatype,
                           deps->output[callback_data->k].data.wire.forward.count);
#endif

    remote_dep_comm_get_end(es, callback_data->k, deps);

    parsec_ce.mem_unregister(&callback_data->memory_handle);
    parsec_thread_mempool_free(parsec_remote_dep_cb_data_mempool->thread_mempools, callback_data);

    parsec_comm_gets--;

    return 1;
}

/**
 * @brief Called in the context of the communication thread once a change in the
 * configuration has been noticed. This allows the full reconfiguration of the
 * communication engine, including the allocation of the necessary structures on
 * the correct memory node. In a single-process run there is no communication
 * thread, and remote_dep_dequeue_on() calls it instead, on the thread that
 * turns the engine on (parsec_context_start(), a wait or test entry point, or
 * the DTD lazy start).
 * 
 * @param context 
 * @return int mostly PARSEC_SUCCESS
 */
int remote_dep_ce_reconfigure(parsec_context_t* context)
{
    int same_pos_items_size = context->nb_nodes + (int)DEP_LAST;

    /**
     * Finalize the initialization of the upper level structures
     * Worst case: one of the DAGs is going to use up to
     * MAX_PARAM_COUNT times nb_nodes dependencies.
     */
    remote_deps_allocation_init(context->nb_nodes, MAX_PARAM_COUNT);

    /* Each slot points at the first pending command of one peer or one action
     * while it waits in the ordered fifo. Replace the array only when its size
     * has to change, so that turning the engine on again (once per context
     * start) never drops the slot of a command that is still queued. */
    if( same_pos_items_size != remote_dep_same_pos_items_size ) {
        free(remote_dep_same_pos_items);
        remote_dep_same_pos_items = (dep_cmd_item_t**)calloc(same_pos_items_size,
                                                            sizeof(dep_cmd_item_t*));
        remote_dep_same_pos_items_size = same_pos_items_size;
    }

    if(1 < context->nb_nodes) {
        /* if nb_nodes==1, the parsec comm engine does not run with its own thread, so don't change the thread
         * execution stream to parsec_comm_es. */
        parsec_set_my_execution_stream(&parsec_comm_es);
    }

    return PARSEC_SUCCESS;
}

int
remote_dep_ce_init(parsec_context_t* context)
{
    int rc;

    assert(NULL == parsec_remote_dep_cb_data_mempool);

    PARSEC_OBJ_CONSTRUCT(&dep_activates_fifo, parsec_list_t);
    PARSEC_OBJ_CONSTRUCT(&dep_activates_noobj_fifo, parsec_list_t);
    PARSEC_OBJ_CONSTRUCT(&dep_put_fifo, parsec_list_t);

    /* Register Persistent requests */
    rc = parsec_ce.tag_register(PARSEC_CE_REMOTE_DEP_ACTIVATE_TAG, remote_dep_comm_save_activate_cb, context,
                                DEP_SHORT_BUFFER_SIZE * sizeof(char));
    if( PARSEC_SUCCESS != rc ) {
        parsec_warning("[CE] Failed to register communication tag PARSEC_CE_REMOTE_DEP_ACTIVATE_TAG (error %d)\n", rc);
        parsec_comm_engine_fini(&parsec_ce);
        return rc;
    }
    rc = parsec_ce.tag_register(PARSEC_CE_REMOTE_DEP_GET_DATA_TAG, remote_dep_comm_save_put_cb, context,
                                4096);
    if( PARSEC_SUCCESS != rc ) {
        parsec_warning("[CE] Failed to register communication tag PARSEC_CE_REMOTE_DEP_GET_DATA_TAG (error %d)\n", rc);
        parsec_ce.tag_unregister(PARSEC_CE_REMOTE_DEP_ACTIVATE_TAG);
        parsec_comm_engine_fini(&parsec_ce);
        return rc;
    }

    parsec_remote_dep_cb_data_mempool = (parsec_mempool_t*) malloc (sizeof(parsec_mempool_t));
    parsec_mempool_construct(parsec_remote_dep_cb_data_mempool,
                             PARSEC_OBJ_CLASS(remote_dep_cb_data_t), sizeof(remote_dep_cb_data_t),
                             offsetof(remote_dep_cb_data_t, mempool_owner),
                             1);
    /* Lazy or delayed initializations */
    remote_dep_comm_initialize_execution_stream(context);
    return PARSEC_SUCCESS;
}

int remote_dep_ce_fini(parsec_context_t* context)
{
    (void)context;
    remote_dep_comm_profiling_fini();

    // Unregister tags
    parsec_ce.tag_unregister(PARSEC_CE_REMOTE_DEP_ACTIVATE_TAG);
    parsec_ce.tag_unregister(PARSEC_CE_REMOTE_DEP_GET_DATA_TAG);
    //parsec_ce.tag_unregister(PARSEC_CE_REMOTE_DEP_PUT_END_TAG);

    if( NULL != parsec_remote_dep_cb_data_mempool ) {
        parsec_mempool_destruct(parsec_remote_dep_cb_data_mempool);
        free(parsec_remote_dep_cb_data_mempool); parsec_remote_dep_cb_data_mempool = NULL;
    }
    if( NULL != remote_dep_same_pos_items ) {
        free(remote_dep_same_pos_items); remote_dep_same_pos_items = NULL;
        remote_dep_same_pos_items_size = 0;
    }

    PARSEC_OBJ_DESTRUCT(&dep_activates_fifo);
    PARSEC_OBJ_DESTRUCT(&dep_activates_noobj_fifo);
    PARSEC_OBJ_DESTRUCT(&dep_put_fifo);

    return 0;
}
