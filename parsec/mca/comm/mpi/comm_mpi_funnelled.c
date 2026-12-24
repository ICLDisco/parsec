/*
 * Copyright (c) 2009-2023 The University of Tennessee and The University
 *                         of Tennessee Research Foundation.  All rights
 *                         reserved.
 * Copyright (c) 2026      NVIDIA Corporation.  All rights reserved.
 */
/**
 * @file
 *
 * Funnelled MPI implementation of the communication engine callbacks.
 *
 * This file is intentionally still transport-specific after the first comm MCA
 * componentization step.  The generic remote-dependency protocol continues to
 * call through parsec_comm_engine_t, while this backend provides the MPI active
 * message, memory-handle, pack/unpack, and progress operations.
 */

#include <mpi.h>
#include <assert.h>
#include <stdlib.h>
#include <stdio.h>
#include "comm_mpi_funnelled.h"
#if defined(PARSEC_HAVE_MPIX_QUERY_CUDA_SUPPORT) || defined(PARSEC_HAVE_MPIX_QUERY_ROCM_SUPPORT)
/* MPIX_Query_cuda_support() and friends live here, not in mpi.h. */
#include <mpi-ext.h>
#endif
#include "parsec/remote_dep.h"
#include "parsec/class/parsec_hash_table.h"
#include "parsec/class/dequeue.h"
#include "parsec/class/list.h"
#include "parsec/execution_stream.h"
#include "parsec/utils/debug.h"
#include "parsec/utils/mca_param.h"
#if defined(PARSEC_HAVE_DEV_CUDA_SUPPORT)
#include "parsec/mca/device/device_gpu.h"
#endif  /* defined(PARSEC_HAVE_DEV_CUDA_SUPPORT) */

static int
mpi_no_thread_push_posted_req(parsec_comm_engine_t *ce);

/* These are only ever reached through the communication engine function table,
 * which is filled in before they are defined. */
static int
parsec_mpi_no_thread_taskpool_sync_ids(parsec_comm_engine_t *ce,
                                       intptr_t comm_ctx,
                                       uint32_t *next_taskpool_id);
static int
parsec_mpi_no_thread_node_reduce(parsec_comm_engine_t *ce,
                                 void *buffer, int count,
                                 parsec_datatype_t dtt,
                                 parsec_ce_reduce_op_t op,
                                 int *nb_local);
static int
parsec_mpi_no_thread_describe(parsec_comm_engine_t *ce,
                              size_t len, char *description);

// TODO put all the active ones(for debug) in a table and create a mempool
parsec_mempool_t *mpi_funnelled_mem_reg_handle_mempool = NULL;

/* Memory handles, opaque to upper layers */
typedef struct mpi_funnelled_mem_reg_handle_s {
    parsec_list_item_t        super;
    parsec_thread_mempool_t *mempool_owner;
    void *self;
    void *mem;
    parsec_datatype_t datatype;
    int count;
} mpi_funnelled_mem_reg_handle_t;

PARSEC_DECLSPEC PARSEC_OBJ_CLASS_DECLARATION(mpi_funnelled_mem_reg_handle_t);

/* To create object of class mpi_funnelled_mem_reg_handle_t that inherits
 * parsec_list_item_t class
 */
PARSEC_OBJ_CLASS_INSTANCE(mpi_funnelled_mem_reg_handle_t, parsec_list_item_t,
                   NULL, NULL);

/* Pointers are converted to long to be used as keys to fetch data in the get
 * rdv protocol. Make sure we can carry pointers correctly.
 */
#ifdef PARSEC_HAVE_LIMITS_H
#include <limits.h>
#endif
#if ULONG_MAX < UINTPTR_MAX
#error "unsigned long is not large enough to hold a pointer!"
#endif

/* note: tags are necessary to order communication between pairs. They are used to
 * correctly handle data transfers, as each data provider will provide a tag which
 * combined with the source ensure message matching consistency. As MPI requires the
 * max tag to be positive, initializing it to a negative value allows us to check
 * if the layer has been initialized or not.
 */
static int MAX_MPI_TAG = -1, mca_tag_ub = -1;
/*
 * Track MPI ownership explicitly. Applications that initialized MPI keep
 * ownership of MPI_Finalize(); PaRSEC only finalizes MPI when the MPI backend
 * had to initialize it during parsec_init().
 */
static int mpi_funnelled_initialized_mpi = 0;
/*
 * MPI cannot be initialized twice, so a later context cannot use this backend.
 * Remembered to report the real cause to a second parsec_init().
 */
static int mpi_funnelled_finalized_mpi = 0;
/*
 * context->comm_ctx is also owned by the MPI backend when the backend installs
 * the default communicator or duplicates a user-provided communicator through
 * set_ctx().  The communication engine may later replace that duplicate with
 * parsec_ce_mpi_comm, which has its own lifetime.
 */
static int mpi_funnelled_context_comm_owned = 0;
static volatile int __VAL_NEXT_TAG = 0;
#if INT_MAX == INT32_MAX
#define next_tag_cas(t, o, n) parsec_atomic_cas_int32(t, o, n)
#elif INT_MAX == INT64_MAX
#define next_tag_cas(t, o, n) parsec_atomic_cas_int64(t, o, n)
#else
#error "next_tag_cas written to support sizeof(int) of 4 or 8"
#endif
static inline int next_tag(int k) {
    int __tag, __tag_o, __next_tag;
reread:
    __tag = __tag_o = __VAL_NEXT_TAG;
    if( __tag > (MAX_MPI_TAG-k) ) {
        PARSEC_DEBUG_VERBOSE(20, parsec_comm_output_stream, "rank %d tag rollover: min %d < %d (+%d) < max %d", parsec_debug_rank,
                0, __tag, k, MAX_MPI_TAG);
        __tag = 0;
    }
    __next_tag = __tag+k;

    if( parsec_comm_es.virtual_process->parsec_context->flags & PARSEC_CONTEXT_FLAG_COMM_MT ) {
        if(!next_tag_cas(&__VAL_NEXT_TAG, __tag_o, __next_tag)) {
            goto reread;
        }
    }
    else {
        __VAL_NEXT_TAG = __next_tag;
    }
    return __tag;
}

static const char *
mpi_funnelled_thread_level_name(int level)
{
    switch(level) {
    case MPI_THREAD_SINGLE:     return "MPI_THREAD_SINGLE";
    case MPI_THREAD_FUNNELED:   return "MPI_THREAD_FUNNELED";
    case MPI_THREAD_SERIALIZED: return "MPI_THREAD_SERIALIZED";
    case MPI_THREAD_MULTIPLE:   return "MPI_THREAD_MULTIPLE";
    default:                    return "MPI_THREAD_UNKNOWN";
    }
}

static int
mpi_funnelled_requested_thread_level(void)
{
    /*
     * When PaRSEC owns MPI initialization, ask MPI for the strongest guarantee.
     * The existing comm_thread_multiple logic still decides whether PaRSEC uses
     * concurrent MPI access internally, but applications and tests may call MPI
     * collectives after parsec_init() while PaRSEC is active.
     *
     * An application that needs a weaker level must initialize MPI itself.
     */
    return MPI_THREAD_MULTIPLE;
}

static void
mpi_funnelled_release_context_comm(parsec_context_t *context)
{
    if( mpi_funnelled_context_comm_owned && (-1 != context->comm_ctx) ) {
        MPI_Comm comm = (MPI_Comm)context->comm_ctx;

        if( (MPI_COMM_NULL != comm) &&
            (MPI_COMM_WORLD != comm) ) {
            MPI_Comm_free(&comm);
        }
        context->comm_ctx = -1;
        mpi_funnelled_context_comm_owned = 0;
    }
}

/* Count and protect the internal building of the arrays of AM */
static int parsec_ce_am_design_version = 0;
static int parsec_ce_am_build_version = 0;
static parsec_atomic_lock_t parsec_ce_am_build_lock = PARSEC_ATOMIC_UNLOCKED;
static int mpi_funnelled_tag_unregister_unsafe_internal(parsec_ce_tag_t tag);

/* Range of index allowed for each type of request.
 * For registered tags, each gets a tested window in array_of_requests,
 * backed by a larger pool of posted persistent receives owned by the tag.
 * Dynamic requests use the remaining slots in array_of_requests.
 */
#define MPI_FUNNELLED_AM_POSTED_DEFAULT      (2 * DEP_NB_CONCURRENT)
#define MPI_FUNNELLED_DYNAMIC_REQ_DEFAULT    30
#define MPI_FUNNELLED_DYNAMIC_RECV_DEFAULT   15

static int parsec_param_comm_mpi_am_posted_requests = MPI_FUNNELLED_AM_POSTED_DEFAULT;
static int parsec_param_comm_mpi_am_tested_requests = 0;
static int parsec_param_comm_mpi_dynamic_requests = MPI_FUNNELLED_DYNAMIC_REQ_DEFAULT;
static int parsec_param_comm_mpi_dynamic_recv_requests = MPI_FUNNELLED_DYNAMIC_RECV_DEFAULT;

typedef enum parsec_ce_tag_status_e {
    PARSEC_CE_TAG_STATUS_INACTIVE = 1,
    PARSEC_CE_TAG_STATUS_ENABLE,
    PARSEC_CE_TAG_STATUS_ACTIVE,
    PARSEC_CE_TAG_STATUS_DISABLE
} parsec_ce_tag_status_t;

typedef struct mpi_funnelled_tag_s {
    parsec_ce_tag_t tag; /* tag user wants to register */
    int16_t start_idx; /* Records the starting index for every TAG
                        * to unregister from the array_of_[requests/indices/statuses]
                        */
    int req_count; /* Number of posted persistent receives owned by this AM tag. */
    int tested_count; /* Number of this tag's posted requests present in MPI_Testsome. */
    int req_idx; /* Next request from the posted pool to move into the tested window. */
    parsec_ce_tag_status_t status;  /* The current status of this tag (inactive/active, enable/disable) */
    size_t  msg_length; /* Maximum length allowed to send for this TAG */
    parsec_ce_am_callback_t callback;  /* callback to call upon reception of the
                                          associated AM */
    void*  cb_data;  /* upper-level data to pass back to the callback */
    char*  am_backend_memory; /* Buffer where we will receive msg for each TAG. This area is
                               * allocated to host the number of AM messages for this tag times
                               * the msg_length. It is better if the msg_length is a multiple of the
                               * cache lines size.
                               */
    MPI_Request *reqs; /* All posted persistent receive requests for this tag. */
    bool *reqs_in_testsome; /* Tracks which posted receives are in the tested window. */
} mpi_funnelled_tag_t;

static struct mpi_funnelled_tag_s parsec_mpi_funnelled_array_of_registered_tags[PARSEC_MAX_REGISTERED_TAGS];

typedef enum mpi_funnelled_callback_type_e {
    MPI_FUNNELLED_TYPE_AM       = 0, /* indicating active message */
    MPI_FUNNELLED_TYPE_ONESIDED = 1,  /* indicating one sided */
    MPI_FUNNELLED_TYPE_ONESIDED_MIMIC_AM = 2  /* indicating one sided with am callback type */
} mpi_funnelled_callback_type_t;

/* Structure to hold information about callbacks,
 * since we have multiple type of callbacks (active message and one-sided,
 * we store a type to know which to call.
 */
typedef struct mpi_funnelled_callback_s {
    long storage1; /* callback data */
    long storage2; /* callback data */
    void *cb_data; /* callback data */
    mpi_funnelled_callback_type_t type;
    mpi_funnelled_tag_t *tag_reg;
    bool is_dynamic_recv;

    union {
        struct {
            parsec_ce_am_callback_t fct;
        } am;
        struct {
            parsec_ce_am_callback_t fct;
            void *msg;
        } onesided_mimic_am;
    } cb_type;
    struct {
        parsec_ce_onesided_callback_t fct;
        parsec_ce_mem_reg_handle_t lreg; /* local memory handle */
        ptrdiff_t ldispl; /* displacement for local memory handle */
        parsec_ce_mem_reg_handle_t rreg; /* remote memory handle */
        ptrdiff_t rdispl; /* displacement for remote memory handle */
        size_t size; /* size of data */
        int remote; /* remote process id */
        int tag;
    } onesided;
} mpi_funnelled_callback_t;

/* The internal communicators used by the CE to host its requests and
 * other operations. Some are copies of the context->comm_ctx (which is
 * a duplicate of whatever the user provided upon initialization). We
 * use two communicators one for handling the AM and the other dedicated
 * to moving data around.
 */
static MPI_Comm parsec_ce_mpi_am_comm[PARSEC_MAX_REGISTERED_TAGS] = {MPI_COMM_NULL};  /* Active message communicator */
static MPI_Comm parsec_ce_mpi_comm = MPI_COMM_NULL;     /* Data moving communicator */
/* The internal communicator for all intra-node communications */
static MPI_Comm parsec_ce_mpi_self_comm = MPI_COMM_NULL;
/* The processes of the context communicator that share this node. Built on
 * first use. */
static MPI_Comm parsec_ce_mpi_node_comm = MPI_COMM_NULL;

static mpi_funnelled_callback_t *array_of_callbacks;
static MPI_Request              *array_of_requests;
static int                      *array_of_indices;
static MPI_Status               *array_of_statuses;

/** The expected size of the next version of the arrays of requests */
static int size_of_total_reqs = 0;
/** The current size of the arrays of requests. */
static int current_size_of_total_reqs = 0;
static int mpi_funnelled_last_active_req = 0;
static int mpi_funnelled_static_req_idx = 0;
static int mpi_funnelled_num_recv_req_in_arr = 0;

#if defined(PARSEC_HAVE_MPI_OVERTAKE)
static int parsec_param_enable_mpi_overtake = 1;
#else
static int parsec_param_enable_mpi_overtake = 0;  /* Default to 0 if not supported to avoid complaints about the MCA */
#endif

/* List to hold pending requests */
parsec_list_t mpi_funnelled_dynamic_sendreq_fifo; /* ordered non threaded fifo */
parsec_list_t mpi_funnelled_dynamic_recvreq_fifo; /* ordered non threaded fifo */
parsec_mempool_t *mpi_funnelled_dynamic_req_mempool = NULL;

/* What this MPI turned out to accept as a communication buffer, settled once
 * by mpi_funnelled_settle_buffer_device_types() and then reported as a
 * capability. Host memory is the floor, not a claim. */
static uint8_t mpi_funnelled_buffer_device_types = PARSEC_DEV_CPU;

/* This structure is used to save all the information necessary to
 * invoke a callback after a MPI_Request is satisfied
 */
typedef struct mpi_funnelled_dynamic_req_s {
    parsec_list_item_t super;
    parsec_thread_mempool_t *mempool_owner;
    int post_isend;
    MPI_Request request;
    mpi_funnelled_callback_t cb;
} mpi_funnelled_dynamic_req_t;

PARSEC_DECLSPEC PARSEC_OBJ_CLASS_DECLARATION(mpi_funnelled_dynamic_req_t);

/* To create object of class mpi_funnelled_dynamic_req_t that inherits
 * parsec_list_item_t class
 */
PARSEC_OBJ_CLASS_INSTANCE(mpi_funnelled_dynamic_req_t, parsec_list_item_t,
                   NULL, NULL);

static void mpi_funnelled_normalize_params(void)
{
    if( parsec_param_comm_mpi_am_posted_requests <= 0 ) {
        parsec_param_comm_mpi_am_posted_requests = MPI_FUNNELLED_AM_POSTED_DEFAULT;
    }
    if( parsec_param_comm_mpi_am_tested_requests <= 0 ) {
        parsec_param_comm_mpi_am_tested_requests = parsec_param_comm_mpi_am_posted_requests / 4;
        if( parsec_param_comm_mpi_am_tested_requests <= 0 ) {
            parsec_param_comm_mpi_am_tested_requests = 1;
        }
    }
    if( parsec_param_comm_mpi_am_tested_requests > parsec_param_comm_mpi_am_posted_requests ) {
        parsec_warning("runtime_comm_mpi_am_tested_requests (%d) is larger than runtime_comm_mpi_am_posted_requests (%d); capping it.",
                       parsec_param_comm_mpi_am_tested_requests, parsec_param_comm_mpi_am_posted_requests);
        parsec_param_comm_mpi_am_tested_requests = parsec_param_comm_mpi_am_posted_requests;
    }

    if( parsec_param_comm_mpi_dynamic_requests <= 0 ) {
        parsec_param_comm_mpi_dynamic_requests = MPI_FUNNELLED_DYNAMIC_REQ_DEFAULT;
    }
    if( parsec_param_comm_mpi_dynamic_recv_requests <= 0 ) {
        parsec_param_comm_mpi_dynamic_recv_requests = parsec_param_comm_mpi_dynamic_requests / 2;
        if( parsec_param_comm_mpi_dynamic_recv_requests <= 0 ) {
            parsec_param_comm_mpi_dynamic_recv_requests = 1;
        }
    }
    if( parsec_param_comm_mpi_dynamic_recv_requests > parsec_param_comm_mpi_dynamic_requests ) {
        parsec_warning("runtime_comm_mpi_dynamic_recv_requests (%d) is larger than runtime_comm_mpi_dynamic_requests (%d); capping it.",
                       parsec_param_comm_mpi_dynamic_recv_requests, parsec_param_comm_mpi_dynamic_requests);
        parsec_param_comm_mpi_dynamic_recv_requests = parsec_param_comm_mpi_dynamic_requests;
    }
}

static int
mpi_funnelled_can_post_dynamic_recv(void)
{
    /* A dynamic receive may be posted immediately only if the dynamic region
     * has room and doing so does not exceed the receive share of MPI_Testsome.
     */
    return (mpi_funnelled_last_active_req < current_size_of_total_reqs) &&
           (mpi_funnelled_num_recv_req_in_arr < parsec_param_comm_mpi_dynamic_recv_requests);
}

static void
mpi_funnelled_append_dynamic_request(mpi_funnelled_dynamic_req_t *item)
{
    int slot = mpi_funnelled_last_active_req;

    assert(slot >= mpi_funnelled_static_req_idx);
    assert(slot < current_size_of_total_reqs);

    /* Queued requests are installed through one path so their callback state
     * always names the slot where MPI_Testsome will report completion.
     */
    array_of_callbacks[slot] = item->cb;
    array_of_callbacks[slot].storage1 = slot;

    if(item->post_isend) {
        mpi_funnelled_mem_reg_handle_t *ldata = (mpi_funnelled_mem_reg_handle_t *) item->cb.onesided.lreg;
        MPI_Isend((char *)ldata->mem + item->cb.onesided.ldispl, ldata->count,
                  ldata->datatype, item->cb.onesided.remote, item->cb.onesided.tag, parsec_ce_mpi_comm,
                  &array_of_requests[slot]);
    } else {
        array_of_requests[slot] = item->request;
        item->request = MPI_REQUEST_NULL;
    }

    mpi_funnelled_last_active_req++;
}

/* Data we pass internally inside GET and PUT for handshake and other
 * synchronizations.
 */
typedef struct get_am_data_s {
    int tag;
    parsec_ce_mem_reg_handle_t lreg;
    parsec_ce_mem_reg_handle_t rreg;
    uintptr_t cb_fn;
    uintptr_t deps;
} get_am_data_t;

typedef struct mpi_funnelled_handshake_info_s {
    int tag;
    parsec_ce_mem_reg_handle_t source_memory_handle;
    parsec_ce_mem_reg_handle_t remote_memory_handle;
    uintptr_t cb_fn;

} mpi_funnelled_handshake_info_t;

/* This is the callback that is triggered on the sender side for a
 * GET. In this function we get the TAG on which the receiver has
 * posted an Irecv and using which the sender should post an Isend
 */
static int
mpi_funnelled_internal_get_am_callback(parsec_comm_engine_t *ce,
                                       parsec_ce_tag_t tag,
                                       void *msg,
                                       size_t msg_size,
                                       int src,
                                       void *cb_data)
{
    (void) ce; (void) tag; (void) cb_data;
    assert(mpi_funnelled_last_active_req <= current_size_of_total_reqs);

    mpi_funnelled_handshake_info_t *handshake_info = (mpi_funnelled_handshake_info_t *) msg;
    mpi_funnelled_callback_t *cb;

    /* This rank sent it's mem_reg in the activation msg, which is being
     * sent back as rreg of the msg */
    mpi_funnelled_mem_reg_handle_t *remote_memory_handle = (mpi_funnelled_mem_reg_handle_t *) (handshake_info->remote_memory_handle); /* This is the memory handle of the remote(our) side */

    assert(mpi_funnelled_last_active_req >= mpi_funnelled_static_req_idx);

    int post_in_static_array = mpi_funnelled_last_active_req < current_size_of_total_reqs;
    mpi_funnelled_dynamic_req_t *item;

    if(post_in_static_array) {
        cb = &array_of_callbacks[mpi_funnelled_last_active_req];
        MPI_Isend(remote_memory_handle->mem, remote_memory_handle->count, remote_memory_handle->datatype,
                  src, handshake_info->tag, parsec_ce_mpi_comm,
                  &array_of_requests[mpi_funnelled_last_active_req]);
    } else {
        item = (mpi_funnelled_dynamic_req_t *)parsec_thread_mempool_allocate(mpi_funnelled_dynamic_req_mempool->thread_mempools);
        item->post_isend = 1;
        item->request = MPI_REQUEST_NULL;
        cb = &item->cb;
    }

    /* we(the remote side) requested the source to forward us callback data that will be passed
     * to the callback function to notify upper level that the data has reached. We are copying
     * the callback data sent from the source.
     */
    void *callback_data = malloc(msg_size - sizeof(mpi_funnelled_handshake_info_t));
    memcpy( callback_data,
            ((char*)msg) + sizeof(mpi_funnelled_handshake_info_t),
            msg_size - sizeof(mpi_funnelled_handshake_info_t) );

    cb->cb_type.onesided_mimic_am.fct = (parsec_ce_am_callback_t) handshake_info->cb_fn;
    cb->cb_type.onesided_mimic_am.msg = callback_data;
    cb->storage1 = mpi_funnelled_last_active_req;
    cb->storage2 = src;
    cb->cb_data  = remote_memory_handle;
    cb->tag_reg  = NULL;
    cb->type     = MPI_FUNNELLED_TYPE_ONESIDED_MIMIC_AM;
    cb->is_dynamic_recv = false;

    cb->onesided.fct = NULL;
    cb->onesided.lreg = remote_memory_handle;
    cb->onesided.ldispl = 0;
    cb->onesided.remote = src;
    cb->onesided.tag = handshake_info->tag;

    if(post_in_static_array) {
        mpi_funnelled_last_active_req++;
    } else {
        parsec_list_nolock_push_back(&mpi_funnelled_dynamic_sendreq_fifo,
                                     (parsec_list_item_t *)item);
    }

    return 1;
}

/* This is the callback that is triggered on the receiver side for a
 * PUT. This is where we know the TAG to post the Irecv on.
 */
static int
mpi_funnelled_internal_put_am_callback(parsec_comm_engine_t *ce,
                                       parsec_ce_tag_t tag,
                                       void *msg,
                                       size_t msg_size,
                                       int src,
                                       void *cb_data)
{
    (void) ce; (void) tag; (void)msg_size; (void)cb_data;

    mpi_funnelled_callback_t *cb;
    MPI_Request *request;

    mpi_funnelled_handshake_info_t *handshake_info = (mpi_funnelled_handshake_info_t *) msg;

    /* Get the local memory handle from the peer (it was originally sent with the request) */
    mpi_funnelled_mem_reg_handle_t *remote_memory_handle = (mpi_funnelled_mem_reg_handle_t*)handshake_info->remote_memory_handle;

    assert(mpi_funnelled_last_active_req >= mpi_funnelled_static_req_idx);

    mpi_funnelled_dynamic_req_t *item = NULL;
    int post_in_static_array = mpi_funnelled_can_post_dynamic_recv();
    if(post_in_static_array) {
        mpi_funnelled_num_recv_req_in_arr++;
    }

    if(post_in_static_array) {
        request = &array_of_requests[mpi_funnelled_last_active_req];
        cb = &array_of_callbacks[mpi_funnelled_last_active_req];
    } else {
        /* we are not delaying posting the Irecv as the other side will post the Isend as soon
         * as it get an acknowledgement of the completion of the active message it sent for handshake.
         * This ensures we are not generating MPI unexpected and all the sends and receives are in order.
         */
        item = (mpi_funnelled_dynamic_req_t *)parsec_thread_mempool_allocate(mpi_funnelled_dynamic_req_mempool->thread_mempools);
        item->post_isend = 0;
        request = &item->request;
        cb = &item->cb;
    }

    MPI_Irecv(remote_memory_handle->mem, remote_memory_handle->count, remote_memory_handle->datatype,
              src, handshake_info->tag, parsec_ce_mpi_comm, request);

    /* we(the remote side) requested the source to forward us callback data that will be passed
     * to the callback function to notify upper level that the data has reached. We are copying
     * the callback data sent from the source.
     */
    void *callback_data = malloc(msg_size - sizeof(mpi_funnelled_handshake_info_t));
    memcpy( callback_data,
            ((char*)msg) + sizeof(mpi_funnelled_handshake_info_t),
            msg_size - sizeof(mpi_funnelled_handshake_info_t) );

    /* We sent the pointer to the call back function for PUT over notification.
     * For a TRUE one sided this would be accomplished by an active message at
     * the tag of the integer value of the function pointer we trigger as callback.
     */
    cb->cb_type.onesided_mimic_am.fct = (parsec_ce_am_callback_t) handshake_info->cb_fn;
    cb->cb_type.onesided_mimic_am.msg = callback_data;
    cb->storage1 = mpi_funnelled_last_active_req;
    cb->storage2 = src;
    /* The completion callback recovers its state from the message payload. */
    cb->cb_data  = NULL;
    cb->tag_reg  = NULL;
    cb->type     = MPI_FUNNELLED_TYPE_ONESIDED_MIMIC_AM;
    cb->is_dynamic_recv = true;

    /* we don't need to initialize anything in the onesided part, we will never send
     * a message to the peer but instead will only complete the local receive and
     * trigger the local AM callback.
     */
    if(post_in_static_array) {
        mpi_funnelled_last_active_req++;
    } else {
        parsec_list_nolock_push_back(&mpi_funnelled_dynamic_recvreq_fifo,
                                     (parsec_list_item_t *)item);
    }

    return 1;
}

int parsec_mpi_sendrecv(parsec_comm_engine_t *ce,
                        parsec_execution_stream_t* es,
                        parsec_data_copy_t *dst,
                        int64_t displ_dst,
                        parsec_datatype_t layout_dst,
                        uint64_t count_dst,
                        parsec_data_copy_t *src,
                        int64_t displ_src,
                        parsec_datatype_t layout_src,
                        uint64_t count_src)
{
    int rc;
    PARSEC_DEBUG_VERBOSE(20, parsec_comm_output_stream,
                         "COPY LOCAL DATA from %p (%d elements of dtt %p) to %p (%d elements of dtt %p)",
                         PARSEC_DATA_COPY_GET_PTR(src) + displ_src, count_src, layout_src,
                         PARSEC_DATA_COPY_GET_PTR(dst) + displ_dst, count_dst, layout_dst);
    rc = MPI_Sendrecv((char*)PARSEC_DATA_COPY_GET_PTR(src) + displ_src,
                      count_src, layout_src, 0, es->th_id,
                      (char*)PARSEC_DATA_COPY_GET_PTR(dst) + displ_dst,
                      count_dst, layout_dst, 0, es->th_id,
                      parsec_ce_mpi_self_comm, MPI_STATUS_IGNORE);
    (void)ce;
    return (MPI_SUCCESS == rc ? 0 : -1);
}

/**
 * Release everything the engine built on the context communicator, so that the
 * next enable() builds it again on the new one. The registered tags are kept:
 * their persistent receives are retired here, and posted again on the new
 * communicators by the next rebuild of the AM requests.
 *
 * All communications must be complete. Each process completes its own posted
 * receives by sending to itself, as MPI_Cancel is broken on Cray MPICH.
 */
static void mpi_funnelled_release_engine_comms(parsec_context_t *context)
{
    int my_rank;

    assert(MPI_COMM_NULL != parsec_ce_mpi_comm);
    assert(mpi_funnelled_last_active_req == mpi_funnelled_static_req_idx);
    assert(parsec_list_nolock_is_empty(&mpi_funnelled_dynamic_sendreq_fifo));
    assert(parsec_list_nolock_is_empty(&mpi_funnelled_dynamic_recvreq_fifo));

    MPI_Comm_rank(parsec_ce_mpi_comm, &my_rank);
    parsec_atomic_lock(&parsec_ce_am_build_lock);
    for( int tag = 0; tag < PARSEC_MAX_REGISTERED_TAGS; tag++ ) {
        mpi_funnelled_tag_t *tag_struct = &parsec_mpi_funnelled_array_of_registered_tags[tag];

        if( PARSEC_CE_TAG_STATUS_DISABLE == tag_struct->status ) {
            mpi_funnelled_tag_unregister_unsafe_internal(tag);
            continue;
        }
        if( PARSEC_CE_TAG_STATUS_ACTIVE != tag_struct->status )
            continue;

        MPI_Request *self_sends = (MPI_Request*)malloc(tag_struct->req_count * sizeof(MPI_Request));
        MPI_Status *statuses = (MPI_Status*)malloc(tag_struct->req_count * sizeof(MPI_Status));
        for( int i = 0; i < tag_struct->req_count; i++ ) {
            MPI_Isend(NULL, 0, MPI_BYTE, my_rank, tag, parsec_ce_mpi_am_comm[tag], &self_sends[i]);
        }
        MPI_Waitall(tag_struct->req_count, tag_struct->reqs, statuses);
        MPI_Waitall(tag_struct->req_count, self_sends, MPI_STATUSES_IGNORE);
#if defined(PARSEC_DEBUG_PARANOID)
        for( int count, i = 0; i < tag_struct->req_count; i++ ) {
            MPI_Get_count(&statuses[i], MPI_BYTE, &count);
            assert(0 == count);  /* an active message would be lost */
        }
#endif  /* defined(PARSEC_DEBUG_PARANOID) */
        free(statuses);
        free(self_sends);

        for( int i = 0; i < tag_struct->req_count; i++ ) {
            MPI_Request_free(&tag_struct->reqs[i]);
        }
        free(tag_struct->reqs);
        tag_struct->reqs = NULL;
        free(tag_struct->reqs_in_testsome);
        tag_struct->reqs_in_testsome = NULL;
        free(tag_struct->am_backend_memory);
        tag_struct->am_backend_memory = NULL;
        tag_struct->start_idx = -1;
        tag_struct->req_idx = 0;
        tag_struct->status = PARSEC_CE_TAG_STATUS_ENABLE;
    }
    for( int i = 0; i < mpi_funnelled_static_req_idx; i++ ) {
        array_of_requests[i] = MPI_REQUEST_NULL;
    }
    mpi_funnelled_static_req_idx = 0;
    mpi_funnelled_last_active_req = 0;
    parsec_ce_am_design_version++;
    parsec_atomic_unlock(&parsec_ce_am_build_lock);

    for( int i = 0; i < PARSEC_MAX_REGISTERED_TAGS; i++ ) {
        MPI_Comm_free(&parsec_ce_mpi_am_comm[i]);
    }
    if( MPI_COMM_NULL != parsec_ce_mpi_node_comm ) {
        MPI_Comm_free(&parsec_ce_mpi_node_comm);
    }
    if( (MPI_Comm)context->comm_ctx == parsec_ce_mpi_comm ) {
        context->comm_ctx = -1;
    }
    MPI_Comm_free(&parsec_ce_mpi_comm);
}

/**
 * Store the user provided communicator in the PaRSEC context. We need to make a
 * copy to make sure the communicator does not disappear before the communication
 * engine starts up.
 * 
 * This function is collective, all processes in the current and the new communicator
 * should call it in same time. A process that is not part of the new communicator
 * still has to call it, for example with MPI_COMM_SELF.
 */
static int parsec_mpi_set_ctx(parsec_comm_engine_t* ce, intptr_t opaque_comm_ctx )
{
    parsec_context_t* context = ce->parsec_context;
    MPI_Comm comm;
    int rc;

    /* We can only change the communicator if the communication engine is not active */
    if( 1 < parsec_communication_engine_up ) {
        parsec_warning("Cannot change PaRSEC's MPI communicator while the engine is running [ignored]");
        return PARSEC_ERROR;
    }

    /* Nothing was built on the current communicator if the engine never started */
    if( MPI_COMM_NULL != parsec_ce_mpi_comm ) {
        ce->disable(ce);
        ce->sync(ce);
        mpi_funnelled_release_engine_comms(context);
    }
    mpi_funnelled_release_context_comm(context);

    rc = MPI_Comm_dup((MPI_Comm)opaque_comm_ctx, &comm);
    if( MPI_SUCCESS != rc ) {
        return PARSEC_ERROR;
    }
    context->comm_ctx = (intptr_t)comm;
    mpi_funnelled_context_comm_owned = 1;
    parsec_ce_am_design_version++;  /* signal need for update */
    /* We need to know who we are and how many others are there, in order to
     * correctly initialize the communication engine at the next start. */
    MPI_Comm_size( (MPI_Comm)context->comm_ctx, (int*)&(context->nb_nodes));
    MPI_Comm_rank( (MPI_Comm)context->comm_ctx, (int*)&(context->my_rank));

    /* We might not need a barrier on the new communicator, the communicator
     * creation is a strong enough synchronization.
     */
    parsec_taskpool_sync_ids_context(context->comm_ctx);

    return (MPI_SUCCESS == rc) ? PARSEC_SUCCESS : PARSEC_ERROR;
}

#if defined(PARSEC_HAVE_DEV_CUDA_SUPPORT)
/**
 * @brief Ask MPI whether it can read and write CUDA device memory.
 *
 * Whether an MPI was built against an accelerator is a property of that build,
 * so only the running library can answer. Open MPI and MPICH each ask it their
 * own way, and an MPI that does neither does not answer at all.
 *
 * @return 1 if it can, 0 if it cannot, -1 if this MPI does not say.
 */
static int mpi_funnelled_takes_cuda_memory(void)
{
#if defined(PARSEC_HAVE_MPIX_QUERY_CUDA_SUPPORT)
    return MPIX_Query_cuda_support();
#elif defined(PARSEC_HAVE_MPIX_GPU_QUERY_SUPPORT)
    int supported;
    if( MPI_SUCCESS == MPIX_GPU_query_support(MPIX_GPU_SUPPORT_CUDA, &supported) ) return supported;
#endif
    return -1;
}
#endif  /* defined(PARSEC_HAVE_DEV_CUDA_SUPPORT) */

#if defined(PARSEC_HAVE_DEV_HIP_SUPPORT)
/**
 * @brief Ask MPI whether it can read and write ROCm device memory.
 *
 * @return 1 if it can, 0 if it cannot, -1 if this MPI does not say.
 */
static int mpi_funnelled_takes_rocm_memory(void)
{
#if defined(PARSEC_HAVE_MPIX_QUERY_ROCM_SUPPORT)
    return MPIX_Query_rocm_support();
#elif defined(PARSEC_HAVE_MPIX_GPU_QUERY_SUPPORT)
    int supported;
    if( MPI_SUCCESS == MPIX_GPU_query_support(MPIX_GPU_SUPPORT_HIP, &supported) ) return supported;
#endif
    return -1;
}
#endif  /* defined(PARSEC_HAVE_DEV_HIP_SUPPORT) */

#if defined(PARSEC_HAVE_DEV_LEVEL_ZERO_SUPPORT) && defined(PARSEC_MPI_IS_GPU_AWARE)
/**
 * @brief Ask MPI whether it can read and write Level Zero device memory.
 *
 * Open MPI has no query for this type. MPICH answers through the same call it
 * uses for CUDA and HIP, naming the type MPIX_GPU_SUPPORT_ZE.
 *
 * @return 1 if it can, 0 if it cannot, -1 if this MPI does not say.
 */
static int mpi_funnelled_takes_level_zero_memory(void)
{
#if defined(PARSEC_HAVE_MPIX_GPU_QUERY_ZE_SUPPORT)
    int supported;
    if( MPI_SUCCESS == MPIX_GPU_query_support(MPIX_GPU_SUPPORT_ZE, &supported) ) return supported;
#endif
    return -1;
}
#endif  /* defined(PARSEC_HAVE_DEV_LEVEL_ZERO_SUPPORT) && defined(PARSEC_MPI_IS_GPU_AWARE) */

/**
 * @brief Work out which device types this MPI can be handed memory from.
 *
 * PARSEC_MPI_IS_GPU_AWARE is a claim made at configure time that nothing has
 * checked, and an MPI that cannot take an accelerator pointer does not refuse
 * one: it reads the address and dies in the communication thread, far from
 * whoever made the claim. MPI is up by the time this runs, so ask it, type by
 * type, and keep only what it owns up to. An MPI that does not answer for CUDA
 * or HIP is believed, there being nothing better to go on. Level Zero has no
 * such claim behind it, so silence there leaves the bit clear.
 *
 * This reports and does not complain. What the backend can do is one thing and
 * what the user asked for is another; it is the engine above, which hears both,
 * that can tell whether anyone is going to be disappointed.
 */
static void mpi_funnelled_settle_buffer_device_types(void)
{
    char names[MAX_DEVICE_TYPE_NAMES_LEN];

    /* Claim only what this build has accelerators for. Saying MPI can take HIP
     * memory where no HIP device can exist is not generous, it is noise in
     * whatever is told to the user downstream. */
#if defined(PARSEC_MPI_IS_GPU_AWARE)
#if defined(PARSEC_HAVE_DEV_CUDA_SUPPORT)
    mpi_funnelled_buffer_device_types |= PARSEC_DEV_CUDA;
#endif
#if defined(PARSEC_HAVE_DEV_HIP_SUPPORT)
    mpi_funnelled_buffer_device_types |= PARSEC_DEV_HIP;
#endif
#if defined(PARSEC_HAVE_DEV_LEVEL_ZERO_SUPPORT)
    /* Set only on an explicit yes. An MPI that cannot be asked does not get
     * the configure-time claim CUDA and HIP still fall back to. */
    if( 1 == mpi_funnelled_takes_level_zero_memory() )
        mpi_funnelled_buffer_device_types |= PARSEC_DEV_LEVEL_ZERO;
#endif
#endif  /* defined(PARSEC_MPI_IS_GPU_AWARE) */
#if defined(PARSEC_HAVE_DEV_CUDA_SUPPORT)
    if( (0 != (mpi_funnelled_buffer_device_types & PARSEC_DEV_CUDA)) &&
        (0 == mpi_funnelled_takes_cuda_memory()) ) mpi_funnelled_buffer_device_types &= ~PARSEC_DEV_CUDA;
#endif
#if defined(PARSEC_HAVE_DEV_HIP_SUPPORT)
    if( (0 != (mpi_funnelled_buffer_device_types & PARSEC_DEV_HIP)) &&
        (0 == mpi_funnelled_takes_rocm_memory()) ) mpi_funnelled_buffer_device_types &= ~PARSEC_DEV_HIP;
#endif
    parsec_device_type_to_names(mpi_funnelled_buffer_device_types, names, sizeof(names));
    PARSEC_DEBUG_VERBOSE(10, parsec_comm_output_stream,
                         "MPI can be handed memory of type %s as a communication buffer", names);
}

/**
 * The following function take care of all the steps necessary to initialize the
 * invariable part of the communication engine such as the const dependencies
 * to MPI (max tag and other global info), or local objects.
 */
static int mpi_funneled_init_once(parsec_context_t* context)
{
    int mpi_tag_ub_exists, *ub;

    assert(-1 == MAX_MPI_TAG);

    assert(MPI_COMM_NULL == parsec_ce_mpi_self_comm);
    MPI_Comm_dup(MPI_COMM_SELF, &parsec_ce_mpi_self_comm);
    assert(MPI_COMM_NULL == parsec_ce_mpi_comm);
    assert(MPI_COMM_NULL == parsec_ce_mpi_am_comm[0]);

    /*
     * Based on MPI 1.1 the MPI_TAG_UB should only be defined
     * on MPI_COMM_WORLD.
     */
#if defined(PARSEC_HAVE_MPI_20)
    MPI_Comm_get_attr(MPI_COMM_WORLD, MPI_TAG_UB, &ub, &mpi_tag_ub_exists);
#else
    MPI_Attr_get(MPI_COMM_WORLD, MPI_TAG_UB, &ub, &mpi_tag_ub_exists);
#endif  /* defined(PARSEC_HAVE_MPI_20) */

    parsec_mca_param_reg_int_name("mpi", "tag_ub",
                                  "The upper bound of the TAG used by the MPI communication engine. Bounded by the MPI_TAG_UB attribute on the MPI implementation MPI_COMM_WORLD. (-1 for MPI default)",
                                  false, false, -1, &mca_tag_ub);

    if( !mpi_tag_ub_exists ) {
        MAX_MPI_TAG = (-1 == mca_tag_ub) ? INT_MAX : mca_tag_ub;
        parsec_warning("Your MPI implementation does not define MPI_TAG_UB and thus violates the standard (MPI-2.2, page 29, line 30). The max tag is therefore set using the MCA mpi_tag_ub (current value %d).\n", MAX_MPI_TAG);
    } else {
        MAX_MPI_TAG = ((-1 == mca_tag_ub) || (mca_tag_ub > *ub)) ? *ub : mca_tag_ub;
    }
    if( MAX_MPI_TAG < INT_MAX ) {
        parsec_debug_verbose(3, parsec_comm_output_stream,
                             "MPI:\tYour MPI implementation defines the maximal TAG value to %d (0x%08x),"
                             " which might be too small should you have more than %d pending remote dependencies",
                             MAX_MPI_TAG, (unsigned int)MAX_MPI_TAG, MAX_MPI_TAG / MAX_DEP_OUT_COUNT);
    }

    parsec_mca_param_reg_int_name("runtime", "comm_mpi_overtake",
#if defined(PARSEC_HAVE_MPI_OVERTAKE)
                                  "Enable MPI allow overtaking of messages (if applicable). (0: no, 1: yes)",
#else
                                  "Not supported by the current MPI library (forced to zero)",
#endif  /* defined(PARSEC_HAVE_MPI_OVERTAKE) */
                                  false, false, parsec_param_enable_mpi_overtake, &parsec_param_enable_mpi_overtake);
#if !defined(PARSEC_HAVE_MPI_OVERTAKE)
    parsec_param_enable_mpi_overtake = 0;  /* Don't allow to be changed */
#endif  /* !defined(PARSEC_HAVE_MPI_OVERTAKE) */

    parsec_mca_param_reg_int_name("runtime", "comm_mpi_am_posted_requests",
                                  "Maximum number of persistent receive requests posted for each active-message tag. "
                                  "Only a smaller tested window is kept in MPI_Testsome; set to 0 for the runtime default.",
                                  false, false, parsec_param_comm_mpi_am_posted_requests,
                                  &parsec_param_comm_mpi_am_posted_requests);
    parsec_mca_param_reg_int_name("runtime", "comm_mpi_am_tested_requests",
                                  "Number of active-message requests per tag kept in MPI_Testsome during progress. "
                                  "This should be no larger than comm_mpi_am_posted_requests; set to 0 for a runtime-selected value.",
                                  false, false, parsec_param_comm_mpi_am_tested_requests,
                                  &parsec_param_comm_mpi_am_tested_requests);
    parsec_mca_param_reg_int_name("runtime", "comm_mpi_dynamic_requests",
                                  "Maximum number of dynamic MPI communication requests, such as data GET and PUT operations, "
                                  "kept in MPI_Testsome.",
                                  false, false, parsec_param_comm_mpi_dynamic_requests,
                                  &parsec_param_comm_mpi_dynamic_requests);
    parsec_mca_param_reg_int_name("runtime", "comm_mpi_dynamic_recv_requests",
                                  "Maximum number of dynamic receive requests kept in MPI_Testsome. "
                                  "This value is capped by comm_mpi_dynamic_requests.",
                                  false, false, parsec_param_comm_mpi_dynamic_recv_requests,
                                  &parsec_param_comm_mpi_dynamic_recv_requests);
    mpi_funnelled_normalize_params();

    mpi_funnelled_settle_buffer_device_types();

    (void)context;
    return 0;
}

parsec_comm_engine_t *
mpi_funnelled_init(parsec_context_t *context)
{
    int i, rc, is_mpi_up = 0, is_mpi_finalized = 0;
    int requested_thread_level, thread_level_support;

    if( (MPI_SUCCESS != MPI_Finalized(&is_mpi_finalized)) ||
        is_mpi_finalized ) {
        context->nb_nodes = 1;
        parsec_communication_engine_up = -1;
        if( mpi_funnelled_finalized_mpi ) {
            parsec_fatal("PaRSEC initialized MPI for a previous context and finalized it in the matching parsec_fini().\n"
                         "\t* MPI cannot be initialized twice, so this context cannot use the MPI communication backend.\n"
                         "\t* An application that calls parsec_init() more than once must initialize MPI itself.\n");
        } else {
            parsec_fatal("MPI was already finalized before PaRSEC initialized the MPI communication backend.\n");
        }
        return NULL;
    }

    if( MPI_SUCCESS != MPI_Initialized(&is_mpi_up) ) {
        context->nb_nodes = 1;
        parsec_communication_engine_up = -1;
        parsec_fatal("PaRSEC could not query the MPI initialization state.\n");
        return NULL;
    }
    if( 0 == is_mpi_up ) {
        /*
         * Tests and applications that only need PaRSEC's communication backend
         * should not have to initialize MPI themselves.  Initialize MPI lazily
         * here, and remember ownership so mpi_funnelled_fini() can perform the
         * matching MPI_Finalize().
         */
        requested_thread_level = mpi_funnelled_requested_thread_level();
        rc = MPI_Init_thread(NULL, NULL, requested_thread_level, &thread_level_support);
        if( MPI_SUCCESS != rc ) {
            context->nb_nodes = 1;
            parsec_communication_engine_up = -1;  /* No communications supported */
            parsec_fatal("PaRSEC failed to initialize MPI for the MPI communication backend.\n");
            return NULL;
        }
        mpi_funnelled_initialized_mpi = 1;
        PARSEC_DEBUG_VERBOSE(4, parsec_comm_output_stream,
                             "MPI backend initialized MPI: requested %s, provided %s",
                             mpi_funnelled_thread_level_name(requested_thread_level),
                             mpi_funnelled_thread_level_name(thread_level_support));
    } else {
        MPI_Query_thread(&thread_level_support);
    }

    if( thread_level_support == MPI_THREAD_SINGLE ||
        thread_level_support == MPI_THREAD_FUNNELED ) {
        parsec_warning("MPI was not initialized with the appropriate level of thread support.\n"
                       "\t* Current level is %s, while MPI_THREAD_SERIALIZED or MPI_THREAD_MULTIPLE is needed\n"
                       "\t* to guarantee correctness of the PaRSEC runtime.\n",
                       mpi_funnelled_thread_level_name(thread_level_support));
    }

    /* Establish rank/size as soon as MPI is available, including the case
     * where this backend initialized MPI on behalf of parsec_init().
     */
    if( -1 == context->comm_ctx ) {
        MPI_Comm comm, source = MPI_COMM_WORLD;
        intptr_t requested;

        /* The user can ask for a communicator in the configuration of the context
         * (the key runtime_comm_ctx), to run on a subset of the processes. */
        if( PARSEC_SUCCESS == parsec_context_get_comm_ctx_request(context, &requested) ) {
            source = (MPI_Comm)requested;
            if( mpi_funnelled_initialized_mpi || (MPI_COMM_NULL == source) ) {
                context->nb_nodes = 1;
                parsec_communication_engine_up = -1;
                parsec_fatal("The communicator given with runtime_comm_ctx is not usable: %s.\n",
                             mpi_funnelled_initialized_mpi ? "the application has to initialize MPI itself to create it"
                                                           : "it is MPI_COMM_NULL");
                return NULL;
            }
        }

        /*
         * Keep PaRSEC isolated from application-level MPI communicator changes.
         * Even when the MPI backend initialized MPI itself, the communicator
         * (MPI_COMM_WORLD, unless the user gave another one) is duplicated
         * before being stored in the PaRSEC context.
         */
        rc = MPI_Comm_dup(source, &comm);
        if( MPI_SUCCESS != rc ) {
            context->nb_nodes = 1;
            parsec_communication_engine_up = -1;
            parsec_fatal("PaRSEC failed to duplicate %s for the MPI communication backend.\n",
                         (MPI_COMM_WORLD == source) ? "MPI_COMM_WORLD" : "the communicator given with runtime_comm_ctx");
            return NULL;
        }
        context->comm_ctx = (intptr_t)comm;
        mpi_funnelled_context_comm_owned = 1;
        MPI_Comm_size( comm, (int*)&(context->nb_nodes));
        MPI_Comm_rank( comm, (int*)&(context->my_rank));
        parsec_debug_rank = context->my_rank;
    }

    if( -1 == MAX_MPI_TAG )
        if( 0 != (rc = mpi_funneled_init_once(context)) ) {
            parsec_debug_verbose(3, parsec_comm_output_stream, "MPI: Failed to correctly retrieve the max TAG."
                                 " PaRSEC cannot continue using MPI\n");
            return NULL;
        }

    PARSEC_DEBUG_VERBOSE(10, parsec_comm_output_stream, "rank %d ENABLE MPI communication engine",
                         parsec_debug_rank);

    for(i = 0; i < PARSEC_MAX_REGISTERED_TAGS; i++) {
        parsec_mpi_funnelled_array_of_registered_tags[i].am_backend_memory = NULL;
        parsec_mpi_funnelled_array_of_registered_tags[i].callback = NULL;
        parsec_mpi_funnelled_array_of_registered_tags[i].status = PARSEC_CE_TAG_STATUS_INACTIVE;
        parsec_mpi_funnelled_array_of_registered_tags[i].start_idx = -1;
        parsec_mpi_funnelled_array_of_registered_tags[i].req_count = 0;
        parsec_mpi_funnelled_array_of_registered_tags[i].tested_count = 0;
        parsec_mpi_funnelled_array_of_registered_tags[i].req_idx = 0;
        parsec_mpi_funnelled_array_of_registered_tags[i].reqs = NULL;
        parsec_mpi_funnelled_array_of_registered_tags[i].reqs_in_testsome = NULL;
    }

    size_of_total_reqs = parsec_param_comm_mpi_dynamic_requests;

     /* Make all the fn pointers point to this component's function */
    parsec_ce.enable              = mpi_no_thread_enable;
    parsec_ce.disable             = mpi_no_thread_disable;
    parsec_ce.set_ctx             = parsec_mpi_set_ctx;
    parsec_ce.fini                = mpi_funnelled_fini;
    parsec_ce.tag_register        = mpi_no_thread_tag_register;
    parsec_ce.tag_unregister      = mpi_no_thread_tag_unregister;
    parsec_ce.mem_register        = NULL;
    parsec_ce.mem_unregister      = NULL;
    parsec_ce.get_mem_handle_size = NULL;
    parsec_ce.mem_retrieve        = NULL;
    parsec_ce.put                 = NULL;
    parsec_ce.get                 = NULL;
    parsec_ce.progress            = NULL;
    parsec_ce.pack                = NULL;
    parsec_ce.pack_size           = NULL;
    parsec_ce.unpack              = NULL;
    parsec_ce.sync                = NULL;
    parsec_ce.reshape             = NULL;
    parsec_ce.can_serve           = NULL;
    parsec_ce.send_am             = NULL;
    parsec_ce.taskpool_sync_ids   = parsec_mpi_no_thread_taskpool_sync_ids;
    parsec_ce.node_reduce         = parsec_mpi_no_thread_node_reduce;
    parsec_ce.describe            = parsec_mpi_no_thread_describe;

    parsec_ce.parsec_context      = context;
    parsec_ce.capabilites.sided   = 2;
    parsec_ce.capabilites.supports_noncontiguous_datatype = 1;
    parsec_ce.capabilites.multithreaded = (thread_level_support >= MPI_THREAD_MULTIPLE);
    parsec_ce.capabilites.buffer_device_types = mpi_funnelled_buffer_device_types;

    /* Register for internal GET and PUT AMs */
    parsec_ce.tag_register(PARSEC_CE_MPI_FUNNELLED_GET_TAG_INTERNAL,
                           mpi_funnelled_internal_get_am_callback,
                           context,
                           4096);

    parsec_ce.tag_register(PARSEC_CE_MPI_FUNNELLED_PUT_TAG_INTERNAL,
                           mpi_funnelled_internal_put_am_callback,
                           context,
                           4096);

    return &parsec_ce;
}

/**
 * The communication engine is now completely disabled. All internal resources
 * are released, and no future communications are possible.
 * Anything initialized in init_once must be disposed off here
 */
int
mpi_funnelled_fini(parsec_comm_engine_t *ce)
{
    assert( -1 != MAX_MPI_TAG );

    /* TODO: GO through all registered tags and unregister them */
    ce->tag_unregister(PARSEC_CE_MPI_FUNNELLED_GET_TAG_INTERNAL);
    ce->tag_unregister(PARSEC_CE_MPI_FUNNELLED_PUT_TAG_INTERNAL);
    parsec_atomic_lock(&parsec_ce_am_build_lock);
    for(int tag = 0; tag < PARSEC_MAX_REGISTERED_TAGS; tag++) {
        mpi_funnelled_tag_t *tag_struct = &parsec_mpi_funnelled_array_of_registered_tags[tag];
        if( tag_struct->status != PARSEC_CE_TAG_STATUS_INACTIVE)
            mpi_funnelled_tag_unregister_unsafe_internal(tag);
    }
    /* By now the entire AM management is clean, reset the design and build versions.*/
    parsec_ce_am_design_version = 0;
    parsec_ce_am_build_version = 0;
    parsec_atomic_unlock(&parsec_ce_am_build_lock);

    free(array_of_callbacks); array_of_callbacks = NULL;
    free(array_of_requests);  array_of_requests  = NULL;
    free(array_of_indices);   array_of_indices   = NULL;
    free(array_of_statuses);  array_of_statuses  = NULL;

    if( NULL != mpi_funnelled_mem_reg_handle_mempool ) {
        PARSEC_OBJ_DESTRUCT(&mpi_funnelled_dynamic_sendreq_fifo);
        PARSEC_OBJ_DESTRUCT(&mpi_funnelled_dynamic_recvreq_fifo);

        parsec_mempool_destruct(mpi_funnelled_mem_reg_handle_mempool);
        free(mpi_funnelled_mem_reg_handle_mempool); mpi_funnelled_mem_reg_handle_mempool = NULL;

        parsec_mempool_destruct(mpi_funnelled_dynamic_req_mempool);
        free(mpi_funnelled_dynamic_req_mempool); mpi_funnelled_dynamic_req_mempool = NULL;
    }
    /* Remove the static handles */
    MPI_Comm_free(&parsec_ce_mpi_self_comm); /* parsec_ce_mpi_self_comm becomes MPI_COMM_NULL */
    if( MPI_COMM_NULL != parsec_ce_mpi_node_comm ) {
        MPI_Comm_free(&parsec_ce_mpi_node_comm);
    }

    /* Release the context communicators if any */
    if( MPI_COMM_NULL != parsec_ce_mpi_comm) {
        MPI_Comm_free(&parsec_ce_mpi_comm);
        for(int i = 0; i < PARSEC_MAX_REGISTERED_TAGS; i++) {
            MPI_Comm_free(&parsec_ce_mpi_am_comm[i]);
        }
        ce->parsec_context->comm_ctx = -1; /* We use -1 for the opaque comm_ctx, rather than the MPI specific MPI_COMM_NULL */
        mpi_funnelled_context_comm_owned = 0;
    } else {
        mpi_funnelled_release_context_comm(ce->parsec_context);
    }
    assert(MPI_COMM_NULL == parsec_ce_mpi_comm );  /* no communicator */
    assert(MPI_COMM_NULL == parsec_ce_mpi_am_comm[0] );  /* no communicator */
    MAX_MPI_TAG = -1;  /* mark the layer as uninitialized */
    size_of_total_reqs = 0;
    mpi_funnelled_last_active_req = 0;
    mpi_funnelled_static_req_idx = 0;

    /*
     * Nothing may reach MPI through this engine anymore, and in particular not
     * after the MPI_Finalize() below. A NULL fini also tells
     * parsec_comm_engine_fini() that no engine is up.
     */
    memset(&parsec_ce, 0, sizeof(parsec_comm_engine_t));

    if( mpi_funnelled_initialized_mpi ) {
        int is_mpi_finalized = 0;

        if( (MPI_SUCCESS == MPI_Finalized(&is_mpi_finalized)) &&
            !is_mpi_finalized ) {
            MPI_Finalize();
        }
        mpi_funnelled_initialized_mpi = 0;
        mpi_funnelled_finalized_mpi = 1;
    }

    return 1;
}

/**
 * @brief Register AM tags. Classical API, a tag a callback function and a callback data
 *        for the message arrival and a maximum length of the AM message for preallocating
 *        all necessary buffers. The registration can happen at any moment, before or after
 *        the communication engine was started. If the communication engine is inactive,
 *        the tags will be stored but anything related to the communication registration of
 *        such AM will be delayed until the engine starts. If the engine is running, we
 *        notify it that the AM infrastructure needs to be rebuilt, and it will do it at
 *        the next progress cycle.
 */
int
mpi_no_thread_tag_register(parsec_ce_tag_t tag,
                           parsec_ce_am_callback_t callback,
                           void *cb_data,
                           size_t msg_length)
{
    /* All internal tags have been registered */
    if(tag >= PARSEC_MAX_REGISTERED_TAGS) {
        parsec_warning("Tag is out of range, it has to be between %d - %d\n", 0, PARSEC_MAX_REGISTERED_TAGS);
        return PARSEC_ERR_VALUE_OUT_OF_BOUNDS;
    }
    mpi_funnelled_tag_t *tag_struct = &parsec_mpi_funnelled_array_of_registered_tags[tag];
    if(NULL != parsec_mpi_funnelled_array_of_registered_tags[tag].callback ) {
        parsec_warning("Tag: %ld is already registered (callback %p, callback data %p, msg length %d)\n",
                       tag, tag_struct->callback, tag_struct->cb_data, (int)tag_struct->msg_length);
        return PARSEC_ERR_EXISTS;
    }
    parsec_atomic_lock(&parsec_ce_am_build_lock);
    tag_struct->tag = tag;
    tag_struct->msg_length = (msg_length + 15) & ~0xF;  /* align to 16 bytes */
    tag_struct->callback = callback;
    tag_struct->cb_data = cb_data;
    tag_struct->req_count = parsec_param_comm_mpi_am_posted_requests;
    tag_struct->tested_count = parsec_param_comm_mpi_am_tested_requests;
    tag_struct->req_idx = 0;
    tag_struct->status = PARSEC_CE_TAG_STATUS_ENABLE;

    /* Update the total number of requests we know about */
    size_of_total_reqs += tag_struct->tested_count;
    /* Make sure the AM infrastructure is rebuilt at the next progress cycle */
    parsec_ce_am_design_version++;
    parsec_atomic_unlock(&parsec_ce_am_build_lock);
    return PARSEC_SUCCESS;
}

static void
mpi_funnelled_set_am_request_slot(mpi_funnelled_callback_t *callbacks,
                                  MPI_Request *requests,
                                  int slot,
                                  mpi_funnelled_tag_t *tag_struct,
                                  int req_idx)
{
    mpi_funnelled_callback_t *cb = &callbacks[slot];

    assert(!tag_struct->reqs_in_testsome[req_idx]);
    requests[slot] = tag_struct->reqs[req_idx];
    tag_struct->reqs_in_testsome[req_idx] = true;
    cb->cb_type.am.fct = tag_struct->callback;
    cb->cb_data        = tag_struct->cb_data;
    cb->storage1       = slot;
    cb->storage2       = req_idx;
    cb->tag_reg        = tag_struct;
    cb->type           = MPI_FUNNELLED_TYPE_AM;
    cb->is_dynamic_recv = false;
}

static int parsec_ce_rebuild_am_requests(void)
{
    if(parsec_ce_am_build_version == parsec_ce_am_design_version) {
        /* There is nothing to update, the engine is ready to rock */
        return PARSEC_SUCCESS;
    }

    parsec_atomic_lock(&parsec_ce_am_build_lock);
    parsec_ce_am_build_version = parsec_ce_am_design_version;
    /* Reallocate the management arrays. Indices and statuses can be simply shifted around,
     * while the array of callbacks and statuses need a little extra work.
     */
    array_of_indices = realloc(array_of_indices, size_of_total_reqs * sizeof(int));
    array_of_statuses = realloc(array_of_statuses, size_of_total_reqs * sizeof(MPI_Status));
    mpi_funnelled_callback_t *tmp_array_cb = calloc(size_of_total_reqs, sizeof(mpi_funnelled_callback_t));
    MPI_Request *tmp_array_req = malloc(sizeof(MPI_Request) * size_of_total_reqs);
    for( int i = 0; i < size_of_total_reqs; i++ ) {
        tmp_array_req[i] = MPI_REQUEST_NULL;
    }

    int idx = 0, old_idx = 0;
    for( int tag = 0; tag < PARSEC_MAX_REGISTERED_TAGS; tag++ ) {
        mpi_funnelled_tag_t *tag_struct = &parsec_mpi_funnelled_array_of_registered_tags[tag];
        if( (NULL == tag_struct->callback) ||
            (tag_struct->status == PARSEC_CE_TAG_STATUS_INACTIVE) )  /* No changes for this tag */
            continue;
        if( tag_struct->status == PARSEC_CE_TAG_STATUS_DISABLE ) {
            old_idx += tag_struct->tested_count;
            mpi_funnelled_tag_unregister_unsafe_internal(tag);
            continue;
        }
        if( tag_struct->status == PARSEC_CE_TAG_STATUS_ACTIVE ) {
            memcpy(&tmp_array_cb[idx], &array_of_callbacks[old_idx],
                   sizeof(mpi_funnelled_callback_t) * tag_struct->tested_count);
            memcpy(&tmp_array_req[idx], &array_of_requests[old_idx],
                   sizeof(MPI_Request) * tag_struct->tested_count);
            tag_struct->start_idx = idx;
            for( int i = 0; i < tag_struct->tested_count; i++ ) {
                tmp_array_cb[idx + i].storage1 = idx + i;
            }
            idx     += tag_struct->tested_count;
            old_idx += tag_struct->tested_count;
            continue;
        }
        assert(PARSEC_CE_TAG_STATUS_ENABLE == tag_struct->status);

        char *buf = (char *) calloc(tag_struct->req_count, tag_struct->msg_length * sizeof(char));

        tag_struct->am_backend_memory = buf;
        tag_struct->reqs = (MPI_Request *) calloc(tag_struct->req_count, sizeof(MPI_Request));
        tag_struct->reqs_in_testsome = (bool *) calloc(tag_struct->req_count, sizeof(bool));
        tag_struct->start_idx  = idx;
        tag_struct->status = PARSEC_CE_TAG_STATUS_ACTIVE;

        for(int i = 0; i < tag_struct->req_count; i++) {
            buf = tag_struct->am_backend_memory + i * tag_struct->msg_length * sizeof(char);

            MPI_Recv_init(buf, tag_struct->msg_length, MPI_BYTE,
                          MPI_ANY_SOURCE, tag, parsec_ce_mpi_am_comm[tag],
                          &tag_struct->reqs[i]);
        }
        /* Tag ready to receive data, start all persistent receives. */
        MPI_Startall(tag_struct->req_count, tag_struct->reqs);

        /* Keep only the oldest posted receives in MPI_Testsome. The rest stay
         * posted and rotate into the tested window as earlier requests complete.
         */
        for(int i = 0; i < tag_struct->tested_count; i++) {
            mpi_funnelled_set_am_request_slot(tmp_array_cb, tmp_array_req, idx, tag_struct, i);
            idx++;
        }
        tag_struct->req_idx = tag_struct->tested_count % tag_struct->req_count;
    }
    mpi_funnelled_static_req_idx = idx;
    /* Replace the arrays of callbacks and requests with the newly populated ones */
    free(array_of_callbacks);
    array_of_callbacks = tmp_array_cb;
    free(array_of_requests);
    array_of_requests = tmp_array_req;

    mpi_funnelled_last_active_req = idx;

    current_size_of_total_reqs = size_of_total_reqs;
    assert((idx + parsec_param_comm_mpi_dynamic_requests) == current_size_of_total_reqs);
    parsec_atomic_unlock(&parsec_ce_am_build_lock);
    return PARSEC_SUCCESS;
}

static int
mpi_funnelled_tag_unregister_unsafe_internal(parsec_ce_tag_t tag)
{
    /* remove this tag from the arrays */
    mpi_funnelled_tag_t *tag_struct = &parsec_mpi_funnelled_array_of_registered_tags[tag];

    if( (PARSEC_CE_TAG_STATUS_ACTIVE == tag_struct->status) ||
        (PARSEC_CE_TAG_STATUS_DISABLE == tag_struct->status) ) {
        MPI_Status status;

        for(int flag, i = 0; i < tag_struct->req_count; i++) {
#if !defined(CRAY_MPICH_VERSION)
            // MPI Cancel broken on Cray
            MPI_Cancel(&tag_struct->reqs[i]);
            MPI_Test(&tag_struct->reqs[i], &flag, &status);
#endif
            MPI_Request_free(&tag_struct->reqs[i]);
            assert( MPI_REQUEST_NULL == tag_struct->reqs[i] );
        }
        free(tag_struct->reqs);
        tag_struct->reqs = NULL;
        free(tag_struct->reqs_in_testsome);
        tag_struct->reqs_in_testsome = NULL;
        free(tag_struct->am_backend_memory);
        tag_struct->am_backend_memory = NULL;
    }
    tag_struct->callback = NULL;
    tag_struct->cb_data = NULL;
    tag_struct->start_idx = -1;
    tag_struct->req_count = 0;
    tag_struct->tested_count = 0;
    tag_struct->req_idx = 0;
    tag_struct->status = PARSEC_CE_TAG_STATUS_INACTIVE;

    return PARSEC_SUCCESS;
}

int
mpi_no_thread_tag_unregister(parsec_ce_tag_t tag)
{
    mpi_funnelled_tag_t *tag_struct = &parsec_mpi_funnelled_array_of_registered_tags[tag];
    if( (PARSEC_CE_TAG_STATUS_INACTIVE == tag_struct->status) ||
        (PARSEC_CE_TAG_STATUS_DISABLE == tag_struct->status) ) {
        if(parsec_ce.parsec_context->nb_nodes > 1) {
            parsec_inform("Tag %ld is not registered\n", tag);
        }
        return PARSEC_SUCCESS;
    }
    parsec_atomic_lock(&parsec_ce_am_build_lock);
    if( PARSEC_CE_TAG_STATUS_ENABLE == tag_struct->status ) {
        /* requests not yet create, change the status and return */
        size_of_total_reqs -= tag_struct->tested_count;
        tag_struct->callback = NULL;
        tag_struct->cb_data = NULL;
        tag_struct->req_count = 0;
        tag_struct->tested_count = 0;
        tag_struct->req_idx = 0;
        tag_struct->reqs_in_testsome = NULL;
        tag_struct->status = PARSEC_CE_TAG_STATUS_INACTIVE;
        parsec_atomic_unlock(&parsec_ce_am_build_lock);
        return PARSEC_SUCCESS;
    }
    size_of_total_reqs -= tag_struct->tested_count;
    tag_struct->status = PARSEC_CE_TAG_STATUS_DISABLE;
    /* if the engine is active, notify it to rebuild the arrays of requests at the next cycle */
    parsec_ce_am_design_version++;
    parsec_atomic_unlock(&parsec_ce_am_build_lock);

    return PARSEC_SUCCESS;
}

int
mpi_no_thread_mem_register(void *mem, parsec_mem_type_t mem_type,
                           size_t count, parsec_datatype_t datatype,
                           size_t mem_size,
                           parsec_ce_mem_reg_handle_t *lreg,
                           size_t *lreg_size)
{
    /* For now we only expect non-contiguous data or a layout and count */
    assert(mem_type == PARSEC_MEM_TYPE_NONCONTIGUOUS);
    (void) mem_type; (void) mem_size;

    /* This is mpi two_sided, the type can be of noncontiguous */
    *lreg = (void *)parsec_thread_mempool_allocate(mpi_funnelled_mem_reg_handle_mempool->thread_mempools);

    mpi_funnelled_mem_reg_handle_t *handle = (mpi_funnelled_mem_reg_handle_t *) *lreg;
    *lreg_size = sizeof(mpi_funnelled_mem_reg_handle_t);

    handle->self = handle;
    handle->mem  = mem;
    handle->datatype = datatype;
    handle->count = count;

    // Push in a table

    return 1;
}

int
mpi_no_thread_mem_unregister(parsec_ce_mem_reg_handle_t *lreg)
{
    //remove from table

    mpi_funnelled_mem_reg_handle_t *handle = (mpi_funnelled_mem_reg_handle_t *) *lreg;
    parsec_thread_mempool_free(mpi_funnelled_mem_reg_handle_mempool->thread_mempools, handle->self);
    return 1;
}

/* Returns the size of the memory handle that is opaque to the upper level */
int mpi_no_thread_get_mem_reg_handle_size(void)
{
    return sizeof(mpi_funnelled_mem_reg_handle_t);
}

/* Return the address of memory and the size that was registered
 * with a mem_reg_handle
 */
int
mpi_no_thread_mem_retrieve(parsec_ce_mem_reg_handle_t lreg,
                           void **mem, parsec_datatype_t *datatype, int *count)
{
    mpi_funnelled_mem_reg_handle_t *handle = (mpi_funnelled_mem_reg_handle_t *) lreg;
    *mem = handle->mem;
    *datatype = handle->datatype;
    *count = handle->count;

    return 1;
}

int
mpi_no_thread_put(parsec_comm_engine_t *ce,
                  parsec_ce_mem_reg_handle_t lreg,
                  ptrdiff_t ldispl,
                  parsec_ce_mem_reg_handle_t rreg,
                  ptrdiff_t rdispl,
                  size_t size,
                  int remote,
                  parsec_ce_onesided_callback_t l_cb, void *l_cb_data,
                  parsec_ce_tag_t r_tag, void *r_cb_data, size_t r_cb_data_size)
{
    assert(mpi_funnelled_last_active_req < current_size_of_total_reqs);

    (void)r_cb_data; (void) size;

    mpi_funnelled_callback_t *cb;

    int tag = next_tag(1);

    mpi_funnelled_mem_reg_handle_t *source_memory_handle = (mpi_funnelled_mem_reg_handle_t *) lreg;
    mpi_funnelled_mem_reg_handle_t *remote_memory_handle = (mpi_funnelled_mem_reg_handle_t *) rreg;


    mpi_funnelled_handshake_info_t handshake_info;

    handshake_info.tag = tag;
    handshake_info.source_memory_handle = source_memory_handle;
    handshake_info.remote_memory_handle = remote_memory_handle->self; /* pass the actual pointer
                                                                         instead of copying the whole
                                                                         memory_handle */
    handshake_info.cb_fn = (uintptr_t) r_tag;

    /* We pack the static message(handshake_info) and the callback data
     * the other side have sent us, to be forwarded.
     */
    int buf_size = sizeof(mpi_funnelled_handshake_info_t) + r_cb_data_size;
    void *buf = malloc(buf_size);
    memcpy( buf,
            &handshake_info,
            sizeof(mpi_funnelled_handshake_info_t) );
    memcpy( ((char *)buf) + sizeof(mpi_funnelled_handshake_info_t),
            r_cb_data,
            r_cb_data_size );

    /* Send AM to src to post Isend on this tag */
    /* this is blocking, so using data on stack is not a problem */
    ce->send_am(ce, PARSEC_CE_MPI_FUNNELLED_PUT_TAG_INTERNAL, remote, buf, buf_size);

    free(buf);

    assert(mpi_funnelled_last_active_req >= mpi_funnelled_static_req_idx);
    /* Now we can post the Isend on the lreg */
    /*MPI_Isend((char *)ldata->mem + ldispl, ldata->size, MPI_BYTE, remote, tag, comm,
              &array_of_requests[mpi_funnelled_last_active_req]);*/

    int post_in_static_array = mpi_funnelled_last_active_req < current_size_of_total_reqs;
    mpi_funnelled_dynamic_req_t *item;

    if(post_in_static_array) {
        cb = &array_of_callbacks[mpi_funnelled_last_active_req];
        MPI_Isend((char *)source_memory_handle->mem + ldispl, source_memory_handle->count,
                  source_memory_handle->datatype, remote, tag, parsec_ce_mpi_comm,
                  &array_of_requests[mpi_funnelled_last_active_req]);
    } else {
        item = (mpi_funnelled_dynamic_req_t *)parsec_thread_mempool_allocate(mpi_funnelled_dynamic_req_mempool->thread_mempools);
        item->post_isend = 1;
        item->request = MPI_REQUEST_NULL;
        cb = &item->cb;
    }

    cb->storage1 = mpi_funnelled_last_active_req;
    cb->storage2 = remote;
    cb->cb_data  = l_cb_data;
    cb->tag_reg = NULL;
    cb->type = MPI_FUNNELLED_TYPE_ONESIDED;
    cb->is_dynamic_recv = false;

    cb->onesided.fct = l_cb;
    cb->onesided.lreg = source_memory_handle->self;
    cb->onesided.ldispl = ldispl;
    cb->onesided.rreg = remote_memory_handle;
    cb->onesided.rdispl = rdispl;
    cb->onesided.size = source_memory_handle->count;
    cb->onesided.remote = remote;
    cb->onesided.tag = tag;

    if(post_in_static_array) {
        mpi_funnelled_last_active_req++;
    } else {
        parsec_list_nolock_push_back(&mpi_funnelled_dynamic_sendreq_fifo,
                                     (parsec_list_item_t *)item);
    }

    return 1;
}

int
mpi_no_thread_get(parsec_comm_engine_t *ce,
                  parsec_ce_mem_reg_handle_t lreg,
                  ptrdiff_t ldispl,
                  parsec_ce_mem_reg_handle_t rreg,
                  ptrdiff_t rdispl,
                  size_t size,
                  int remote,
                  parsec_ce_onesided_callback_t l_cb, void *l_cb_data,
                  parsec_ce_tag_t r_tag, void *r_cb_data, size_t r_cb_data_size)
{
    (void)r_tag; (void)r_cb_data;

    mpi_funnelled_callback_t *cb;
    MPI_Request *request;

    int tag = next_tag(1);

    mpi_funnelled_mem_reg_handle_t *source_memory_handle = (mpi_funnelled_mem_reg_handle_t *) lreg;
    mpi_funnelled_mem_reg_handle_t *remote_memory_handle = (mpi_funnelled_mem_reg_handle_t *) rreg;

    mpi_funnelled_handshake_info_t handshake_info;

    handshake_info.tag = tag;
    handshake_info.source_memory_handle = source_memory_handle;
    handshake_info.remote_memory_handle = remote_memory_handle->self; /* we store the actual pointer, as we
                                                                         do not pass the while handle */
    handshake_info.cb_fn = r_tag; /* This is what the other side has passed to us to invoke when the GET is done */

    /* Packing the callback data the other side has sent us and sending it back to them */
    int buf_size = sizeof(mpi_funnelled_handshake_info_t) + r_cb_data_size;

    void *buf = malloc(buf_size);
    memcpy( buf,
            &handshake_info,
            sizeof(mpi_funnelled_handshake_info_t) );
    memcpy( ((char *)buf) + sizeof(mpi_funnelled_handshake_info_t),
            r_cb_data,
            r_cb_data_size );


    /* Send AM to src to post Isend on this tag */
    /* this is blocking, so using data on stack is not a problem */
    ce->send_am(ce, PARSEC_CE_MPI_FUNNELLED_GET_TAG_INTERNAL, remote, buf, buf_size);

    free(buf);

    assert(mpi_funnelled_last_active_req >= mpi_funnelled_static_req_idx);

    int post_in_static_array = mpi_funnelled_can_post_dynamic_recv();
    if(post_in_static_array) {
        mpi_funnelled_num_recv_req_in_arr++;
    }

    mpi_funnelled_dynamic_req_t *item;

    if(post_in_static_array) {
        request = &array_of_requests[mpi_funnelled_last_active_req];
        cb = &array_of_callbacks[mpi_funnelled_last_active_req];
    } else {
        item = (mpi_funnelled_dynamic_req_t *)parsec_thread_mempool_allocate(mpi_funnelled_dynamic_req_mempool->thread_mempools);
        item->post_isend = 0;
        request = &item->request;
        cb = &item->cb;
    }

    MPI_Irecv((char*)source_memory_handle->mem + ldispl, source_memory_handle->count, source_memory_handle->datatype,
              remote, tag, parsec_ce_mpi_comm,
              request);

    cb->storage1 = mpi_funnelled_last_active_req;
    cb->storage2 = remote;
    cb->cb_data  = l_cb_data;
    cb->tag_reg = NULL;
    cb->type     = MPI_FUNNELLED_TYPE_ONESIDED;
    cb->is_dynamic_recv = true;

    cb->onesided.fct = l_cb;
    cb->onesided.lreg = source_memory_handle;
    cb->onesided.ldispl = ldispl;
    cb->onesided.rreg = remote_memory_handle;
    cb->onesided.rdispl = rdispl;
    cb->onesided.size = size;
    cb->onesided.remote = remote;
    cb->onesided.tag = tag;

    if(post_in_static_array) {
        mpi_funnelled_last_active_req++;
    } else {
        parsec_list_nolock_push_back(&mpi_funnelled_dynamic_recvreq_fifo,
                                     (parsec_list_item_t *)item);
    }

    return 1;
}

int
mpi_no_thread_send_active_message(parsec_comm_engine_t *ce,
                                  parsec_ce_tag_t tag,
                                  int remote,
                                  void *addr, size_t size)
{
    (void) ce;
    mpi_funnelled_tag_t *tag_struct = &parsec_mpi_funnelled_array_of_registered_tags[tag];
    assert(tag_struct->msg_length >= size);
    (void) tag_struct;

    MPI_Send(addr, size, MPI_BYTE, remote, tag, parsec_ce_mpi_am_comm[tag]);

    return 1;
}

/* Common function to serve callbacks of completed request */
int
mpi_no_thread_serve_cb(parsec_comm_engine_t *ce, mpi_funnelled_callback_t *cb,
                       int mpi_tag, int mpi_source, int length, void *buf)
{
    int ret = 0;
    if(cb->type == MPI_FUNNELLED_TYPE_AM) {
        if(cb->cb_type.am.fct != NULL) {
            ret = cb->cb_type.am.fct(ce, mpi_tag, buf, length,
                                     mpi_source, cb->cb_data);
        }
        /* Restart the completed persistent receive, but leave it outside the
         * tested window until the per-tag rotation brings it back in.
         */
        MPI_Start(&cb->tag_reg->reqs[cb->storage2]);
        cb->tag_reg->reqs_in_testsome[cb->storage2] = false;
        array_of_requests[cb->storage1] = MPI_REQUEST_NULL;
    } else if(cb->type == MPI_FUNNELLED_TYPE_ONESIDED) {
        if(NULL != cb->onesided.fct) {
            ret = cb->onesided.fct(ce, cb->onesided.lreg,
                                   cb->onesided.ldispl,
                                   cb->onesided.rreg,
                                   cb->onesided.rdispl,
                                   cb->onesided.size,
                                   cb->onesided.remote,
                                   cb->cb_data);
        }
    } else if (cb->type == MPI_FUNNELLED_TYPE_ONESIDED_MIMIC_AM) {
        if(NULL != cb->cb_type.onesided_mimic_am.fct) {
            ret = cb->cb_type.onesided_mimic_am.fct(ce, mpi_tag, cb->cb_type.onesided_mimic_am.msg,
                                     length, mpi_source, cb->cb_data);
            free(cb->cb_type.onesided_mimic_am.msg);
        }
    } else {
        /* We only have three types */
        assert(0);
    }

    return ret;
}

static void
mpi_funnelled_refill_am_requests(void)
{
    for( int tag = 0; tag < PARSEC_MAX_REGISTERED_TAGS; tag++ ) {
        mpi_funnelled_tag_t *tag_struct = &parsec_mpi_funnelled_array_of_registered_tags[tag];
        int start, end, write;

        if( PARSEC_CE_TAG_STATUS_ACTIVE != tag_struct->status ) {
            continue;
        }

        start = tag_struct->start_idx;
        end = start + tag_struct->tested_count;
        write = start;

        /* Keep the tested AM windows packed, preserving the order of the
         * requests still present in MPI_Testsome.
         */
        for( int read = start; read < end; read++ ) {
            if( MPI_REQUEST_NULL == array_of_requests[read] ) {
                continue;
            }
            if( write != read ) {
                array_of_requests[write] = array_of_requests[read];
                array_of_callbacks[write] = array_of_callbacks[read];
                array_of_callbacks[write].storage1 = write;
                array_of_requests[read] = MPI_REQUEST_NULL;
            }
            write++;
        }

        /* Refill the empty tail with already-posted receives from the tag's
         * private pool. These receives were active all along; moving only a
         * small window into MPI_Testsome keeps progress scans bounded.
         */
        for( ; write < end; write++ ) {
            for( int i = 0; i < tag_struct->req_count; i++ ) {
                if( !tag_struct->reqs_in_testsome[tag_struct->req_idx] ) {
                    break;
                }
                tag_struct->req_idx = (tag_struct->req_idx + 1) % tag_struct->req_count;
            }
            assert(!tag_struct->reqs_in_testsome[tag_struct->req_idx]);
            mpi_funnelled_set_am_request_slot(array_of_callbacks, array_of_requests,
                                              write, tag_struct, tag_struct->req_idx);
            tag_struct->req_idx = (tag_struct->req_idx + 1) % tag_struct->req_count;
        }
    }
}

static int
mpi_no_thread_push_posted_req(parsec_comm_engine_t *ce)
{
    (void) ce;
    assert(mpi_funnelled_last_active_req < current_size_of_total_reqs);
    assert(parsec_param_comm_mpi_dynamic_recv_requests >= mpi_funnelled_num_recv_req_in_arr);

    mpi_funnelled_dynamic_req_t *item = NULL;
    if (parsec_param_comm_mpi_dynamic_recv_requests > mpi_funnelled_num_recv_req_in_arr) {
        item = (mpi_funnelled_dynamic_req_t *) parsec_list_nolock_pop_front(&mpi_funnelled_dynamic_recvreq_fifo);
        if (NULL != item) {
            mpi_funnelled_num_recv_req_in_arr++;
            item->cb.is_dynamic_recv = true;
        }
    }
    if (NULL == item) {
        item = (mpi_funnelled_dynamic_req_t *) parsec_list_nolock_pop_front(&mpi_funnelled_dynamic_sendreq_fifo);
    }
    if (NULL == item) {
        return 0;
    }

    if((item->cb.type != MPI_FUNNELLED_TYPE_ONESIDED) &&
       (item->cb.type != MPI_FUNNELLED_TYPE_ONESIDED_MIMIC_AM)) {
        /* No other types of callbacks should be postponed */
        assert(0);
    }
    mpi_funnelled_append_dynamic_request(item);

    parsec_thread_mempool_free(mpi_funnelled_dynamic_req_mempool->thread_mempools, item);

    return 1;
}

int
mpi_no_thread_progress(parsec_comm_engine_t *ce)
{
    MPI_Status *status;
    int ret = 0, idx, outcount, pos;
    mpi_funnelled_callback_t *cb;
    int length;
    void *buf;

    do {
        MPI_Testsome(mpi_funnelled_last_active_req, array_of_requests,
                     &outcount, array_of_indices, array_of_statuses);

        if(0 == outcount) goto feed_more_work;  /* can we push some more work? */

        /* Trigger the callbacks */
        for( idx = 0; idx < outcount; idx++ ) {
            pos = array_of_indices[idx];
            cb = &array_of_callbacks[pos];
            if (cb->is_dynamic_recv) {
                mpi_funnelled_num_recv_req_in_arr--;
            }
            status = &(array_of_statuses[idx]);

            MPI_Get_count(status, MPI_PACKED, &length);
            cb->storage1 = pos;
            buf = (MPI_FUNNELLED_TYPE_AM == cb->type) ?
                  (cb->tag_reg->am_backend_memory + cb->tag_reg->msg_length * cb->storage2) : NULL;

            /* Serve the callback and comeback */
            mpi_no_thread_serve_cb(ce, cb, status->MPI_TAG,
                                   status->MPI_SOURCE, length, buf);
            ret++;
        }
        mpi_funnelled_refill_am_requests();
        for( idx = outcount-1; idx >= 0; idx-- ) {
            pos = array_of_indices[idx];
            if( pos < mpi_funnelled_static_req_idx ) {
                continue;
            }
            if(MPI_REQUEST_NULL != array_of_requests[pos])
                continue;  /* The callback replaced the completed request, keep going */
            assert(pos >= mpi_funnelled_static_req_idx);
            /* Get the last active callback to replace the empty one */
            mpi_funnelled_last_active_req--;
            if(mpi_funnelled_last_active_req > pos) {
                array_of_requests[pos]  = array_of_requests[mpi_funnelled_last_active_req];
                array_of_callbacks[pos] = array_of_callbacks[mpi_funnelled_last_active_req];
                array_of_callbacks[pos].storage1 = pos;
            }
            array_of_requests[mpi_funnelled_last_active_req] = MPI_REQUEST_NULL;
        }

      feed_more_work:
        /* check completion of posted requests */
        while(mpi_funnelled_last_active_req < current_size_of_total_reqs &&
              (!parsec_list_nolock_is_empty(&mpi_funnelled_dynamic_sendreq_fifo) ||
               !parsec_list_nolock_is_empty(&mpi_funnelled_dynamic_recvreq_fifo))) {
            assert(mpi_funnelled_last_active_req < current_size_of_total_reqs);
            if (0 == mpi_no_thread_push_posted_req(ce)) {
                break;
            }
        }
        if(0 == outcount) return ret;
    } while(1);
}

/* The part of enable() that does not depend on the context communicator */
static void
mpi_no_thread_enable_once(void)
{
    int i;

    /* Finish the initialization of the communication engine */
    parsec_ce.mem_register        = mpi_no_thread_mem_register;
    parsec_ce.mem_unregister      = mpi_no_thread_mem_unregister;
    parsec_ce.get_mem_handle_size = mpi_no_thread_get_mem_reg_handle_size;
    parsec_ce.mem_retrieve        = mpi_no_thread_mem_retrieve;
    parsec_ce.put                 = mpi_no_thread_put;
    parsec_ce.get                 = mpi_no_thread_get;
    parsec_ce.progress            = mpi_no_thread_progress;
    parsec_ce.pack                = mpi_no_thread_pack;
    parsec_ce.pack_size           = mpi_no_thread_pack_size;
    parsec_ce.unpack              = mpi_no_thread_unpack;
    parsec_ce.sync                = mpi_no_thread_sync;
    parsec_ce.reshape             = parsec_mpi_sendrecv;
    parsec_ce.can_serve           = mpi_no_thread_can_push_more;
    parsec_ce.send_am             = mpi_no_thread_send_active_message;
    parsec_ce.taskpool_sync_ids   = parsec_mpi_no_thread_taskpool_sync_ids;
    parsec_ce.node_reduce         = parsec_mpi_no_thread_node_reduce;
    parsec_ce.describe            = parsec_mpi_no_thread_describe;

    /* Initialize the arrays */
    array_of_callbacks = (mpi_funnelled_callback_t *) calloc(parsec_param_comm_mpi_dynamic_requests,
                            sizeof(mpi_funnelled_callback_t));
    array_of_requests  = (MPI_Request *) calloc(parsec_param_comm_mpi_dynamic_requests, sizeof(MPI_Request));
    array_of_indices   = (int *) calloc(parsec_param_comm_mpi_dynamic_requests, sizeof(int));
    array_of_statuses  = (MPI_Status *) calloc(parsec_param_comm_mpi_dynamic_requests, sizeof(MPI_Status));

    for(i = 0; i < parsec_param_comm_mpi_dynamic_requests; i++) {
        array_of_requests[i] = MPI_REQUEST_NULL;
    }

    PARSEC_OBJ_CONSTRUCT(&mpi_funnelled_dynamic_sendreq_fifo, parsec_list_t);
    PARSEC_OBJ_CONSTRUCT(&mpi_funnelled_dynamic_recvreq_fifo, parsec_list_t);

    mpi_funnelled_mem_reg_handle_mempool = (parsec_mempool_t*) malloc (sizeof(parsec_mempool_t));
    parsec_mempool_construct(mpi_funnelled_mem_reg_handle_mempool,
                             PARSEC_OBJ_CLASS(mpi_funnelled_mem_reg_handle_t), sizeof(mpi_funnelled_mem_reg_handle_t),
                             offsetof(mpi_funnelled_mem_reg_handle_t, mempool_owner),
                             1);

    mpi_funnelled_dynamic_req_mempool = (parsec_mempool_t*) malloc (sizeof(parsec_mempool_t));
    parsec_mempool_construct(mpi_funnelled_dynamic_req_mempool,
                             PARSEC_OBJ_CLASS(mpi_funnelled_dynamic_req_t), sizeof(mpi_funnelled_dynamic_req_t),
                             offsetof(mpi_funnelled_dynamic_req_t, mempool_owner),
                             1);
}

int
mpi_no_thread_enable(parsec_comm_engine_t *ce)
{
    parsec_context_t *context = ce->parsec_context;
    int i, rc;

    /* Did anything changed that would require a reconstruction of the management structures? */
    assert(-1 != context->comm_ctx);
    if(parsec_ce_mpi_comm == (MPI_Comm)context->comm_ctx) {
        return PARSEC_SUCCESS;
    }
#if defined(PARSEC_HAVE_DEV_CUDA_SUPPORT)
    /* The communication thread need to have a CUDA context in order to be able to use
     * CUDA managed memory. It should be enough to just create a context onto the first
     * active device.
     */
    for (int dev = 0; dev < (int)parsec_nb_devices; dev++) {
        parsec_device_module_t *device = parsec_mca_device_get(dev);
        if (PARSEC_DEV_CUDA & device->type) {
            parsec_device_gpu_module_t *gpu_dev = (parsec_device_gpu_module_t*)device;
            gpu_dev->set_device(gpu_dev);
        }
    }
#endif  /* defined(PARSEC_HAVE_DEV_CUDA_SUPPORT) */

    /* After set_ctx() only the communicators have to be built again */
    if( NULL == mpi_funnelled_mem_reg_handle_mempool ) {
        mpi_no_thread_enable_once();
    }

    MPI_Info info = MPI_INFO_NULL;
    MPI_Info_create(&info);
#if defined(PARSEC_HAVE_MPI_OVERTAKE)
    if( parsec_param_enable_mpi_overtake ) {
        MPI_Info_set(info, "mpi_assert_allow_overtaking", "true");
    }
#endif /* defined(PARSEC_HAVE_MPI_OVERTAKE) */
    /* There is no need to enable overtake for the AM communicator */
    MPI_Comm input_comm = (MPI_Comm)context->comm_ctx;
    rc = MPI_Comm_dup_with_info(input_comm, info, &parsec_ce_mpi_comm);
    MPI_Info_free(&info);
    if( MPI_SUCCESS != rc ) {
        return PARSEC_ERROR;
    }
    if( mpi_funnelled_context_comm_owned ) {
        MPI_Comm_free(&input_comm);
        mpi_funnelled_context_comm_owned = 0;
    }
    /* Replace the provided communicator with a pointer to the PaRSEC duplicate */
    context->comm_ctx = (uintptr_t)parsec_ce_mpi_comm;

    MPI_Comm_size(parsec_ce_mpi_comm, &(context->nb_nodes));
    MPI_Comm_rank(parsec_ce_mpi_comm, &(context->my_rank));

    for(i = 0; i < PARSEC_MAX_REGISTERED_TAGS; i++) {
        MPI_Comm_dup((MPI_Comm) context->comm_ctx, &parsec_ce_mpi_am_comm[i]);
    }

    parsec_ce_rebuild_am_requests();
    return 1;
}

int
mpi_no_thread_disable(parsec_comm_engine_t *ce)
{
    (void) ce;
    return 1;
}

int
mpi_no_thread_pack(parsec_comm_engine_t *ce,
                   void *inbuf, int incount, parsec_datatype_t type,
                   void *outbuf, int outsize,
                   int *positionA)
{
    (void) ce;
    return MPI_Pack(inbuf, incount, type, outbuf, outsize, positionA, parsec_ce_mpi_comm);

}

int
mpi_no_thread_pack_size(parsec_comm_engine_t *ce,
                        int incount, parsec_datatype_t type,
                        int* size)
{
    (void) ce;
    return MPI_Pack_size(incount, type, parsec_ce_mpi_comm, size);
}
int
mpi_no_thread_unpack(parsec_comm_engine_t *ce,
                     void *inbuf, int insize, int *position,
                     void *outbuf, int outcount, parsec_datatype_t type)
{
    (void) ce;
    return MPI_Unpack(inbuf, insize, position, outbuf, outcount, type, parsec_ce_mpi_comm);
}

/* Mechanism to post global synchronization from upper layer */
int
mpi_no_thread_sync(parsec_comm_engine_t *ce)
{
    (void) ce;
    MPI_Barrier(parsec_ce_mpi_comm);
    return 0;
}

/* The upper layer will query the bottom layer before pushing
 * additional one-sided messages.
 */
int
mpi_no_thread_can_push_more(parsec_comm_engine_t *ce)
{
    (void) ce;
#if 0
    /* Here we first push pending work before we decide and let the
     * upper layer know if they should push more work or not
     */
    /* Push saved requests first */
    while(mpi_funnelled_last_active_req < current_size_of_total_reqs &&
          !parsec_list_nolock_is_empty(&mpi_funnelled_dynamic_req_fifo)) {
        assert(mpi_funnelled_last_active_req < current_size_of_total_reqs);
        mpi_no_thread_progress_saved_req(ce);
    }
#endif

    /* Do we have room to post more requests? */
    return mpi_funnelled_last_active_req < current_size_of_total_reqs;
}

static int
parsec_mpi_no_thread_describe(parsec_comm_engine_t *ce, size_t len, char *description)
{
    int is_mpi_initialized = 0, provided = MPI_THREAD_SINGLE;

    (void)ce;

    MPI_Initialized(&is_mpi_initialized);
    if( !is_mpi_initialized ) {
        return snprintf(description, len, "MPI not initialized");
    }

    MPI_Query_thread(&provided);
    return snprintf(description, len, "%s, initialized by %s",
                    mpi_funnelled_thread_level_name(provided),
                    mpi_funnelled_initialized_mpi ? "PaRSEC" : "the application");
}

static int
parsec_mpi_no_thread_node_reduce(parsec_comm_engine_t *ce,
                                 void *buffer, int count,
                                 parsec_datatype_t dtt,
                                 parsec_ce_reduce_op_t op,
                                 int *nb_local)
{
    MPI_Op mpi_op;

    if( MPI_COMM_NULL == parsec_ce_mpi_node_comm ) {
        MPI_Comm comm = (MPI_Comm)ce->parsec_context->comm_ctx;

        if( (-1 == ce->parsec_context->comm_ctx) || (MPI_COMM_NULL == comm) ) {
            return PARSEC_ERR_NOT_FOUND;
        }
        if( MPI_SUCCESS != MPI_Comm_split_type(comm, MPI_COMM_TYPE_SHARED, 0,
                                               MPI_INFO_NULL, &parsec_ce_mpi_node_comm) ) {
            return PARSEC_ERROR;
        }
    }

    if( NULL != nb_local ) {
        if( MPI_SUCCESS != MPI_Comm_size(parsec_ce_mpi_node_comm, nb_local) ) {
            return PARSEC_ERROR;
        }
    }
    if( 0 == count ) {
        return PARSEC_SUCCESS;
    }

    switch( op ) {
    case PARSEC_CE_REDUCE_OP_MAX: mpi_op = MPI_MAX; break;
    case PARSEC_CE_REDUCE_OP_SUM: mpi_op = MPI_SUM; break;
    default: return PARSEC_ERR_BAD_PARAM;
    }

    if( MPI_SUCCESS != MPI_Allreduce(MPI_IN_PLACE, buffer, count, dtt, mpi_op,
                                     parsec_ce_mpi_node_comm) ) {
        return PARSEC_ERROR;
    }
    return PARSEC_SUCCESS;
}

static int
parsec_mpi_no_thread_taskpool_sync_ids(parsec_comm_engine_t *ce,
                                       intptr_t comm_ctx,
                                       uint32_t *next_taskpool_id)
{
    MPI_Comm comm = (MPI_Comm)comm_ctx;
    int mpi_is_on, idx;

    if( (NULL == next_taskpool_id) ||
        (MPI_SUCCESS != MPI_Initialized(&mpi_is_on)) ||
        !mpi_is_on ) {
        return PARSEC_ERR_NOT_IMPLEMENTED;
    }
    if( MPI_COMM_NULL == comm ) {
        comm = (NULL != ce) ? (MPI_Comm)ce->parsec_context->comm_ctx : MPI_COMM_WORLD;
    }

    idx = (int)*next_taskpool_id;
    if( MPI_SUCCESS != MPI_Allreduce(MPI_IN_PLACE, &idx, 1, MPI_INT, MPI_MAX, comm) ) {
        return PARSEC_ERROR;
    }
    *next_taskpool_id = (uint32_t)idx;
    return PARSEC_SUCCESS;
}
