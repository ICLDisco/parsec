/*
 * Copyright (c) 2026      NVIDIA Corporation.  All rights reserved.
 */

#include "parsec/parsec_config.h"
#include "parsec/mca/comm/local/comm_local.h"
#include "parsec/constants.h"
#include "parsec/data_internal.h"
#include "parsec/mca/device/device.h"
#include "parsec/utils/debug.h"

#include <inttypes.h>
#include <stdio.h>
#include <string.h>

/**
 * The communication engine of a process that is alone.
 *
 * Whatever moves data inside this process works: copying from one layout to
 * another, packing and unpacking. A tag can be registered, since a component
 * registers its tag without asking whether anybody could ever send to it.
 * Whatever needs a peer fails with PARSEC_ERR_NOT_SUPPORTED, which tells the
 * caller what is going on, where an empty entry in the table would only have
 * crashed it.
 *
 * The engine needs no thread, no progress and no enabling, and any thread may
 * call it. For that reason parsec_communication_engine_up stays as it is: the
 * scheduler never has a reason to wake it up.
 */

typedef struct comm_local_tag_s {
    parsec_ce_am_callback_t callback;
    void                   *callback_data;
    size_t                  message_length;
} comm_local_tag_t;

static comm_local_tag_t comm_local_registered_tags[PARSEC_MAX_REGISTERED_TAGS];

/**
 * A cursor over the bytes that @p count elements of a layout cover, in packing
 * order, starting at @p base.
 */
typedef struct comm_local_cursor_s {
    const parsec_comm_local_layout_t *layout;
    unsigned char                    *base;
    uint64_t                          count;
    uint64_t                          element;
    int                               segment;
    size_t                            consumed;
} comm_local_cursor_t;

static void
comm_local_cursor_init(comm_local_cursor_t *cursor, const parsec_comm_local_layout_t *layout,
                       void *base, uint64_t count)
{
    cursor->layout   = layout;
    cursor->base     = (unsigned char *)base;
    cursor->count    = (0 == layout->size) ? 0 : count;
    cursor->element  = 0;
    cursor->segment  = 0;
    cursor->consumed = 0;
}

/**
 * The next run of bytes the cursor has not handed out, or 0 when it is done.
 */
static size_t
comm_local_cursor_run(comm_local_cursor_t *cursor, unsigned char **address)
{
    while( cursor->element < cursor->count ) {
        if( cursor->segment < cursor->layout->nb_segments ) {
            const parsec_comm_local_segment_t *segment = &cursor->layout->segments[cursor->segment];
            if( cursor->consumed < segment->length ) {
                *address = cursor->base + (ptrdiff_t)cursor->element * cursor->layout->extent +
                           segment->displacement + (ptrdiff_t)cursor->consumed;
                return segment->length - cursor->consumed;
            }
            cursor->segment++;
            cursor->consumed = 0;
            continue;
        }
        cursor->element++;
        cursor->segment  = 0;
        cursor->consumed = 0;
    }
    return 0;
}

static int
comm_local_layout_is_dense(const parsec_comm_local_layout_t *layout)
{
    return (1 == layout->nb_segments) &&
           (0 == layout->segments[0].displacement) &&
           ((ptrdiff_t)layout->segments[0].length == layout->extent);
}

/**
 * Move the bytes of @p count_src elements of @p layout_src, found at @p src, into the
 * elements of @p layout_dst found at @p dst. The two layouts agree on the order of
 * the bytes and not on where they sit, the way two MPI datatypes with the same type
 * signature do. A source with more bytes than the destination has room for is an
 * error, as a truncated receive is, and as with MPI the error is fatal; one with
 * fewer fills the front of the destination.
 */
static int
comm_local_truncated(const char *operation, uint64_t bytes_src, uint64_t bytes_dst)
{
    parsec_fatal("LOCAL COMM: %s: message truncated: %" PRIu64 " bytes of data do not fit in the %"
                 PRIu64 " bytes of the destination (error %d)",
                 operation, bytes_src, bytes_dst, PARSEC_ERR_TRUNCATE);
    return PARSEC_ERR_TRUNCATE;  /* reached only if the process was not terminated */
}

static int
comm_local_copy(void *dst, const parsec_comm_local_layout_t *layout_dst, uint64_t count_dst,
                const void *src, const parsec_comm_local_layout_t *layout_src, uint64_t count_src)
{
    comm_local_cursor_t cursor_src, cursor_dst;
    unsigned char *address_src, *address_dst;
    size_t run_src, run_dst;
    uint64_t bytes_src = count_src * (uint64_t)layout_src->size;
    uint64_t bytes_dst = count_dst * (uint64_t)layout_dst->size;

    if( bytes_src > bytes_dst ) {
        return comm_local_truncated("copy", bytes_src, bytes_dst);
    }
    if( comm_local_layout_is_dense(layout_src) && comm_local_layout_is_dense(layout_dst) ) {
        if( (0 != bytes_src) && (dst != src) ) {
            memcpy(dst, src, (size_t)bytes_src);
        }
        return PARSEC_SUCCESS;
    }

    comm_local_cursor_init(&cursor_src, layout_src, (void *)src, count_src);
    comm_local_cursor_init(&cursor_dst, layout_dst, dst, count_dst);
    while( 0 != (run_src = comm_local_cursor_run(&cursor_src, &address_src)) ) {
        size_t chunk;
        run_dst = comm_local_cursor_run(&cursor_dst, &address_dst);
        if( 0 == run_dst ) {
            return comm_local_truncated("copy", bytes_src, bytes_dst);
        }
        chunk = (run_src < run_dst) ? run_src : run_dst;
        memmove(address_dst, address_src, chunk);
        cursor_src.consumed += chunk;
        cursor_dst.consumed += chunk;
    }
    return PARSEC_SUCCESS;
}

static int
comm_local_reshape(parsec_comm_engine_t *ce, parsec_execution_stream_t *es,
                   parsec_data_copy_t *dst, int64_t displ_dst,
                   parsec_datatype_t layout_dst, uint64_t count_dst,
                   parsec_data_copy_t *src, int64_t displ_src,
                   parsec_datatype_t layout_src, uint64_t count_src)
{
    parsec_comm_local_layout_t view_src, view_dst;
    int rc;

    (void)ce; (void)es;
    if( (PARSEC_SUCCESS != comm_local_datatype_layout(parsec_datatype_backend(layout_src), &view_src)) ||
        (PARSEC_SUCCESS != comm_local_datatype_layout(parsec_datatype_backend(layout_dst), &view_dst)) ) {
        parsec_debug_verbose(1, parsec_debug_output,
                             "LOCAL COMM: cannot reshape between datatypes 0x%" PRIxPTR " and 0x%" PRIxPTR
                             ", at least one is not a datatype of this engine",
                             (uintptr_t)layout_src, (uintptr_t)layout_dst);
        return -1;
    }
    rc = comm_local_copy((char *)PARSEC_DATA_COPY_GET_PTR(dst) + displ_dst, &view_dst, count_dst,
                         (const char *)PARSEC_DATA_COPY_GET_PTR(src) + displ_src, &view_src, count_src);
    return (PARSEC_SUCCESS == rc) ? 0 : -1;
}

static int
comm_local_pack_size(parsec_comm_engine_t *ce, int incount, parsec_datatype_t type, int *size)
{
    parsec_comm_local_layout_t layout;

    (void)ce;
    if( PARSEC_SUCCESS != comm_local_datatype_layout(parsec_datatype_backend(type), &layout) ) {
        return PARSEC_ERR_BAD_PARAM;
    }
    *size = incount * layout.size;
    return PARSEC_SUCCESS;
}

static int
comm_local_pack(parsec_comm_engine_t *ce, void *inbuf, int incount, parsec_datatype_t type,
                void *outbuf, int outsize, int *position)
{
    parsec_comm_local_layout_t layout, dense;
    int rc;

    (void)ce;
    if( PARSEC_SUCCESS != comm_local_datatype_layout(parsec_datatype_backend(type), &layout) ) {
        return PARSEC_ERR_BAD_PARAM;
    }
    if( (int64_t)*position + (int64_t)incount * layout.size > outsize ) {
        return comm_local_truncated("pack", (uint64_t)((int64_t)*position + (int64_t)incount * layout.size),
                                    (uint64_t)outsize);
    }
    comm_local_datatype_layout(PARSEC_DATATYPE_BACKEND_PACKED, &dense);
    rc = comm_local_copy((char *)outbuf + *position, &dense, (uint64_t)incount * layout.size,
                         inbuf, &layout, (uint64_t)incount);
    if( PARSEC_SUCCESS == rc ) {
        *position += incount * layout.size;
    }
    return rc;
}

static int
comm_local_unpack(parsec_comm_engine_t *ce, void *inbuf, int insize, int *position,
                  void *outbuf, int outcount, parsec_datatype_t type)
{
    parsec_comm_local_layout_t layout, dense;
    int rc;

    (void)ce;
    if( PARSEC_SUCCESS != comm_local_datatype_layout(parsec_datatype_backend(type), &layout) ) {
        return PARSEC_ERR_BAD_PARAM;
    }
    if( (int64_t)*position + (int64_t)outcount * layout.size > insize ) {
        return comm_local_truncated("unpack", (uint64_t)((int64_t)*position + (int64_t)outcount * layout.size),
                                    (uint64_t)insize);
    }
    comm_local_datatype_layout(PARSEC_DATATYPE_BACKEND_PACKED, &dense);
    rc = comm_local_copy(outbuf, &layout, (uint64_t)outcount,
                         (char *)inbuf + *position, &dense, (uint64_t)outcount * layout.size);
    if( PARSEC_SUCCESS == rc ) {
        *position += outcount * layout.size;
    }
    return rc;
}

static int
comm_local_tag_register(parsec_ce_tag_t tag, parsec_ce_am_callback_t callback,
                        void *callback_data, size_t message_length)
{
    if( tag >= PARSEC_MAX_REGISTERED_TAGS ) {
        return PARSEC_ERR_BAD_PARAM;
    }
    if( NULL != comm_local_registered_tags[tag].callback ) {
        return PARSEC_ERR_EXISTS;
    }
    comm_local_registered_tags[tag].callback       = callback;
    comm_local_registered_tags[tag].callback_data  = callback_data;
    comm_local_registered_tags[tag].message_length = message_length;
    return PARSEC_SUCCESS;
}

static int
comm_local_tag_unregister(parsec_ce_tag_t tag)
{
    if( tag >= PARSEC_MAX_REGISTERED_TAGS ) {
        return PARSEC_ERR_BAD_PARAM;
    }
    memset(&comm_local_registered_tags[tag], 0, sizeof(comm_local_tag_t));
    return PARSEC_SUCCESS;
}

/* Entry points that have nobody to talk to */

static int
comm_local_send_am(parsec_comm_engine_t *ce, parsec_ce_tag_t tag, int remote,
                   void *addr, size_t size)
{
    (void)ce; (void)tag; (void)remote; (void)addr; (void)size;
    return PARSEC_ERR_NOT_SUPPORTED;
}

static int
comm_local_mem_register(void *mem, parsec_mem_type_t mem_type, size_t count,
                        parsec_datatype_t datatype, size_t mem_size,
                        parsec_ce_mem_reg_handle_t *lreg, size_t *lreg_size)
{
    (void)mem; (void)mem_type; (void)count; (void)datatype; (void)mem_size;
    (void)lreg; (void)lreg_size;
    return PARSEC_ERR_NOT_SUPPORTED;
}

static int
comm_local_mem_unregister(parsec_ce_mem_reg_handle_t *lreg)
{
    (void)lreg;
    return PARSEC_ERR_NOT_SUPPORTED;
}

static int
comm_local_get_mem_handle_size(void)
{
    return 0;
}

static int
comm_local_mem_retrieve(parsec_ce_mem_reg_handle_t lreg, void **mem,
                        parsec_datatype_t *datatype, int *count)
{
    (void)lreg; (void)mem; (void)datatype; (void)count;
    return PARSEC_ERR_NOT_SUPPORTED;
}

static int
comm_local_one_sided(parsec_comm_engine_t *ce,
                     parsec_ce_mem_reg_handle_t lreg, ptrdiff_t ldispl,
                     parsec_ce_mem_reg_handle_t rreg, ptrdiff_t rdispl,
                     size_t size, int remote,
                     parsec_ce_onesided_callback_t l_cb, void *l_cb_data,
                     parsec_ce_tag_t r_tag, void *r_cb_data, size_t r_cb_data_size)
{
    (void)ce; (void)lreg; (void)ldispl; (void)rreg; (void)rdispl; (void)size;
    (void)remote; (void)l_cb; (void)l_cb_data; (void)r_tag; (void)r_cb_data;
    (void)r_cb_data_size;
    return PARSEC_ERR_NOT_SUPPORTED;
}

/* Entry points that have nothing to do */

static int
comm_local_nothing_to_do(parsec_comm_engine_t *ce)
{
    (void)ce;
    return 0;
}

static int
comm_local_can_serve(parsec_comm_engine_t *ce)
{
    (void)ce;
    return 1;
}

static int
comm_local_set_ctx(parsec_comm_engine_t *ce, intptr_t comm_ctx)
{
    (void)ce; (void)comm_ctx;
    return PARSEC_ERR_NOT_SUPPORTED;
}

/* A process that is alone is the only one on its node. */
static int
comm_local_node_reduce(parsec_comm_engine_t *ce, void *buffer, int count,
                       parsec_datatype_t dtt, parsec_ce_reduce_op_t op, int *nb_local)
{
    (void)ce; (void)buffer; (void)count; (void)dtt; (void)op;
    if( NULL != nb_local ) {
        *nb_local = 1;
    }
    return PARSEC_SUCCESS;
}

/* Nobody to agree with: the next id of this process stands. */
static int
comm_local_taskpool_sync_ids(parsec_comm_engine_t *ce, intptr_t comm_ctx,
                             uint32_t *next_taskpool_id)
{
    (void)ce; (void)comm_ctx; (void)next_taskpool_id;
    return PARSEC_SUCCESS;
}

static int
comm_local_describe(parsec_comm_engine_t *ce, size_t len, char *description)
{
    (void)ce;
    return snprintf(description, len, "single process, no transport");
}

static int
comm_local_fini(parsec_comm_engine_t *ce)
{
    (void)ce;
    memset(comm_local_registered_tags, 0, sizeof(comm_local_registered_tags));
    /* An empty table is how parsec_comm_engine_fini() knows nothing is up. */
    memset(&parsec_ce, 0, sizeof(parsec_comm_engine_t));
    return PARSEC_SUCCESS;
}

parsec_comm_engine_t *
comm_local_init(parsec_context_t *context)
{
    memset(&parsec_ce, 0, sizeof(parsec_comm_engine_t));
    memset(comm_local_registered_tags, 0, sizeof(comm_local_registered_tags));

    parsec_ce.parsec_context                           = context;
    parsec_ce.capabilites.sided                        = 2;
    parsec_ce.capabilites.supports_noncontiguous_datatype = 1;
    parsec_ce.capabilites.multithreaded                = 1;
    /* There is no transport to hand a buffer to. */
    parsec_ce.capabilites.buffer_device_types          = PARSEC_DEV_CPU;

    parsec_ce.enable              = comm_local_nothing_to_do;
    parsec_ce.disable             = comm_local_nothing_to_do;
    parsec_ce.set_ctx             = comm_local_set_ctx;
    parsec_ce.tag_register        = comm_local_tag_register;
    parsec_ce.tag_unregister      = comm_local_tag_unregister;
    parsec_ce.mem_register        = comm_local_mem_register;
    parsec_ce.mem_unregister      = comm_local_mem_unregister;
    parsec_ce.get_mem_handle_size = comm_local_get_mem_handle_size;
    parsec_ce.mem_retrieve        = comm_local_mem_retrieve;
    parsec_ce.put                 = comm_local_one_sided;
    parsec_ce.get                 = comm_local_one_sided;
    parsec_ce.progress            = comm_local_nothing_to_do;
    parsec_ce.pack                = comm_local_pack;
    parsec_ce.pack_size           = comm_local_pack_size;
    parsec_ce.unpack              = comm_local_unpack;
    parsec_ce.reshape             = comm_local_reshape;
    parsec_ce.sync                = comm_local_nothing_to_do;
    parsec_ce.can_serve           = comm_local_can_serve;
    parsec_ce.send_am             = comm_local_send_am;
    parsec_ce.taskpool_sync_ids   = comm_local_taskpool_sync_ids;
    parsec_ce.node_reduce         = comm_local_node_reduce;
    parsec_ce.describe            = comm_local_describe;
    /* Last: this is what says the engine is up. */
    parsec_ce.fini                = comm_local_fini;
    return &parsec_ce;
}
