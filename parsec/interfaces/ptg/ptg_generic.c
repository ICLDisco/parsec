/*
 * Copyright (c) 2026      NVIDIA Corporation.  All rights reserved.
 */

/*
 * The per task class functions jdf2c generates, written once for all the
 * task classes built with ptg_construct.h: they read the flows, the
 * dependencies and the symbols of the task class instead of having them
 * compiled in. Each follows the code jdf2c emits for the same slot.
 */

#include "parsec/parsec_config.h"

#include <stdlib.h>
#include <string.h>
#if defined(PARSEC_HAVE_ALLOCA_H)
#include <alloca.h>
#endif

#include "parsec/interfaces/ptg/ptg_construct_internal.h"
#include "parsec/interfaces/interface.h"
#include "parsec/execution_stream.h"
#include "parsec/scheduling.h"
#include "parsec/remote_dep.h"
#include "parsec/data_internal.h"
#include "parsec/data_distribution.h"
#include "parsec/arena.h"
#include "parsec/mca/device/device.h"
#if defined(PARSEC_HAVE_DEV_CUDA_SUPPORT) || defined(PARSEC_HAVE_DEV_HIP_SUPPORT) || defined(PARSEC_HAVE_DEV_LEVEL_ZERO_SUPPORT)
#include "parsec/mca/device/device_gpu.h"
#endif
#include "parsec/mca/termdet/termdet.h"
#include "parsec/utils/debug.h"
#include "parsec/mca/pins/pins.h"

#define PTG_TC(tc)  ((parsec_ptg_task_class_t*)(tc))
#define PTG_TP(tp)  ((parsec_ptg_taskpool_t*)(tp))
#define PTG_DEP(d)  ((const parsec_ptg_dep_t*)(d))

#define PTG_RESHAPE_OR_SEND (PARSEC_ACTION_RESHAPE_ON_RELEASE | PARSEC_ACTION_RESHAPE_REMOTE_ON_RELEASE | \
                             PARSEC_ACTION_SEND_REMOTE_DEPS)

static inline int ptg_is_ctl(const parsec_flow_t *flow)
{
    return PARSEC_FLOW_ACCESS_NONE == (flow->flow_flags & PARSEC_FLOW_ACCESS_MASK);
}

static inline int ptg_dep_holds(const parsec_dep_t *dep, const parsec_taskpool_t *tp, const parsec_assignment_t *locals)
{
    return (NULL == dep->cond) || (0 != parsec_ptg_expr_eval(dep->cond, tp, locals));
}

/*
 * Data collections, keys and affinity
 */

static parsec_data_key_t ptg_dc_key(parsec_data_collection_t *dc, int nb, const int32_t *idx)
{
    switch( nb ) {
    case 1: return dc->data_key(dc, idx[0]);
    case 2: return dc->data_key(dc, idx[0], idx[1]);
    case 3: return dc->data_key(dc, idx[0], idx[1], idx[2]);
    case 4: return dc->data_key(dc, idx[0], idx[1], idx[2], idx[3]);
    case 5: return dc->data_key(dc, idx[0], idx[1], idx[2], idx[3], idx[4]);
    default:
        assert(PARSEC_PTG_MAX_DC_INDICES == nb);
        return dc->data_key(dc, idx[0], idx[1], idx[2], idx[3], idx[4], idx[5]);
    }
}

static parsec_data_key_t ptg_dep_data_key(const parsec_ptg_dep_t *dep, const parsec_taskpool_t *tp,
                                          const parsec_assignment_t *locals)
{
    int32_t idx[PARSEC_PTG_MAX_DC_INDICES];
    for( int i = 0; i < dep->super.nb_call_params; i++ )
        idx[i] = parsec_ptg_expr_eval(dep->super.call_params[i], tp, locals);
    return ptg_dc_key(dep->dc, dep->super.nb_call_params, idx);
}

static parsec_data_t *ptg_dep_data_of(const parsec_ptg_dep_t *dep, const parsec_taskpool_t *tp,
                                      const parsec_assignment_t *locals)
{
    return dep->dc->data_of_key(dep->dc, ptg_dep_data_key(dep, tp, locals));
}

static void ptg_affinity_of(const parsec_ptg_task_class_t *tc, const parsec_taskpool_t *tp,
                            const parsec_assignment_t *locals, parsec_data_ref_t *ref)
{
    int32_t idx[PARSEC_PTG_MAX_DC_INDICES];
    for( int i = 0; i < tc->affinity_nb; i++ )
        idx[i] = parsec_ptg_expr_eval(tc->affinity_idx[i], tp, locals);
    ref->dc = tc->affinity_dc;
    ref->key = ptg_dc_key(tc->affinity_dc, tc->affinity_nb, idx);
}

static int ptg_data_affinity(const parsec_task_t *task, parsec_data_ref_t *ref)
{
    ptg_affinity_of(PTG_TC(task->task_class), task->taskpool, task->locals, ref);
    return 1;
}

static inline int ptg_rank_of(const parsec_ptg_task_class_t *tc, const parsec_taskpool_t *tp,
                              const parsec_assignment_t *locals, int32_t *vpid)
{
    parsec_data_ref_t ref;
    ptg_affinity_of(tc, tp, locals, &ref);
    if( NULL != vpid ) *vpid = ref.dc->vpid_of_key(ref.dc, ref.key);
    return (int)ref.dc->rank_of_key(ref.dc, ref.key);
}

static inline parsec_key_t ptg_make_key(const parsec_ptg_task_class_t *tc, const parsec_assignment_t *locals)
{
    uint64_t key = 0;
    for( int p = tc->super.nb_parameters - 1; p >= 0; p-- ) {
        key = key * (uint64_t)tc->param_range[p] +
              (uint64_t)(locals[tc->super.params[p]->context_index].value - tc->param_min[p]);
    }
    return (parsec_key_t)key;
}

/* make_key has no task class argument: one trampoline per task_class_id */
#define PTG_MAKE_KEY(ID)                                                                        \
    static parsec_key_t ptg_make_key_##ID(const parsec_taskpool_t *tp, const parsec_assignment_t *locals) \
    { return ptg_make_key(PTG_TC(tp->task_classes_array[ID]), locals); }
PTG_MAKE_KEY(0)  PTG_MAKE_KEY(1)  PTG_MAKE_KEY(2)  PTG_MAKE_KEY(3)
PTG_MAKE_KEY(4)  PTG_MAKE_KEY(5)  PTG_MAKE_KEY(6)  PTG_MAKE_KEY(7)
PTG_MAKE_KEY(8)  PTG_MAKE_KEY(9)  PTG_MAKE_KEY(10) PTG_MAKE_KEY(11)
PTG_MAKE_KEY(12) PTG_MAKE_KEY(13) PTG_MAKE_KEY(14) PTG_MAKE_KEY(15)
PTG_MAKE_KEY(16) PTG_MAKE_KEY(17) PTG_MAKE_KEY(18) PTG_MAKE_KEY(19)
PTG_MAKE_KEY(20) PTG_MAKE_KEY(21) PTG_MAKE_KEY(22) PTG_MAKE_KEY(23)
PTG_MAKE_KEY(24) PTG_MAKE_KEY(25) PTG_MAKE_KEY(26) PTG_MAKE_KEY(27)
PTG_MAKE_KEY(28) PTG_MAKE_KEY(29) PTG_MAKE_KEY(30) PTG_MAKE_KEY(31)
#undef PTG_MAKE_KEY

static parsec_functionkey_fn_t * const ptg_make_keys[PARSEC_PTG_MAX_TASK_CLASSES] = {
    ptg_make_key_0,  ptg_make_key_1,  ptg_make_key_2,  ptg_make_key_3,
    ptg_make_key_4,  ptg_make_key_5,  ptg_make_key_6,  ptg_make_key_7,
    ptg_make_key_8,  ptg_make_key_9,  ptg_make_key_10, ptg_make_key_11,
    ptg_make_key_12, ptg_make_key_13, ptg_make_key_14, ptg_make_key_15,
    ptg_make_key_16, ptg_make_key_17, ptg_make_key_18, ptg_make_key_19,
    ptg_make_key_20, ptg_make_key_21, ptg_make_key_22, ptg_make_key_23,
    ptg_make_key_24, ptg_make_key_25, ptg_make_key_26, ptg_make_key_27,
    ptg_make_key_28, ptg_make_key_29, ptg_make_key_30, ptg_make_key_31
};

static char *ptg_key_print(char *buffer, size_t buffer_size, parsec_key_t _key, void *user_data)
{
    const parsec_ptg_task_class_t *tc = (const parsec_ptg_task_class_t*)user_data;
    uint64_t key = (uint64_t)(uintptr_t)_key;
    int len = snprintf(buffer, buffer_size, "%s(", tc->super.name);

    for( int p = 0; (p < tc->super.nb_parameters) && (len >= 0) && ((size_t)len < buffer_size); p++ ) {
        int32_t value = (int32_t)(key % (uint64_t)tc->param_range[p]) + tc->param_min[p];
        key /= (uint64_t)tc->param_range[p];
        len += snprintf(buffer + len, buffer_size - len, "%s%d", (0 == p) ? "" : ", ", value);
    }
    if( (len >= 0) && ((size_t)len < buffer_size) ) snprintf(buffer + len, buffer_size - len, ")");
    return buffer;
}

/*
 * The shape of a dependency
 */

static inline void ptg_dep_spec(const parsec_ptg_dep_t *dep, const parsec_task_t *task,
                                const parsec_dep_context_t *ctx, parsec_dep_spec_t *spec)
{
    spec->data.set = 0;
    spec->task.set = 0;
    if( NULL != dep->shape )
        dep->shape(task->taskpool, task->locals, task, ctx, spec);
}

/*
 * The values of a parameter: min, min + step, ... up to max, both included,
 * going down when the step is negative, as for a JDF
 */

static inline int32_t ptg_symbol_step(const parsec_ptg_task_class_t *tc, const parsec_symbol_t *symbol,
                                      const parsec_taskpool_t *tp, const parsec_assignment_t *locals)
{
    int32_t step;

    if( NULL == symbol->expr_inc ) return symbol->cst_inc;
    if( 0 == (step = parsec_ptg_expr_eval(symbol->expr_inc, tp, locals)) )
        parsec_fatal("PTG construct: parameter %s of task class %s has a step of 0", symbol->name, tc->super.name);
    return step;
}

static inline int ptg_symbol_has(int32_t min, int32_t max, int32_t step, int32_t value)
{
    if( step > 0 )
        return (value >= min) && (value <= max) && (0 == ((int64_t)value - min) % step);
    return (value <= min) && (value >= max) && (0 == ((int64_t)min - value) % -(int64_t)step);
}

/*
 * Walking the peers of a dependency
 */

typedef struct {
    int32_t lo, hi, step;
} ptg_call_range_t;

typedef parsec_ontask_iterate_t (ptg_peer_fn_t)(parsec_task_t *peer, void *arg);

/* Fill peer->locals from the parameters of the call (one value or a range
 * each), checking them against the domain of the peer, and call fn on each
 * peer that exists. */
static parsec_ontask_iterate_t ptg_walk_peers(const parsec_ptg_task_class_t *peer_tc, parsec_task_t *peer,
                                              const ptg_call_range_t *calls, int li,
                                              ptg_peer_fn_t *fn, void *arg)
{
    const parsec_taskpool_t *tp = peer->taskpool;
    const parsec_symbol_t *symbol;
    int p;

    if( li == peer_tc->super.nb_locals ) return fn(peer, arg);
    symbol = peer_tc->super.locals[li];
    p = peer_tc->param_of_local[li];
    if( p < 0 ) {
        peer->locals[li].value = parsec_ptg_expr_eval(symbol->min, tp, peer->locals);
        return ptg_walk_peers(peer_tc, peer, calls, li + 1, fn, arg);
    }
    int32_t min  = parsec_ptg_expr_eval(symbol->min, tp, peer->locals);
    int32_t max  = parsec_ptg_expr_eval(symbol->max, tp, peer->locals);
    int32_t step = ptg_symbol_step(peer_tc, symbol, tp, peer->locals);
    for( int64_t v = calls[p].lo; (calls[p].step > 0) ? (v <= calls[p].hi) : (v >= calls[p].hi); v += calls[p].step ) {
        if( !ptg_symbol_has(min, max, step, (int32_t)v) ) continue;
        peer->locals[li].value = (int32_t)v;
        if( PARSEC_ITERATE_STOP == ptg_walk_peers(peer_tc, peer, calls, li + 1, fn, arg) )
            return PARSEC_ITERATE_STOP;
    }
    return PARSEC_ITERATE_CONTINUE;
}

static void ptg_eval_calls(const parsec_dep_t *dep, const parsec_taskpool_t *tp, const parsec_assignment_t *locals,
                           ptg_call_range_t *calls)
{
    for( int i = 0; i < dep->nb_call_params; i++ ) {
        const parsec_expr_t *expr = dep->call_params[i];
        if( PARSEC_EXPR_OP_RANGE_CST_INCREMENT == expr->op ) {
            calls[i].lo   = parsec_ptg_expr_eval(expr->u_expr.range.op1, tp, locals);
            calls[i].hi   = parsec_ptg_expr_eval(expr->u_expr.range.op2, tp, locals);
            calls[i].step = expr->u_expr.range.increment.cst;
        } else if( PARSEC_EXPR_OP_RANGE_EXPR_INCREMENT == expr->op ) {
            calls[i].lo   = parsec_ptg_expr_eval(expr->u_expr.range.op1, tp, locals);
            calls[i].hi   = parsec_ptg_expr_eval(expr->u_expr.range.op2, tp, locals);
            calls[i].step = parsec_ptg_expr_eval(expr->u_expr.range.increment.expr, tp, locals);
            if( 0 == calls[i].step )
                parsec_fatal("PTG construct: a range given to a dependency has a step of 0");
        } else {
            calls[i].lo = calls[i].hi = parsec_ptg_expr_eval(expr, tp, locals);
            calls[i].step = 1;
        }
    }
}

/*
 * iterate_successors / iterate_predecessors
 */

typedef struct {
    parsec_execution_stream_t *es;
    const parsec_task_t       *this_task;
    const parsec_dep_t        *dep;
    parsec_dep_data_description_t *data;
    int                        rank_src;
    parsec_ontask_function_t  *ontask;
    void                      *ontask_arg;
} ptg_iterate_arg_t;

static parsec_ontask_iterate_t ptg_iterate_one(parsec_task_t *nc, void *_arg)
{
    ptg_iterate_arg_t *arg = (ptg_iterate_arg_t*)_arg;
    const parsec_ptg_task_class_t *peer_tc = PTG_TC(nc->task_class);
    const parsec_taskpool_t *tp = nc->taskpool;
    int rank_dst = 0, vpid_dst = -1;
    int32_t vpid;

    rank_dst = ptg_rank_of(peer_tc, tp, nc->locals, &vpid);
#if defined(DISTRIBUTED)
    if( (NULL != arg->es) && (rank_dst == arg->es->virtual_process->parsec_context->my_rank) )
#endif
        vpid_dst = vpid;
    nc->priority = tp->priority;
    if( NULL != peer_tc->super.priority )
        nc->priority += parsec_ptg_expr_eval(peer_tc->super.priority, tp, nc->locals);
    return arg->ontask(arg->es, nc, arg->this_task, arg->dep, arg->data, arg->rank_src, rank_dst, vpid_dst,
                       tp->repo_array[peer_tc->super.task_class_id], ptg_make_key(peer_tc, nc->locals),
                       arg->ontask_arg);
}

static void ptg_iterate(parsec_execution_stream_t *es, const parsec_task_t *this_task,
                        uint32_t action_mask, parsec_ontask_function_t *ontask, void *ontask_arg,
                        int successors)
{
    const parsec_ptg_task_class_t *tc = PTG_TC(this_task->task_class);
    const parsec_taskpool_t *tp = this_task->taskpool;
    parsec_task_t nc;
    parsec_dep_data_description_t data;
    ptg_call_range_t calls[MAX_CALL_PARAM_COUNT];
    ptg_iterate_arg_t arg = { .es = es, .this_task = this_task, .data = &data, .rank_src = 0,
                              .ontask = ontask, .ontask_arg = ontask_arg };

    memset(&data, 0, sizeof(data));
    PARSEC_OBJ_CONSTRUCT(&nc, parsec_task_t);
    nc.taskpool   = this_task->taskpool;
    nc.priority   = this_task->priority;
    nc.chore_mask = PARSEC_DEV_ALL;
#if defined(DISTRIBUTED)
    arg.rank_src = ptg_rank_of(tc, tp, this_task->locals, NULL);
#endif

    for( int f = 0; f < tc->super.nb_flows; f++ ) {
        const parsec_flow_t *flow = tc->flows[f];
        parsec_dep_t const * const *deps = successors ? flow->dep_out : flow->dep_in;
        const int max = successors ? MAX_DEP_OUT_COUNT : MAX_DEP_IN_COUNT;
        const int is_ctl = ptg_is_ctl(flow);

        for( int d = 0; (d < max) && (NULL != deps[d]); d++ ) {
            const parsec_ptg_dep_t *dep = PTG_DEP(deps[d]);
            const parsec_ptg_task_class_t *peer_tc = dep->peer;

            if( !(action_mask & (1U << dep->super.dep_index)) ) continue;
            if( PARSEC_PTG_DEP_TASK != dep->kind ) continue;  /* goes to (or comes from) a data */
            if( !ptg_dep_holds(&dep->super, tp, this_task->locals) ) continue;

            data.data = this_task->data[flow->flow_index].data_out;
            data.data_future = NULL;
            if( action_mask & PTG_RESHAPE_OR_SEND ) {
                parsec_dep_spec_t spec;
                if( is_ctl ) {
                    spec.task.set = spec.data.set = PARSEC_DEP_TYPE_COUNT;
                    spec.task.count = spec.data.count = 0;  /* Control: always empty */
                    parsec_dep_type_apply(&data.local, &spec.task, PARSEC_DEP_DEFAULT_NONE, NULL,
                                          &spec.task, PARSEC_DEP_DEFAULT_NONE, NULL);
                    parsec_dep_wire_apply(&data.wire, &spec.data, PARSEC_DEP_DEFAULT_NONE, NULL);
                } else {
                    if( NULL != dep->shape ) {
                        ptg_dep_spec(dep, this_task, &parsec_dep_context_none, &spec);
                    } else {
                        spec.task.set = spec.data.set = 0;
                        if( NULL != PTG_TP(tp)->default_adt ) {
                            spec.task.arena = spec.data.arena = PTG_TP(tp)->default_adt->arena;
                            spec.task.set = spec.data.set = PARSEC_DEP_TYPE_ARENA;
                        }
                    }
                    parsec_dep_type_apply(&data.local, &spec.task, PARSEC_DEP_DEFAULT_NONE, NULL,
                                          &spec.task, PARSEC_DEP_DEFAULT_NONE, NULL);
                    parsec_dep_wire_apply(&data.wire, &spec.data, PARSEC_DEP_DEFAULT_COPY_ALL, data.data);
                }
            }

            nc.task_class = &peer_tc->super;
            for( int i = 0; i < peer_tc->super.nb_flows; i++ ) nc.data[i].data_in = NULL;
            ptg_eval_calls(&dep->super, tp, this_task->locals, calls);
            arg.dep = &dep->super;
            if( PARSEC_ITERATE_STOP == ptg_walk_peers(peer_tc, &nc, calls, 0, ptg_iterate_one, &arg) )
                return;
        }
    }
}

static void ptg_iterate_successors(parsec_execution_stream_t *es, const parsec_task_t *this_task,
                                   uint32_t action_mask, parsec_ontask_function_t *ontask, void *ontask_arg)
{
    ptg_iterate(es, this_task, action_mask, ontask, ontask_arg, 1);
}

static void ptg_iterate_predecessors(parsec_execution_stream_t *es, const parsec_task_t *this_task,
                                     uint32_t action_mask, parsec_ontask_function_t *ontask, void *ontask_arg)
{
    ptg_iterate(es, this_task, action_mask, ontask, ontask_arg, 0);
}

/*
 * release_deps
 */

static int ptg_release_deps(parsec_execution_stream_t *es, parsec_task_t *this_task, uint32_t action_mask,
                            parsec_remote_deps_t *deps)
{
    const parsec_ptg_task_class_t *tc = PTG_TC(this_task->task_class);
    const parsec_taskpool_t *tp = this_task->taskpool;
    data_repo_t *repo = tp->repo_array[tc->super.task_class_id];
    parsec_release_dep_fct_arg_t arg;
    int consume_local_repo;

    PARSEC_PINS(es, RELEASE_DEPS_BEGIN, this_task);
    assert(NULL != es);
    (void)deps;
    if( action_mask & PARSEC_ACTION_RELEASE_LOCAL_REFS ) {
        for( int i = 0; (i < MAX_PARAM_COUNT) && (NULL != tc->super.in[i]); i++ ) {
            const parsec_flow_t *flow = tc->super.in[i];
            if( ptg_is_ctl(flow) ) continue;
            if( NULL != this_task->data[flow->flow_index].source_repo_entry )
                data_repo_entry_used_once(this_task->data[flow->flow_index].source_repo,
                                          this_task->data[flow->flow_index].source_repo_entry->ht_item.key);
        }
    }
    consume_local_repo = (NULL != this_task->repo_entry);
    arg.action_mask = action_mask;
#if defined(DISTRIBUTED)
    arg.remote_deps = deps;
#endif
    arg.ready_lists = NULL;
    if( action_mask & PARSEC_ACTION_RELEASE_LOCAL_DEPS ) {
        arg.ready_lists = alloca(sizeof(parsec_task_t *) * es->virtual_process->parsec_context->nb_vp);
        for( int vp = 0; vp < es->virtual_process->parsec_context->nb_vp; arg.ready_lists[vp++] = NULL );
    }
    arg.output_repo = repo;
    arg.output_entry = this_task->repo_entry;
    arg.output_usage = 0;
    if( action_mask & (PARSEC_ACTION_RELEASE_LOCAL_DEPS | PARSEC_ACTION_GET_REPO_ENTRY) ) {
        arg.output_entry = data_repo_lookup_entry_and_create(es, arg.output_repo, ptg_make_key(tc, this_task->locals));
        arg.output_entry->generator = (void*)this_task;  /* for AYU */
    }
    if( action_mask & (PARSEC_ACTION_RESHAPE_ON_RELEASE | PARSEC_ACTION_RESHAPE_REMOTE_ON_RELEASE) ) {
        /* Generate the reshape promise for the outputs that need it */
        ptg_iterate_successors(es, this_task, action_mask, parsec_set_up_reshape_promise, &arg);
    }
    ptg_iterate_successors(es, this_task, action_mask, parsec_release_dep_fct, &arg);

#if defined(DISTRIBUTED)
    if( (action_mask & PARSEC_ACTION_SEND_REMOTE_DEPS) && (NULL != arg.remote_deps) ) {
        parsec_remote_dep_activate(es, this_task, arg.remote_deps, arg.remote_deps->outgoing_mask);
    }
#endif

    if( action_mask & PARSEC_ACTION_RELEASE_LOCAL_DEPS ) {
        data_repo_entry_addto_usage_limit(repo, arg.output_entry->ht_item.key, arg.output_usage);
        __parsec_schedule_vp(es, arg.ready_lists, 0);
    }
    if( consume_local_repo ) {
        data_repo_entry_used_once(repo, this_task->repo_entry->ht_item.key);
    }
    if( action_mask & PARSEC_ACTION_RELEASE_LOCAL_REFS ) {
        for( int i = 0; (i < MAX_PARAM_COUNT) && (NULL != tc->super.in[i]); i++ ) {
            const parsec_flow_t *flow = tc->super.in[i];
            if( ptg_is_ctl(flow) ) continue;
            if( NULL != this_task->data[flow->flow_index].data_in )
                PARSEC_DATA_COPY_RELEASE(this_task->data[flow->flow_index].data_in);
        }
    }
    PARSEC_PINS(es, RELEASE_DEPS_END, this_task);
    return 0;
}

/*
 * data_lookup (prepare_input)
 */

static parsec_hook_return_t ptg_data_lookup(parsec_execution_stream_t *es, parsec_task_t *this_task)
{
    const parsec_ptg_task_class_t *tc = PTG_TC(this_task->task_class);
    parsec_taskpool_t *tp = this_task->taskpool;
    data_repo_t *repo = tp->repo_array[tc->super.task_class_id];
    parsec_assignment_t generic_locals[MAX_LOCAL_COUNT];
    const int target_device = 0;
    data_repo_t *reshape_repo, *consumed_repo;
    data_repo_entry_t *reshape_entry, *consumed_entry;
    parsec_key_t reshape_entry_key;
    parsec_dep_data_description_t data;
    int ret;

    memset(&data, 0, sizeof(data));
    if( NULL == this_task->repo_entry ) {
        this_task->repo_entry = data_repo_lookup_entry_and_create(es, repo, ptg_make_key(tc, this_task->locals));
        data_repo_entry_addto_usage_limit(repo, this_task->repo_entry->ht_item.key, 1);
        this_task->repo_entry->generator = (void*)this_task;  /* for AYU */
    }
    /* The reshape repo is the current task repo */
    reshape_repo = repo;
    reshape_entry_key = this_task->repo_entry->ht_item.key;
    reshape_entry = this_task->repo_entry;

    for( int i = 0; (i < MAX_PARAM_COUNT) && (NULL != tc->super.in[i]); i++ ) {
        const parsec_flow_t *flow = tc->super.in[i];
        const uint8_t fi = flow->flow_index;
        parsec_data_pair_t *pair = &this_task->data[fi];
        const parsec_ptg_dep_t *dep = NULL;
        parsec_data_copy_t *chunk = NULL;
        parsec_dep_spec_t spec;

        if( pair->fulfill ) continue;
        if( ptg_is_ctl(flow) ) {
            pair->data_in = pair->data_out = NULL;
            pair->source_repo = NULL;
            pair->source_repo_entry = NULL;
            pair->fulfill = 1;
            continue;
        }
        consumed_repo = NULL;
        consumed_entry = NULL;
        pair->data_out = NULL;  /* By default, if nothing matches */

        for( int d = 0; (d < MAX_DEP_IN_COUNT) && (NULL != flow->dep_in[d]); d++ ) {
            if( ptg_dep_holds(flow->dep_in[d], tp, this_task->locals) ) {
                dep = PTG_DEP(flow->dep_in[d]);
                break;
            }
        }
        if( NULL != dep ) {
            switch( dep->kind ) {
            case PARSEC_PTG_DEP_DATA:
                if( NULL == (chunk = pair->data_in) ) {
                    chunk = parsec_data_get_copy(ptg_dep_data_of(dep, tp, this_task->locals), target_device);
                    data.data = chunk;
                    data.data_future = NULL;
                    ptg_dep_spec(dep, this_task, &parsec_dep_context_none, &spec);
                    parsec_dep_type_apply(&data.local, &spec.data, PARSEC_DEP_DEFAULT_COPY, data.data,
                                          &spec.task, PARSEC_DEP_DEFAULT_NONE, NULL);
                    if( (ret = parsec_get_copy_reshape_from_desc(es, tp, this_task, fi, reshape_repo,
                                                                 reshape_entry_key, &data, &chunk)) < 0 )
                        return ret;
                    pair->data_out = chunk;
                    if( PARSEC_HOOK_RETURN_RESHAPE_DONE != ret ) PARSEC_DATA_COPY_RETAIN(chunk);
                }
                break;
            case PARSEC_PTG_DEP_NEW: {
                parsec_arena_t *arena = NULL;
                parsec_datatype_t dtt = PARSEC_DATATYPE_NULL;
                uint64_t count = 1;
                ptg_dep_spec(dep, this_task, &parsec_dep_context_none, &spec);
                if( NULL != PTG_TP(tp)->default_adt ) {
                    arena = PTG_TP(tp)->default_adt->arena;
                    dtt = PTG_TP(tp)->default_adt->opaque_dtt;
                }
                if( spec.task.set & PARSEC_DEP_TYPE_ARENA )    arena = spec.task.arena;
                if( spec.task.set & PARSEC_DEP_TYPE_DATATYPE ) dtt = spec.task.datatype;
                if( spec.task.set & PARSEC_DEP_TYPE_COUNT )    count = spec.task.count;
                if( NULL == arena )
                    parsec_fatal("PTG construct: flow %s.%s is NEW, with no arena to allocate it from "
                                 "(no shape and no default arena datatype)", tc->super.name, flow->name);
                chunk = parsec_arena_get_new_flow_copy(arena, count, target_device, dtt, tc->super.name, flow->name);
                chunk->original->owner_device = target_device;
                pair->data_out = chunk;
                break;
            }
            case PARSEC_PTG_DEP_TASK: {
                const parsec_ptg_task_class_t *peer_tc = dep->peer;
                uint8_t consumed_flow_index;
                if( NULL == (chunk = pair->data_in) ) {
                    /* No data set up by predecessor on this task input flow */
                    if( (NULL != reshape_entry) && (NULL != reshape_entry->data[fi]) ) {
                        /* Reshape promise set up on this task repo by predecessor */
                        consumed_repo = reshape_repo;
                        consumed_entry = reshape_entry;
                        consumed_flow_index = fi;
                    } else {
                        /* Consume from predecessor's repo */
                        for( int p = 0; p < peer_tc->super.nb_parameters; p++ )
                            generic_locals[peer_tc->super.params[p]->context_index].value =
                                parsec_ptg_expr_eval(dep->super.call_params[p], tp, this_task->locals);
                        consumed_repo = tp->repo_array[peer_tc->super.task_class_id];
                        consumed_entry = data_repo_lookup_entry(consumed_repo, ptg_make_key(peer_tc, generic_locals));
                        consumed_flow_index = dep->super.flow->flow_index;
                    }
                } else {
                    /* Data set up by predecessor on this task input flow */
                    consumed_repo = pair->source_repo;
                    consumed_entry = pair->source_repo_entry;
                    if( (NULL != reshape_entry) && (NULL != reshape_entry->data[fi]) ) {
                        /* Reshape promise set up on input by predecessor is on this task repo */
                        consumed_flow_index = fi;
                        assert((pair->source_repo == reshape_repo) && (pair->source_repo_entry == reshape_entry));
                    } else {
                        /* Reshape promise set up on input by predecessor is the predecessor task repo */
                        consumed_flow_index = dep->super.flow->flow_index;
                    }
                }
                data.data = NULL;
                data.data_future = (parsec_datacopy_future_t*)consumed_entry->data[consumed_flow_index];
                ptg_dep_spec(dep, this_task, &parsec_dep_context_none, &spec);
                parsec_dep_type_apply(&data.local, &spec.task, PARSEC_DEP_DEFAULT_NONE, NULL,
                                      &spec.task, PARSEC_DEP_DEFAULT_NONE, NULL);
                if( (ret = parsec_get_copy_reshape_from_dep(es, tp, this_task, fi, reshape_repo,
                                                            reshape_entry_key, &data, &chunk)) < 0 )
                    return ret;
                pair->data_out = chunk;
                break;
            }
            default:
                assert(0);
            }
        }
        pair->data_in = chunk;
        pair->source_repo = consumed_repo;
        pair->source_repo_entry = consumed_entry;
        if( pair->source_repo_entry == this_task->repo_entry ) {
            /* in case we have consumed from this task repo entry for the flow,
             * it is cleaned up, avoiding having old stuff during release_deps */
            this_task->repo_entry->data[fi] = NULL;
        }
        pair->fulfill = 1;
    }
    return PARSEC_HOOK_RETURN_DONE;
}

/*
 * datatype_lookup (get_datatype)
 */

static int ptg_datatype_lookup(parsec_execution_stream_t *es, const parsec_task_t *this_task,
                               const parsec_task_t *parent_task, uint32_t *flow_mask,
                               parsec_dep_data_description_t *data)
{
    const parsec_ptg_task_class_t *tc = PTG_TC(this_task->task_class);
    const parsec_taskpool_t *tp = this_task->taskpool;
    const parsec_arena_datatype_t *default_adt = PTG_TP(tp)->default_adt;
    const parsec_dep_context_t ctx = { .parent = parent_task, .incoming_bytes = data->incoming_bytes };
    parsec_dep_spec_t spec;
    (void)es;

    data->local.arena = data->wire.arena = NULL;
    data->local.from.datatype = data->local.to.datatype = PARSEC_DATATYPE_NULL;
    data->local.from.count    = data->local.to.count = 0;
    data->local.from.displ    = data->local.to.displ = 0;
    data->data_future = NULL;

    if( (*flow_mask) & 0x80000000U ) {  /* these are the input dependencies remote datatypes */
        for( int i = 0; (i < MAX_PARAM_COUNT) && (NULL != tc->super.in[i]); i++ ) {
            const parsec_flow_t *flow = tc->super.in[i];
            const uint32_t bit = 1U << flow->flow_index;
            if( ptg_is_ctl(flow) || !((*flow_mask) & bit) ) continue;
            for( int d = 0; (d < MAX_DEP_IN_COUNT) && (NULL != flow->dep_in[d]); d++ ) {
                const parsec_ptg_dep_t *dep = PTG_DEP(flow->dep_in[d]);
                if( !ptg_dep_holds(&dep->super, tp, this_task->locals) ) continue;
                if( NULL == default_adt )
                    parsec_fatal("PTG construct: flow %s.%s receives a data, and the taskpool has no default "
                                 "arena datatype", tc->super.name, flow->name);
                ptg_dep_spec(dep, this_task, &ctx, &spec);
                parsec_dep_wire_receive(&data->wire, &spec.data, default_adt, &ctx, flow->name);
                (*flow_mask) &= ~bit;
                return PARSEC_HOOK_RETURN_NEXT;
            }
        }
        goto no_mask_match;
    }

    /* these are the output dependencies remote datatypes */
    for( int i = 0; (i < MAX_PARAM_COUNT) && (NULL != tc->super.out[i]); i++ ) {
        const parsec_flow_t *flow = tc->super.out[i];
        if( ptg_is_ctl(flow) || !((*flow_mask) & flow->flow_datatype_mask) ) continue;
        for( int d = 0; (d < MAX_DEP_OUT_COUNT) && (NULL != flow->dep_out[d]); d++ ) {
            const parsec_ptg_dep_t *dep = PTG_DEP(flow->dep_out[d]);
            const uint32_t bit = 1U << dep->super.dep_datatype_index;
            if( !((*flow_mask) & bit) ) continue;
            if( !ptg_dep_holds(&dep->super, tp, this_task->locals) ) continue;
            if( (NULL == dep->shape) && (PARSEC_PTG_DEP_TASK == dep->kind) ) {
                spec.data.set = 0;
                if( NULL != default_adt ) {
                    spec.data.arena = default_adt->arena;
                    spec.data.datatype = default_adt->opaque_dtt;
                    spec.data.set = PARSEC_DEP_TYPE_ARENA | PARSEC_DEP_TYPE_DATATYPE;
                }
            } else {
                ptg_dep_spec(dep, this_task, &ctx, &spec);
            }
            parsec_dep_wire_apply(&data->wire, &spec.data, PARSEC_DEP_DEFAULT_NONE, NULL);
            (*flow_mask) &= ~bit;
            return PARSEC_HOOK_RETURN_NEXT;
        }
    }

  no_mask_match:
    data->data = NULL;
    data->wire.forward.datatype = data->wire.layout.datatype = PARSEC_DATATYPE_NULL;
    data->wire.forward.count    = data->wire.layout.count = 0;
    data->wire.forward.displ    = data->wire.layout.displ = 0;
    data->data_future = NULL;
    (*flow_mask) = 0;  /* nothing left */
    return PARSEC_HOOK_RETURN_DONE;
}

/*
 * Execution: the CPU hook around the body, completion and release
 */

static parsec_hook_return_t ptg_cpu_hook(parsec_execution_stream_t *es, parsec_task_t *this_task)
{
    const parsec_ptg_task_class_t *tc = PTG_TC(this_task->task_class);
    const uint8_t type = tc->super.incarnations[this_task->selected_chore].type;

    /* Make sure we have the data_out set to the data_in */
    for( int f = 0; f < tc->super.nb_flows; f++ ) {
        const parsec_flow_t *flow = tc->flows[f];
        parsec_data_copy_t *copy;
        if( ptg_is_ctl(flow) ) continue;
        copy = this_task->data[flow->flow_index].data_out = this_task->data[flow->flow_index].data_in;
        if( (NULL != copy) && (flow->flow_flags & PARSEC_FLOW_ACCESS_WRITE) ) {
#if defined(PARSEC_HAVE_DEV_CUDA_SUPPORT) || defined(PARSEC_HAVE_DEV_HIP_SUPPORT) || defined(PARSEC_HAVE_DEV_LEVEL_ZERO_SUPPORT)
            parsec_data_transfer_ownership_to_copy(copy->original, 0 /* device */,
                                                   flow->flow_flags & PARSEC_FLOW_ACCESS_MASK);
#endif
            copy->version++;
        }
    }
    for( int b = 0; b < tc->nb_bodies; b++ ) {
        if( tc->bodies[b].type == type )
            return ((parsec_hook_t*)tc->bodies[b].fn)(es, this_task);
    }
    assert(0);
    return PARSEC_HOOK_RETURN_ERROR;
}

#if defined(PARSEC_HAVE_DEV_CUDA_SUPPORT) || defined(PARSEC_HAVE_DEV_HIP_SUPPORT) || defined(PARSEC_HAVE_DEV_LEVEL_ZERO_SUPPORT)
static int ptg_has_body(const parsec_ptg_task_class_t *tc, uint8_t type)
{
    for( int b = 0; b < tc->nb_bodies; b++ )
        if( tc->bodies[b].type == type ) return 1;
    return 0;
}

/* The data of a written flow go back to the host after a device body when an
 * output that holds goes to memory, or to a task class with no body for that
 * device type, as jdf2c decides at compile time */
static int ptg_needs_pushout(const parsec_flow_t *flow, uint8_t type,
                             const parsec_taskpool_t *tp, const parsec_assignment_t *locals)
{
    for( int d = 0; (d < MAX_DEP_OUT_COUNT) && (NULL != flow->dep_out[d]); d++ ) {
        const parsec_ptg_dep_t *dep = PTG_DEP(flow->dep_out[d]);
        if( (PARSEC_PTG_DEP_TASK == dep->kind) && ptg_has_body(dep->peer, type) ) continue;
        if( ptg_dep_holds(&dep->super, tp, locals) ) return 1;
    }
    return 0;
}

/* Hand the task to the device it was scheduled on, with the body of that
 * device type as the submit function of the device task */
static parsec_hook_return_t ptg_gpu_hook(parsec_execution_stream_t *es, parsec_task_t *this_task)
{
    const parsec_ptg_task_class_t *tc = PTG_TC(this_task->task_class);
    const parsec_taskpool_t *tp = this_task->taskpool;
    parsec_device_module_t *dev = this_task->selected_device;
    const uint8_t type = tc->super.incarnations[this_task->selected_chore].type;
    const parsec_ptg_body_t *body = NULL;
    parsec_gpu_task_t *gpu_task;

    assert((NULL != dev) && PARSEC_DEV_IS_GPU(dev->type));
    for( int b = 0; b < tc->nb_bodies; b++ )
        if( tc->bodies[b].type == type ) body = &tc->bodies[b];
    assert(NULL != body);

    gpu_task = (parsec_gpu_task_t*)PARSEC_OBJ_NEW(parsec_gpu_dsl_task_t);
    gpu_task->ec        = this_task;
    gpu_task->submit    = (parsec_advance_task_function_t)body->fn;
    gpu_task->task_type = PARSEC_GPU_TASK_TYPE_KERNEL;
#if defined(PARSEC_PROF_TRACE)
    /* The task classes are not in the profiling dictionary */
    gpu_task->prof_exec_state = PARSEC_GPU_TASK_PROF_EXEC_DISABLED;
#endif
    gpu_task->stage_in  = (NULL != body->stage_in)  ? body->stage_in  : parsec_default_gpu_stage_in;
    gpu_task->stage_out = (NULL != body->stage_out) ? body->stage_out : parsec_default_gpu_stage_out;
    gpu_task->pushout   = 0;
    for( int f = 0; f < tc->super.nb_flows; f++ ) {
        const parsec_flow_t *flow = tc->flows[f];
        const parsec_ptg_flow_t *pflow = PTG_FLOW(flow);
        parsec_gpu_flow_info_t *info = &gpu_task->flow_info[flow->flow_index];
        const parsec_data_copy_t *data_in = this_task->data[flow->flow_index].data_in;

        info->flow      = flow;
        info->flow_dc   = pflow->device_dc;
        info->flow_span = 0;
        if( ptg_is_ctl(flow) ) continue;
        if( NULL != data_in ) {
            if( NULL == pflow->device_span ) {
                info->flow_span = data_in->original->span;
            } else {
                info->flow_span = (size_t)parsec_ptg_expr_eval(pflow->device_span, tp, this_task->locals);
                assert(((NULL != body->stage_in) && (NULL != body->stage_out)) ||
                       (data_in->original->span <= info->flow_span));
            }
        }
        if( (flow->flow_flags & PARSEC_FLOW_ACCESS_WRITE) && ptg_needs_pushout(flow, type, tp, this_task->locals) )
            gpu_task->pushout |= 1U << flow->flow_index;
    }
    gpu_task->nb_flows = tc->super.nb_flows;
    return dev->kernel_scheduler(dev, es, gpu_task);
}
#endif  /* GPU support */

static parsec_hook_return_t ptg_complete_hook(parsec_execution_stream_t *es, parsec_task_t *this_task)
{
    const parsec_ptg_task_class_t *tc = PTG_TC(this_task->task_class);
    parsec_taskpool_t *tp = this_task->taskpool;
    parsec_ptg_writebacks_t *writes = NULL;
    const int write_back = (PARSEC_TASK_STATUS_WRITEBACK_DONE != this_task->status);
    uint32_t all_deps = 0;

    /* A successor can overwrite an output in place: the writes back to memory
     * land before the dependencies are released, the task coming back here
     * once the last one did */
    for( int i = 0; (i < MAX_PARAM_COUNT) && (NULL != tc->super.out[i]); i++ ) {
        const parsec_flow_t *flow = tc->super.out[i];
        for( int d = 0; (d < MAX_DEP_OUT_COUNT) && (NULL != flow->dep_out[d]); d++ ) {
            const parsec_ptg_dep_t *dep = PTG_DEP(flow->dep_out[d]);
            parsec_data_copy_t *data_out = this_task->data[flow->flow_index].data_out;
            parsec_data_t *data_t_desc;

            all_deps |= 1U << dep->super.dep_index;
            if( !write_back || (PARSEC_PTG_DEP_DATA != dep->kind) ) continue;
            if( !ptg_dep_holds(&dep->super, tp, this_task->locals) ) continue;
            data_t_desc = ptg_dep_data_of(dep, tp, this_task->locals);
            if( (NULL != data_out) && (data_out->original != data_t_desc) ) {
                /* Writing back using remote_type */
                parsec_dep_data_description_t data;
                parsec_dep_spec_t spec;
                memset(&data, 0, sizeof(data));
                data.data = data_out;
                ptg_dep_spec(dep, this_task, &parsec_dep_context_none, &spec);
                parsec_dep_type_apply(&data.local, &spec.task, PARSEC_DEP_DEFAULT_COPY, data.data,
                                      &spec.data, PARSEC_DEP_DEFAULT_COPY, parsec_data_get_copy(data_t_desc, 0));
                data.data_future = NULL;
                assert(data.local.from.count > 0);
                parsec_ptg_writeback(es, this_task, parsec_data_get_copy(data_t_desc, 0), data_out,
                                     &data.local, &writes);
            }
        }
    }
    if( NULL != writes ) {
        parsec_ptg_writebacks_submitted(es, writes);
        return PARSEC_HOOK_RETURN_ASYNC;
    }
    ptg_release_deps(es, this_task,
                     PARSEC_ACTION_RELEASE_REMOTE_DEPS | PARSEC_ACTION_RELEASE_LOCAL_DEPS |
                     PARSEC_ACTION_RELEASE_LOCAL_REFS | PARSEC_ACTION_RESHAPE_ON_RELEASE | all_deps,
                     NULL);
    return PARSEC_HOOK_RETURN_DONE;
}

static parsec_hook_return_t ptg_release_task(parsec_execution_stream_t *es, parsec_task_t *this_task)
{
    const parsec_taskpool_t *tp = this_task->taskpool;
    parsec_hash_table_t *ht = (parsec_hash_table_t*)tp->dependencies_array[this_task->task_class->task_class_id];
    parsec_key_t key = ptg_make_key(PTG_TC(this_task->task_class), this_task->locals);
    parsec_hashable_dependency_t *hash_dep = (parsec_hashable_dependency_t*)parsec_hash_table_remove(ht, key);
    parsec_thread_mempool_free(hash_dep->mempool_owner, hash_dep);
    return parsec_release_task_to_mempool_update_nbtasks(es, this_task);
}

/*
 * Installation on a finalized task class
 */

int parsec_ptg_task_class_is_constructed(const parsec_task_class_t *tc)
{
    return ptg_data_affinity == tc->data_affinity;
}

void parsec_ptg_generic_install(parsec_ptg_task_class_t *tc)
{
    parsec_task_class_t *s = &tc->super;
    int c = 0;

    for( int li = 0; li < s->nb_locals; li++ ) {
        tc->param_of_local[li] = -1;
        for( int p = 0; p < s->nb_parameters; p++ )
            if( s->params[p] == s->locals[li] ) tc->param_of_local[li] = (int8_t)p;
    }
    for( int b = 0; b < tc->nb_bodies; b++ ) {
        tc->chores[c].type     = tc->bodies[b].type;
        tc->chores[c].flags    = PARSEC_CHORE_FLAG_NONE;
        tc->chores[c].dyld     = NULL;
        tc->chores[c].dyld_fn  = NULL;
        tc->chores[c].evaluate = NULL;
        if( PARSEC_DEV_CPU == tc->bodies[b].type ) {
            tc->chores[c].hook = ptg_cpu_hook;
        } else {
#if defined(PARSEC_HAVE_DEV_CUDA_SUPPORT) || defined(PARSEC_HAVE_DEV_HIP_SUPPORT) || defined(PARSEC_HAVE_DEV_LEVEL_ZERO_SUPPORT)
            tc->chores[c].hook = ptg_gpu_hook;
#else
            continue;  /* No device of that type in this build */
#endif
        }
        c++;
    }
    tc->chores[c].type = PARSEC_DEV_NONE;
    tc->chores[c].hook = NULL;
    s->incarnations = tc->chores;

    tc->key_fns.key_equal = parsec_hash_table_generic_64bits_key_equal;
    tc->key_fns.key_print = ptg_key_print;
    tc->key_fns.key_hash  = parsec_hash_table_generic_64bits_key_hash;

    s->data_affinity        = ptg_data_affinity;
    s->initial_data         = ptg_data_affinity;
    s->final_data           = ptg_data_affinity;
    s->key_functions        = &tc->key_fns;
    s->make_key             = ptg_make_keys[s->task_class_id];
    s->task_snprintf        = parsec_task_snprintf;
#if defined(PARSEC_PROF_TRACE)
    s->profile_info         = &parsec_task_profile_info;
#endif
    s->get_datatype         = ptg_datatype_lookup;
    s->prepare_input        = ptg_data_lookup;
    s->prepare_output       = NULL;
    s->find_deps            = parsec_hash_find_deps;
    s->update_deps          = parsec_update_deps_with_counter;
    s->iterate_successors   = ptg_iterate_successors;
    s->iterate_predecessors = ptg_iterate_predecessors;
    s->release_deps         = ptg_release_deps;
    s->complete_execution   = ptg_complete_hook;
    s->release_task         = ptg_release_task;
}

/*
 * Startup
 */

typedef struct {
    parsec_ptg_task_class_t *tc;
    parsec_context_t        *context;
    int                      my_rank;
    int32_t                  nb_local_tasks;
    int32_t                  vmin[MAX_LOCAL_COUNT], vmax[MAX_LOCAL_COUNT];
    parsec_task_t          **ready;          /**< one chain per virtual process, through list_next */
    int                      next_vp;
} ptg_startup_arg_t;

/* A local task is ready at startup if it waits for no other task, the way
 * parsec_check_IN_dependencies_with_counter() counts them */
static int ptg_waits_for_none(const parsec_ptg_task_class_t *tc, const parsec_taskpool_t *tp,
                              const parsec_assignment_t *locals)
{
    for( int i = 0; (i < MAX_PARAM_COUNT) && (NULL != tc->super.in[i]); i++ ) {
        const parsec_flow_t *flow = tc->super.in[i];
        for( int d = 0; (d < MAX_DEP_IN_COUNT) && (NULL != flow->dep_in[d]); d++ ) {
            const parsec_dep_t *dep = flow->dep_in[d];
            if( !ptg_dep_holds(dep, tp, locals) ) continue;
            if( ptg_is_ctl(flow) ) {
                if( (NULL == dep->ctl_gather_nb) || (0 != parsec_ptg_expr_eval(dep->ctl_gather_nb, tp, locals)) )
                    return 0;
                continue;
            }
            if( PARSEC_LOCAL_DATA_TASK_CLASS_ID != dep->task_class_id ) return 0;
            break;
        }
    }
    return 1;
}

static void ptg_startup_visit(ptg_startup_arg_t *arg, const parsec_taskpool_t *tp, parsec_assignment_t *locals)
{
    parsec_ptg_task_class_t *tc = arg->tc;
    parsec_context_t *context = arg->context;
    int32_t vpid;
    parsec_task_t *task;

    for( int p = 0; p < tc->super.nb_parameters; p++ ) {
        int32_t v = locals[tc->super.params[p]->context_index].value;
        if( v < arg->vmin[p] ) arg->vmin[p] = v;
        if( v > arg->vmax[p] ) arg->vmax[p] = v;
    }
    if( ptg_rank_of(tc, tp, locals, &vpid) != arg->my_rank ) return;
    arg->nb_local_tasks++;
    if( !ptg_waits_for_none(tc, tp, locals) ) return;

    if( (vpid < 0) || (vpid >= context->nb_vp) ) {
        vpid = arg->next_vp;  /* spread the initial joy */
        arg->next_vp = (arg->next_vp + 1) % context->nb_vp;
    }
    task = (parsec_task_t*)parsec_thread_mempool_allocate(context->virtual_processes[vpid]->execution_streams[0]->context_mempool);
    task->taskpool   = (parsec_taskpool_t*)tp;
    task->task_class = &tc->super;
    task->chore_mask = PARSEC_DEV_ALL;
    memcpy(task->locals, locals, tc->super.nb_locals * sizeof(parsec_assignment_t));
    task->priority = tp->priority;
    if( NULL != tc->super.priority )
        task->priority += parsec_ptg_expr_eval(tc->super.priority, tp, locals);
    task->repo_entry = NULL;
    memset(task->data, 0, tc->super.nb_flows * sizeof(parsec_data_pair_t));
    task->super.list_next = (parsec_list_item_t*)arg->ready[vpid];
    arg->ready[vpid] = task;
}

static void ptg_startup_walk(ptg_startup_arg_t *arg, const parsec_taskpool_t *tp, parsec_assignment_t *locals, int li)
{
    const parsec_ptg_task_class_t *tc = arg->tc;
    const parsec_symbol_t *symbol;

    if( li == tc->super.nb_locals ) {
        ptg_startup_visit(arg, tp, locals);
        return;
    }
    symbol = tc->super.locals[li];
    if( tc->param_of_local[li] < 0 ) {
        locals[li].value = parsec_ptg_expr_eval(symbol->min, tp, locals);
        ptg_startup_walk(arg, tp, locals, li + 1);
        return;
    }
    int32_t min  = parsec_ptg_expr_eval(symbol->min, tp, locals);
    int32_t max  = parsec_ptg_expr_eval(symbol->max, tp, locals);
    int32_t step = ptg_symbol_step(tc, symbol, tp, locals);
    for( int64_t v = min; (step > 0) ? (v <= max) : (v >= max); v += step ) {
        locals[li].value = (int32_t)v;
        ptg_startup_walk(arg, tp, locals, li + 1);
    }
}

void parsec_ptg_generic_startup(parsec_context_t *context, parsec_taskpool_t *_tp, parsec_task_t **startup_list)
{
    parsec_ptg_taskpool_t *tp = PTG_TP(_tp);
    parsec_execution_stream_t *es = parsec_my_execution_stream();
    parsec_task_t **ready = alloca(context->nb_vp * sizeof(parsec_task_t*));
    int32_t nb_tasks = 0;
    uint32_t supported_dev = 0;

    if( !tp->finalized ) {
        parsec_fatal("PTG construct: taskpool %s is added to a context without being finalized "
                     "(parsec_ptg_taskpool_finalize)", tp->super.taskpool_name);
    }
    if( NULL == es ) es = context->virtual_processes[0]->execution_streams[0];

    /* Register the taskpool with the devices, and keep those on which the
     * application registered the memory of every data collection */
    uint32_t devices_mask = 0;
    for( uint32_t i = 0; (i < parsec_nb_devices) && (i < 32); i++ ) {
        parsec_device_module_t *device;
        if( !(tp->super.devices_index_mask & (1u << i)) ) continue;
        if( NULL == (device = parsec_mca_device_get(i)) ) continue;
        if( (NULL != device->taskpool_register) &&
            (PARSEC_SUCCESS != device->taskpool_register(device, &tp->super)) ) {
            parsec_debug_verbose(10, parsec_debug_output, "Device %s refused to register taskpool %p",
                                 device->name, tp);
            continue;
        }
        devices_mask |= 1u << i;
    }
    tp->super.devices_index_mask = devices_mask;
    for( int d = 0; d < tp->nb_dcs; d++ )
        parsec_mca_device_taskpool_retain_dc(&tp->super, tp->dcs[d], &devices_mask);
    for( uint32_t i = 0; (i < parsec_nb_devices) && (i < 32); i++ ) {
        parsec_device_module_t *device;
        if( !(tp->super.devices_index_mask & (1u << i)) ) continue;
        if( NULL == (device = parsec_mca_device_get(i)) ) continue;
        if( devices_mask & (1u << i) ) supported_dev |= device->type;
        else if( NULL != device->taskpool_unregister ) (void)device->taskpool_unregister(device, &tp->super);
    }
    tp->super.devices_index_mask = devices_mask;
    (void)parsec_taskpool_drop_chores(&tp->super, NULL, ~supported_dev & PARSEC_DEV_ANY_TYPE);

    /* The parameter space of each task class: its box for the keys, its
     * local tasks, and those of them that wait for no other task */
    for( int vp = 0; vp < context->nb_vp; ready[vp++] = NULL );
    for( uint32_t c = 0; c < tp->super.nb_task_classes; c++ ) {
        parsec_ptg_task_class_t *tc = PTG_TC(tp->super.task_classes_array[c]);
        parsec_assignment_t locals[MAX_LOCAL_COUNT];
        ptg_startup_arg_t arg = { .tc = tc, .context = context, .my_rank = context->my_rank,
                                  .nb_local_tasks = 0, .ready = ready, .next_vp = 0 };
        parsec_hash_table_t *ht;

        for( int p = 0; p < MAX_LOCAL_COUNT; p++ ) { arg.vmin[p] = INT32_MAX; arg.vmax[p] = INT32_MIN; }
        memset(locals, 0, sizeof(locals));
        ptg_startup_walk(&arg, &tp->super, locals, 0);
        for( int p = 0; p < tc->super.nb_parameters; p++ ) {
            if( arg.vmin[p] > arg.vmax[p] ) { arg.vmin[p] = 0; arg.vmax[p] = 0; }  /* no task */
            tc->param_min[p]   = arg.vmin[p];
            tc->param_range[p] = arg.vmax[p] - arg.vmin[p] + 1;
        }
        nb_tasks += arg.nb_local_tasks;

        ht = PARSEC_OBJ_NEW(parsec_hash_table_t);
        parsec_hash_table_init(ht, offsetof(parsec_hashable_dependency_t, ht_item), 10, tc->key_fns, tc);
        tp->super.dependencies_array[c] = ht;
        tp->repositories[c] = data_repo_create_nothreadsafe(arg.nb_local_tasks, tc->key_fns, tc,
                                                            (0 == tc->super.nb_flows) ? 1 : tc->super.nb_flows);
    }

    tp->super.tdm.module->taskpool_addto_nb_tasks(&tp->super, nb_tasks);
    parsec_mfence();  /* the scheduler has to see the number of tasks */
    parsec_taskpool_enable(&tp->super, NULL, NULL, es, 1);
    tp->super.tdm.module->taskpool_ready(&tp->super);

    /* The keys are known now: register the ready tasks and hand them to the caller */
    for( int vpid = 0; vpid < context->nb_vp; vpid++ ) {
        parsec_task_t *task = ready[vpid], *next;
        for( ; NULL != task; task = next ) {
            next = (parsec_task_t*)task->super.list_next;
            PARSEC_LIST_ITEM_SINGLETON(task);
            parsec_dependencies_mark_task_as_startup(task, es);
            startup_list[vpid] = (parsec_task_t*)
                parsec_list_item_ring_push_sorted((parsec_list_item_t*)startup_list[vpid], &task->super,
                                                  parsec_execution_context_priority_comparator);
        }
    }
}
