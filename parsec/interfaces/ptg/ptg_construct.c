/*
 * Copyright (c) 2026      NVIDIA Corporation.  All rights reserved.
 */

#include "parsec/parsec_config.h"

#include <stdarg.h>
#include <stdlib.h>
#include <string.h>

#include "parsec/interfaces/ptg/ptg_construct_internal.h"
#include "parsec/interfaces/interface.h"
#include "parsec/mca/device/device.h"
#include "parsec/mca/termdet/termdet.h"
#include "parsec/scheduling.h"
#include "parsec/data_distribution.h"
#include "parsec/utils/debug.h"

#define PTG_TC(tc)  ((parsec_ptg_task_class_t*)(tc))
#define PTG_TP(tp)  ((parsec_ptg_taskpool_t*)(tp))
#define PTG_DEP(d)  ((parsec_ptg_dep_t*)(d))

static void *ptg_tp_alloc(parsec_ptg_taskpool_t *tp, size_t size)
{
    void *ptr;

    if( tp->nb_allocations == tp->size_allocations ) {
        int size_allocations = (0 == tp->size_allocations) ? 64 : 2 * tp->size_allocations;
        void **allocations = realloc(tp->allocations, size_allocations * sizeof(void*));
        if( NULL == allocations ) return NULL;
        tp->allocations = allocations;
        tp->size_allocations = size_allocations;
    }
    if( NULL == (ptr = calloc(1, size)) ) return NULL;
    tp->allocations[tp->nb_allocations++] = ptr;
    return ptr;
}

static void *ptg_alloc(parsec_ptg_task_class_t *tc, size_t size)
{
    return ptg_tp_alloc(PTG_TP(tc->tp), size);
}

static char *ptg_strdup(parsec_ptg_task_class_t *tc, const char *str)
{
    char *copy = ptg_alloc(tc, strlen(str) + 1);
    if( NULL != copy ) strcpy(copy, str);
    return copy;
}

static int ptg_can_change(const parsec_ptg_task_class_t *tc, const char *what)
{
    if( PTG_TP(tc->tp)->finalized ) {
        parsec_warning("PTG construct: %s on task class %s of taskpool %s, which is already finalized",
                       what, tc->super.name, tc->tp->taskpool_name);
        return 0;
    }
    return 1;
}

static int ptg_add_dc(parsec_ptg_taskpool_t *tp, parsec_data_collection_t *dc)
{
    for( int i = 0; i < tp->nb_dcs; i++ )
        if( tp->dcs[i] == dc ) return PARSEC_SUCCESS;
    if( tp->nb_dcs == tp->size_dcs ) {
        int size_dcs = (0 == tp->size_dcs) ? 4 : 2 * tp->size_dcs;
        parsec_data_collection_t **dcs = realloc(tp->dcs, size_dcs * sizeof(parsec_data_collection_t*));
        if( NULL == dcs ) return PARSEC_ERR_OUT_OF_RESOURCE;
        tp->dcs = dcs;
        tp->size_dcs = size_dcs;
    }
    tp->dcs[tp->nb_dcs++] = dc;
    return PARSEC_SUCCESS;
}

/*
 * Expressions
 */

/* Expressions may come from the PARSEC_EXPR_* initializers rather than the
 * constructors: check they are of a kind the engine evaluates */
static int ptg_expr_valid(const parsec_expr_t *expr, int allow_range)
{
    if( NULL == expr ) return 0;
    switch( expr->op ) {
    case PARSEC_EXPR_OP_CST:
        return 1;
    case PARSEC_EXPR_OP_INLINE:
        return (PARSEC_RETURN_TYPE_INT32 == expr->u_expr.v_func.type) &&
               (NULL != expr->u_expr.v_func.func.inline_func_int32);
    case PARSEC_EXPR_OP_RANGE_CST_INCREMENT:
        return allow_range && (0 != expr->u_expr.range.increment.cst) &&
               ptg_expr_valid(expr->u_expr.range.op1, 0) && ptg_expr_valid(expr->u_expr.range.op2, 0);
    case PARSEC_EXPR_OP_RANGE_EXPR_INCREMENT:
        return allow_range && ptg_expr_valid(expr->u_expr.range.increment.expr, 0) &&
               ptg_expr_valid(expr->u_expr.range.op1, 0) && ptg_expr_valid(expr->u_expr.range.op2, 0);
    default:
        return 0;
    }
}

static int ptg_check_expr(const parsec_expr_t *expr, int allow_range, const char *what)
{
    if( ptg_expr_valid(expr, allow_range) ) return 1;
    parsec_warning("PTG construct: invalid expression for %s: it has to be a constant, an int32 function%s",
                   what, allow_range ? ", or a range of those with a step other than 0" : "");
    return 0;
}

static int ptg_is_range(const parsec_expr_t *expr)
{
    return (PARSEC_EXPR_OP_RANGE_CST_INCREMENT == expr->op) || (PARSEC_EXPR_OP_RANGE_EXPR_INCREMENT == expr->op);
}

/* An iterator is valid if its bounds are, and its step is 1 (NULL), a
 * constant other than 0, or a function */
static int ptg_check_iter(const parsec_ptg_iter_t *iter, const char *what)
{
    if( NULL == iter ) {
        parsec_warning("PTG construct: no iterator for %s", what);
        return 0;
    }
    if( !ptg_check_expr(iter->min, 0, what) || !ptg_check_expr(iter->max, 0, what) ) return 0;
    if( NULL == iter->step ) return 1;
    if( !ptg_check_expr(iter->step, 0, what) ) return 0;
    if( (PARSEC_EXPR_OP_CST == iter->step->op) && (0 == iter->step->u_expr.cst) ) {
        parsec_warning("PTG construct: the step of %s is 0", what);
        return 0;
    }
    return 1;
}

const parsec_expr_t *parsec_expr_cst(parsec_taskpool_t *tp, int32_t value)
{
    parsec_expr_t *expr = ptg_tp_alloc(PTG_TP(tp), sizeof(parsec_expr_t));
    if( NULL == expr ) return NULL;
    expr->op = PARSEC_EXPR_OP_CST;
    expr->u_expr.cst = value;
    return expr;
}

const parsec_expr_t *parsec_expr_fn(parsec_taskpool_t *tp, parsec_ptg_expr_fn_t *fn)
{
    parsec_expr_t *expr = ptg_tp_alloc(PTG_TP(tp), sizeof(parsec_expr_t));
    if( NULL == expr ) return NULL;
    expr->op = PARSEC_EXPR_OP_INLINE;
    expr->u_expr.v_func.type = PARSEC_RETURN_TYPE_INT32;
    expr->u_expr.v_func.func.inline_func_int32 = (parsec_expr_op_int32_inline_func_t)fn;
    return expr;
}

const parsec_expr_t *parsec_expr_range(parsec_taskpool_t *tp, const parsec_expr_t *lo,
                                       const parsec_expr_t *hi, int32_t step)
{
    parsec_expr_t *expr;

    if( (NULL == lo) || (NULL == hi) || (0 == step) ) return NULL;
    if( NULL == (expr = ptg_tp_alloc(PTG_TP(tp), sizeof(parsec_expr_t))) ) return NULL;
    expr->op = PARSEC_EXPR_OP_RANGE_CST_INCREMENT;
    expr->u_expr.range.op1 = lo;
    expr->u_expr.range.op2 = hi;
    expr->u_expr.range.increment.cst = step;
    return expr;
}

const parsec_expr_t *parsec_expr_range_of(parsec_taskpool_t *tp, const parsec_ptg_iter_t *iter)
{
    parsec_expr_t *expr;

    if( !ptg_check_iter(iter, "a range") ) return NULL;
    if( (NULL == iter->step) || (PARSEC_EXPR_OP_CST == iter->step->op) )
        return parsec_expr_range(tp, iter->min, iter->max, (NULL == iter->step) ? 1 : iter->step->u_expr.cst);
    if( NULL == (expr = ptg_tp_alloc(PTG_TP(tp), sizeof(parsec_expr_t))) ) return NULL;
    expr->op = PARSEC_EXPR_OP_RANGE_EXPR_INCREMENT;
    expr->u_expr.range.op1 = iter->min;
    expr->u_expr.range.op2 = iter->max;
    expr->u_expr.range.increment.expr = iter->step;
    return expr;
}

/*
 * Task classes
 */

parsec_task_class_t *parsec_task_class_new(parsec_taskpool_t *tp, const char *name)
{
    parsec_ptg_task_class_t *tc;

    if( PTG_TP(tp)->finalized ) {
        parsec_warning("PTG construct: task class %s added to taskpool %s, which is already finalized",
                       name, tp->taskpool_name);
        return NULL;
    }
    if( tp->nb_task_classes >= PARSEC_PTG_MAX_TASK_CLASSES ) {
        parsec_warning("PTG construct: taskpool %s cannot have more than %d task classes",
                       tp->taskpool_name, PARSEC_PTG_MAX_TASK_CLASSES);
        return NULL;
    }
    if( NULL == (tc = calloc(1, sizeof(parsec_ptg_task_class_t))) ) return NULL;
    tc->tp = tp;
    tc->super.name = ptg_strdup(tc, name);
    tc->super.task_class_id = (uint8_t)tp->nb_task_classes;
    tc->super.task_class_type = PARSEC_TASK_CLASS_TYPE_PTG;
    tc->super.incarnations = tc->chores;
    tc->chores[0].type = PARSEC_DEV_NONE;
    tp->task_classes_array[tp->nb_task_classes++] = &tc->super;
    return &tc->super;
}

static int ptg_add_symbol(parsec_ptg_task_class_t *tc, const char *name, const parsec_expr_t *min,
                          const parsec_expr_t *max, const parsec_expr_t *step, int is_param)
{
    parsec_symbol_t *symbol;

    if( !ptg_can_change(tc, "a local is added") ) return PARSEC_ERR_BAD_PARAM;
    if( NULL == name ) {
        parsec_warning("PTG construct: a local of task class %s has no name", tc->super.name);
        return PARSEC_ERR_BAD_PARAM;
    }
    if( is_param ) {
        const parsec_ptg_iter_t iter = { min, max, step };
        if( !ptg_check_iter(&iter, name) ) return PARSEC_ERR_BAD_PARAM;
    } else if( !ptg_check_expr(min, 0, name) ) {
        return PARSEC_ERR_BAD_PARAM;
    }
    if( tc->super.nb_locals >= MAX_LOCAL_COUNT ) {
        parsec_warning("PTG construct: task class %s cannot have more than %d locals", tc->super.name, MAX_LOCAL_COUNT);
        return PARSEC_ERR_BAD_PARAM;
    }
    if( NULL == (symbol = ptg_alloc(tc, sizeof(parsec_symbol_t))) ) return PARSEC_ERR_OUT_OF_RESOURCE;
    symbol->name = ptg_strdup(tc, name);
    symbol->context_index = tc->super.nb_locals;
    symbol->min = min;
    symbol->max = max;
    if( NULL == step ) {
        symbol->cst_inc = 1;
    } else if( PARSEC_EXPR_OP_CST == step->op ) {
        symbol->cst_inc = step->u_expr.cst;
    } else {
        symbol->expr_inc = step;
    }
    tc->super.locals[tc->super.nb_locals++] = symbol;
    if( is_param )
        tc->super.params[tc->super.nb_parameters++] = symbol;
    return symbol->context_index;
}

/* Undo the symbols added since first, once one of them is not valid */
static int ptg_drop_symbols(parsec_task_class_t *tc, int first, int nb_parameters, int rc)
{
    if( rc < 0 ) {
        tc->nb_locals = first;
        tc->nb_parameters = nb_parameters;
        return rc;
    }
    return first;
}

static int ptg_add_param(parsec_task_class_t *tc, const char *name, const parsec_ptg_iter_t *iter)
{
    if( NULL == iter ) {
        parsec_warning("PTG construct: parameter %s of task class %s has no iterator",
                       (NULL == name) ? "(no name)" : name, tc->name);
        return PARSEC_ERR_BAD_PARAM;
    }
    return ptg_add_symbol(PTG_TC(tc), name, iter->min, iter->max, iter->step, 1);
}

int parsec_task_class_add_params(parsec_task_class_t *tc, const char *name, const parsec_ptg_iter_t *iter, ...)
{
    int first = tc->nb_locals, nb_parameters = tc->nb_parameters, rc;
    va_list ap;

    rc = ptg_add_param(tc, name, iter);
    va_start(ap, iter);
    while( (rc >= 0) && (NULL != (name = va_arg(ap, const char*))) )
        rc = ptg_add_param(tc, name, va_arg(ap, const parsec_ptg_iter_t*));
    va_end(ap);
    return ptg_drop_symbols(tc, first, nb_parameters, rc);
}

/* (name, value) pairs, up to a NULL name */
int parsec_task_class_add_locals(parsec_task_class_t *tc, ...)
{
    int first = tc->nb_locals, nb_parameters = tc->nb_parameters, rc = PARSEC_ERR_BAD_PARAM;
    const parsec_expr_t *value;
    const char *name;
    va_list ap;

    va_start(ap, tc);
    while( NULL != (name = va_arg(ap, const char*)) ) {
        value = va_arg(ap, const parsec_expr_t*);
        if( (rc = ptg_add_symbol(PTG_TC(tc), name, value, value, NULL, 0)) < 0 ) break;
    }
    va_end(ap);
    return ptg_drop_symbols(tc, first, nb_parameters, rc);
}

int parsec_task_class_set_priority(parsec_task_class_t *tc, const parsec_expr_t *priority)
{
    if( !ptg_can_change(PTG_TC(tc), "the priority is set") ) return PARSEC_ERR_BAD_PARAM;
    if( (NULL != priority) && !ptg_check_expr(priority, 0, "a priority") ) return PARSEC_ERR_BAD_PARAM;
    tc->priority = priority;
    return PARSEC_SUCCESS;
}

int parsec_task_class_set_affinity(parsec_task_class_t *_tc, parsec_data_collection_t *dc,
                                   int nb_indices, const parsec_expr_t * const *indices)
{
    parsec_ptg_task_class_t *tc = PTG_TC(_tc);
    int rc;

    if( !ptg_can_change(tc, "the affinity is set") ) return PARSEC_ERR_BAD_PARAM;
    if( (NULL == dc) || (nb_indices < 1) || (nb_indices > PARSEC_PTG_MAX_DC_INDICES) ) return PARSEC_ERR_BAD_PARAM;
    for( int i = 0; i < nb_indices; i++ )
        if( !ptg_check_expr(indices[i], 0, "an affinity index") ) return PARSEC_ERR_BAD_PARAM;
    if( PARSEC_SUCCESS != (rc = ptg_add_dc(PTG_TP(tc->tp), dc)) ) return rc;
    tc->affinity_dc = dc;
    tc->affinity_nb = (uint8_t)nb_indices;
    for( int i = 0; i < nb_indices; i++ )
        tc->affinity_idx[i] = indices[i];
    return PARSEC_SUCCESS;
}

static parsec_ptg_body_t *ptg_body_of(parsec_ptg_task_class_t *tc, uint8_t device_type)
{
    for( int i = 0; i < tc->nb_bodies; i++ )
        if( tc->bodies[i].type == device_type ) return &tc->bodies[i];
    return NULL;
}

int parsec_task_class_add_incarnation(parsec_task_class_t *_tc, uint8_t device_type, void *body)
{
    parsec_ptg_task_class_t *tc = PTG_TC(_tc);

    if( !ptg_can_change(tc, "an incarnation is added") ) return PARSEC_ERR_BAD_PARAM;
    if( NULL == body ) return PARSEC_ERR_BAD_PARAM;
    /* One device type, the CPU or a GPU: the engine knows how to prepare the data of those */
    if( ((PARSEC_DEV_CPU != device_type) && !PARSEC_DEV_IS_GPU(device_type)) ||
        (0 != (device_type & (device_type - 1))) ) {
        parsec_warning("PTG construct: task class %s: device type 0x%x is not the CPU nor one GPU type",
                       tc->super.name, device_type);
        return PARSEC_ERR_BAD_PARAM;
    }
    if( tc->nb_bodies >= PARSEC_PTG_MAX_INCARNATIONS ) {
        parsec_warning("PTG construct: task class %s cannot have more than %d incarnations",
                       tc->super.name, PARSEC_PTG_MAX_INCARNATIONS);
        return PARSEC_ERR_BAD_PARAM;
    }
    if( NULL != ptg_body_of(tc, device_type) ) {
        parsec_warning("PTG construct: task class %s already has an incarnation for device type 0x%x",
                       tc->super.name, device_type);
        return PARSEC_ERR_BAD_PARAM;
    }
    tc->bodies[tc->nb_bodies] = (parsec_ptg_body_t){ .type = device_type, .fn = body };
    tc->nb_bodies++;
    return PARSEC_SUCCESS;
}

int parsec_task_class_set_time_estimate(parsec_task_class_t *_tc, parsec_ptg_time_estimate_fn_t *time_estimate)
{
    parsec_ptg_task_class_t *tc = PTG_TC(_tc);

    if( !ptg_can_change(tc, "the time estimate is set") ) return PARSEC_ERR_BAD_PARAM;
    tc->super.time_estimate = time_estimate;
    return PARSEC_SUCCESS;
}

int parsec_task_class_set_stage(parsec_task_class_t *_tc, uint8_t device_type,
                                parsec_ptg_stage_fn_t *stage_in, parsec_ptg_stage_fn_t *stage_out)
{
    parsec_ptg_task_class_t *tc = PTG_TC(_tc);
    parsec_ptg_body_t *body;

    if( !ptg_can_change(tc, "the stage functions are set") ) return PARSEC_ERR_BAD_PARAM;
    if( !PARSEC_DEV_IS_GPU(device_type) || (NULL == (body = ptg_body_of(tc, device_type))) ) {
        parsec_warning("PTG construct: task class %s has no GPU incarnation for device type 0x%x",
                       tc->super.name, device_type);
        return PARSEC_ERR_BAD_PARAM;
    }
    body->stage_in  = stage_in;
    body->stage_out = stage_out;
    return PARSEC_SUCCESS;
}

/*
 * Flows and dependencies
 */

parsec_flow_t *parsec_flow_new(parsec_task_class_t *_tc, const char *name, uint8_t access)
{
    parsec_ptg_task_class_t *tc = PTG_TC(_tc);
    parsec_flow_t *flow;

    if( !ptg_can_change(tc, "a flow is added") ) return NULL;
    if( access & ~PARSEC_FLOW_ACCESS_MASK ) return NULL;
    if( tc->super.nb_flows >= MAX_PARAM_COUNT ) {
        parsec_warning("PTG construct: task class %s cannot have more than %d flows", tc->super.name, MAX_PARAM_COUNT);
        return NULL;
    }
    for( int i = 0; i < tc->super.nb_flows; i++ ) {
        if( 0 == strcmp(tc->flows[i]->name, name) ) {
            parsec_warning("PTG construct: task class %s already has a flow %s", tc->super.name, name);
            return NULL;
        }
    }
    if( NULL == (flow = ptg_alloc(tc, sizeof(parsec_ptg_flow_t))) ) return NULL;
    PTG_FLOW(flow)->tc = tc;
    flow->name = ptg_strdup(tc, name);
    flow->flow_flags = access;
    flow->flow_index = tc->super.nb_flows;
    tc->flows[tc->super.nb_flows++] = flow;
    return flow;
}

parsec_dep_t *parsec_dep_new(parsec_task_class_t *_tc)
{
    parsec_ptg_task_class_t *tc = PTG_TC(_tc);
    parsec_ptg_dep_t *dep;

    if( !ptg_can_change(tc, "a dependency is created") ) return NULL;
    if( NULL == (dep = ptg_alloc(tc, sizeof(parsec_ptg_dep_t))) ) return NULL;
    return &dep->super;
}

int parsec_dep_set_cond(parsec_dep_t *dep, const parsec_expr_t *cond)
{
    if( (NULL != cond) && (!ptg_expr_valid(cond, 0) || (PARSEC_EXPR_OP_INLINE != cond->op)) ) {
        /* The runtime evaluates the conditions of the inputs itself, and only knows of functions */
        parsec_warning("PTG construct: the condition of a dependency has to be a function (parsec_expr_fn)");
        return PARSEC_ERR_BAD_PARAM;
    }
    dep->cond = cond;
    return PARSEC_SUCCESS;
}

static int ptg_set_call_params(parsec_dep_t *dep, int nb, const parsec_expr_t * const *params, int allow_range)
{
    if( (nb < 0) || (nb > MAX_CALL_PARAM_COUNT) ) return PARSEC_ERR_BAD_PARAM;
    for( int i = 0; i < nb; i++ )
        if( !ptg_check_expr(params[i], allow_range, allow_range ? "a task parameter" : "a data index") )
            return PARSEC_ERR_BAD_PARAM;
    for( int i = 0; i < nb; i++ )
        dep->call_params[i] = params[i];
    dep->nb_call_params = (uint8_t)nb;
    return PARSEC_SUCCESS;
}

int parsec_dep_set_task(parsec_dep_t *_dep, parsec_task_class_t *peer, const char *peer_flow,
                        int nb_params, const parsec_expr_t * const *params)
{
    parsec_ptg_dep_t *dep = PTG_DEP(_dep);
    int rc;

    if( (NULL == peer) || (NULL == peer_flow) ) return PARSEC_ERR_BAD_PARAM;
    if( PARSEC_SUCCESS != (rc = ptg_set_call_params(_dep, nb_params, params, 1)) ) return rc;
    dep->kind = PARSEC_PTG_DEP_TASK;
    dep->peer = PTG_TC(peer);
    dep->peer_flow_name = ptg_strdup(PTG_TC(peer), peer_flow);
    return PARSEC_SUCCESS;
}

int parsec_dep_set_data(parsec_dep_t *_dep, parsec_data_collection_t *dc,
                        int nb_indices, const parsec_expr_t * const *indices)
{
    parsec_ptg_dep_t *dep = PTG_DEP(_dep);
    int rc;

    if( (NULL == dc) || (nb_indices < 1) || (nb_indices > PARSEC_PTG_MAX_DC_INDICES) ) return PARSEC_ERR_BAD_PARAM;
    if( PARSEC_SUCCESS != (rc = ptg_set_call_params(_dep, nb_indices, indices, 0)) ) return rc;
    dep->kind = PARSEC_PTG_DEP_DATA;
    dep->dc = dc;
    return PARSEC_SUCCESS;
}

int parsec_dep_set_new(parsec_dep_t *dep)
{
    PTG_DEP(dep)->kind = PARSEC_PTG_DEP_NEW;
    dep->nb_call_params = 0;
    return PARSEC_SUCCESS;
}

int parsec_dep_set_shape(parsec_dep_t *dep, parsec_ptg_shape_fn_t *shape)
{
    PTG_DEP(dep)->shape = shape;
    return PARSEC_SUCCESS;
}

int parsec_dep_set_ctl_gather(parsec_dep_t *dep, const parsec_expr_t *nb)
{
    if( (NULL != nb) && (!ptg_expr_valid(nb, 0) || (PARSEC_EXPR_OP_INLINE != nb->op)) ) {
        parsec_warning("PTG construct: the number of controls of a gather has to be a function (parsec_expr_fn)");
        return PARSEC_ERR_BAD_PARAM;
    }
    dep->ctl_gather_nb = nb;
    return PARSEC_SUCCESS;
}

int parsec_flow_add_dep(parsec_flow_t *flow, parsec_dep_t *_dep, uint8_t direction)
{
    parsec_ptg_dep_t *dep = PTG_DEP(_dep);
    parsec_dep_t const **deps;
    int max, i;

    if( (PARSEC_SYM_IN != direction) && (PARSEC_SYM_OUT != direction) ) return PARSEC_ERR_BAD_PARAM;
    if( 0 != dep->direction ) {
        parsec_warning("PTG construct: a dependency can only be added to one flow, once");
        return PARSEC_ERR_BAD_PARAM;
    }
    deps = (PARSEC_SYM_IN == direction) ? (parsec_dep_t const **)flow->dep_in : (parsec_dep_t const **)flow->dep_out;
    max  = (PARSEC_SYM_IN == direction) ? MAX_DEP_IN_COUNT : MAX_DEP_OUT_COUNT;
    for( i = 0; (i < max) && (NULL != deps[i]); i++ );
    if( i == max ) {
        parsec_warning("PTG construct: flow %s cannot have more than %d %s dependencies",
                       flow->name, max, (PARSEC_SYM_IN == direction) ? "input" : "output");
        return PARSEC_ERR_BAD_PARAM;
    }
    deps[i] = &dep->super;
    dep->direction = direction;
    dep->super.belongs_to = flow;
    return PARSEC_SUCCESS;
}

static int ptg_can_set_device(parsec_flow_t *flow, const char *what)
{
    if( !ptg_can_change(PTG_FLOW(flow)->tc, what) ) return 0;
    if( PARSEC_FLOW_ACCESS_NONE == (flow->flow_flags & PARSEC_FLOW_ACCESS_MASK) ) {
        parsec_warning("PTG construct: flow %s of task class %s is a control flow: it has no %s",
                       flow->name, PTG_FLOW(flow)->tc->super.name, what);
        return 0;
    }
    return 1;
}

int parsec_flow_set_device_span(parsec_flow_t *flow, const parsec_expr_t *span)
{
    if( !ptg_can_set_device(flow, "device span") ) return PARSEC_ERR_BAD_PARAM;
    if( !ptg_check_expr(span, 0, "a device span") ) return PARSEC_ERR_BAD_PARAM;
    PTG_FLOW(flow)->device_span = span;
    return PARSEC_SUCCESS;
}

int parsec_flow_set_device_dc(parsec_flow_t *flow, struct parsec_data_collection_s *dc)
{
    if( !ptg_can_set_device(flow, "device data collection") ) return PARSEC_ERR_BAD_PARAM;
    if( NULL == dc ) return PARSEC_ERR_BAD_PARAM;
    PTG_FLOW(flow)->device_dc = dc;
    return PARSEC_SUCCESS;
}

/*
 * Finalization
 */

static parsec_flow_t *ptg_find_flow(parsec_ptg_task_class_t *tc, const char *name)
{
    for( int i = 0; i < tc->super.nb_flows; i++ )
        if( 0 == strcmp(tc->flows[i]->name, name) ) return tc->flows[i];
    return NULL;
}

static int ptg_finalize_dep(parsec_ptg_task_class_t *tc, parsec_flow_t *flow, parsec_ptg_dep_t *dep)
{
    const char *dir = (PARSEC_SYM_IN == dep->direction) ? "input" : "output";
    int is_ctl = (PARSEC_FLOW_ACCESS_NONE == (flow->flow_flags & PARSEC_FLOW_ACCESS_MASK));

    switch( dep->kind ) {
    case PARSEC_PTG_DEP_TASK: {
        parsec_flow_t *peer_flow = ptg_find_flow(dep->peer, dep->peer_flow_name);
        if( dep->peer->tp != tc->tp ) {
            parsec_warning("PTG construct: %s %s of flow %s.%s reaches task class %s of another taskpool",
                           dir, dep->peer_flow_name, tc->super.name, flow->name, dep->peer->super.name);
            return PARSEC_ERR_BAD_PARAM;
        }
        if( NULL == peer_flow ) {
            parsec_warning("PTG construct: %s of flow %s.%s reaches flow %s, which task class %s does not have",
                           dir, tc->super.name, flow->name, dep->peer_flow_name, dep->peer->super.name);
            return PARSEC_ERR_BAD_PARAM;
        }
        if( is_ctl != (PARSEC_FLOW_ACCESS_NONE == (peer_flow->flow_flags & PARSEC_FLOW_ACCESS_MASK)) ) {
            parsec_warning("PTG construct: %s of flow %s.%s links a control and a data flow (%s.%s)",
                           dir, tc->super.name, flow->name, dep->peer->super.name, peer_flow->name);
            return PARSEC_ERR_BAD_PARAM;
        }
        if( dep->super.nb_call_params != dep->peer->super.nb_parameters ) {
            parsec_warning("PTG construct: %s of flow %s.%s gives %d parameters to %s, which has %d",
                           dir, tc->super.name, flow->name, dep->super.nb_call_params,
                           dep->peer->super.name, dep->peer->super.nb_parameters);
            return PARSEC_ERR_BAD_PARAM;
        }
        for( int i = 0; i < dep->super.nb_call_params; i++ ) {
            if( ptg_is_range(dep->super.call_params[i]) ) {
                if( (PARSEC_SYM_IN == dep->direction) && !is_ctl ) {
                    parsec_warning("PTG construct: the input of data flow %s.%s comes from a range of tasks",
                                   tc->super.name, flow->name);
                    return PARSEC_ERR_BAD_PARAM;
                }
            }
        }
        dep->super.task_class_id = dep->peer->super.task_class_id;
        dep->super.flow = peer_flow;
        break;
    }
    case PARSEC_PTG_DEP_DATA:
    case PARSEC_PTG_DEP_NEW:
        if( is_ctl ) {
            parsec_warning("PTG construct: control flow %s.%s has a dependency to a data", tc->super.name, flow->name);
            return PARSEC_ERR_BAD_PARAM;
        }
        if( (PARSEC_PTG_DEP_NEW == dep->kind) && (PARSEC_SYM_OUT == dep->direction) ) {
            parsec_warning("PTG construct: flow %s.%s has a NEW output", tc->super.name, flow->name);
            return PARSEC_ERR_BAD_PARAM;
        }
        if( PARSEC_PTG_DEP_DATA == dep->kind ) {
            int rc = ptg_add_dc(PTG_TP(tc->tp), dep->dc);
            if( PARSEC_SUCCESS != rc ) return rc;
        }
        dep->super.task_class_id = PARSEC_LOCAL_DATA_TASK_CLASS_ID;
        dep->super.flow = NULL;
        break;
    default:
        parsec_warning("PTG construct: %s of flow %s.%s is set as neither a task, a data nor a NEW",
                       dir, tc->super.name, flow->name);
        return PARSEC_ERR_BAD_PARAM;
    }
    if( (NULL != dep->super.ctl_gather_nb) && !(is_ctl && (PARSEC_SYM_IN == dep->direction)) ) {
        parsec_warning("PTG construct: dependency of flow %s.%s gathers controls, but is not a control input",
                       tc->super.name, flow->name);
        return PARSEC_ERR_BAD_PARAM;
    }
    return PARSEC_SUCCESS;
}

static int ptg_finalize_task_class(parsec_ptg_task_class_t *tc)
{
    int nb_in = 0, nb_out = 0, nin_deps = 0, nout_deps = 0, idx = 0, has_ctl_gather = 0;
    parsec_flow_t *ordered[MAX_PARAM_COUNT];

    if( NULL == tc->affinity_dc ) {
        parsec_warning("PTG construct: task class %s has no affinity", tc->super.name);
        return PARSEC_ERR_BAD_PARAM;
    }
    if( 0 == tc->nb_bodies ) {
        parsec_warning("PTG construct: task class %s has no incarnation", tc->super.name);
        return PARSEC_ERR_BAD_PARAM;
    }
#if !defined(PARSEC_HAVE_DEV_CUDA_SUPPORT) && !defined(PARSEC_HAVE_DEV_HIP_SUPPORT) && !defined(PARSEC_HAVE_DEV_LEVEL_ZERO_SUPPORT)
    if( NULL == ptg_body_of(tc, PARSEC_DEV_CPU) ) {
        parsec_warning("PTG construct: task class %s only has GPU incarnations, and PaRSEC is built without GPU support",
                       tc->super.name);
        return PARSEC_ERR_BAD_PARAM;
    }
#endif

    /* The runtime reads in[i] as the flow of index i: the flows with an input come first */
    for( int pass = 0; pass < 2; pass++ ) {
        for( int f = 0; f < tc->super.nb_flows; f++ ) {
            parsec_flow_t *flow = tc->flows[f];
            if( (NULL != flow->dep_in[0]) == (0 == pass) ) ordered[idx++] = flow;
        }
    }
    for( int f = 0; f < tc->super.nb_flows; f++ ) {
        tc->flows[f] = ordered[f];
        tc->flows[f]->flow_index = (uint8_t)f;
    }

    for( int f = 0; f < tc->super.nb_flows; f++ ) {
        parsec_flow_t *flow = tc->flows[f];
        uint8_t access = flow->flow_flags & PARSEC_FLOW_ACCESS_MASK;
        int rc;

        flow->sym_type = 0;
        flow->flow_datatype_mask = 0;
        for( int d = 0; (d < MAX_DEP_IN_COUNT) && (NULL != flow->dep_in[d]); d++ ) {
            parsec_ptg_dep_t *dep = (parsec_ptg_dep_t*)flow->dep_in[d];
            if( PARSEC_SUCCESS != (rc = ptg_finalize_dep(tc, flow, dep)) ) return rc;
            dep->super.dep_index = (uint8_t)nin_deps;
            dep->super.dep_datatype_index = (uint8_t)nin_deps;
            nin_deps++;
            if( PARSEC_LOCAL_DATA_TASK_CLASS_ID == dep->super.task_class_id )
                flow->flow_flags |= PARSEC_FLOW_HAS_IN_DEPS;
            if( NULL != dep->super.ctl_gather_nb ) has_ctl_gather = 1;
            flow->sym_type |= PARSEC_SYM_IN;
        }
        for( int d = 0; (d < MAX_DEP_OUT_COUNT) && (NULL != flow->dep_out[d]); d++ ) {
            parsec_ptg_dep_t *dep = (parsec_ptg_dep_t*)flow->dep_out[d];
            if( PARSEC_SUCCESS != (rc = ptg_finalize_dep(tc, flow, dep)) ) return rc;
            dep->super.dep_index = (uint8_t)nout_deps;
            dep->super.dep_datatype_index = (uint8_t)nout_deps;
            flow->flow_datatype_mask |= (1U << nout_deps);
            nout_deps++;
            flow->sym_type |= PARSEC_SYM_OUT;
        }
        if( (PARSEC_FLOW_ACCESS_NONE != access) && (NULL == flow->dep_in[0]) ) {
            parsec_warning("PTG construct: data flow %s.%s has no input (a NEW one for a write only flow)",
                           tc->super.name, flow->name);
            return PARSEC_ERR_BAD_PARAM;
        }
        if( NULL != flow->dep_in[0] ) tc->super.in[nb_in++] = flow;
        if( NULL != flow->dep_out[0] ) tc->super.out[nb_out++] = flow;
    }
    /* The low bits of an action mask are the output deps, the remote output
     * array has MAX_PARAM_COUNT entries indexed by dep_datatype_index */
    if( (nout_deps > MAX_PARAM_COUNT) || (nin_deps > 24) ) {
        parsec_warning("PTG construct: task class %s has too many dependencies (%d inputs, %d outputs)",
                       tc->super.name, nin_deps, nout_deps);
        return PARSEC_ERR_BAD_PARAM;
    }
    tc->super.flags = PARSEC_HAS_IN_IN_DEPENDENCIES | (has_ctl_gather ? PARSEC_HAS_CTL_GATHER : 0);
    tc->super.dependencies_goal = 0;
    parsec_ptg_generic_install(tc);
    return PARSEC_SUCCESS;
}

int parsec_ptg_taskpool_finalize(parsec_taskpool_t *_tp)
{
    parsec_ptg_taskpool_t *tp = PTG_TP(_tp);
    int rc;

    if( tp->finalized ) return PARSEC_SUCCESS;
    if( 0 == tp->super.nb_task_classes ) {
        parsec_warning("PTG construct: taskpool %s has no task class", tp->super.taskpool_name);
        return PARSEC_ERR_BAD_PARAM;
    }
    for( uint32_t i = 0; i < tp->super.nb_task_classes; i++ ) {
        rc = ptg_finalize_task_class(PTG_TC(tp->super.task_classes_array[i]));
        if( PARSEC_SUCCESS != rc ) return rc;
    }
    tp->finalized = 1;
    return PARSEC_SUCCESS;
}

/*
 * Taskpool
 */

void *parsec_ptg_taskpool_user_data(const parsec_taskpool_t *tp)
{
    return PTG_TP(tp)->user_data;
}

int parsec_ptg_taskpool_set_default_adt(parsec_taskpool_t *tp, struct parsec_arena_datatype_s *adt)
{
    PTG_TP(tp)->default_adt = adt;
    return PARSEC_SUCCESS;
}

static void parsec_ptg_taskpool_construct(parsec_ptg_taskpool_t *tp)
{
    tp->user_data = NULL;
    tp->default_adt = NULL;
    tp->finalized = 0;
    tp->allocations = NULL;
    tp->nb_allocations = tp->size_allocations = 0;
    tp->dcs = NULL;
    tp->nb_dcs = tp->size_dcs = 0;
    memset(tp->repositories, 0, sizeof(tp->repositories));

    tp->super.taskpool_type = PARSEC_TASKPOOL_TYPE_PTG;
    tp->super.devices_index_mask = PARSEC_TASKPOOL_DEVICES_ALL;
    tp->super.nb_task_classes = 0;
    tp->super.task_classes_array = calloc(PARSEC_PTG_MAX_TASK_CLASSES, sizeof(parsec_task_class_t*));
    tp->super.dependencies_array = calloc(PARSEC_PTG_MAX_TASK_CLASSES, sizeof(void*));
    tp->super.repo_array = tp->repositories;
    tp->super.update_nb_runtime_task = parsec_add_fetch_runtime_task;
    tp->super.startup_hook = parsec_ptg_generic_startup;
#if defined(PARSEC_PROF_TRACE)
    for( int i = 0; i < 2 * PARSEC_PTG_MAX_TASK_CLASSES; i++ ) tp->profiling_array[i] = -1;
    tp->super.profiling_array = tp->profiling_array;
#endif
    parsec_termdet_open_module(&tp->super, "local");
    tp->super.tdm.module->monitor_taskpool(&tp->super, parsec_taskpool_termination_detected);
}

static void parsec_ptg_taskpool_destruct(parsec_ptg_taskpool_t *tp)
{
    parsec_taskpool_unregister(&tp->super);
    if( NULL != tp->super.tdm.module ) tp->super.tdm.module->unmonitor_taskpool(&tp->super);

    for( uint32_t i = 0; i < tp->super.nb_task_classes; i++ ) {
        if( NULL != tp->repositories[i] ) data_repo_destroy_nothreadsafe(tp->repositories[i]);
        if( NULL != tp->super.dependencies_array[i] ) {
            parsec_hash_table_fini((parsec_hash_table_t*)tp->super.dependencies_array[i]);
            PARSEC_OBJ_RELEASE(tp->super.dependencies_array[i]);
        }
    }

    /* Without a context the startup hook never ran, and nothing was registered */
    if( NULL == tp->super.context ) tp->super.devices_index_mask = 0;
    for( uint32_t d = 0; (d < parsec_nb_devices) && (d < 32); d++ ) {
        parsec_device_module_t *device;
        if( !(tp->super.devices_index_mask & (1u << d)) ) continue;
        if( NULL == (device = parsec_mca_device_get(d)) ) continue;
        if( NULL != device->taskpool_unregister ) (void)device->taskpool_unregister(device, &tp->super);
    }
    tp->super.devices_index_mask = 0;
    parsec_mca_device_taskpool_release_memory(&tp->super);

    for( uint32_t i = 0; i < tp->super.nb_task_classes; i++ )
        free((void*)tp->super.task_classes_array[i]);
    for( int a = 0; a < tp->nb_allocations; a++ ) free(tp->allocations[a]);
    free(tp->allocations);
    free(tp->super.task_classes_array); tp->super.task_classes_array = NULL;
    free(tp->super.dependencies_array); tp->super.dependencies_array = NULL;
    tp->super.nb_task_classes = 0;
    free(tp->dcs);
    free(tp->super.taskpool_name); tp->super.taskpool_name = NULL;
}

PARSEC_OBJ_CLASS_INSTANCE(parsec_ptg_taskpool_t, parsec_taskpool_t,
                          parsec_ptg_taskpool_construct, parsec_ptg_taskpool_destruct);

parsec_taskpool_t *parsec_ptg_taskpool_new(const char *name, void *user_data)
{
    parsec_ptg_taskpool_t *tp = PARSEC_OBJ_NEW(parsec_ptg_taskpool_t);

    tp->super.taskpool_name = strdup(name);
    tp->user_data = user_data;
    (void)parsec_taskpool_reserve_id(&tp->super);
    return &tp->super;
}
