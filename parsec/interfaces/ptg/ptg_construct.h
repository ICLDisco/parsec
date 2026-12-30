/*
 * Copyright (c) 2026      NVIDIA Corporation.  All rights reserved.
 */
#ifndef PARSEC_PTG_CONSTRUCT_H_HAS_BEEN_INCLUDED
#define PARSEC_PTG_CONSTRUCT_H_HAS_BEEN_INCLUDED

/**
 * @defgroup parsec_ptg_construct Programmatic PTG construction
 * @ingroup parsec_public
 *
 * Build at runtime the structures jdf2c emits for a JDF: task classes,
 * flows, dependencies, symbols and expressions are the regular
 * parsec_task_class_t, parsec_flow_t, parsec_dep_t, parsec_symbol_t and
 * parsec_expr_t, and the per task class functions (successors, data lookup,
 * release, keys, startup...) are generic ones driven by these descriptions.
 *
 * Expressions are C functions of the taskpool and of the locals of the task
 * they are evaluated for, as the inline expressions of a JDF are. The
 * user data given to the taskpool holds what a JDF has as globals.
 *
 * Everything created for a description (task classes, expressions, flows,
 * dependencies) belongs to its taskpool: releasing the taskpool frees them
 * all. An expression can be used by any task class of its taskpool.
 *
 * Typical use:
 *   tp = parsec_ptg_taskpool_new("gemm", &globals);
 *   tc = parsec_task_class_new(tp, "GEMM");
 *   zero = parsec_expr_cst(tp, 0);
 *   m  = parsec_task_class_add_params(tc, "m", PARSEC_PTG_ITER(zero, parsec_expr_fn(tp, mt_minus_1)),
 *                                         "n", PARSEC_PTG_ITER(zero, parsec_expr_fn(tp, nt_minus_1)), NULL);
 *   C  = parsec_flow_new(tc, "C", PARSEC_FLOW_ACCESS_RW);
 *   dep = parsec_dep_new(tc);
 *   parsec_dep_set_cond(dep, parsec_expr_fn(tp, k_is_zero));
 *   parsec_dep_set_data(dep, dcC, 2, (const parsec_expr_t*[]){ em, en });
 *   parsec_flow_add_dep(C, dep, PARSEC_SYM_IN);
 *   ...
 *   parsec_task_class_add_incarnation(tc, PARSEC_DEV_CPU, gemm_body);
 *   parsec_ptg_taskpool_finalize(tp);
 *   parsec_context_add_taskpool(context, tp);
 */

#include <stdio.h>

#include "parsec/runtime.h"
#include "parsec/parsec_description_structures.h"
#include "parsec/remote_dep.h"

BEGIN_C_DECLS

struct parsec_arena_datatype_s;
struct parsec_data_collection_s;
struct parsec_device_module_s;
struct parsec_device_gpu_module_s;
struct parsec_gpu_task_s;
struct parsec_gpu_exec_stream_s;

/** An integer expression: a function of the taskpool and of the locals of a task */
typedef int32_t (parsec_ptg_expr_fn_t)(const parsec_taskpool_t *tp, const parsec_assignment_t *locals);

/**
 * The shape of a dependency, the [shape = ...] of a JDF: fills the sides of
 * spec it sets (parsec_dep_type_set_arena, _datatype, _count, _displ,
 * _adt), what it leaves is defaulted as for a JDF dependency.
 */
typedef void (parsec_ptg_shape_fn_t)(const parsec_taskpool_t *tp, const parsec_assignment_t *locals,
                                     const parsec_task_t *task, const parsec_dep_context_t *dep_ctx,
                                     parsec_dep_spec_t *spec);

/**
 * Taskpool
 */

/**
 * A new taskpool with no task class.
 *
 * @param[in] name      the name of the taskpool, copied
 * @param[in] user_data what the expressions and bodies get back with
 *                      parsec_ptg_taskpool_user_data(); not owned
 */
PARSEC_DECLSPEC parsec_taskpool_t *parsec_ptg_taskpool_new(const char *name, void *user_data);

PARSEC_DECLSPEC void *parsec_ptg_taskpool_user_data(const parsec_taskpool_t *tp);

/**
 * The arena and datatype of the data exchanged between tasks when the shape
 * of a dependency does not say otherwise, the DEFAULT arena of a JDF. Not
 * owned: it has to outlive the taskpool.
 */
PARSEC_DECLSPEC int parsec_ptg_taskpool_set_default_adt(parsec_taskpool_t *tp,
                                                        struct parsec_arena_datatype_s *adt);

/**
 * Resolve the dependencies (the flow each one reaches on its peer task
 * class), number them and complete the task classes. No task class, flow or
 * dependency can be added afterwards. Has to be called before the taskpool
 * is added to a context.
 *
 * @return PARSEC_SUCCESS, or PARSEC_ERR_BAD_PARAM if the description is not
 *         complete or not consistent (an error message says why).
 */
PARSEC_DECLSPEC int parsec_ptg_taskpool_finalize(parsec_taskpool_t *tp);

/**
 * Expressions, owned by tp and usable by all its task classes
 */
PARSEC_DECLSPEC const parsec_expr_t *parsec_expr_cst(parsec_taskpool_t *tp, int32_t value);
PARSEC_DECLSPEC const parsec_expr_t *parsec_expr_fn(parsec_taskpool_t *tp, parsec_ptg_expr_fn_t *fn);
/**
 * The values of a task parameter, or of a range of peers, the
 * min .. max .. step of a JDF: min, min + step, ... as long as they do not
 * pass max, going down when the step is negative. A NULL step is 1, and a
 * step of 0 is an error. The expressions are evaluated on the locals of the
 * task, those declared before the parameter for a parameter.
 *
 * The API copies an iterator, not its expressions: a compound literal, as
 * PARSEC_PTG_ITER() gives, can be passed.
 */
typedef struct parsec_ptg_iter_s {
    const parsec_expr_t *min;
    const parsec_expr_t *max;
    const parsec_expr_t *step;   /**< NULL: 1 */
} parsec_ptg_iter_t;

#define PARSEC_PTG_ITER(min, max)            (&(const parsec_ptg_iter_t){ (min), (max), NULL })
#define PARSEC_PTG_ITER_STEP(min, max, step) (&(const parsec_ptg_iter_t){ (min), (max), (step) })

/**
 * The range lo..hi by step (positive or negative, not 0), both ends
 * included. Only valid as a parameter of the peer of a dependency, and of an
 * input dependency only for a control flow.
 */
PARSEC_DECLSPEC const parsec_expr_t *parsec_expr_range(parsec_taskpool_t *tp, const parsec_expr_t *lo,
                                                       const parsec_expr_t *hi, int32_t step);
/** The same range, from an iterator whose step may also be an expression */
PARSEC_DECLSPEC const parsec_expr_t *parsec_expr_range_of(parsec_taskpool_t *tp, const parsec_ptg_iter_t *iter);

/**
 * Initializers of the same expressions, for expressions owned by the user:
 *
 *   static const parsec_expr_t zero  = PARSEC_EXPR_CST(0);
 *   static const parsec_expr_t nt1   = PARSEC_EXPR_FN(nt_minus_1);
 *   static const parsec_expr_t all_n = PARSEC_EXPR_RANGE(&zero, &nt1, 1);
 *
 * The taskpool only keeps pointers to them: they have to outlive it, which
 * static storage does. They can be mixed with the expressions of the
 * constructors, and they are checked when given to the API.
 */
#define PARSEC_EXPR_CST(value) \
    { .u_expr = { .cst = (value) }, .op = PARSEC_EXPR_OP_CST }
#define PARSEC_EXPR_FN(fn) \
    { .u_expr = { .v_func = { .type = PARSEC_RETURN_TYPE_INT32, .func = { .inline_func_int32 = (fn) } } }, \
      .op = PARSEC_EXPR_OP_INLINE }
#define PARSEC_EXPR_RANGE(lo, hi, step) \
    { .u_expr = { .range = { .op1 = (lo), .op2 = (hi), .increment = { .cst = (step) } } }, \
      .op = PARSEC_EXPR_OP_RANGE_CST_INCREMENT }

/**
 * Task classes
 */

/** A new task class of tp, with the next task_class_id */
PARSEC_DECLSPEC parsec_task_class_t *parsec_task_class_new(parsec_taskpool_t *tp, const char *name);

/**
 * Add parameters, given as (const char *name, const parsec_ptg_iter_t *iter)
 * pairs terminated by a NULL name, the first pair being required: the
 * name = min .. max .. step of a JDF. Parameters take consecutive indices
 * in the locals. A task named by a dependency exists only if each of its
 * parameters is one of the values of its iterator.
 *
 *   parsec_task_class_add_params(tc, "k", PARSEC_PTG_ITER_STEP(&ten, &zero, &minus_three),
 *                                    "n", PARSEC_PTG_ITER(&zero, &nt1), NULL);
 *
 * @return the index in the locals of a task (task->locals[index].value) of
 *         the first parameter added, or a negative error code, in which case
 *         none is added.
 */
PARSEC_DECLSPEC int parsec_task_class_add_params(parsec_task_class_t *tc, const char *name,
                                                 const parsec_ptg_iter_t *iter, ...);

/**
 * Add locals, given as (const char *name, const parsec_expr_t *value) pairs
 * terminated by a NULL name. Each value may use the locals declared before
 * it. Locals take consecutive indices in the locals of a task.
 *
 * @return the index in the locals of a task of the first local added, or a
 *         negative error code, in which case none is added.
 */
PARSEC_DECLSPEC int parsec_task_class_add_locals(parsec_task_class_t *tc, ...);

/** The priority of the tasks, added to the priority of the taskpool */
PARSEC_DECLSPEC int parsec_task_class_set_priority(parsec_task_class_t *tc, const parsec_expr_t *priority);

/**
 * Where a task runs: on the rank and the virtual process owning the element
 * of dc at the given indices (as : descC(m, n) in a JDF). Required.
 */
PARSEC_DECLSPEC int parsec_task_class_set_affinity(parsec_task_class_t *tc, struct parsec_data_collection_s *dc,
                                                   int nb_indices, const parsec_expr_t * const *indices);

/**
 * Add a body for a device type, at most one per device type. What body is
 * depends on the device type, as for parsec_dtd_task_class_add_chore():
 *
 * - PARSEC_DEV_CPU: a parsec_hook_t, called once the data of the task are in
 *   task->data[i].data_in, i being the flow_index of the flow, and the locals
 *   in task->locals. It reads and writes the data through
 *   PARSEC_DATA_COPY_GET_PTR().
 * - PARSEC_DEV_CUDA, PARSEC_DEV_HIP or PARSEC_DEV_LEVEL_ZERO: a
 *   parsec_advance_task_function_t, the submit function of the device task,
 *   called once the data are on the device. It finds the task in
 *   gpu_task->ec, the device copy of each data in
 *   gpu_task->ec->data[i].data_out (PARSEC_DATA_COPY_GET_PTR() gives the
 *   device pointer), and submits its work on the stream it is given, without
 *   waiting for it. It returns PARSEC_HOOK_RETURN_DONE once submitted.
 *
 * A written flow is copied back to the host after a device body when one of
 * its outputs that holds goes to memory, or to a task class without a body
 * for that device type.
 */
PARSEC_DECLSPEC int parsec_task_class_add_incarnation(parsec_task_class_t *tc, uint8_t device_type,
                                                      void *body);

/**
 * The time a task takes on a device, in ns, to choose between the devices that
 * can run it. Without one, the runtime uses the relative speed of the devices.
 */
typedef int64_t (parsec_ptg_time_estimate_fn_t)(const parsec_task_t *task, struct parsec_device_module_s *device);
PARSEC_DECLSPEC int parsec_task_class_set_time_estimate(parsec_task_class_t *tc,
                                                        parsec_ptg_time_estimate_fn_t *time_estimate);

/**
 * Move the data of a device incarnation to the device and back with these
 * functions (parsec_stage_in_function_t and parsec_stage_out_function_t of
 * parsec/mca/device/device_gpu.h) instead of the default contiguous copies,
 * for data whose layout differs on the device. NULL keeps the default.
 * The incarnation of device_type has to be added first.
 */
typedef int (parsec_ptg_stage_fn_t)(struct parsec_gpu_task_s *gpu_task, uint32_t flow_mask,
                                    struct parsec_gpu_exec_stream_s *gpu_stream);
PARSEC_DECLSPEC int parsec_task_class_set_stage(parsec_task_class_t *tc, uint8_t device_type,
                                                parsec_ptg_stage_fn_t *stage_in, parsec_ptg_stage_fn_t *stage_out);

/**
 * Flows
 */

/**
 * A new flow of tc. access is PARSEC_FLOW_ACCESS_READ, _WRITE, _RW, or
 * _NONE for a control flow. Its flow_index, the index of its data in
 * task->data[], is set by parsec_ptg_taskpool_finalize(): the flows with an
 * input come first, each group in the order of creation.
 */
PARSEC_DECLSPEC parsec_flow_t *parsec_flow_new(parsec_task_class_t *tc, const char *name, uint8_t access);

/**
 * Add dep to flow, as an input (PARSEC_SYM_IN) or an output (PARSEC_SYM_OUT).
 * The dependencies of a direction are tried in the order they are added: an
 * input flow takes its data from the first one whose condition holds.
 */
PARSEC_DECLSPEC int parsec_flow_add_dep(parsec_flow_t *flow, parsec_dep_t *dep, uint8_t direction);

/**
 * The number of bytes the data of a data flow takes on a device, evaluated on
 * the locals of the task (the X.size of a JDF device body). Without it, the
 * size of the data the task gets. A larger span needs the stage functions
 * that fill it (parsec_task_class_set_stage()).
 */
PARSEC_DECLSPEC int parsec_flow_set_device_span(parsec_flow_t *flow, const parsec_expr_t *span);

/**
 * The data collection whose layout the data of a data flow has, for the
 * transfers to and from a device (the X.dc of a JDF device body). Data
 * received from another rank belong to no data collection: the stage
 * functions find the layout here. Not owned.
 */
PARSEC_DECLSPEC int parsec_flow_set_device_dc(parsec_flow_t *flow, struct parsec_data_collection_s *dc);

/**
 * Dependencies
 */

/** A new dependency of tc; it has to be set as one of task, data or new */
PARSEC_DECLSPEC parsec_dep_t *parsec_dep_new(parsec_task_class_t *tc);

/** The dependency only exists when cond is not 0. Without one, it always does. */
PARSEC_DECLSPEC int parsec_dep_set_cond(parsec_dep_t *dep, const parsec_expr_t *cond);

/**
 * The peer is the flow peer_flow of the tasks of peer whose parameters are
 * params, evaluated on the locals of the task owning the dependency. A
 * parameter of the peer of an output may be a range, the dependency then
 * reaches all the tasks in it. peer may be defined after this call, its flows
 * are only looked up by parsec_ptg_taskpool_finalize().
 */
PARSEC_DECLSPEC int parsec_dep_set_task(parsec_dep_t *dep, parsec_task_class_t *peer, const char *peer_flow,
                                        int nb_params, const parsec_expr_t * const *params);

/** The peer is the element of dc at indices: read from it, or written back to it */
PARSEC_DECLSPEC int parsec_dep_set_data(parsec_dep_t *dep, struct parsec_data_collection_s *dc,
                                        int nb_indices, const parsec_expr_t * const *indices);

/** An input with no peer: a new data allocated from the arena of the shape, or the default one */
PARSEC_DECLSPEC int parsec_dep_set_new(parsec_dep_t *dep);

PARSEC_DECLSPEC int parsec_dep_set_shape(parsec_dep_t *dep, parsec_ptg_shape_fn_t *shape);

/** For a control input from a range of tasks: the number of controls to wait for */
PARSEC_DECLSPEC int parsec_dep_set_ctl_gather(parsec_dep_t *dep, const parsec_expr_t *nb);

/**
 * Inspection
 */

/**
 * Print a task class in a JDF-like form: parameters and locals, affinity,
 * priority, flows with their dependencies (condition, peer, parameters,
 * gather, dep and datatype indices) and incarnations. Works on the task
 * classes generated by jdf2c and on the finalized ones of this interface.
 *
 * Expressions and lookups are function pointers: they are printed by name
 * when the dynamic symbols know them, by address otherwise. jdf2c does not
 * record the parameters of the peer of a dependency, printed (?), nor the
 * data collection of a memory dependency, printed as its lookup function.
 *
 * @param[in] tp  the taskpool of a jdf2c task class, to name the peers of its
 *                dependencies; may be NULL, then they are printed by
 *                task_class_id. Ignored for a task class of this interface,
 *                which knows its taskpool.
 */
PARSEC_DECLSPEC void parsec_task_class_print(FILE *out, const parsec_taskpool_t *tp, const parsec_task_class_t *tc);

END_C_DECLS

#endif  /* PARSEC_PTG_CONSTRUCT_H_HAS_BEEN_INCLUDED */
