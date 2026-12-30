/*
 * Copyright (c) 2026      NVIDIA Corporation.  All rights reserved.
 */

#include "parsec/parsec_config.h"

#if defined(PARSEC_HAVE_DLFCN_H)
#if !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif
#include <dlfcn.h>
#endif
#include <stdio.h>
#include <string.h>

#include "parsec/interfaces/ptg/ptg_construct_internal.h"
#include "parsec/interfaces/interface.h"
#include "parsec/mca/device/device.h"
#include "parsec/data_distribution.h"

/* The name of the function at addr when the dynamic symbols know it, else
 * its offset in its module (for addr2line -f -e module offset), else its address */
static void ptg_print_fn(FILE *out, const void *addr)
{
#if defined(PARSEC_HAVE_DLFCN_H)
    Dl_info info;
    if( 0 != dladdr(addr, &info) ) {
        if( (info.dli_saddr == addr) && (NULL != info.dli_sname) ) {
            fprintf(out, "%s()", info.dli_sname);
            return;
        }
        if( NULL != info.dli_fname ) {
            const char *module = strrchr(info.dli_fname, '/');
            fprintf(out, "%s+0x%lx", (NULL != module) ? module + 1 : info.dli_fname,
                    (unsigned long)((const char*)addr - (const char*)info.dli_fbase));
            return;
        }
    }
#endif
    fprintf(out, "fn@%p", addr);
}

static void ptg_print_expr(FILE *out, const parsec_expr_t *expr)
{
    if( NULL == expr ) {
        fprintf(out, "<none>");
        return;
    }
    switch( expr->op ) {
    case PARSEC_EXPR_OP_CST:
        fprintf(out, "%d", expr->u_expr.cst);
        break;
    case PARSEC_EXPR_OP_INLINE:
        ptg_print_fn(out, (const void*)expr->u_expr.v_func.func.inline_func_int32);
        break;
    case PARSEC_EXPR_OP_RANGE_CST_INCREMENT:
        ptg_print_expr(out, expr->u_expr.range.op1);
        fprintf(out, " .. ");
        ptg_print_expr(out, expr->u_expr.range.op2);
        if( 1 != expr->u_expr.range.increment.cst )
            fprintf(out, " .. %d", expr->u_expr.range.increment.cst);
        break;
    case PARSEC_EXPR_OP_RANGE_EXPR_INCREMENT:
        ptg_print_expr(out, expr->u_expr.range.op1);
        fprintf(out, " .. ");
        ptg_print_expr(out, expr->u_expr.range.op2);
        fprintf(out, " .. ");
        ptg_print_expr(out, expr->u_expr.range.increment.expr);
        break;
    default:
        fprintf(out, "<op %d>", expr->op);
    }
}

static void ptg_print_exprs(FILE *out, int nb, const parsec_expr_t * const *exprs)
{
    fprintf(out, "(");
    for( int i = 0; i < nb; i++ ) {
        if( 0 != i ) fprintf(out, ", ");
        ptg_print_expr(out, exprs[i]);
    }
    fprintf(out, ")");
}

/* key_base is only set in builds with PARSEC_PROF_TRACE: otherwise, name a
 * data collection by its index in the ones the taskpool registers */
static void ptg_print_dc(FILE *out, const parsec_taskpool_t *tp, const parsec_data_collection_t *dc)
{
    const parsec_ptg_taskpool_t *ptp = (const parsec_ptg_taskpool_t*)tp;

    if( (NULL != dc->key_base) && ('\0' != dc->key_base[0]) ) {
        fprintf(out, "%s", dc->key_base);
        return;
    }
    for( int i = 0; i < ptp->nb_dcs; i++ ) {
        if( ptp->dcs[i] == dc ) {
            fprintf(out, "dc#%d", i);
            return;
        }
    }
    fprintf(out, "dc@%p", (const void*)dc);
}

static const char *ptg_access_name(uint8_t flags)
{
    switch( flags & PARSEC_FLOW_ACCESS_MASK ) {
    case PARSEC_FLOW_ACCESS_READ:  return "READ";
    case PARSEC_FLOW_ACCESS_WRITE: return "WRITE";
    case PARSEC_FLOW_ACCESS_RW:    return "RW";
    default:                       return "CTL";
    }
}

static const char *ptg_device_name(uint8_t type)
{
    switch( type & PARSEC_DEV_ANY_TYPE ) {
    case PARSEC_DEV_CPU:        return "CPU";
    case PARSEC_DEV_RECURSIVE:  return "RECURSIVE";
    case PARSEC_DEV_CUDA:       return "CUDA";
    case PARSEC_DEV_HIP:        return "HIP";
    case PARSEC_DEV_LEVEL_ZERO: return "LEVEL_ZERO";
    default:                    return "?";
    }
}

static void ptg_print_dep(FILE *out, const parsec_taskpool_t *tp, const parsec_dep_t *dep,
                          int is_input, int constructed)
{
    fprintf(out, "    %s ", is_input ? "<-" : "->");
    if( NULL != dep->cond ) {
        fprintf(out, "[");
        ptg_print_expr(out, dep->cond);
        fprintf(out, "] ");
    }

    if( PARSEC_LOCAL_DATA_TASK_CLASS_ID == dep->task_class_id ) {
        if( constructed ) {
            const parsec_ptg_dep_t *pdep = (const parsec_ptg_dep_t*)dep;
            if( PARSEC_PTG_DEP_NEW == pdep->kind ) {
                fprintf(out, "NEW");
            } else {
                fprintf(out, "data ");
                ptg_print_dc(out, tp, pdep->dc);
                ptg_print_exprs(out, dep->nb_call_params, dep->call_params);
            }
        } else if( NULL != dep->direct_data ) {
            fprintf(out, "data through ");
            ptg_print_fn(out, (const void*)dep->direct_data);
        } else {
            fprintf(out, "NEW or NULL");
        }
    } else {
        const parsec_task_class_t *peer = NULL;
        if( (NULL != tp) && (dep->task_class_id < tp->nb_task_classes) )
            peer = tp->task_classes_array[dep->task_class_id];
        if( NULL != peer ) fprintf(out, "%s", peer->name);
        else fprintf(out, "task_class#%d", dep->task_class_id);
        fprintf(out, ".%s", (NULL != dep->flow) ? dep->flow->name : "?");
        if( dep->nb_call_params > 0 ) ptg_print_exprs(out, dep->nb_call_params, dep->call_params);
        else fprintf(out, "(?)");
    }

    if( NULL != dep->ctl_gather_nb ) {
        fprintf(out, " gather ");
        ptg_print_expr(out, dep->ctl_gather_nb);
    }
    if( constructed && (NULL != ((const parsec_ptg_dep_t*)dep)->shape) ) {
        fprintf(out, " shape ");
        ptg_print_fn(out, (const void*)((const parsec_ptg_dep_t*)dep)->shape);
    }
    fprintf(out, "   {dep %d, datatype %d}\n", dep->dep_index, dep->dep_datatype_index);
}

void parsec_task_class_print(FILE *out, const parsec_taskpool_t *tp, const parsec_task_class_t *tc)
{
    int constructed = parsec_ptg_task_class_is_constructed(tc);

    if( constructed ) tp = ((const parsec_ptg_task_class_t*)tc)->tp;

    fprintf(out, "%s(", tc->name);
    for( int p = 0; p < tc->nb_parameters; p++ )
        fprintf(out, "%s%s", (0 == p) ? "" : ", ", tc->params[p]->name);
    fprintf(out, ")   {id %d, %s", tc->task_class_id, constructed ? "constructed" : "generated");
    if( NULL != tp ) fprintf(out, ", taskpool %s", tp->taskpool_name);
    fprintf(out, ", flags 0x%x, dependencies goal 0x%x}\n", tc->flags, (unsigned)tc->dependencies_goal);

    for( int l = 0; l < tc->nb_locals; l++ ) {
        const parsec_symbol_t *sym = tc->locals[l];
        int is_param = 0;
        for( int p = 0; p < tc->nb_parameters; p++ )
            if( tc->params[p] == sym ) is_param = 1;
        /* jdf2c sets cst_inc to 0 for a parameter that is not a range */
        int has_step = (NULL != sym->expr_inc) || ((0 != sym->cst_inc) && (1 != sym->cst_inc));
        fprintf(out, "  %s = ", sym->name);
        ptg_print_expr(out, sym->min);
        if( is_param && (has_step || (sym->min != sym->max)) ) {
            fprintf(out, " .. ");
            ptg_print_expr(out, sym->max);
            if( NULL != sym->expr_inc ) {
                fprintf(out, " .. ");
                ptg_print_expr(out, sym->expr_inc);
            } else if( has_step ) {
                fprintf(out, " .. %d", sym->cst_inc);
            }
        }
        fprintf(out, "   {local %d%s}\n", sym->context_index, is_param ? "" : ", derived");
    }

    fprintf(out, "  : ");
    if( constructed ) {
        const parsec_ptg_task_class_t *ptc = (const parsec_ptg_task_class_t*)tc;
        ptg_print_dc(out, tp, ptc->affinity_dc);
        ptg_print_exprs(out, ptc->affinity_nb, ptc->affinity_idx);
    } else if( NULL != tc->data_affinity ) {
        ptg_print_fn(out, (const void*)tc->data_affinity);
    } else {
        fprintf(out, "<none>");
    }
    fprintf(out, "\n");

    if( NULL != tc->priority ) {
        fprintf(out, "  ; ");
        ptg_print_expr(out, tc->priority);
        fprintf(out, "\n");
    }

    /* in[] holds the flows with inputs, out[] the ones with outputs: a flow is in either or both */
    for( int f = 0; f < 2 * MAX_PARAM_COUNT; f++ ) {
        const parsec_flow_t *flow = (f < MAX_PARAM_COUNT) ? tc->in[f] : tc->out[f - MAX_PARAM_COUNT];
        int seen = 0;
        if( NULL == flow ) continue;
        for( int i = 0; !seen && (i < MAX_PARAM_COUNT) && (i < f); i++ )
            seen = (tc->in[i] == flow);
        for( int i = MAX_PARAM_COUNT; !seen && (i < f); i++ )
            seen = (tc->out[i - MAX_PARAM_COUNT] == flow);
        if( seen ) continue;

        fprintf(out, "  %s %s   {flow %d, datatype mask 0x%x%s}\n",
                ptg_access_name(flow->flow_flags), flow->name, flow->flow_index,
                (unsigned)flow->flow_datatype_mask,
                (flow->flow_flags & PARSEC_FLOW_HAS_IN_DEPS) ? ", HAS_IN_DEPS" : "");
        if( constructed && (NULL != PTG_FLOW(flow)->device_span) ) {
            fprintf(out, "    device span ");
            ptg_print_expr(out, PTG_FLOW(flow)->device_span);
            fprintf(out, "\n");
        }
        if( constructed && (NULL != PTG_FLOW(flow)->device_dc) ) {
            fprintf(out, "    device dc ");
            ptg_print_dc(out, tp, PTG_FLOW(flow)->device_dc);
            fprintf(out, "\n");
        }
        for( int d = 0; (d < MAX_DEP_IN_COUNT) && (NULL != flow->dep_in[d]); d++ )
            ptg_print_dep(out, tp, flow->dep_in[d], 1, constructed);
        for( int d = 0; (d < MAX_DEP_OUT_COUNT) && (NULL != flow->dep_out[d]); d++ )
            ptg_print_dep(out, tp, flow->dep_out[d], 0, constructed);
    }

    fprintf(out, "  BODY");
    for( int c = 0; (NULL != tc->incarnations) && (PARSEC_DEV_NONE != tc->incarnations[c].type); c++ ) {
        const void *hook = (const void*)tc->incarnations[c].hook;
        const parsec_ptg_body_t *body = NULL;
        if( constructed ) {
            const parsec_ptg_task_class_t *ptc = (const parsec_ptg_task_class_t*)tc;
            for( int b = 0; b < ptc->nb_bodies; b++ )
                if( ptc->bodies[b].type == tc->incarnations[c].type ) body = &ptc->bodies[b];
            if( NULL != body ) hook = body->fn;
        }
        fprintf(out, " [%s ", ptg_device_name(tc->incarnations[c].type));
        ptg_print_fn(out, hook);
        if( (NULL != body) && (NULL != body->stage_in) ) {
            fprintf(out, " stage_in ");
            ptg_print_fn(out, (const void*)body->stage_in);
        }
        if( (NULL != body) && (NULL != body->stage_out) ) {
            fprintf(out, " stage_out ");
            ptg_print_fn(out, (const void*)body->stage_out);
        }
        fprintf(out, "]");
    }
    fprintf(out, "\n");
    if( NULL != tc->time_estimate ) {
        fprintf(out, "  time_estimate ");
        ptg_print_fn(out, (const void*)tc->time_estimate);
        fprintf(out, "\n");
    }
}
