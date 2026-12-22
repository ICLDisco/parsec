/*
 * Copyright (c) 2013-2022 The University of Tennessee and The University
 *                         of Tennessee Research Foundation.  All rights
 *                         reserved.
 */
#include "parsec/parsec_config.h"

#if defined(PARSEC_DEBUG_HISTORY)
#include "parsec/debug_marks.h"
#include "parsec/utils/debug.h"
#include "parsec/parsec_internal.h"
#include "parsec/remote_dep.h"

void debug_mark_exe(int th, int vp, const struct parsec_task_s *ctx)
{
    char msg[MAX_TASK_STRLEN];

    /* Called as the task completes, when the data it held may be gone: name it
     * by its class and parameters, not with parsec_task_snprintf which also
     * prints the keys of the data. */
    parsec_snprintf_assignments(msg, MAX_TASK_STRLEN, ctx->task_class, ctx->locals);
    parsec_debug_history_add("Mark: thread %2d VP %d executes:\t%s\n",
                            th, vp, msg);
}

void debug_mark_ctl_msg_activate_sent(int to, const void *b, const struct remote_dep_wire_activate_s *m)
{
    char task[MAX_TASK_STRLEN];

    parsec_debug_history_add("Mark: emission of an activate message to %d\n"
                             "\t      Using buffer %p for emission\n"
                             "\t      Activation passed=%s\n"
                             "\toutput_mask = 0x%08x\n",
                             to, b,
                             remote_dep_cmd_to_string(m, task, MAX_TASK_STRLEN),
                             (uint32_t)m->output_mask);
}

void debug_mark_ctl_msg_activate_recv(int from, const void *b, const struct remote_dep_wire_activate_s *m)
{
    char task[MAX_TASK_STRLEN];

    parsec_debug_history_add("Mark: reception of an activate message from %d\n"
                             "\t      Using buffer %p for reception\n"
                             "\t      Activation passed=%s\n"
                             "\toutput_mask = 0x%08x\n"
                             "\t      deps = 0x%X\n",
                             from, b,
                             remote_dep_cmd_to_string(m, task, MAX_TASK_STRLEN),
                             (uint32_t)m->output_mask, (uint32_t)m->deps);
}

void debug_mark_ctl_msg_get_sent(int to, const void *b, const struct remote_dep_wire_get_s *m)
{
    parsec_debug_history_add("Mark: emission of a Get control message to %d\n"
                            "\t      Using buffer %p for emission\n"
                            "\t      deps requested = 0x%X\n"
                            "\t      which requested = 0x%08x\n",
                            to, b, m->source_deps, (uint32_t)m->output_mask);
}

void debug_mark_ctl_msg_get_recv(int from, const void *b, const struct remote_dep_wire_get_s *m)
{
    parsec_debug_history_add("Mark: reception of a Get control message from %d\n"
                            "\t      Using buffer %p for reception\n"
                            "\t      deps requested = 0x%X\n"
                            "\t      which requested = 0x%08x\n",
                            from, b, m->source_deps, (uint32_t)m->output_mask);
}

void debug_mark_dta_msg_start_send(int to, const void *b, int tag)
{
    parsec_debug_history_add("Mark: Start emitting data to %d\n"
                            "\t      Using buffer %p for emission\n"
                            "\t      tag for the emission of data = %d\n",
                            to, b, tag);
}

void debug_mark_dta_msg_end_send(int tag)
{
    parsec_debug_history_add("Mark: Done sending data of tag %d\n", tag);
}

void debug_mark_dta_msg_start_recv(int from, const void *b, int tag)
{
    parsec_debug_history_add("Mark: Start receiving data from %d\n"
                            "\t      Using buffer %p for reception\n"
                            "\t      tag for the reception of data = %d\n",
                            from, b, tag);
}

void debug_mark_dta_msg_end_recv(int tag)
{
    parsec_debug_history_add("Mark: Done receiving data with tag %d\n", tag);
}

#endif /* defined(PARSEC_DEBUG_HISTORY) */
