/**
 * Copyright (c) 2009-2023 The University of Tennessee and The University
 *                         of Tennessee Research Foundation. All rights
 *                         reserved.
 */

#ifndef jdf_h
#define jdf_h

#include "parsec/parsec_config.h"
#include "string_arena.h"

#include <stdint.h>

/**
 * This file holds all data structures to parse the JDF file format.
 * It should be independent from the internal representation of the JDF,
 * although it mechanically mimics some of its structures.
 *
 * Nothing of this structure holds atomic things, or memory efficient representations,
 * since we don't expect to do High Performance Parsing.
 */

void jdf_prepare_parsing(void);
void jdf_warn(int lineno, const char *format, ...);
void jdf_fatal(int lineno, const char *format, ...);

typedef struct jdf_object_t {
    uint32_t    refcount;
    int         lineno;    /**< line number in the JDF file where the object has been defined */
    char       *filename;  /**< the name of the JDF file source of this object */
    char       *comment;   /**< Additional comments to be dumped through the code generation process */
    char       *oname;     /* name of the object for simplified reference */
} jdf_object_t;

/**
 * Macros to handle the basic information for the jdf_object_t.
 */
#define JDF_OBJECT_RETAIN(OBJ) ((((struct jdf_object_t*)(OBJ))->refcount)++)
#define JDF_OBJECT_RELEASE(OBJ)                                         \
    do {                                                                \
        if( --(((struct jdf_object_t*)(OBJ))->refcount) == 0 ) {        \
            free((OBJ));                                                \
        }                                                               \
    } while(0)
#define JDF_OBJECT_SET( OBJ, FILENAME, LINENO, COMMENT )                \
    do {                                                                \
        ((jdf_object_t*)(OBJ))->refcount = 1;  /* no copy here */       \
        ((jdf_object_t*)(OBJ))->filename = (FILENAME);  /* no copy here */ \
        ((jdf_object_t*)(OBJ))->lineno   = (LINENO);                    \
        ((jdf_object_t*)(OBJ))->comment  = (COMMENT);                   \
        ((jdf_object_t*)(OBJ))->oname    = NULL;                        \
    } while (0)
#define JDF_OBJECT_LINENO( OBJ )   ((OBJ)->super.lineno)
#define JDF_OBJECT_FILENAME( OBJ ) ((OBJ)->super.filename)
#define JDF_OBJECT_COMMENT( OBJ )  ((OBJ)->super.comment)
#define JDF_OBJECT_ONAME( OBJ )    (OBJ)->super.oname

/**
 * Internal name marker for the arena allocation of the WRITE-only
 * dependencies. This name is internally associated with the corresponding
 * variable, and can be safely used as a marker.
 */
#define PARSEC_WRITE_MAGIC_NAME "__parsec_write_type"
#define PARSEC_NULL_MAGIC_NAME "__parsec_null_type"

/**
 * Checks the sanity of the current_jdf.
 *
 * @param [IN] mask defines what level of warnings must be raised
 *
 * @return -1 if a fatal error was encountered
 * @return 0 if no warning was signaled (except for warnings during parsing)
 * @return >0 the number of warnings signaled if a non fatal but probable
 *            error was encountered
 */
typedef uint64_t jdf_warning_mask_t;
#define JDF_WARN_MASKED_GLOBALS          ((jdf_warning_mask_t)(1 <<  0))
#define JDF_WARN_MUTUAL_EXCLUSIVE_INPUTS ((jdf_warning_mask_t)(1 <<  1))
#define JDF_WARN_REMOTE_MEM_REFERENCE    ((jdf_warning_mask_t)(1 <<  2))

#define JDF_WARNINGS_ARE_ERROR           (jdf_warning_mask_t)(1 <<  3)
#define JDF_WARN_DEPRECATED              ((jdf_warning_mask_t)(1 <<  4))

#define JDF_WARNINGS_DISABLED_BY_DEFAULT (JDF_WARNINGS_ARE_ERROR)
#define JDF_ALL_WARNINGS                 ((jdf_warning_mask_t)~JDF_WARNINGS_DISABLED_BY_DEFAULT)
int jdf_sanity_checks( jdf_warning_mask_t mask );

/**
 * The properties of a dependency that describe its data field by field. They
 * are replaced by the shape, [shape = %{ ... %}], with which they cannot be used.
 */
extern const char *jdf_deprecated_keywords[];  /**< NULL terminated */

#define DEP_MANAGEMENT_DYNAMIC_HASH_TABLE_STRING "dynamic-hash-table"
#define DEP_MANAGEMENT_DYNAMIC_HASH_TABLE 1
#define DEP_MANAGEMENT_INDEX_ARRAY_STRING        "index-array"
#define DEP_MANAGEMENT_INDEX_ARRAY        2

#define TERMDET_DEFAULT                   0
#define TERMDET_DYNAMIC                   1

#define DISABLE_DEP_WARNING_PROPERTY_NAME        "warning"

typedef struct jdf_compiler_global_args {
    char *input;
    char *output_c;
    char *output_h;
    char *output_dpcpp;
    int   output_dpcpp_requested;  /**< the DPCPP file must be generated even if the JDF has no DPCPP BODY */
    char *output_o;
    char *funcid;
    jdf_warning_mask_t wmask;
    int   compile;  /**< Should we generate the .[cho] files directly or should we
                     *   limit the generation to the .[ch] files */
    int   dep_management;
    int   noline;  /**< Don't dump the jdf line number in the generate .c file */
    struct jdf_name_list *ignore_properties; /**< Properties to ignore */
    int   termdet; /**< What termination detection to use (one of TERMDET_*) */
    int   interface;  /**< The input is an interface file: only generate its header */
    struct jdf_name_list *include_dirs; /**< Where to look for the files of the #include directives */
} jdf_compiler_global_args_t;
extern jdf_compiler_global_args_t JDF_COMPILER_GLOBAL_ARGS;

/**
 * Toplevel structure: four linked lists: prologues, epilogues, globals and functions
 */
typedef struct jdf {
    struct jdf_object_t        super;
    struct jdf_external_entry *prologue;                  /**< Piece of code copied without processing in the generated file before generation */
    struct jdf_external_entry *epilogue;                  /**< Piece of code copied without processing in the generated file after generation */
    struct jdf_global_entry   *globals;                   /**< List of global variables (and their definition) */
    struct jdf_def_list       *global_properties;         /**< List of global properties */
    struct jdf_function_entry *functions;                 /**< List of task classes */
    struct jdf_interface      *interfaces;                /**< List of the task interfaces declared or included */
    struct jdf_data_entry     *data;                      /**< List of defined data collections */
    struct jdf_name_list      *datatypes;                 /**< List of datatypes found during parsing */
    struct jdf_expr           *inline_c_functions;        /**< List of inline functions found during parsing */
    const char                *nb_local_tasks_fn_name;    /**< In case one is defined, what is the name of the user-defined function to compute the number of tasks */
    string_arena_t            *termdet_init_line;         /**< Computed during the initial phase of generation, and used in the end: how should the termination detector be initialized for this JDF */
} jdf_t;

/**
 * dumps a jdf_t structure into a file. The output should be parsable by the current grammar.
 *
 * @param [IN]    jdf: the jdf to output
 * @param [INOUT] out: the file to output to
 */
int jdf_unparse( const jdf_t *jdf, FILE *out );

extern jdf_t current_jdf;
extern int   jdfdebug;

/** A prologue/epilogue is a c-code that is dumped as-is with a sharp-line directive
 *  We remember the line number in the JDF file where this external code was found
 */
typedef struct jdf_external_entry {
    struct jdf_object_t        super;
    struct jdf_external_entry *next;
    char                      *language;
    char                      *external_code;
} jdf_external_entry_t;

typedef struct jdf_code_string {
    char  *language;
    char  *string;
} jdf_code_string_t;

/** A global is a variable name, optionally an expression to define it,
 *  and a line number associated with it for error printing purposes
 */
typedef struct jdf_global_entry {
    struct jdf_object_t      super;
    struct jdf_global_entry *next;
    char                    *name;
    struct jdf_def_list     *properties;
    struct jdf_expr         *expression;
    struct jdf_data_entry   *data;
} jdf_global_entry_t;

/**
 * The definition of a BODY.
 */
typedef struct jdf_body {
    struct jdf_object_t      super;
    struct jdf_body         *next;
    struct jdf_def_list     *properties;
    char                    *external_code;
} jdf_body_t;

/**
 * A JDF function is the complex object described below
 * It uses a jdf_flags_t type for its flags
 */
typedef unsigned int jdf_flags_t;
#define JDF_FUNCTION_FLAG_HIGH_PRIORITY     ((jdf_flags_t)(1 << 0))
#define JDF_FUNCTION_FLAG_CAN_BE_STARTUP    ((jdf_flags_t)(1 << 1))
#define JDF_FUNCTION_FLAG_NO_SUCCESSORS     ((jdf_flags_t)(1 << 2))
#define JDF_FUNCTION_FLAG_HAS_DISPLACEMENT  ((jdf_flags_t)(1 << 3))
#define JDF_FUNCTION_FLAG_HAS_DATA_INPUT    ((jdf_flags_t)(1 << 4))
#define JDF_FUNCTION_FLAG_HAS_DATA_OUTPUT   ((jdf_flags_t)(1 << 5))
#define JDF_FUNCTION_FLAG_NO_PREDECESSORS   ((jdf_flags_t)(1 << 6))

#define JDF_HAS_UD_NB_LOCAL_TASKS              ((jdf_flags_t)(1 << 0))
#define JDF_PROP_UD_NB_LOCAL_TASKS_FN_NAME     "nb_local_tasks_fn"

#define JDF_FUNCTION_HAS_UD_HASH_STRUCT        ((jdf_flags_t)(1 << 1))
#define JDF_PROP_UD_HASH_STRUCT_NAME           "hash_struct"

#define JDF_FUNCTION_HAS_UD_MAKE_KEY           ((jdf_flags_t)(1 << 2))
#define JDF_PROP_UD_MAKE_KEY_FN_NAME           "make_key_fn"

#define JDF_FUNCTION_HAS_UD_STARTUP_TASKS_FUN  ((jdf_flags_t)(1 << 3))
#define JDF_PROP_UD_STARTUP_TASKS_FN_NAME      "startup_fn"

#define JDF_FUNCTION_HAS_UD_DEPENDENCIES_FUNS  ((jdf_flags_t)(1 << 4))

#define JDF_PROP_UD_FIND_DEPS_FN_NAME          "find_deps_fn"
#define JDF_PROP_UD_ALLOC_DEPS_FN_NAME         "alloc_deps_fn"
#define JDF_PROP_UD_FREE_DEPS_FN_NAME          "free_deps_fn"

#define JDF_PROP_NO_AUTOMATIC_TASKPOOL_INSTANCE "no_taskpool_instance"

#define JDF_PROP_TERMDET_NAME                  "termdet"
#define JDF_HAS_USER_TRIGGERED_TERMDET         ((jdf_flags_t)(1 << 5))
#define JDF_HAS_DYNAMIC_TERMDET                ((jdf_flags_t)(1 << 6))
#define JDF_PROP_TERMDET_LOCAL                 "local"
#define JDF_PROP_TERMDET_DYNAMIC               "dynamic"
#define JDF_PROP_TERMDET_USER_TRIGGERED        "user-triggered"

#define JDF_BODY_PROP_EVALUATE                 "evaluate"
#define JDF_BODY_PROP_HOOK                     "hook"

typedef struct jdf_function_entry {
    struct jdf_object_t        super;
    struct jdf_function_entry *next;
    char                      *fname;
    struct jdf_param_list     *parameters;
    jdf_flags_t                flags;
    jdf_flags_t                user_defines;
    int32_t                    task_class_id;
    int32_t                    nb_max_local_def;
    struct jdf_variable_list  *locals;
    struct jdf_call           *predicate;
    struct jdf_dataflow       *dataflow;
    struct jdf_expr           *priority;
    struct jdf_expr           *simcost;
    struct jdf_def_list       *properties;
    struct jdf_body           *bodies;
    struct jdf_expr           *inline_c_functions;
    struct jdf_def_list       *values;      /**< @name = expr: the values of the interface it implements */
    struct jdf_interface      *interface;   /**< The interface it implements ([implements = NAME]), or NULL */
} jdf_function_entry_t;

#define JDF_PROP_IMPLEMENTS                    "implements"

/**
 * A value of a task interface: a C type and a name. The task classes that
 * implement the interface define it with @name = expr.
 */
typedef struct jdf_interface_value {
    struct jdf_object_t         super;
    struct jdf_interface_value *next;
    char                       *type;
    char                       *name;
} jdf_interface_value_t;

/**
 * A task interface, declared in an interface file:
 *   INTERFACE NAME(param, ...)
 *     type value, ...
 *   READ|RW|WRITE flow
 * The task classes that implement it bind its parameters to their locals,
 * define all its values, and have its flows, with the same names and
 * accesses. The parameters lead its values, as int.
 */
typedef struct jdf_interface {
    struct jdf_object_t         super;
    struct jdf_interface       *next;
    char                       *name;
    char                       *header;      /**< The header generated from the interface file */
    struct jdf_param_list      *parameters;
    struct jdf_interface_value *values;      /**< The parameters, then the declared values */
    struct jdf_dataflow        *dataflow;    /**< Names and accesses only; flow_index is the index of
                                              *   the flow in the tasks of the implementing classes */
    int                         nb_flows;
} jdf_interface_t;

jdf_interface_t *jdf_find_interface(const jdf_t *jdf, const char *name);

/**
 * Check an interface as it is declared: its names are unique and it has data
 * flows only. Put its parameters first in its values, as int. Index its
 * flows: the ones it can write first, then the ones it only reads, each in
 * their order of declaration.
 */
int jdf_interface_check(jdf_interface_t *iface);

/**
 * Add interfaces to the JDF, with the header generated from their file
 * (NULL when the input is the interface file itself). An interface declared
 * again identically is dropped, one declared again differently is an error.
 */
void jdf_append_interfaces(jdf_t *jdf, jdf_interface_t *ifaces, const char *header);

/**
 * Find the interface a task class implements ([implements = NAME(local, ...)])
 * and check the class against it: the locals bound to the parameters of the
 * interface (the locals of the same names without a list), each of its values
 * defined once, its flows with the same names and accesses (extra flows are
 * CTL only). The bound locals become the values of the parameters. Called
 * before jdf_flatten_function, which then puts the flows where the interface
 * puts them.
 */
int jdf_function_bind_interface(jdf_t *jdf, jdf_function_entry_t *f);

typedef struct jdf_data_entry {
    struct jdf_object_t      super;
    struct jdf_data_entry   *next;
    char                    *dname;
    struct jdf_global_entry *global;
    int                      nbparams;
} jdf_data_entry_t;

/*******************************************************************/
/*          Internal structures of the jdf_function                */
/*******************************************************************/

typedef struct jdf_param_list {
    struct jdf_object_t         super;
    struct jdf_param_list      *next;
    char                       *name;
    struct jdf_variable_list   *local;
} jdf_param_list_t;

typedef struct jdf_variable_list {
    struct jdf_object_t       super;
    struct jdf_variable_list *next;
    char                     *name;
    struct jdf_param_list    *param;
    struct jdf_expr          *expr;
    struct jdf_def_list      *properties;
} jdf_variable_list_t;

typedef struct jdf_name_list {
    struct jdf_object_t   super;
    struct jdf_name_list *next;
    char                 *name;
} jdf_name_list_t;

typedef struct jdf_def_list {
    struct jdf_object_t  super;
    struct jdf_def_list *next;
    char                *name;
    struct jdf_expr     *expr;
    struct jdf_def_list *properties;
    struct jdf_expr     *args;        /**< name = expr(args): the arguments, as in implements = ZGEMM(m, n, k) */
} jdf_def_list_t;

typedef struct jdf_dataflow jdf_dataflow_t;
typedef struct jdf_dep jdf_dep_t;
typedef uint32_t jdf_flow_flags_t;
#define JDF_FLOW_TYPE_CTL     ((jdf_flow_flags_t)(1 << 0))
#define JDF_FLOW_TYPE_READ    ((jdf_flow_flags_t)(1 << 1))
#define JDF_FLOW_TYPE_WRITE   ((jdf_flow_flags_t)(1 << 2))
#define JDF_FLOW_HAS_DISPL    ((jdf_flow_flags_t)(1 << 3))
#define JDF_FLOW_HAS_IN_DEPS  ((jdf_flow_flags_t)(1 << 4))
#define JDF_FLOW_IS_IN        ((jdf_flow_flags_t)(1 << 5))
#define JDF_FLOW_IS_OUT       ((jdf_flow_flags_t)(1 << 6))

struct jdf_dataflow {
    struct jdf_object_t       super;
    jdf_flow_flags_t          flow_flags;
    jdf_dataflow_t           *next;
    char                     *varname;
    struct jdf_dep           *deps;
    uint8_t                   flow_index;
    uint32_t                  flow_dep_mask_out;
    uint32_t                  flow_dep_mask_in;
};

typedef uint16_t jdf_dep_flags_t;
#define JDF_DEP_FLOW_IN    ((jdf_dep_flags_t)(1 << 0))
#define JDF_DEP_FLOW_OUT   ((jdf_dep_flags_t)(1 << 1))
#define JDF_DEP_HAS_DISPL  ((jdf_dep_flags_t)(1 << 2))
#define JDF_DEP_HAS_IN     ((jdf_dep_flags_t)(1 << 3))

typedef struct jdf_datatransfer_type {
    struct jdf_object_t           super;
    struct jdf_expr              *type;    /**< the internal type of the data associated with the dependency */
    struct jdf_expr              *layout;  /**< the basic memory layout in case it is different from the type.
                                            *< InMPI case this must be an MPI datatype, working together with the
                                            *< displacement and the count. */
    struct jdf_expr              *count;   /**< number of elements of layout type to transfer */
    struct jdf_expr              *displ;   /**< displacement in number of bytes from the pointer associated with
                                            *< the dependency */
    int                           has_count; /**< count was written; otherwise it is the default constant 1 */
    int                           has_displ; /**< displ was written; otherwise it is the default constant 0 */
} jdf_datatransfer_type_t;

struct jdf_dep {
    struct jdf_object_t      super;
    jdf_dep_t               *next;
    struct jdf_expr         *local_defs;         /**< named ranges can specify sets of deps from this single dep */
    struct jdf_guarded_call *guard;               /**< there can be conditions and ternaries to produce the calls */
    jdf_datatransfer_type_t  datatype_local;      /**< type reshaping */
    jdf_datatransfer_type_t  datatype_remote;     /**< type for packing & sending to a remote */
    jdf_datatransfer_type_t  datatype_data;       /**< type applied to the data collection when reading or writing */
    uint32_t                 old_keywords;        /**< the deprecated keywords the dependency uses: bit i is
                                                   *   jdf_deprecated_keywords[i] */
    struct jdf_expr         *shape;               /**< [shape = %{ ... %}]: inline C code that describes the data of the
                                                   *   dependency, instead of the type, layout, count and displ properties.
                                                   *   NULL when these are used. */
    jdf_dep_flags_t          dep_flags;           /**< flags (see JDF_DEP_* above) */
    uint8_t                  dep_index;           /**< the index of the dependency in the context of the function */
    uint8_t                  dep_datatype_index;  /**< the smallest index of all dependencies
                                                   *   sharing a common remote datatype. */
};

typedef enum { JDF_GUARD_UNCONDITIONAL,
               JDF_GUARD_BINARY,
               JDF_GUARD_TERNARY } jdf_guard_type_t;

typedef struct jdf_guarded_call {
    struct jdf_object_t       super;
    jdf_guard_type_t          guard_type;
    struct jdf_expr          *guard;
    struct jdf_def_list      *properties;
    struct jdf_call          *calltrue;
    struct jdf_call          *callfalse;
} jdf_guarded_call_t;

typedef struct jdf_call {
    struct jdf_object_t       super;
    struct jdf_expr          *local_defs;     /**< Each call can have some local indices, allowing to define sets of deps */
    char                     *var;             /**< If func_or_mem is a function, var is the name of the flow on that function */
    char                     *func_or_mem;     /**< string of the function (task class) or data collection referred to in this call */
    struct jdf_expr          *parameters;      /**< list of parameters for that task class / data collection */
} jdf_call_t;

#define JDF_IS_CALL_WITH_NO_INPUT(CALL)                         \
    ((NULL == (CALL)->var) && (NULL == (CALL)->parameters))

/**
 * Return true if the flow is set only to define the global datatype of WRITE-only flow
 * If it is the case the guard is unconditional with only the NEW keyword and
 * optionally some properties as follow:
 *   WRITE X <- NEW  [type = DEFAULT]
 */
#define JDF_IS_DEP_WRITE_ONLY_INPUT_TYPE(DEP)                           \
    ((NULL == (DEP)->guard->guard) &&                                   \
     (NULL != (DEP)->guard->calltrue) &&                                \
     (NULL == (DEP)->guard->callfalse) &&                               \
     (0 == strcmp(PARSEC_WRITE_MAGIC_NAME, (DEP)->guard->calltrue->func_or_mem)))

/*******************************************************************/
/*             Expressions (and list of expressions)              */
/*******************************************************************/

typedef enum { JDF_EQUAL,
               JDF_NOTEQUAL,
               JDF_AND,
               JDF_OR,
               JDF_XOR,
               JDF_LESS,
               JDF_LEQ,
               JDF_MORE,
               JDF_MEQ,
               JDF_NOT,
               JDF_PLUS,
               JDF_MINUS,
               JDF_TIMES,
               JDF_DIV,
               JDF_MODULO,
               JDF_SHL,
               JDF_SHR,
               JDF_RANGE,
               JDF_TERNARY,
               JDF_VAR,
               JDF_STRING,
               JDF_CST,
               JDF_C_CODE
} jdf_expr_operand_t;

#define JDF_OP_IS_UNARY(op)    ( (op) == JDF_NOT )
#define JDF_OP_IS_TERNARY(op)  ( (op) == JDF_TERNARY )
#define JDF_OP_IS_CST(op)      ( (op) == JDF_CST )
#define JDF_OP_IS_STRING(op)   ( (op) == JDF_STRING )
#define JDF_OP_IS_VAR(op)      ( (op) == JDF_VAR )
#define JDF_OP_IS_C_CODE(op)   ( (op) == JDF_C_CODE )
#define JDF_OP_IS_BINARY(op)   ( !( JDF_OP_IS_UNARY(op) ||              \
                                    JDF_OP_IS_TERNARY(op) ||            \
                                    JDF_OP_IS_CST(op) ||                \
                                    JDF_OP_IS_VAR(op) ||                \
                                    JDF_OP_IS_C_CODE(op)) )

typedef struct jdf_expr {
    struct jdf_object_t           super;
    struct jdf_expr              *next;
    struct jdf_expr              *next_inline;
    struct jdf_expr              *local_variables; /**< the list of named local variables that are defined with
                                                    *   a named range and are used to define this expression */
    jdf_expr_operand_t            op;
    char                         *protected_by;    /**< if non NULL the function definition if protected by this #define */
    char                         *alias;           /**< if alias != NULL, this expression defines a local variable named alias */
    int                      ldef_index;           /**< if alias != NULL, the local variable is stored in ldef[ldef_index] */
    int                           scope;           /**< if alias != NULL, scope is the scope of that definition
                                                    *    (this is used internally by the parser to compute how many definitions to
                                                    *     remove; this is not used outside the parser) */
    union {
        struct {
            struct jdf_expr      *arg1;
            struct jdf_expr      *arg2;
            struct jdf_expr      *arg3;
        } ternary;
        struct {
            struct jdf_expr      *arg1;
            struct jdf_expr      *arg2;
        } binary;
        struct {
            struct jdf_expr      *arg;
        } unary;
        char                     *varname;
        struct {
            int                   type;
            union{
                struct {
                    char                 *code;
                    int                   lineno;
                    char                 *fname;
                    jdf_function_entry_t *function_context;
                    int                   dep_context;  /**< a property of a dependency: the inline function
                                                         *   also receives the parsec_dep_context_t dep_ctx */
                    const char           *value_type;   /**< PARSEC_RETURN_TYPE_VALUE: the C type it returns */
                } c_code;
                int32_t           int32_cstval;
                int64_t           int64_cstval;
                float             float_cstval;
                double            double_cstval;
            } w;
        } v;
    } u;
} jdf_expr_t;

#define jdf_ua        u.unary.arg
#define jdf_ba1       u.binary.arg1
#define jdf_ba2       u.binary.arg2
#define jdf_ta1       u.ternary.arg1
#define jdf_ta2       u.ternary.arg2
#define jdf_tat       u.ternary.arg3
#define jdf_ta3       u.ternary.arg3
#define jdf_var       u.varname
#define jdf_type      u.v.type
#define jdf_c_code    u.v.w.c_code
#define jdf_cst       u.v.w.int32_cstval
#define jdf_cst64     u.v.w.int64_cstval
#define jdf_cstfloat  u.v.w.float_cstval
#define jdf_cstdouble u.v.w.double_cstval

#define EXPR_TYPE_INT32   0
#define EXPR_TYPE_INT64   1
#define EXPR_TYPE_FLOAT   2
#define EXPR_TYPE_DOUBLE  3

char *malloc_and_dump_jdf_expr_list( const jdf_expr_t *e );

#define JDF_COUNT_LIST_ENTRIES(LIST, TYPEOF, NEXT, COUNT)    \
    do {                                                     \
        TYPEOF* _item = (LIST);                              \
        (COUNT) = 0;                                         \
        while( NULL != _item) {                              \
            (COUNT)++;                                       \
            _item = _item->NEXT;                             \
        }                                                    \
    } while (0)

/**
 * Parse a list of properties in search for a specific name. The list of expressions is
 * supposed to be of the form VAR = expr. If the returned value is not NULL the property
 * parameter is updated to point to the matched property (if not NULL).
 *
 * @param [IN] the properties list
 * @param [IN] the name of the property to search
 * @param [OUT] if not NULL upon return it will contain the pointer to the matched property
 *
 * @return NULL if the requested property has not been found.
 * @return the expr on the left side of the = otherwise.
 */
jdf_expr_t* jdf_find_property( const jdf_def_list_t* properties, const char* property_name, jdf_def_list_t** property );

/**
 * Accessors for the properties
 */
int jdf_property_get_int( const jdf_def_list_t* properties, const char* prop_name, int ret_if_not_found );
const char* jdf_property_get_string( const jdf_def_list_t* properties, const char* prop_name, const char* ret_if_not_found );
const char* jdf_property_get_function( const jdf_def_list_t* properties, const char* prop_name, const char* ret_if_not_found );

/**
 * Add a new user-defined function as a property
 */
jdf_def_list_t *jdf_add_function_property(jdf_def_list_t **properties, const char *prop_name, const char *prop_value);

/**
 * Add a new user-defined string as a property
 */
jdf_def_list_t *jdf_add_string_property(jdf_def_list_t **properties, const char *prop_name, const char *prop_value);

/**
 * Function cleanup and management. Available in jdf.c
 */
int jdf_flatten_function(jdf_function_entry_t* function);

/**
 * Returns true iff property name is a property keyword for a function.
 **/
int jdf_function_property_is_keyword(const char *name);

/**
 * Assign the ldef_index to all local definitions of a given jdf_function_t, and
 * compute the number of local definitions required
 */
int jdf_assign_ldef_index(jdf_function_entry_t *f);

/*
 * Link the parameters and the local of a function. Don't check for correctness,
 * just link each param with the first matching local.
 */
int jdf_link_params_and_locals(jdf_function_entry_t* f);

/* Function to check the datatype specified on the dependency.
 * Returns:
 * - DEP_UNDEFINED_DATATYPE if no datatype has been set up by the user.
 * - DEP_CUSTOM_DATATYPE otherwise. */
#define DEP_UNDEFINED_DATATYPE 0
#define DEP_CUSTOM_DATATYPE 1
int jdf_dep_undefined_type(jdf_datatransfer_type_t datatype );

/* [type = AUTO] was replaced by a shape that sets the AUTO arena (PARSEC_ARENA_AUTO): the
 * parser rejects it. [shape = AUTO] is that shape in one word: it stands for the code
 * JDF_SHAPE_AUTO_CODE. */
#define JDF_DATATYPE_AUTO_NAME "AUTO"
#define JDF_SHAPE_AUTO_CODE "parsec_dep_type_set_arena(&spec->data, PARSEC_ARENA_AUTO);"
int jdf_datatype_expr_is_auto(const jdf_expr_t *expr);

/* Mark the inline C code of a dependency property (type, layout, count,
 * displ and their _remote / _data variants): its function also receives the
 * description of the dependency at runtime, parsec_dep_context_t *dep_ctx. */
void jdf_expr_mark_dep_context(jdf_expr_t *expr);

#define PARSEC_RETURN_TYPE_INT32                0
#define PARSEC_RETURN_TYPE_INT64                1
#define PARSEC_RETURN_TYPE_FLOAT                2
#define PARSEC_RETURN_TYPE_DOUBLE               3
#define PARSEC_RETURN_TYPE_ARENA_DATATYPE_T     4
#define PARSEC_INLINE_WITH_TASK                 5
#define PARSEC_RETURN_TYPE_DEP_SHAPE            6  /**< the shape of a dependency: fills a parsec_dep_spec_t */
#define PARSEC_RETURN_TYPE_VALUE                7  /**< a value of an interface: returns its type, and sees the
                                                    *   data of the task like the type of a dependency */

static inline char* enum_type_name(int type)
{
    switch(type) {
    case PARSEC_RETURN_TYPE_INT64: return "PARSEC_RETURN_TYPE_INT64"; break;
    case PARSEC_RETURN_TYPE_FLOAT: return "PARSEC_RETURN_TYPE_FLOAT"; break;
    case PARSEC_RETURN_TYPE_DOUBLE: return "PARSEC_RETURN_TYPE_DOUBLE"; break;
    case PARSEC_RETURN_TYPE_ARENA_DATATYPE_T: return "PARSEC_RETURN_TYPE_ARENA_DATATYPE_T"; break;
    default:
        return "PARSEC_RETURN_TYPE_INT32";
        break;
    }
}


#endif
