/**
 * Copyright (c) 2015-2023 The University of Tennessee and The University
 *                         of Tennessee Research Foundation.  All rights
 *                         reserved.
 * Copyright (c) 2026      NVIDIA Corporation.  All rights reserved.
 **/
/**
 *
 * @file insert_function.h
 *
 **/

#ifndef PARSEC_INSERT_FUNCTION_H_HAS_BEEN_INCLUDED
#define PARSEC_INSERT_FUNCTION_H_HAS_BEEN_INCLUDED

#include "parsec/runtime.h"
#include "parsec/data_distribution.h"

BEGIN_C_DECLS

/**
 * @addtogroup DTD_INTERFACE
 *  @{
 */

/**
 * The following is a definition of the flags, for usage please check usage of parsec_dtd_insert_task() below.
 *
 *   **  Details of Flags **
 *
 *  PARSEC_INPUT:        Data is used in read-only mode, no modification is done.
 *  PARSEC_OUTPUT:       Data is used in write-only, written only, not read.
 *  PARSEC_INOUT:        Data is read and written both.
 *  PARSEC_ATOMIC_WRITE: Data is read and written like with PARSEC_INOUT, except that consecutive tasks using this
 *                       access type on the same data are not ordered with each other: they run concurrently,
 *                       like a chain of PARSEC_INPUT tasks. Towards every other access type it behaves like
 *                       PARSEC_INOUT: it waits for all the earlier users of the data (readers included), and
 *                       every later access of another type waits for all the ATOMIC_WRITE tasks.
 *                       Typical uses are a counter updated with atomic operations, or tasks that each write a
 *                       different part of the same data. The user is responsible for the coherency of what the
 *                       concurrent tasks write, and the tasks may read the previous content of the data.
 *                       All the concurrent writes must land on a single copy of the data:
 *                         - a run is a sequence of consecutive ATOMIC_WRITE accesses on the same data, placed on
 *                           one rank. It does not have to be the owner of the data, but the task must be placed
 *                           explicitly (see PARSEC_AFFINITY). Consecutive ATOMIC_WRITE accesses placed on different
 *                           ranks are different runs, ordered like regular writes: the second starts when the first
 *                           is over, which moves the data to the new rank;
 *                         - all the tasks of a run execute on the same device. The first one scheduled picks it
 *                           like for any other write: the preferred device of the data if it can run the task,
 *                           else the GPU that owns the data, else the lowest device index with a chore for the
 *                           task. The others follow, and it is an error for one not to have a chore for it;
 *                         - a task has at most one ATOMIC_WRITE flow, and does not use that data in another flow;
 *                         - PARSEC_PUSHOUT is rejected on it, as the tasks of a run cannot push the shared copy.
 *                           The epilogue of the run does it when the run executed on a GPU, so the host copy is
 *                           what other ranks, CPU tasks, readers and the flush get. The exception is a follower
 *                           that writes the data, only has GPU chores and is on the rank of the run: it takes the
 *                           data from the device, and its own PARSEC_PUSHOUT decides what happens next.
 *                       The runtime delimits a run with empty tasks placed on its rank: a prologue before the first
 *                       ATOMIC_WRITE task that follows PARSEC_INPUT tasks, and an epilogue after the last one, before
 *                       the first task of any other access type (wherever it is placed), before an ATOMIC_WRITE task
 *                       on another rank, and before the flush, unless the flush finds the data where the run left
 *                       it (a CPU-only run on the owner, after a writer that was on the owner too). The epilogue is
 *                       the last writer of the data, so whatever follows gets it from the rank where the run
 *                       executed, and it executes on the device of the run.
 *  The access types above all live in a single field (PARSEC_GET_OP_TYPE) and exactly one of them must be
 *  given per parameter: they are values of that field, not bits to combine, and any other value (for example
 *  PARSEC_INPUT | PARSEC_ATOMIC_WRITE) is rejected. PARSEC_INOUT already names the read-write access.
 *  The flags below are separate bits and are the ones meant to be OR-ed with an access type.
 *
 *  PARSEC_AFFINITY:     Indicates where to place a task. This flag should be provided with a data and the
 *                       runtime will place the task in the rank where the data, this flag was provided with,
 *                       resides.
 *  PARSEC_DONT_TRACK:   This flag indicates to the runtime to not track any dependency associated with the
 *                       data this flag was provided to.
 *
 *  Lower 16 bits:       Index (arbitrary value) for different REGIONS to express more specific dependency.
 *                       Regions indices are user provided and must be mutually exclusive for the tile.
 */
typedef enum { PARSEC_INPUT =      0x100000, /* READ               */
               PARSEC_OUTPUT =     0x200000, /* WRITE              */
               PARSEC_INOUT =      0x300000, /* READ | WRITE       */
               PARSEC_ATOMIC_WRITE=0x600000, /* WRITE | UNORDERED  */
               PARSEC_SCRATCH =    0x800000,
               PARSEC_VALUE =      0x900000,
               PARSEC_REF =        0xa00000,
               PARSEC_GET_OP_TYPE =0xf00000, /* MASK: not an actual value, used to filter the relevant enum values */
               PARSEC_NOT_A_FLOW  =0x800000, /* MASK: not an actual value, set on every access type above that does
                                              * not name a data flow */
               PARSEC_AFFINITY    =1<<16, /* Data affinity */
               PARSEC_DONT_TRACK  =1<<17, /* Drop dependency tracking */
               PARSEC_PUSHOUT     =1<<18, /* Push GPU data back to CPU */
               PARSEC_PULLIN      =1<<19, /* Pull data on the CPU */
               PARSEC_PROFILE_INFO=1<<24, /* Mark this VALUE (error if not value) to be saved as info in the profile of this task --
                                           * !! Warning: a string with the info name is expected as the next argument,
                                                and this parameter is not allowed in the insert_task without task class */
               PARSEC_GET_OTHER_FLAG_INFO=0x10f0000, /* MASK: not an actual value, used to filter the relevant enum values */
               PARSEC_GET_REGION_INFO=0xffff /* MASK: not an actual value, used to filter the relevant enum values */
             } parsec_dtd_op_t;
typedef enum { PASSED_BY_REF=-2,
               PARSEC_DTD_ARG_END=-1,
               PARSEC_DTD_EMPTY_FLAG=0
             } parsec_dtd_size_t;

typedef struct {
    parsec_dtd_op_t op;
    long            size;
    char *          profile_info;
} parsec_dtd_param_t;

typedef struct parsec_dtd_task_class_s  parsec_dtd_task_class_t;

/**
 * @brief Attach an Arena Datatype for DTD
 * @details Create a new unique Arena Datatype identifier,
 *    @id, and a sets it in the pre-allocated Datatype; Associates the new Arena
 *    Datatype with the context @p ctx and the unique id @p id.
 *    This function is thread-safe per context, but not
 *    thread-safe if called in parallel on the same context.
 *
 * @param ctx the context in which the arena datatype exists.
 * @param adt the Arena Datatype to attach, the adt must already be constructed
 * @param id Ignored as input. As output: the unique ID assigned
 *    to this Arena Datatype.
 * @return PARSEC_SUCCESS, or PARSEC_ERR_OUT_OF_RESOURCE if the adt was
 * not attached (e.g. no more memory or too many arena datatypes created
 *    within this context.) id and adt are untouched if an error is returned.
 */
int parsec_dtd_attach_arena_datatype(parsec_context_t *ctx, parsec_arena_datatype_t *adt, int *id);

/**
 * @brief detach the Arena Datatype from its association to the
 *    unique identifier
 * @details This function is only valid if @p id is the unique
 *    identifier associated to an Arena Datatype in @p ctx. This
 *    function detaches the Arena Datatype from its association with the
 *    identifier. The Arena Datatype is not freed.
 * @param ctx the context in which the Arena Datatype exists
 * @param id the unique identifier of the Arena Datatype to release
 * @return The detached Arena Datatype in case of success, or NULL if
 * there was an error.
 */
parsec_arena_datatype_t *parsec_dtd_detach_arena_datatype(parsec_context_t *ctx, int id);

/**
 * @brief returns the Arena Datatype associated with this identifier
 *    in this context
 * @details This function is thread-safe as long as the Arena Datatype
 *    associated with this @p id in this @p ctx is not detached in parallel.
 * @param ctx the context in which the Arena Datatype exists
 * @param id the unique identifier of the Arena Datatype
 * @return the existing Arena Datatype, or NULL if there was an
 *    error.
 */
parsec_arena_datatype_t *parsec_dtd_get_arena_datatype(parsec_context_t *ctx, int id);

/**
 * @brief detach and free the Arena Datatype associated with this identified,
 * and the free the type assigned to the Arena Datatype
 * @details This is a convenience function that detach and free the Arena
 *   Datatype, and free its internal members (i.e., the arena, the opaque_dtt).
 *   In some circumstances (e.g., persistent datatypes) calling this function
 *   is not appropriate as it also free the datatype. In this case users should
 *   call parsec_dtd_detach_arena_datatype and parsec_arena_datatype_destruct
 *   themselves instead.
 * @param ctx the context in which the Arena Datatype exists
 * @param id the unique identifier of the Arena Datatype
 * @return PARSEC_SUCCESS or PARSEC_ERR_VALUE_OUT_OF_BOUNDS if the id is
 *   invalid.
 */
int parsec_dtd_free_arena_datatype(parsec_context_t *ctx, int id);

/**
 * Users can use this two variables to control the sliding window of task insertion.
 * This is set using a default number or the number set by the mca_param.
 * The command line to set the value of window size and threshold size are:
 * "-- --mca parsec_dtd_window_size 4000 --mca parsec_dtd_threshold_size 2000"
 * This will set the window size to be 4000 tasks. This means the main thread
 * will insert 4000 tasks and then retire from it and join the workers.
 * The parsec_dtd_threshold_size indicates the number of tasks, reaching which
 * the main thread will resume inserting tasks again.
 * The threshold should always be smaller than the window size.
 */
extern int parsec_dtd_window_size;
extern int parsec_dtd_threshold_size;


typedef struct parsec_dtd_tile_s         parsec_dtd_tile_t;
typedef struct parsec_dtd_task_s         parsec_dtd_task_t;
typedef struct parsec_dtd_taskpool_s     parsec_dtd_taskpool_t;

/**
 * Hard limit on the number of parameters a task inserted with DTD
 * can take
 */
#define PARSEC_DTD_MAX_PARAMS 64

/**
 * Function pointer typeof  kernel pointer passed as parameter to insert_function().
 * This is the prototype of the function in which the actual operations of each task
 * is implemented by the User. The actual computation will be performed in functions
 * having this prototype.
 * 1. parsec_execution_stream_t *
 * 2. parsec_task_t * -> this gives access to the actual task the User inserted
 *                                    using this interface.
 * This function should return one of the following:
 *  PARSEC_HOOK_RETURN_DONE    : This execution succeeded
 *  PARSEC_HOOK_RETURN_AGAIN   : Reschedule later
 *  PARSEC_HOOK_RETURN_NEXT    : Try next variant [if any]
 *  PARSEC_HOOK_RETURN_DISABLE : Disable the device, something went wrong
 *  PARSEC_HOOK_RETURN_ASYNC   : The task is outside our reach, the completion will
 *                               be triggered asynchronously.
 *  PARSEC_HOOK_RETURN_ERROR   : Some other major error happened
 *
 */
typedef parsec_hook_return_t (parsec_dtd_funcptr_t)(parsec_execution_stream_t *, parsec_task_t *);

/**
 * This function is used to retrieve the parameters passed during insertion of a
 * task. The unpacked outputs must be passed in the same order as the insertion
 * or task-class parameters.
 *
 * A data parameter is unpacked as a pointer to the copy held by the device the
 * task is running on, so the same body source works on the host and on an
 * accelerator without going through parsec_dtd_get_dev_ptr().
 *
 * There is no way to unpack individual parameters. e.g. If user wants to unpack the 3rd parameter only, they have to
 * unpack at least the first three to maintain the order in which whey were inserted. However user can unpack
 * a partial amount of parameters. Source code including this header can simply
 * stop passing output arguments after the last parameter it needs; the macro
 * below appends the required terminator. Code that calls the exported function
 * symbol directly must pass (void *)0 as the last output argument when unpacking a
 * prefix.
 *
 *  ******* THE ORDER IN WHICH THE PARAMETERS WERE PASSED DURING INSERTION NEEDS TO BE *******
 *                              STRICTLY FOLLOWED WHILE UNPACKING
 */
void
parsec_dtd_unpack_args( parsec_task_t *this_task, ... );

#define parsec_dtd_unpack_args(this_task, ...) \
    (parsec_dtd_unpack_args)((this_task), ##__VA_ARGS__, (void *)0)

/**
 * The following macro is very specific to two dimensional matrix.
 * The parameters to pass to get pointer to data
 * 1. parsec_data_collection_t *
 * 2. m (coordinates of the data in the matrix)
 * 3. n (coordinates of the data in the matrix)
 */
#define PARSEC_DTD_TILE_OF(DC, I, J) \
    parsec_dtd_tile_of(&(__dc##DC->super.super), (&(__dc##DC->super.super))->data_key(&(__dc##DC->super.super), I, J))

/**
 * This macro is for any type of data. The user needs to provide the
 * data-descriptor and the key. The dc and the key will allow us
 * to uniquely identify the data a task is supposed to use.
 */
#define PARSEC_DTD_TILE_OF_KEY(DC, KEY) \
    parsec_dtd_tile_of(DC, KEY)

/**
 * Returns the tile belonging to data collection dc from its key
 */
parsec_dtd_tile_t *
parsec_dtd_tile_of( parsec_data_collection_t *dc, parsec_data_key_t key );

/**
 * Returns a new (empty) tile ...
 */
parsec_dtd_tile_t * parsec_dtd_tile_new(parsec_taskpool_t *dtd_tp, int rank);

/**
 * Thread-safety contract for DTD insertion.
 *
 * A DTD taskpool may be fed by multiple producer threads once all task classes
 * used by those producers have been created, fully configured with chores, and
 * registered in the taskpool. Task-class creation, direct-insert first use that
 * auto-creates a task class, chore addition, and task-class release/destruction
 * must be serialized by the application.
 *
 * Concurrent producers must also follow the DTD tile contract. Tile handle
 * creation and lookup for a data collection must be externally serialized while
 * the data collection's DTD tile table can be mutated. This includes
 * `parsec_dtd_tile_of()`, `PARSEC_DTD_TILE_OF()`, and `PARSEC_DTD_TILE_OF_KEY()`
 * calls for handles that might not already exist.
 *
 * Once the relevant tile handles have been created, producer threads may insert
 * tasks concurrently only if they use disjoint DTD tile sets, or if the
 * application otherwise serializes every operation that can touch the same DTD
 * tile. Flushes are tile operations too: they must be serialized with task
 * insertion for the same tile. A safe parallel pattern is to create all task
 * classes and tile handles in a serialized setup phase, then let producer
 * threads insert tasks over pre-created disjoint tile sets.
 */

/**
 * Using this function users can insert task in PaRSEC
 * 1. The parsec taskpool (parsec_dtd_taskpool_t *)
 * 2. The function pointer which will be executed as the "real computation task" being inserted.
 *    This function should include the actual computation the user wants to perform on the data.
 * 3. The priority of the task, if not sure user should provide 0.
 * 4. The name of the task.
 * 5. Variadic type parameter. User can pass any number of parameters. The runtime will pack the
 *    parameters and attach them to the task they belong to. User can later use unpacking
 *    function provided to get access to the parameters.
 *    Each parameter to pass to a task should be expressed in the form of a triplet. e.g
 *
 *    1.      sizeof(int),             &uplo,                           VALUE,
 *
 *         (size in bytes),    (pointer to the variable),        (VALUE will result in the value
 *                                                                of the variable "uplo" to be copied)
 *
 *    2.  sizeof(double) * 100,         NULL,                          SCRATCH,
 *
 *         (size in bytes),    (memory of specified size         (runtime will allocate memory
 *                              will be allocated, no pointer     requested by the first of the trio)
 *                              needs to be passed),
 *
 *                                              /
 *
 *         sizeof(double *),           &pointer_to_double,             SCRATCH,
 *
 *          (size in bytes),    (the pointer of the pointer       (runtime will copy the address of
 *                               variable we want to pass to the   the pointer which the task can later
 *                               task. This pointer will be        retrieve)
 *                               copied),
 *
 *
 *    3.    PASSED_BY_REF,         PARSEC_DTD_TILE_OF(dc, i, j),       PARSEC_INOUT/PARSEC_INPUT/PARSEC_OUTPUT,  /
 *                                 PARSEC_DTD_TILE_OF_KEY(dc, key),    PARSEC_INOUT | REGION_INFO, /
 *                                                                     PARSEC_INOUT | PARSEC_AFFINITY/PARSEC_DONT_TRACK, /
 *                                                                     PARSEC_INOUT | PARSEC_REGION_INFO | PARSEC_AFFINITY/PARSEC_DONT_TRACK,
 *
 *          (To specify we        (We call tile_of with            (First shows the essential flag
 *           are passing only      data-descriptor and either       PARSEC_INPUT/PARSEC_INOUT/PARSEC_OUTPUT to indicate the type
 *           reference of data),   a key or indices in a 2D         of operation the task will be performing
 *                                 matrix),                         on the data. The other flags are combined
 *                                                                  with this flag. REGION_INFO states the index
 *                                                                  of parsec_dtd_arenas array this data belongs
 *                                                                  to. AFFINITY flag is a must in distributed
 *                                                                  environment. This is the only way for the runtime
 *                                                                  to place a task in the process grid. It must be
 *                                                                  provided with only one data indicating to place
 *                                                                  the task in the rank the data resides. If
 *                                                                  this flag is provided with multiple data, the
 *                                                                  task is placed in the rank where the last data
 *                                                                  in order is situated)
 *
 *      *******  THIS PARAMETER MUST BE PROVIDED *******
 *      4. "0" indicates the end of parameter list. This should always be the last parameter.
 *
 * Direct insertion is intended for low-volume control tasks, examples, and
 * prototyping. Performance-sensitive DTD applications should pre-create
 * explicit task classes, register their chores, and insert tasks with
 * `parsec_dtd_insert_task_with_task_class()` so the hot path does not repeat
 * the direct-insert class discovery and vararg metadata setup.
 *
 * For direct insertion, `device_type` must name exactly one concrete CPU/GPU
 * device type supported by the taskpool. Device masks are only accepted by
 * `parsec_dtd_insert_task_with_task_class()`, where they select among concrete
 * chores already registered on the task class.
 *
 */
void
parsec_dtd_insert_task(parsec_taskpool_t  *tp,
                       parsec_dtd_funcptr_t *fpointer, int priority,
                       int device_type,
                       const char *name_of_kernel, ...);

/**
 * Return pointer on the device pointer associated with the i-th flow
 * of `this_task`.
 *
 * @deprecated parsec_dtd_unpack_args() now hands out the very same pointer, so
 * bodies that unpack their flows have no reason to call this. Existing callers
 * keep working unchanged, but this function is scheduled for removal in a near
 * future release; unpack the flow instead.
 **/
void*
parsec_dtd_get_dev_ptr(parsec_task_t *this_task, int i);

/**
 * Return the start of the block holding the by-value parameters
 * (PARSEC_VALUE, PARSEC_REF and PARSEC_SCRATCH) of `this_task`.
 *
 * The parameters sit in that block in declaration order. Each one starts on a
 * sizeof(void *) boundary, and occupies the number of bytes declared for it in
 * parsec_dtd_create_task_class(), so a parameter smaller than a pointer is
 * followed by padding up to the next boundary. The block itself is aligned on
 * sizeof(void *), which makes every parameter at least that aligned. The block
 * lives as long as the task; it belongs to the task alone, so a body may write
 * to it.
 *
 * This lets a body read its parameters where they already are instead of
 * copying them out one at a time with parsec_dtd_unpack_args(). Doing so
 * means the body has to know the layout, which is only reasonable if the
 * same declaration produced both the task class and the reading code:
 * see parsec/interfaces/dtd/dtd_task_class_decl.h.
 *
 * Returns NULL for a task with no by-value parameters, and for a remote
 * task, which carries no value block at all.
 **/
void*
parsec_dtd_task_values(parsec_task_t *this_task);

/**
 * Return the data of flow `flow_index` of `this_task`, counting only the data
 * flows (PARSEC_INPUT, PARSEC_OUTPUT, PARSEC_INOUT) in declaration order, so
 * the first flow is 0 whatever the by-value parameters around it.
 *
 * This is the copy that lives on the device the task was scheduled on, which
 * is also what parsec_dtd_unpack_args() hands out: a body written against it
 * serves a host and an accelerator chore alike.
 **/
void*
parsec_dtd_task_flow_ptr(const parsec_task_t *this_task, int flow_index);

/**
 * This function behaves exactly like parsec_dtd_insert_task()
 * except it does not insert the task in PaRSEC and just returns it.
 * Users will need to use parsec_insert_dtd_task() to insert the task.
 * `device_type` follows the same direct-insertion contract as
 * parsec_dtd_insert_task(): exactly one concrete CPU/GPU device type.
 */
parsec_task_t *
parsec_dtd_create_task(parsec_taskpool_t  *tp,
                       parsec_dtd_funcptr_t *fpointer, int priority,
                       int device_type,
                       const char *name_of_kernel, ...);

/**
 * This function allows users to insert a properly formed DTD task in
 * PaRSEC.
 */
void
parsec_insert_dtd_task(parsec_task_t *this_task);

/**
 * Initialize DTD dependency tracking before using a collection, and finalize
 * it before destroying the collection. Device memory registration is separate:
 * the application calls parsec_data_collection_register_memory() with the
 * local allocation size before device use and parsec_data_collection_unregister_memory()
 * after all users finish, before freeing the storage.
 */
void
parsec_dtd_data_collection_init( parsec_data_collection_t *dc );

void
parsec_dtd_data_collection_fini( parsec_data_collection_t *dc );

/**
 * This function create and returns a PaRSEC DTD taskpool. The
 * taskpool is not associated with any context, contains no
 * tasks, and has no callback associated with.
 */
parsec_taskpool_t*
parsec_dtd_taskpool_new(void);

/**
 * This function flushes a specific data,
 * it indicates to the engine that this data
 * will no longer be used by any further tasks.
 * This indication optimizes the reuse of memory
 * related to that piece of data. This also
 * results in transmission of the last version of
 * data from the rank that last edited it
 * to the rank that owns it. So we end up with the
 * same data distribution as we started with.
 * The tile of a data can be acquired using the
 * PARSEC_DTD_TILE_OF or PARSEC_DTD_TILE_OF_KEY macro.
 * To ensure consistent and correct behavior, user
 * must wait on the taskpool before inserting
 * new task using this data after the flush.
 * After the wait, the host tile and all application-supplied accelerator
 * buffers attached to it on the owning rank hold the final value. Cached
 * runtime copies need not be refreshed. If the application modifies any
 * of its buffers after the wait, call parsec_data_mark_modified(data, device)
 * before submitting new users of the tile.
 */
int
parsec_dtd_data_flush( parsec_taskpool_t   *tp,
                       parsec_dtd_tile_t *tile );

/**
 * This function flushes all the data of a dc(data collection).
 * This function must be called for all dc(s) before
 * parsec_context_wait() is called.
 * The same rules as parsec_dtd_data_flush() apply to application writes.
 */
int
parsec_dtd_data_flush_all( parsec_taskpool_t *tp,
                           parsec_data_collection_t  *dc );

/**
 * This function returns the taskpool a task belongs to.
 */
parsec_taskpool_t *
parsec_dtd_get_taskpool(parsec_task_t *this_task);

/**
 * This function allows explicit dequeue of a taskpool.
 * Taskpools are automatically dequeued in parsec_context_wait()
 */
int
parsec_dtd_dequeue_taskpool(parsec_taskpool_t *tp);

parsec_task_class_t*
parsec_dtd_create_task_class( parsec_taskpool_t *__tp,
                              const char* name,
                              ... );

parsec_dtd_task_class_t *
parsec_dtd_create_task_classv(const char *name,
                              int nb_params,
                              const parsec_dtd_param_t *params);

void
parsec_dtd_task_class_release(parsec_taskpool_t *tp, parsec_task_class_t *tc );

/**
 * Add one concrete chore to a DTD task class.
 *
 * `device_type` must name exactly one CPU/GPU device type, and that device type
 * must be available in the taskpool. Device masks are task-insertion filters,
 * not chore definitions.
 */
int parsec_dtd_task_class_add_chore(parsec_taskpool_t *tp,
                                    parsec_task_class_t *tc,
                                    int device_type,
                                    void *function);

/**
 * Insert a task using an explicit task class.
 *
 * Here `device_type` may be a mask: it selects among the concrete chores already
 * registered on `tc` with parsec_dtd_task_class_add_chore().
 */
void
parsec_dtd_insert_task_with_task_class(parsec_taskpool_t *tp,
                                       parsec_task_class_t *tc, int priority,
                                       int device_type,
                                       ...);

/**
 * @defgroup DTD_GRAPH DTD record and replay
 * @ingroup DTD_INTERFACE
 *
 * Record a sequence of DTD insertions once, resolve its dependencies once, and
 * launch the whole set of tasks again with a single call, without paying the
 * insertion cost a second time. See docs/design/dtd-record-replay.md.
 *
 * Usage:
 * @code
 *   parsec_dtd_graph_begin_capture(tp);
 *   parsec_dtd_insert_task(tp, ...);          // recorded, not executed
 *   parsec_dtd_insert_task(tp, ...);
 *   parsec_dtd_graph_end_capture(tp, &graph);
 *
 *   for(iteration ...) {
 *       parsec_dtd_graph_launch(graph);       // all tasks, one call
 *       parsec_taskpool_wait(tp);
 *   }
 *   parsec_dtd_graph_destroy(graph);
 * @endcode
 *
 * Current restrictions (see the design document for the rationale):
 *  - the tasks of the graph run on the CPU or on GPUs, on one process or on several. The device
 *    of a task is chosen when it executes, at every launch. As for a sequence that is inserted,
 *    PARSEC_PUSHOUT is required on a task whose data is next used by the host or by a task on
 *    another rank (the activation is sent from the host copy). A graph over several ranks that
 *    has PARSEC_ATOMIC_WRITE runs on GPUs is not covered;
 *  - on several processes every rank records the same sequence, as it has to insert it, and
 *    keeps what concerns it: its tasks, and what it receives or sends for them. The ranks must
 *    launch the graph the same number of times, in the same order relative to the other graphs
 *    of the taskpool, as the identifiers of the tasks that the activations carry come from the
 *    launches. A tile that is written away from its owner has to be flushed inside the capture
 *    for the data to come back at every launch, the way it does for a sequence that is
 *    inserted. Tiles can only be renamed by tiles of the same owner; the tasks that have the
 *    label of an update are found on the ranks that run them, and a rank that does not run
 *    any has nothing to update (it is not an error). parsec_dtd_graph_nb_tasks() and the indexes
 *    of the tasks count what runs on the rank;
 *  - the taskpool must be quiescent (no task in flight) when capture begins,
 *    and no task using the same tiles may be inserted while a launch is
 *    running;
 *  - capture is driven by a single thread, and tasks must not be inserted
 *    from within a task body while capturing;
 *  - what a launch works on can be changed between launches, within limits
 *    that keep the recorded dependencies valid: the value or the reference
 *    parameters of tasks the caller labeled while recording
 *    (parsec_dtd_graph_set_next_label(), parsec_dtd_graph_set_value(),
 *    parsec_dtd_graph_set_reference()), and the tiles, by renaming them all at
 *    once (parsec_dtd_graph_rebind_tiles()). Which tasks run, in which order
 *    and on which flows cannot change. Priorities are the ones the tasks were
 *    inserted with until parsec_dtd_graph_assign_priorities() is called;
 *  - a task may not name the same tile in two of its flows;
 *  - PARSEC_ATOMIC_WRITE flows are captured with the ordering of a regular insertion: the
 *    members of a run are not ordered among themselves, and the empty tasks that delimit the
 *    run are recorded as tasks of the graph (they count in parsec_dtd_graph_nb_tasks()). Only
 *    the CPU is supported for now;
 *  - a data flush issued while capturing (parsec_dtd_data_flush(),
 *    parsec_dtd_data_flush_all()) is recorded as a node of the graph: it runs
 *    at every launch, ordered after all the previous users of the tile by the
 *    usual data dependencies. The tile leaves the data collection at capture
 *    time, no later task may use it, and the graph keeps it alive until it is
 *    destroyed. A flush of a tile the graph never touched is the regular
 *    flush and runs immediately;
 *  - tiles flushed outside the capture must not be launched again; the
 *    taskpool must not be freed with a graph attached (leftover graphs are
 *    destroyed with the taskpool).
 * @{
 */

/** Opaque handle on a recorded set of DTD tasks. */
typedef struct parsec_dtd_graph_s parsec_dtd_graph_t;

/**
 * Start recording. From now on, until parsec_dtd_graph_end_capture(), every
 * task inserted into @p tp is recorded in the graph instead of being
 * scheduled.
 *
 * @return PARSEC_SUCCESS, PARSEC_ERR_BAD_PARAM if @p tp is not a DTD taskpool
 *         attached to a context, PARSEC_ERR_EXISTS if a capture is already in
 *         progress, PARSEC_ERR_NOT_SUPPORTED in a multi-process run.
 */
int parsec_dtd_graph_begin_capture(parsec_taskpool_t *tp);

/**
 * Stop recording, resolve the dependencies between the recorded tasks and
 * return the graph in @p graph. Nothing has been executed at this point.
 *
 * @return PARSEC_SUCCESS, or PARSEC_ERR_BAD_PARAM if no capture is in progress.
 */
int parsec_dtd_graph_end_capture(parsec_taskpool_t *tp, parsec_dtd_graph_t **graph);

/**
 * Schedule every task of the graph. The caller then waits on the taskpool
 * (parsec_taskpool_wait) exactly as it would after inserting the same tasks.
 * The graph can be launched again once that wait has returned.
 *
 * @return PARSEC_SUCCESS, PARSEC_ERR_BAD_PARAM for an invalid graph, or
 *         PARSEC_ERR_EXISTS if the previous launch has not completed.
 */
int parsec_dtd_graph_launch(parsec_dtd_graph_t *graph);

/**
 * Release the graph and the tasks it holds. It must not be running.
 */
int parsec_dtd_graph_destroy(parsec_dtd_graph_t *graph);

/**
 * Give a label to the next task recorded, so that its parameters can be
 * changed later without knowing where it ended up in the graph. Several tasks
 * may carry the same label, they are then updated together. A label applies to
 * one task only: set it again for the next one. A data flush recorded on the way
 * does not take it. Any value but INT64_MIN is accepted.
 *
 * @return PARSEC_SUCCESS, or PARSEC_ERR_BAD_PARAM if no capture is in progress
 *         on @p tp or the label is not valid.
 */
int parsec_dtd_graph_set_next_label(parsec_taskpool_t *tp, int64_t label);

/**
 * Change the value of a PARSEC_VALUE argument of every task labeled @p label.
 * @p param_index is the position of the argument in the insertion call, tiles
 * included, counting from 0: the same position parsec_dtd_unpack_args() uses.
 * The new value must have the size of the one recorded. Nothing is changed
 * unless all the tasks accept it.
 *
 * @param[out] nb_updated  if not NULL, the number of tasks changed
 * @return PARSEC_SUCCESS, PARSEC_ERR_BAD_PARAM (invalid graph, value, position,
 *         size, or the argument is not a PARSEC_VALUE), PARSEC_ERR_NOT_FOUND (no
 *         task has this label) or PARSEC_ERR_EXISTS (the graph is running).
 */
int parsec_dtd_graph_set_value(parsec_dtd_graph_t *graph, int64_t label, int param_index,
                               const void *value, size_t size, int *nb_updated);

/**
 * Same for a PARSEC_REF argument: the tasks labeled @p label get a new
 * pointer. The caller keeps the memory alive for as long as the graph can be
 * launched.
 */
int parsec_dtd_graph_set_reference(parsec_dtd_graph_t *graph, int64_t label, int param_index,
                                   void *reference, int *nb_updated);

/**
 * Rename tiles: from the next launch on, every task of the graph that used
 * from[i] uses to[i]. The dependencies are the recorded ones, so the mapping
 * must keep them true: it has to be a renaming of the tiles of the graph.
 *   - every from[i] is a tile of the graph, named once;
 *   - the to[i] are all different;
 *   - a to[i] that is a tile of the graph is also one of the from[j], which
 *     allows to swap tiles (ping-pong buffers); a to[i] that the graph does not
 *     use is free to take the place;
 *   - none of the tiles was flushed, in or out of the graph.
 * The new tiles must hold data of the type the flows were recorded with. Nothing
 * is changed unless the whole mapping is accepted. The graph takes a reference
 * on the tiles that come in and gives back one on those that leave.
 *
 * @return PARSEC_SUCCESS, PARSEC_ERR_BAD_PARAM (invalid graph or mapping),
 *         PARSEC_ERR_NOT_FOUND (a from[i] is not used by the graph) or
 *         PARSEC_ERR_EXISTS (the graph is running).
 */
int parsec_dtd_graph_rebind_tiles(parsec_dtd_graph_t *graph, int count,
                                  parsec_dtd_tile_t *const from[], parsec_dtd_tile_t *const to[]);

/** Number of tasks recorded in the graph; on several ranks, the ones that run on this rank. */
int parsec_dtd_graph_nb_tasks(const parsec_dtd_graph_t *graph);

/** Number of dependencies (edges) between recorded tasks. */
int parsec_dtd_graph_nb_edges(const parsec_dtd_graph_t *graph);

/**
 * Cost of a recorded task, in whatever unit the caller prefers (nanoseconds,
 * flops, ...), as long as it is the same for every task. It may look at the
 * task class and at the parameters of the task. A negative value counts as 0.
 */
typedef int32_t (*parsec_dtd_graph_cost_fn_t)(const parsec_task_t *task, void *cost_arg);

/**
 * Drive the schedule along the critical path: every task gets, on top of the
 * priority it was inserted with, the length of the longest chain of tasks that
 * starts with it, so that the tasks that hold up the most work run first. The
 * chain follows every dependency, including the ones that only order a write
 * after the reads of the previous value.
 *
 * It can be called as often as needed, it always starts from the priorities
 * the tasks were inserted with. When the longest chain does not fit in a
 * priority all the lengths are scaled down together, which keeps their order.
 *
 * @param[in]  graph          a finished graph that is not running
 * @param[in]  cost           cost of each task, NULL to count every task as 1
 * @param[in]  cost_arg       handed back to @p cost
 * @param[out] critical_path  if not NULL, length of the longest chain, in the
 *                            unit of @p cost and before any scaling
 * @return PARSEC_SUCCESS, PARSEC_ERR_BAD_PARAM for an invalid graph, or
 *         PARSEC_ERR_EXISTS if the graph is running.
 */
int parsec_dtd_graph_assign_priorities(parsec_dtd_graph_t *graph,
                                       parsec_dtd_graph_cost_fn_t cost, void *cost_arg,
                                       int64_t *critical_path);

/**
 * Time the tasks of the following launches, from the moment their input is
 * ready to the moment their body is done. The last duration of every task is
 * kept. A task that declines (PARSEC_HOOK_RETURN_AGAIN) is charged the time it
 * waited to be run again. Timing costs two clock reads per task.
 *
 * @return PARSEC_SUCCESS, PARSEC_ERR_BAD_PARAM for an invalid graph,
 *         PARSEC_ERR_EXISTS if the graph is running.
 */
int parsec_dtd_graph_set_timing(parsec_dtd_graph_t *graph, int enable);

/**
 * Same as parsec_dtd_graph_assign_priorities() with the durations measured by
 * the last launch (see parsec_dtd_graph_set_timing()) as costs. Typical use:
 * time one launch, assign, and keep launching.
 *
 * @param[out] critical_path_ns  if not NULL, length of the longest chain in
 *                               nanoseconds, before any scaling
 * @return PARSEC_SUCCESS, PARSEC_ERR_BAD_PARAM for an invalid graph,
 *         PARSEC_ERR_EXISTS if the graph is running, or PARSEC_ERR_NOT_FOUND
 *         if some task has never been timed.
 */
int parsec_dtd_graph_assign_priorities_from_timing(parsec_dtd_graph_t *graph,
                                                   int64_t *critical_path_ns);

/**
 * What a task cost the last times it ran, and where. All of it is measured by the runtime while
 * the launches go (see parsec_dtd_graph_set_profiling()), none of it is a prediction.
 */
typedef struct parsec_dtd_graph_task_profile_s {
    /** From the moment a stream picked the task up to the moment its body was done, in
     *  nanoseconds, in the last launch that ran it: on a device that includes the time the inputs
     *  took to get there. -1 if the task never ran with profiling on. */
    int64_t duration_ns;
    /** The same, averaged over the launches that ran with profiling on. */
    int64_t mean_duration_ns;
    /** From the moment the last dependency of the task was satisfied to the moment a stream picked
     *  it up: how long it waited for a free resource. */
    int64_t wait_ns;
    /** When a stream picked the task up, and when its body was done, in the last launch, counted
     *  from the call to parsec_dtd_graph_launch(). They give the timeline of the launch: what ran
     *  at the same time, and, on a device that takes one task after the other, how long each one
     *  really took, which duration_ns does not tell as it contains the wait behind the others. */
    int64_t start_offset_ns;
    int64_t end_offset_ns;
    /** Bytes of the data the task reads (its INPUT and INOUT flows). */
    int64_t bytes_in;
    /** Of them, the bytes whose latest version was not on the device the task ran on when it
     *  started, so that they had to be brought there. */
    int64_t bytes_moved;
    /** Of the inputs, the bytes that came from another rank in the last launch. */
    int64_t bytes_received;
    /** Bytes of the data the task writes (its OUTPUT and INOUT flows). */
    int64_t bytes_out;
    /** Launches counted in mean_duration_ns. */
    int32_t nb_runs;
    /** Device the task ran on in the last launch: 0 for the cores of the host, -1 if it never ran. */
    int32_t device_index;
    /** Its type, one of the PARSEC_DEV_* values, 0 if the task never ran. */
    int32_t device_type;
    /** Execution stream that completed the task in the last launch: the core for a task on the host,
     *  the thread that drives the device for one on an accelerator. -1 if it never ran. */
    int32_t thread_id;
} parsec_dtd_graph_task_profile_t;

/**
 * Track what the tasks cost in the following launches, to hand it to whatever decides where and
 * when to run them: the duration of the tasks, the device and the stream they ran on, how long they
 * waited, and the data they moved. It is meant for an optimizer that works on the graph between two
 * launches, but it only collects: nothing is changed by it, and a graph without it pays nothing.
 * Turning it on also turns the timing of parsec_dtd_graph_set_timing() on, so that the measured
 * durations can be used for the priorities as well. Costs a few clock reads and a few writes per
 * task, on the thread that runs it.
 *
 * What was measured is kept when profiling is turned off, and added to when it is turned on again.
 *
 * @return PARSEC_SUCCESS, PARSEC_ERR_BAD_PARAM for an invalid graph,
 *         PARSEC_ERR_EXISTS if the graph is running.
 */
int parsec_dtd_graph_set_profiling(parsec_dtd_graph_t *graph, int enable);

/**
 * Forget what was measured: the counts, the means and the last values, for every task.
 *
 * @return PARSEC_SUCCESS, PARSEC_ERR_BAD_PARAM for an invalid graph,
 *         PARSEC_ERR_EXISTS if the graph is running, or PARSEC_ERR_NOT_FOUND if profiling was
 *         never turned on.
 */
int parsec_dtd_graph_reset_profile(parsec_dtd_graph_t *graph);

/**
 * What a task cost, as measured by the launches that ran with profiling on. The tasks are
 * numbered as for parsec_dtd_graph_get_task_priority(): those of this rank, in the order they
 * were recorded.
 *
 * @return PARSEC_SUCCESS, PARSEC_ERR_BAD_PARAM for an invalid graph or index,
 *         PARSEC_ERR_EXISTS if the graph is running, or PARSEC_ERR_NOT_FOUND if profiling was
 *         never turned on.
 */
int parsec_dtd_graph_get_task_profile(parsec_dtd_graph_t *graph, int task_index,
                                      parsec_dtd_graph_task_profile_t *profile);

/** What a recorded task is, to put its profile in context. */
typedef struct parsec_dtd_graph_task_description_s {
    const char *name;        /**< name of its task class */
    int32_t     nb_flows;    /**< flows of the task */
    int32_t     priority;    /**< the one it is launched with */
    int64_t     label;       /**< the label it was given, INT64_MIN if it has none */
    int32_t     device_types;/**< types of device it can run on, a mask of PARSEC_DEV_* */
    int32_t     pinned_device;/**< device it is pinned to, see parsec_dtd_graph_set_task_device(), or -1 */
} parsec_dtd_graph_task_description_t;

/**
 * @return PARSEC_SUCCESS, PARSEC_ERR_BAD_PARAM for an invalid graph or index.
 */
int parsec_dtd_graph_get_task_description(const parsec_dtd_graph_t *graph, int task_index,
                                          parsec_dtd_graph_task_description_t *description);

/** A dependency of a task on the one that precedes it. */
typedef struct parsec_dtd_graph_dependency_s {
    int32_t successor;       /**< the task that depends on it, numbered as above */
    int32_t carries_data;    /**< non-zero if the successor takes data from the task, zero if it
                              *   only has to wait for it */
    int32_t flow;            /**< flow of the task the data comes from, if carries_data */
    int32_t successor_flow;  /**< flow of the successor that takes it, if carries_data */
    int64_t bytes;           /**< size of the data it carried in the last launch with profiling on,
                              *   0 if it carries none or has not been measured */
} parsec_dtd_graph_dependency_t;

/**
 * The dependencies that leave a task towards the tasks of this rank. What the task sends to other
 * ranks is not part of them.
 *
 * @param[out] dependencies  room for @p capacity of them, may be NULL to only count
 * @return the number of dependencies of the task, which can be more than @p capacity, or a
 *         negative PARSEC_ERR_* value for an invalid graph or index.
 */
int parsec_dtd_graph_get_dependencies(const parsec_dtd_graph_t *graph, int task_index,
                                      int capacity, parsec_dtd_graph_dependency_t *dependencies);

/**
 * Pin a task to a device: at the following launches the task runs there instead of on the device the
 * runtime would have chosen. This is how an optimizer applies a placement it computed from the profile.
 * The device must be one the task has a body for and be enabled for the taskpool, and the task must not
 * belong to a run of PARSEC_ATOMIC_WRITE accesses, whose members have to share one device that is chosen
 * as the first of them executes. The data goes where the task goes, as it would have for a task that was
 * inserted there.
 *
 * @param[in] device_index  index of the device (see parsec_mca_device_get()), or -1 to let the runtime
 *                          choose again
 * @return PARSEC_SUCCESS, PARSEC_ERR_BAD_PARAM for an invalid graph, index, or a device the task cannot
 *         use, PARSEC_ERR_NOT_SUPPORTED for a member of a run of PARSEC_ATOMIC_WRITE accesses, or
 *         PARSEC_ERR_EXISTS if the graph is running.
 */
int parsec_dtd_graph_set_task_device(parsec_dtd_graph_t *graph, int task_index, int device_index);

/** What parsec_dtd_graph_optimize_gpu_placement() is told. A NULL pointer gives the defaults. */
typedef struct parsec_dtd_graph_gpu_placement_options_s {
    /** Bytes per nanosecond the data moves at between two devices, or between a device and the host;
     *  zero or less: 20, about what a PCIe 4 x16 link sustains. */
    double  link_bytes_per_ns;
    /** Tasks a GPU runs at the same time before they have to wait for each other; zero or less: 1. For
     *  tasks that fill a GPU it is 1, for small ones more. */
    int32_t tasks_per_device;
    /** The placement is only applied if the launch is predicted to be shorter by at least this fraction,
     *  0.05 by default (the default applies when the options are NULL). */
    double  min_gain;
    /** Compute and report the placement without pinning any task. */
    int32_t dry_run;
} parsec_dtd_graph_gpu_placement_options_t;

/** What parsec_dtd_graph_optimize_gpu_placement() found. The predictions come from the model of the
 *  optimizer applied to the measured launch, the same for the placement the runtime made and the new
 *  one: they tell whether the new one is better, not how long a launch will take. */
typedef struct parsec_dtd_graph_gpu_placement_result_s {
    int32_t nb_gpus;               /**< GPUs the context has */
    int32_t nb_tasks_placed;       /**< tasks that ran on a GPU and were considered */
    int32_t nb_tasks_moved;        /**< of them, the ones the new placement puts on another GPU */
    int32_t applied;               /**< non-zero if the tasks were pinned to the new placement */
    int64_t observed_makespan_ns;  /**< length of the launch that was measured */
    int64_t makespan_before_ns;    /**< predicted for the placement of the runtime */
    int64_t makespan_after_ns;     /**< predicted for the new placement */
    double  occupancy_before;      /**< predicted share of the GPU time that is busy, before */
    double  occupancy_after;       /**< and after */
} parsec_dtd_graph_gpu_placement_result_t;

/**
 * The first optimizer built on the profile of a graph (see parsec_dtd_graph_set_profiling()): choose, for
 * the tasks of this rank that ran on a GPU, which GPU runs them, so that the GPUs are busy together and the
 * data does not travel between them more than it must; then pin the tasks there
 * (parsec_dtd_graph_set_task_device()). It replaces the choice the runtime makes for every launch from the
 * state of the devices at that moment. It works from the last launch that ran with profiling on, and can be
 * called again after later ones: the tasks stay where they are pinned until it is, or until they are
 * unpinned. It does not move tasks to or from the CPU and does not cross ranks.
 *
 * The task bodies must be able to run on whichever GPU they are given, with the data brought there.
 * Tasks of a run of PARSEC_ATOMIC_WRITE accesses are left alone.
 *
 * @param[in]  options  NULL for the defaults
 * @param[out] result   may be NULL
 * @return PARSEC_SUCCESS (whether the placement was applied or not, see @p result), PARSEC_ERR_BAD_PARAM for
 *         an invalid graph, PARSEC_ERR_NOT_FOUND if some task has not been profiled, PARSEC_ERR_EXISTS if the
 *         graph is running.
 */
int parsec_dtd_graph_optimize_gpu_placement(parsec_dtd_graph_t *graph,
                                            const parsec_dtd_graph_gpu_placement_options_t *options,
                                            parsec_dtd_graph_gpu_placement_result_t *result);

/** Priority a task of the graph will be launched with. */
int parsec_dtd_graph_get_task_priority(const parsec_dtd_graph_t *graph, int task_index,
                                       int32_t *priority);

/**
 * @}
 */

void
parsec_dtd_register_task_class(parsec_taskpool_t *tp,
                               uint64_t key,
                               parsec_task_class_t *value);

/**
 * @}
 */

END_C_DECLS

#endif  /* PARSEC_INSERT_FUNCTION_H_HAS_BEEN_INCLUDED */
