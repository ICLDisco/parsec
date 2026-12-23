# Migrating from PaRSEC 4.0 to 5.0

**Rebuild every application, library, binding and runtime component that
links to PaRSEC.** The shared library ABI major is now 5. Relinking old
object files is not enough: public structures and DTD parameter values
have changed.

Start with a clean build. Then review the sections that apply to your code:

- [Data collections and device memory](#data-collections-and-device-memory)
- [DTD arena datatypes](#dtd-arena-datatypes) and [task arguments](#dtd-task-arguments)
- [PTG dependencies](#ptg-dependencies)
- [Runtime configuration and callbacks](#runtime-configuration-and-callbacks)
- [Runtime extensions](#runtime-extensions)

## Build and link against PaRSEC 5

1. [Install PaRSEC 5](INSTALL.rst) in a separate prefix. Use a new build
   directory for the application so it does not reuse cached 4.0 paths.
2. Regenerate PTG sources from `.jdf` files with the new `parsec-ptgpp`.
   Rebuild generated code, Fortran modules and any native Python extensions.
3. Point the application at the new prefix using `CMAKE_PREFIX_PATH`.
   Replace any requirement for major version 4 with a request for PaRSEC 5.
   For an existing CMake target named `my_app`, use:

   ```cmake
   find_package(PaRSEC 5 CONFIG REQUIRED)
   target_link_libraries(my_app PRIVATE PaRSEC::parsec)
   ```

4. Check that each rank loads the same PaRSEC installation and, for MPI
   builds, the MPI implementation used to build it. Do not alias the old
   shared library name to the new one.

## Data collections and device memory

Applications now manage device registration for collection storage.
Previously a taskpool could register memory on the application's behalf.
In 5.0 a PTG taskpool skips a device if a required collection is not
registered with it. If a GPU no longer runs tasks after an upgrade, check
registration first.

For a collection `dc` backed by one local allocation, on **each rank**:

1. Allocate and initialize the local storage. First-touch the pages before
   registering them to preserve the intended NUMA placement.
2. Register the allocation before starting any taskpool that uses it. Pass
   the **local byte count**, including padding, not the global matrix size
   or a count of elements. Register a parent allocation once, not each
   overlapping submatrix.
3. Wait for and destroy **all** taskpools using the allocation. Unregister
   it before freeing the storage or destroying the descriptor.

```c
/* dc is a parsec_data_collection_t *; local_bytes is the allocation size. */
if (local_bytes != 0) {
    int status = parsec_data_collection_register_memory(
        dc, local_bytes, PARSEC_DEVICES_ALL);
    PARSEC_CHECK_ERROR(status, "register collection memory");
}

/* Create, run, wait for and destroy the taskpools that use dc. */

if (local_bytes != 0) {
    int status = parsec_data_collection_unregister_memory(
        dc, PARSEC_DEVICES_ALL);
    PARSEC_CHECK_ERROR(status, "unregister collection memory");
}
/* Now release the storage. */
```

If unregistration returns `PARSEC_ERR_BUSY`, a reference is still held.
Release it and retry before freeing the allocation. A zero-byte allocation
has no registration to undo. DTD dependency tracking with
`parsec_dtd_data_collection_init()` and `parsec_dtd_data_collection_fini()`
is separate from registration.

For custom collections, replace the old `register_memory`,
`unregister_memory` and `memory_registration_status` members. Supply
`memory_base` and `memory_range` for a single local range. Leave both
hooks `NULL` for collections without one; the single-range registration
helper does not support those collections. See the
[public contract](parsec/include/parsec/data_distribution.h) and the
[matrix allocation example](tests/tests_data.c).

## DTD arena datatypes

Replace `parsec_dtd_create_arena_datatype()` with construction followed by
`parsec_dtd_attach_arena_datatype(context, datatype, &id)`. For example,
`parsec_matrix_adt_new_rect()` builds an arena datatype for a rectangular
tile. Check the attach result before using `id` in task parameters.

Replace `parsec_dtd_destroy_arena_datatype()` according to ownership:

- For an owned arena datatype and underlying type, call
  `parsec_dtd_free_arena_datatype(context, id)` after the last user finishes.
  This detaches the object, frees its underlying datatype and releases it.
- If the underlying datatype must survive, call
  `parsec_dtd_detach_arena_datatype(context, id)` instead. It returns the
  object without freeing it. The caller is responsible for cleanup.

For an already constructed matrix arena datatype, use
`parsec_matrix_arena_datatype_define_type()` in place of the deprecated
`parsec_add2arena()` and `parsec_matrix_add2arena()` helpers. See the
[matrix API](parsec/data_dist/matrix/matrix.h) and the
[DTD all-reduce example](tests/dsl/dtd/dtd_test_allreduce.c).

## DTD task arguments

- Recompile callers and update bindings that encode numeric constants.
  `PARSEC_SCRATCH`, `PARSEC_VALUE` and `PARSEC_REF` have new values.
- Choose exactly one access type per tracked flow. Use `PARSEC_INOUT` for
  a read followed by a write. Modifiers such as `PARSEC_AFFINITY` can still
  be combined with an access type.
- `PARSEC_ATOMIC_WRITE` is **not** a replacement for `PARSEC_INOUT`.
  Consecutive writes on the same rank can run concurrently on one device.
  The application must make the writes safe, for example with atomic
  operations or disjoint updates. See the [placement and access rules](parsec/interfaces/dtd/insert_function.h).
- On a GPU, `parsec_dtd_unpack_args()` now returns device pointers for
  tracked flows. Do not dereference them on the host. Remove redundant
  calls to the deprecated `parsec_dtd_get_dev_ptr()`.

## PTG dependencies

The `type`, `layout`, `count` and `displ` properties and their `_remote`
and `_data` variants are deprecated. Existing uses produce warnings.
Move the description into a `shape` block. For example, to specify the
arena datatype of an incoming tile in a JDF named `myjdf`:

```text
A <- A SEND(k) [ shape = %{
    parsec_dep_type_set_adt(&spec->data, PARSEC_myjdf_TILE_ADT);
%} ]
```

`spec->data` describes the transferred data; `spec->task` describes the
layout the task receives if reshaping is needed. Rename any user-defined
datatype named `AUTO`. The shorthand `[ shape = AUTO ]` is only valid on a
`READ` input from another task. It receives the payload in a buffer sized
at runtime. See the [shape guide](docs/doxygen/ptg-shape.md),
[layout examples](docs/doxygen/ptg-shape-examples.md) and
[complete PTG example](examples/Ex08_Shape.jdf).

## Runtime configuration and callbacks

The existing `parsec_init(nb_cores, &argc, &argv)` call remains valid.
An explicit core count takes precedence over `runtime_num_cores`. For
per-context settings, create a `parsec_config_t`, use full MCA keys such as
`mca_sched`, and call `parsec_init_config(&argc, &argv, config)`. The
caller can release the handle with `parsec_config_free(&config)` afterward.

- Set taskpool overrides with `parsec_taskpool_set_config()` **before the
  first** `parsec_context_add_taskpool()`. A new configuration replaces
  the previous one. Taskpool settings override context settings, which
  override global MCA parameters. Child taskpools do not inherit overrides
  from their parent.
- The first context selects devices for the process. Set device options
  before creating it. Keep collective settings consistent across ranks.
- To initialize a context on a subset of MPI ranks, initialize MPI yourself
  and set `runtime_comm_ctx` with `parsec_config_set_intptr()` before
  creating the context. Only members of that communicator participate.
- Completion callbacks can now run later on a compute thread, but before
  the associated wait returns. Keep callback data valid until then. Use
  `parsec_taskpool_set_complete_callback_ex()` with
  `PARSEC_TASKPOOL_CB_NONBLOCKING` only for short callbacks that never block
  or wait on another taskpool.

## Runtime extensions

- Termination detectors must declare `PARSEC_TERMDET_BASE_VERSION_2_1_0`.
  Leave `nb_tasks_ends_taskpool` zero unless the module supports deferred
  task-count updates. Use the wait/test APIs instead of treating `nb_tasks`
  as an exact count of live tasks.
- Use `PARSEC_DATA_COPY_RETAIN` and `PARSEC_DATA_COPY_RELEASE` for
  `parsec_data_copy_t` references instead of the generic object macros.
- Replace `parsec_dump_data()` and `parsec_dump_data_copy()` with
  `parsec_data_dump()` and `parsec_data_copy_dump()`. The installed
  `parsec_options.h` exports the release version, not Git build metadata.

For the full list of changes, see the [release changelog](CHANGELOG.md)
and [PTG language changelog](CHANGELOG.ptg.md).
