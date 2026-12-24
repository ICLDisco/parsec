This file contains the main features as well as overviews of specific
changes to this project (since v1.1.0).

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/).
PaRSEC versions use `MAJOR.MINOR.YYMM`: the major number changes for
incompatible API or ABI changes, the minor number for compatible API
additions, and the last field identifies the release year and month.


Unreleased
----------

### Added

 - CMake: the PaRSEC package exposes its optional features as components
   (`CUDA`, `HIP`, `LEVEL_ZERO`, `DPCPP`, `MPI`, `HWLOC`, `PAPI`, `OTF2`,
   `PROF_TRACE`). `find_package(PaRSEC REQUIRED COMPONENTS CUDA)` fails if
   PaRSEC was built without CUDA; with `OPTIONAL_COMPONENTS`, test
   `PaRSEC_<component>_FOUND`.
 - GPU: a data collection can provide `parsec_data_copy_ops_t` through
   `parsec_data_collection_t::copy_ops`, a function the default stage in and
   stage out call to move its data between the host and a device, and the
   datatype of the device copies the runtime allocates. The tiled matrices
   with LAPACK storage use it to move only the rows and columns of a tile
   (`cudaMemcpy2DAsync` on CUDA devices) into contiguous device copies
   (`parsec_tiled_matrix_t::packed_dtt`).
 - Tiled matrices with LAPACK storage give the host copies of the tiles on
   their last tile row and column a datatype covering only the rows and
   columns of the tile, returned by `parsec_tiled_matrix_tile_datatype()`,
   instead of `default_dtt`.
 - Their device copies get the same rows and columns, contiguous with a
   leading dimension of mb, returned by `parsec_tiled_matrix_device_datatype()`
   (`packed_dtt`, `packed_bottom_dtt`, `packed_right_dtt`, `packed_corner_dtt`),
   instead of a full mb-by-nb `packed_dtt`. A device copy sent to another
   process now carries as many elements as its host copy.
 - `parsec_taskpool_add_incarnation()` gives a task class an incarnation at
   runtime, before the taskpool is enqueued. The runtime manages the flows of
   the task the same way whatever the device, and calls the body, a
   `parsec_task_fn_t` for every device type, once the data is in place.
 - A body is called with the execution stream and a `parsec_task_exec_t`
   built by the runtime for the call: the task, and fields whose
   `PARSEC_TASK_EXEC_HAS_*` flags tell which are set. A GPU body finds its
   device and stream in it, adds to `pushout` the flows to send back to the
   host, and batches pending tasks by giving it to `parsec_gpu_batch()`, which
   hands it the `parsec_task_t` of the batch.
 - An incarnation carries the `stage_in` and `stage_out` functions that move
   its data to and from a GPU, given to `parsec_taskpool_add_incarnation()`, so
   each device type can have its own.

### Changed

 - GPU: worker threads now handle eligible accelerator task completions by
   default. Set `--mca device_shift_completion 0` to restore the previous default.
 - Every chore of DTD, given to `parsec_dtd_task_class_add_chore()`,
   `parsec_dtd_insert_task()` or `parsec_dtd_create_task()`, is a
   `parsec_task_fn_t`, and `parsec_dtd_funcptr_t` is gone: a CPU function
   finds its task in the `parsec_task_exec_t` it is called with. A GPU
   chore is called by the device once the data is on it, instead of being a
   submit function taking the device, the GPU task and the stream. Each GPU
   type of a task class keeps its own: a CUDA and a HIP chore no longer
   overwrite each other.
 - `parsec_task_fn_t` and `parsec_task_exec_t` are declared in
   `parsec/runtime.h`, with the rest of the public API.

### Deprecated

### Removed

 - The runtime no longer looks up a symbol for an incarnation in shared
   libraries: the `dyld` and `dyld_fn` fields of the chores, the
   `find_incarnation` operation of GPU devices and the `find_function` of
   devices, `parsec_device_find_function()`, the MCA parameter
   `device_cuda_path` and the environment variables `PARSEC_CUCORES_LIB` and
   `PARSEC_LZCORES_LIB` are gone. A body calls the function it needs.
 - The `flow_dc` field of the flows of a GPU task is gone: the stage functions
   find the data collection of a flow from the task.

### Fixed

 - `parsec_vector_two_dim_cyclic_init` no longer loops forever for
   `PARSEC_VECTOR_DISTRIB_DIAG` on a grid with P < Q, and the
   `PARSEC_VECTOR_DISTRIB_ROW` and `PARSEC_VECTOR_DISTRIB_COL` collections
   allocate the segments their `rank_of` gives each process: they sized
   their storage with the other dimension of the grid, so any grid larger
   than 1x1 had processes writing past their storage.
 - The debug checks of the vector collections' `data_of` and `vpid_of` no
   longer fail for a vector that starts past its first segment.
 - GPU tasks on a matrix with LAPACK storage no longer copy the tiles to and
   from the devices as `mb*nb` contiguous elements, which read and wrote the
   memory of other tiles, or past the end of the matrix.
 - The tiles of a tiled matrix belong to it even when a submatrix created
   them (`parsec_tiled_matrix_t::owner`), so they do not refer to the
   submatrix once it is freed.


v5.0.2612 - 2026-12-23
----------------------

### Upgrading from 4.0

**PaRSEC 5 is not binary compatible with PaRSEC 4.** Regenerate PTG sources
and rebuild applications, bindings and runtime components against the new
headers and libraries. Applications using accelerators must review data
collection registration. DTD users should also check arena datatype ownership,
argument flags and GPU pointers. See the [migration guide](MIGRATION.md).

### Added

 - Communication: a modular communication framework with MPI and a local
   engine for single-process builds (`-DPARSEC_DIST_WITH_MPI=OFF`).
 - GPU: [task batching](docs/doxygen/task-batching.md), batched CUDA and HIP
   memory transfers, GPU-aware MPI communication, and PTG support for
   DPC++/Level Zero. Tasks can create `NEW` data on a GPU without allocating
   a host copy until one is needed.
 - Data: `parsec_data_mark_modified(data, device)` lets applications report
   writes made outside tasks. After the write completes, call it on the
   owning rank before submitting new users of the tile. Use device `0` for
   host memory or the PaRSEC device index for an application-provided GPU
   buffer. The call does not synchronize or transfer data.
 - DTD: `PARSEC_DTD_DECLARE_TASK_CLASS` generates task creation, insertion
   and argument access from one declaration. Task bodies can read arguments
   in place. See the [DTD guide](docs/doxygen/dtd.md).
 - Runtime: `parsec_taskpool_trim_chores()` selects task implementations by
   name. `parsec_taskpool_set_complete_callback_ex()` lets callers mark short,
   nonblocking completion callbacks with `PARSEC_TASKPOOL_CB_NONBLOCKING`.
 - Matrices: symmetric block-cyclic distribution (`parsec_matrix_sbc_t`)
   and redistribution support for symmetric two-dimensional block-cyclic
   matrices.
 - [Profiling](docs/doxygen/profiling.md): independent trace outputs can run
   together. In addition to PaRSEC binary traces and OTF2 files, events can
   be sent to NVTX and Score-P.
 - Tools: [JDF and DTD editor support](tools/vscode_syntax/README.md) for
   VS Code and Cursor, and updated [Vim syntax](tools/vim_syntax/README.md).
 - `parsec_config_t`: per-object key/value configuration, keyed by MCA parameter
   names and overriding them. See `parsec_init_config()` and
   `parsec_context_get_config()`.
 - `parsec_init(&argc, &argv, config)`: `parsec_init()` also takes a
   configuration, selected by the type of its first argument.
 - `parsec_taskpool_set_config()` and `parsec_taskpool_get_config()`: attach a
   configuration to a taskpool after its creation. A DTD taskpool honors
   `dtd_window_size`, `dtd_threshold_size`, `dtd_task_hash_size` and
   `dtd_tile_hash_size`, a PTG one `runtime_comm_coll_bcast` (in a build with
   distributed collectives). A taskpool can only be configured before it is
   started, that is, before it is first added to a context: afterwards the call
   fails with `PARSEC_ERR_NOT_SUPPORTED`, for good, even once the taskpool
   completed or was removed from its context. A new configuration replaces the
   previous one as a whole.
 - The keys of a configuration are held, by the object it was given to, in an
   overlay of the MCA parameters, indexed like them. A taskpool looks a value up
   in its keys, then in the ones of its context, then in the MCA parameter, when
   it is added to the context. It does not inherit from another taskpool, even
   the one that created it: obtain the configuration of the parent with
   `parsec_taskpool_get_config()` and set it on the child. With several
   processes, the keys that must agree between them, like
   `runtime_comm_coll_bcast`, are for the application to set alike.
 - The selection of a framework's components is an MCA parameter (`mca_sched`,
   `mca_pins`, `mca_comm`), so a configuration selects them for its context:
   the key `mca_sched` picks the scheduler of the context, over the MCA
   parameter. The keys are the full names of the parameters, not their
   synonyms (`mca_sched`, not `sched`). The devices are opened once for the
   process, from the keys of the first context (`mca_device`,
   `device_cuda_enabled`, `device_cuda_mask`, ...); the termination detectors
   and the PAPI SDE are chosen from the MCA parameter only.
 - The Fortran bindings gain the configurations: the type `parsec_config_t`, the
   subroutines `parsec_config_create`, `_dup`, `_free`, `_set`, `_set_intptr`,
   `_set_comm` (an MPI communicator of Fortran), `_delete`, `_get`,
   `_get_nkeys`, `_get_nthkey`, `parsec_context_get_config` and
   `parsec_taskpool_set_config`/`_get_config`, and `parsec_init(config, ctx,
   ierr)`, selected by the type of its first argument next to
   `parsec_init(nbcores, ctx, ierr)`.
 - `runtime_comm_ctx` selects the communication context of a context, an
   `MPI_Comm` for the MPI engine, before `parsec_init_config()` instead of
   `parsec_remote_dep_set_ctx()` after it: a context can be created on a
   communicator that is not `MPI_COMM_WORLD`, by the processes of that
   communicator only. `parsec_config_set_intptr()` and
   `parsec_config_get_intptr()` hold such a value, and the MCA parameters
   gain the integer type as wide as a pointer, `PARSEC_MCA_PARAM_TYPE_INTPTRT`
   (`parsec_mca_param_reg_intptr_name()`, `parsec_mca_param_lookup_intptr()`,
   `parsec_mca_param_set_intptr()`), written in decimal or hexadecimal.
 - A key of a configuration that is not the name of a registered MCA parameter,
   or a value that does not fit its parameter, is ignored with a warning, once
   the components registered theirs when the context is created, and at each
   `parsec_taskpool_set_config()`. The DTD parameters (`dtd_window_size`, ...)
   are now registered by `parsec_init()`, rather than by the first DTD
   taskpool, and so show up in `--help`.

 - DTD: `PARSEC_ATOMIC_WRITE`, an access type with INOUT semantics towards the
   accesses before and after it, but that does not order consecutive
   `PARSEC_ATOMIC_WRITE` tasks on the same data: they can run concurrently,
   and the user is responsible for the coherency of the data they write
   (e.g. atomic updates, or each task writing a different part). A run of
   consecutive `PARSEC_ATOMIC_WRITE` tasks is placed on a single rank, which
   does not have to own the data: runs placed on different ranks are ordered,
   and all the tasks of a run execute on the same device. See
   `insert_function.h` for the full list of constraints.
 - Runtime: an execution stream keeps the task-count decrements of the tasks
   it completes and publishes them in one atomic operation, instead of one
   atomic operation per task: when it is about to run a task of another
   taskpool, when it finds no task, when a thread leaves
   `parsec_taskpool_test()`, `parsec_taskpool_wait()` or the DTD insertion
   window, and after 64 decrements. The MCA parameter
   `runtime_nb_tasks_defer_max` changes that number, and 0 turns the batching
   off. A DTD task inserted by a stream that holds decrements for its taskpool
   cancels one instead of adding one. Only termination detectors that
   advertise it (`nb_tasks_ends_taskpool`: `local` and `fourcounter`) are
   affected.

### Changed

 - GPU: PaRSEC keeps application-provided GPU buffers coherent with host
   copies without taking ownership of the allocation. A DTD flush followed
   by a wait refreshes attached buffers on the owning rank.
 - DTD: replace `parsec_dtd_create_arena_datatype()` and
   `parsec_dtd_destroy_arena_datatype()` with explicit attachment of a
   constructed datatype and either detachment or cleanup. See the
   [arena datatype migration](MIGRATION.md#dtd-arena-datatypes).
 - DTD: `parsec_dtd_unpack_args()` returns the flow's pointer on the device
   running the task. `parsec_dtd_get_dev_ptr()` is deprecated.
 - DTD: the access type of a parameter is now validated strictly, and
   exactly one access type must be given (`PARSEC_INPUT | PARSEC_ATOMIC_WRITE`
   is rejected).
 - DTD (ABI): the values of `PARSEC_SCRATCH`, `PARSEC_VALUE` and `PARSEC_REF`
   changed to make room for `PARSEC_ATOMIC_WRITE`. Applications must be
   recompiled.
 - PTG: `[ shape = %{ ... %} ]` describes the data of a dependency, and
   replaces the deprecated `type`, `layout`, `count` and `displ` keywords;
   `[ shape = AUTO ]` receives data sized at runtime, in unpinned buffers (see
   [PTG changelog](CHANGELOG.ptg.md) and [shape guide](docs/doxygen/ptg-shape.md)).
   `AUTO` is a reserved datatype name in a JDF.
 - Runtime: by default, completion callbacks run on a compute thread, possibly
   after the initiating operation, but before the corresponding wait returns.
   `parsec_taskpool_wait()` and `parsec_taskpool_test()` can be called from
   threads other than the main thread.
 - [Thread binding](docs/doxygen/binding.md) accounts for CPU restrictions
   inherited from launchers and resource managers. An explicit core count
   takes precedence over `runtime_num_cores`.
 - Developer headers: use `PARSEC_DATA_COPY_RETAIN` and
   `PARSEC_DATA_COPY_RELEASE` for data copies. Build-specific Git metadata
   is no longer part of the installed `parsec_options.h`.
 - Runtime: the task count of a taskpool (`tp->nb_tasks`) may be higher than
   the number of live tasks, by up to `runtime_nb_tasks_defer_max` (64 by
   default) per execution stream, while streams hold decrements; it is never
   lower. A taskpool is detected as terminated
   as soon as every stream has published its decrements, which happens at the
   latest when the streams run out of tasks. A DTD thread that waits for the task
   count to reach `dtd_threshold_size` (the insertion window) may therefore go
   back to inserting later than that size says, never sooner; lower
   `runtime_nb_tasks_defer_max` for a small threshold with many workers.
 - Runtime (ABI): `parsec_execution_stream_t` has three new fields
   (`nb_tasks_deferred_tp`, `nb_tasks_deferred`, `nb_tasks_defer_ok`), and
   `parsec_termdet_base_module_1_0_0_t` a trailing `nb_tasks_ends_taskpool`;
   `parsec_context_t` has a `config` (`parsec_context_config_t`) holding the
   settings read from the MCA parameters when the context is created.
   The termdet framework version is 2.1.0: components declare
   `PARSEC_TERMDET_BASE_VERSION_2_1_0`, and `PARSEC_TERMDET_BASE_VERSION_2_0_0`
   is gone. A module that leaves the new field out keeps today's behavior
   (every decrement is published at once). Applications must be recompiled.
 - Runtime: `scheduling.h` includes `parsec/parsec_internal.h` and
   `parsec/execution_stream.h`.
 - Data collections (API and ABI): applications now register memory explicitly
   ([#950](https://github.com/ICLDisco/parsec/pull/950)).
   Call `parsec_data_collection_register_memory(dc, length, devices_mask)`
   before taskpool startup, using the local allocation size in bytes, and
   `parsec_data_collection_unregister_memory(dc, devices_mask)` after destroying
   the taskpools, before freeing the memory. Use `PARSEC_DEVICES_ALL` for all
   devices. PTG taskpools skip devices missing a required registration.

### Fixed

 - Data coherence: PTG write-backs and remote DTD flushes now update the
   destination tile's version so GPU tasks do not read stale data. Partial
   writes preserve the rest of the tile, and PTG successors cannot reuse
   the source before pending writes finish. DTD tasks that only enforce
   ordering no longer trigger redundant GPU transfers
   ([#953](https://github.com/ICLDisco/parsec/pull/953)).
 - GPU: prevent hangs and lost updates under memory pressure and races
   between eviction, task completion and destruction of data copies.
 - DTD: make late successors and flushes observe the latest data, including
   results produced on another rank or device. Fix intermittent failures on
   weakly ordered CPUs and double termination during a taskpool wait.
 - Communication: forward broadcasts using the received size and honor
   remote displacements on the rendezvous path.
 - Runtime: fix leaks in reshaping, nested futures and private memory pools,
   and a crash when merging newly submitted tasks in the LLP scheduler.
 - Build: install `parsec_hwloc.h` for consumers of `vpmap.h` and detect
   stale pre-generated Flex/Bison sources.
 - CMake: install `PaRSECConfigVersion.cmake` with the same capitalization
   as `PaRSECConfig.cmake` so versioned `find_package(PaRSEC ...)` calls
   work on case-sensitive file systems.
 - Fortran: `parsec_init` reported failure (`ierr` = -1) when it succeeded,
   and looped forever when the environment variable `PARSEC_ARGS` was set.
 - `parsec_mca_param_deregister()` refused every parameter, and six functions
   of the MCA registry read one parameter past the end of its array when given
   an index equal to the number of parameters.

v4.0.2411
---------

### Added

 - PaRSEC API 4.0.
 - Add DTD CUDA support including NEW tiles in DTD.
 - Add RoCM/HIP device support.
 - Add IrisXE/Level0 device support (experimental).
 - Enable users to manage their own data copies without PaRSEC
   interfering. Data copies are marked as being owned by PaRSEC or
   not and managed by PaRSEC or not. A data copy owned by PaRSEC can
   be reclaimed by PaRSEC when its reference count reaches 0, a data
   copy managed by PaRSEC can be copied / moved onto a different
   device, while a data copy not managed by PaRSEC will never be
   moved by the runtime.
 - Add an info system, and introduce two info hooks. See `parsec/class/info.h`
   for details. The info system allows the user to register info objects
   with different levels of structures and dynamic objects in the PaRSEC
   runtime.
 - PTG supports user-defined routines to move data between GPU and
   CPU, and user-defined sizes for buffers allocated on the GPU.
 - PTG supports reshaping data propagated between local tasks and
   the speficiation of two types on acccesses to data colletions.
 - PINS log `SCHEDULE_BEGIN` and `SCHEDULE_END` events to better track tasks lifecycle.
 - Detect and report oversubscribed binding of core resources.
 - PaRSEC Thread binding can be disabled (`bind_threads 0` MCA parameter).
 - Load balancing between GPUs can be tuned (`device_load_balance_skew` MCA parameter).
 - Load balancing exclusivity between CPU/GPUs can be disabled (`device_load_balance_allow_cpu` MCA parameter).
 - Data sent in messages can be of variable size.
 - New API `parsec_context_query` can be used to obtain information on the system, like the number of devices, ranks, etc.
 - New active-message communication API gives low-level access to the PaRSEC communication system to DSLs.
 - Objects can come from a custom allocator: `PARSEC_OBJ_NEW(type, allocator)` and
   `PARSEC_OBJ_CONSTRUCT(object, type, allocator)` take an optional `parsec_obj_allocator_t`
   that provides the storage and disposes of the object once its reference count drops
   to zero (NULL selects the previous behavior). A thread-safe object free-list is
   available in `parsec/class/parsec_obj_freelist.h`, each thread-mempool is an
   allocator, and GPU devices recycle their data copies through a device-local free-list.

### Changed

 - Single letter command line options have been replaced with `--mca` parameters.
   `--help` is now `--parsec-help`.
 - Renamed symbols related to data distribution to properly prefix them with
   the `parsec_` prefix. The old symbols have been deprecated.
 - DTD interface change: the global array parsec_dtd_arena_datatypes
   is replaced with functions to create, destroy, and get arena
   datatypes for DTD, and these objects now live inside the
   parsec context.
 - `PARSEC_SUCCESS` changed to `0` (from `-1`), all values for `PARSEC_ERR_XYZ` changed.
 - PaRSEC now requires CMake 3.21.
 - PaRSEC profiling tools now require Python 3.x
 - PaRSEC profiling system does not require for local dicitonaries to
   be identical between ranks anymore.
 - `time_estimate` functions can be used to control task load balancing (replaces `weight` PTG property).
 - The layout of `parsec_object_t` changed: `obj_allocator` replaces `obj_release`.
 - Mempools with a class construct an object each time it is allocated and destruct
   it each time it is returned, instead of constructing it once when first allocated.

### Deprecated

 - data distribution w/o the `parsec_` prefix. Further documentation (including a
   sed script) can be found in `contrib/renaming`.
 - `parsec_dtd_get_dev_ptr()`. `parsec_dtd_unpack_args()` now hands a DTD body
   the copy held by the device the task runs on, which is the very same pointer,
   so existing callers keep working but no longer need the call. It will be
   removed in a near future release.

### Removed

 - PaRSEC API 3.0
 - RECURSIVE Device support (this is temporary and will be restored in a future version).
 - Removed obsolete `dbp2paje` tool; `h5totrace` is the replacement tool
   to use. This removes the optional dependency on GTG.
 - Removed all command line options not prefixed by `--mca`, except for `--parsec-help`
   and `--parsec-version`.
 - Using more than `PARSEC_GPU_MAX_WORKSPACE` workspaces per device will now cause an error (instead of computing incorrect values).
 - PTG property `weight` (replaced by `time_estimate`).
 - `parsec_release_t`, `parsec_obj_destruct_and_free()`, `PARSEC_OBJ_CONSTRUCT_WRELEASE`,
   `PARSEC_OBJ_CONSTRUCT_INTERNAL` and the `obj_release` member of `parsec_object_t`:
   pass an allocator to `PARSEC_OBJ_CONSTRUCT` instead.
 - The `release_device_task` callback of `parsec_gpu_task_t`: the device engine releases
   device tasks with `PARSEC_OBJ_RELEASE`, so a DSL controls their disposal through the
   allocator it creates them with. Unlike the callback, which was always called, the
   allocator is only reached once the reference count drops to zero.

### Fixed

 - DTD Termination detection would occasionally assert.
 - Multiple bugs with GPU data ownership causing crashes and incorrect results when executing with more than 1 GPU.
 - Device-to-device memory copies would not work in some scenarios.
 - Suboptimal ordering of members in broadcast tree could cause performance reduction.
 - Cray MPI and MPICH would crash in `MPI_Cancel` and when using `NULL` datatypes.
 - Do not report incorrect flops/s capabilities (`device_show_capabilities` MCA parameter).
 - On some systems PaRSEC would allocate more GPU memory than is available on the device.
 - Performance with large number of GPU tasks with the same priority would be poor due to overhead of sorting by priority.
 - GPU device-to-host transfer tasks were returned to the mempool of whichever thread completed them, instead of the one they came from.
 - On Windows, LIFO items allocated with `_aligned_malloc` were released with `free`.

### Known Bugs

 - PaRSEC Thread binding ignores externally provided binding (e.g., a cpuset enforced by `srun`); see issue icldisco/dplasma#9.
 - Enabling the `RECURSIVE` device will cause crashes (it is disabled by default in this release); see issues #548, #541.
 - Running out of GPU memory when using the NEW keyword in PTG may cause deadlocks; see issue #527.

### Security


v3.0.2012
---------

 - PaRSEC API 3.0
 - PaRSEC now requires CMake 3.16.
 - New configure system to ease the installation of PaRSEC. See
   INSTALL for details. This system automates installation on most DOE
   leadership systems.
 - Split DPLASMA and PaRSEC into separate repositories. PaRSEC moves from
   cmake-2.0 to cmake-3.12, using targets. Targets are exported for
   third-party integration
 - Add visualization tools to extract user-defined properties from the
   application (see: PR 229 visualization-tools)
 - Automate expression of required data transfers from host-to-device and
   device-to-host to satisfy depencencies (and anti-dependencies). PaRSEC tracks
   multiple versions of the same data as data copies with a coherency algorithm
   that initiates data transfers as needed. The heurisitic for the eviction policy
   in out-of-memory event on GPU has been optimized to allow for efficient
   operation in larger than GPU memory problems.
 - Add support for MPI out-of-order matching capabilities; Added capability
   for compute threads to send direct control messages to indicate completion
   of tasks to remote nodes (without delegation to the communication thread)
 - Remove communication mode EAGER from the runtime. It had a rare
   but hard to correct bug that would rarely deadlock, and the performance
   benefit was small.
 - Add a Map operator on the Block Cyclic matrix data collection that
   performs in-place data transformation on the collection with a user provided
   operator.
 - Add support in the runtime for user-defined properties evaluated at
   runtime and easy to export through a shared memory region (see: PR
   229 visualization-tools)
 - Add a PAPI-SDE interface to the parsec library, to expose internal
   counters via the PAPI-Software Defined Events interface.
 - Add a backend support for OTF2 in the profiling mechanism. OTF2 is
   used automatically if a OTF2 installation is found.
 - Add a MCA parameter to control the number of ejected blocks from GPU
   memory (device_cuda_max_number_of_ejected_data). Add a MCA parameter
   to control wether or not the GPU engine will take some time to sort
   the first N tasks of the pending queue (device_cuda_sort_pending_list).
 - Reshape the users vision of PaRSEC: they only have to include a single
   header (parsec.h) for most usages, and link with a single library
   (-lparsec).
 - Update the PaRSEC DSL handling of initial tasks. We now rely on 2
   pieces of information: the number of DSL tasks, and the number of
   tasks imposed by the system (all types of data transfer).
 - Add a purely local scheduler (ll), that uses a single LIFO per
   thread. Each schedule operation does 1 atomic (push in local queue),
   each select operation does up to t atomics (pop in local queue, then
   try any other thread's queue until they are all tested empty).
 - Add a --ignore-properties=... option to parsec_ptgpp
 - Change API of hash tables: allow keys of arbitrary size. The API
   features how to build a key from a task; how to hash a key into
   1 <= N <= 64 bits; and how to compare twy keys (plus a printing
   function to debug).
 - Change behavior of DEBUG_HISTORY: log all information inside
   a buffer of fixed size (MCA parameter) per thread, do not allocate
   memory during logging, and use timestamp to re-order output
   when the user calls dump()
 - DTD interface is updated (new flag to send pointer as parameter,
   unpacking of paramteres is simpler etc).
 - DTD provides mca param (dtd_debug_verbose) to print information
   about traversal of DAG in a separate output stream from the default.


v2.0.0rc2
---------

 - Rename all functions, files, directories from dague/DAGUE/DAGuE to
   parsec/PARSEC/PaRSEC.


v2.0.0rc1
---------

 - .so support. Dynamic Library Build has been succesfully tested on
   Linux platforms, reducing significantly the size of the compiled
   dplasma/testing directory. Note that on modern architectures,
   all depending libraries must be compiled either as Position Independent
   Code (-fPIC) or as shared libraries. Hint: add --cflags="-fPIC" when
   running the plasma-installer.
 - The "inline_c %{ ... %}" block syntax has been simplified to either
   "%c{ ... %}" or "%{ ... %}". The change is backward compatible.


v1.2.0
------

 - The support for C is required from MPI.
 - Revert to an older LEX syntax (not (?i:xxx))
 - Don't recursively call the MPI communication engine progress function.
 - Protect the runtime headers from inclusion in C++ files.
 - Fix a memory leak allowing the remote data to be released once used.
 - Integrate the new profiling system and the python interface (added
   Panda support).
 - Change several default parameters for the DPLASMA tests.
 - Add Fortran support for the PaRSEC and the profiling API and add tests
   to validate it.
 - Backport all the profiling features from the devel branch (panda support,
   simpler management, better integration with python, support for HDF5...).
 - Change the colorscheme of the .dot generator
 - Correctly compute the identifier of the tasks (ticket #33).
 - Allocate the list items from the corresponding list using the requested
   gap.
 - Add support for older lex (without support for ?i).
 - Add support for 128 bits atomics and resolve the lingering ABA issue.
   When 128 bits atomics are not available fall back to an atomic lock
   implementation of the most basic data structures.
 - Required Cython 0.19.1 (at least)
 - Completely disconnect the ordering of parameters and locals in the JDF.
 - Many other minor bug fixes, code readability impeovement and typos.
 - DPLASMA:
   - Add the doxygen documentation generation.
   - Improved ztrmm with all the matrix reads unified.
   - Support for potri functions (trtri+lauum), and corresponding testings.
   - Fix bug in symmetric/hermitian norms when A.mt < P.
