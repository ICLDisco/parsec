PaRSEC
======

PaRSEC (Parallel Runtime Scheduler and Execution Controller) is a task-based
runtime system for scientific computing on multicore processors and
GPU-accelerated clusters.

Applications describe their computation as a directed acyclic graph (DAG).
Each vertex represents a task, and each edge represents a dependency between
tasks. PaRSEC schedules ready tasks on CPUs and GPUs and moves data between
devices and nodes, overlapping communication with computation.


Programming models
------------------

PaRSEC offers two ways to describe the task graph:

* **Parameterized Task Graph (PTG)** -- Describe families of tasks and their
  dependencies symbolically in a ``.jdf`` file. Each process can discover
  the tasks it needs on demand, without constructing the entire graph.
  Start with `PTG Hello World <examples/Ex01_HelloWorld.jdf>`_ or see how
  to `distribute a chain of tasks across MPI ranks <examples/Ex03_ChainMPI.jdf>`_.
* **Dynamic Task Discovery (DTD)** -- Insert tasks as the application
  discovers work at runtime. PaRSEC infers dependencies from the order of
  insertion and the access modes declared for tracked data. See
  `DTD Hello World <examples/interfaces/dtd/dtd_example_hello_world.c>`_
  and the `DTD programming guide <docs/doxygen/dtd.md>`_.


Features
--------

* Shared-memory execution on a single node or distributed execution with MPI.
* GPU support for NVIDIA CUDA and AMD HIP.
* Configurable scheduling policies and NUMA-aware `thread placement
  <docs/doxygen/binding.md>`_.
* Optional `task batching <docs/doxygen/task-batching.md>`_ to combine
  compatible tasks into a single device operation.
* `Profiling and tracing <docs/doxygen/profiling.md>`_ to analyze task
  execution and data transfers.


Getting started
---------------

To try PaRSEC without MPI, run the following commands from the root of the
source tree with a C compiler and CMake 3.21 or later:

.. code:: bash

   cmake -S . -B ../parsec-build -DPARSEC_DIST_WITH_MPI=OFF -DBUILD_TESTING=ON
   cmake --build ../parsec-build --target dtd_example_hello_world
   ../parsec-build/examples/interfaces/dtd/dtd_example_hello_world

The example inserts one task that prints ``Hello World my rank is: 0``.
For a distributed build, configure a fresh build directory with an MPI
implementation available and omit ``-DPARSEC_DIST_WITH_MPI=OFF``.

See the `installation guide <INSTALL.rst>`_ for dependencies, build options,
and installation instructions. Browse the `examples <examples/>`_ for more
programs.


Python bindings
---------------

The `py-parsec <https://github.com/QingleiCao/py-parsec>`_ project publishes
the bindings on PyPI as `python-parsec <https://pypi.org/project/python-parsec/>`_.
The `Python installation instructions <INSTALL.rst#python-bindings>`_ explain
how to use an existing PaRSEC installation or build the bundled version.


Releases and community
----------------------

* Download `PaRSEC releases <https://github.com/ICLDisco/parsec/releases>`_.
* Upgrading from PaRSEC 4? Start with the `migration guide <MIGRATION.md>`_.
  See the `changelog <CHANGELOG.md>`_ and `PTG changelog <CHANGELOG.ptg.md>`_
  for the full release and language changes.
* Find tutorials on the `PaRSEC wiki <https://github.com/ICLDisco/parsec/wiki>`_.
* Ask questions and share ideas in
  `GitHub Discussions <https://github.com/ICLDisco/parsec/discussions>`_.
* Report bugs on `GitHub Issues <https://github.com/ICLDisco/parsec/issues>`_.


Citation and license
--------------------

If you use PaRSEC in your research, please cite `DAGuE: A generic distributed
DAG engine for High Performance Computing <https://doi.org/10.1016/j.parco.2011.10.003>`_.
See `CITATION.cff <CITATION.cff>`_ for the full reference.

PaRSEC is distributed under the `BSD 3-Clause Open MPI variant <LICENSE.txt>`_.