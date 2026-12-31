#
# Copyright (c) 2026      NVIDIA Corporation.  All rights reserved.
#
set(PINGPONG_GPU_KERNEL_SOURCES)

if(PARSEC_HAVE_LEVEL_ZERO AND PARSEC_HAVE_DPCPP AND NOT PARSEC_HAVE_CUDA)
  # The nvlink test also exists as a DPC++/oneMKL version that runs on Level Zero
  # devices. Its JDF holds both bodies, and ptgpp generates a separate
  # nvlink.dpcpp.C file for the DPC++ one.
  if(NOT TARGET MKL::MKL_DPCPP)
    find_package(MKL)
    if(NOT MKL_FOUND)
      message(WARNING "Could not find the package for MKL. Define the CMake variable MKL_ROOT to point to the directory holding MKLConfig.cmake, or the MKL_DIR environment variable to point to the same directory")
    endif(NOT MKL_FOUND)
  endif(NOT TARGET MKL::MKL_DPCPP)
  if(TARGET MKL::MKL_DPCPP)
    include(ParsecCompilePTG)

    parsec_addtest_executable(C nvlink SOURCES nvlink_main.c nvlink_wrapper.c)
    target_link_libraries(nvlink PRIVATE tests_runtime_common)
    target_include_directories(nvlink PRIVATE $<$<NOT:${PARSEC_BUILD_INPLACE}>:${CMAKE_CURRENT_SOURCE_DIR}>)
    target_ptg_source_ex(SOURCE "nvlink.jdf" MODE PRIVATE TARGET nvlink DESTINATION_DPCPP "nvlink.dpcpp.C")
    target_link_libraries(nvlink PRIVATE MKL::MKL_DPCPP level_zero::ze_loader)
  else(TARGET MKL::MKL_DPCPP)
    message(STATUS "Target MKL::MKL_DPCPP is not defined, the nvlink test with DPC++ is disabled")
  endif(TARGET MKL::MKL_DPCPP)
endif()

if(PARSEC_HAVE_CUDA)
  include(ParsecCompilePTG)
  if( NOT TARGET CUDA::cublas )
    message(WARNING "CUBLAS library not automatically detected when CUDA was found -- not enabling nvlink test")
  else( NOT TARGET CUDA::cublas )

    parsec_addtest_executable(C nvlink SOURCES nvlink_main.c nvlink_wrapper.c)
    target_link_libraries(nvlink PRIVATE tests_runtime_common)
    target_include_directories(nvlink PRIVATE $<$<NOT:${PARSEC_BUILD_INPLACE}>:${CMAKE_CURRENT_SOURCE_DIR}>)
    target_ptg_sources(nvlink PRIVATE "nvlink.jdf")
    target_link_libraries(nvlink PRIVATE CUDA::cublas)

    parsec_addtest_executable(C stress SOURCES stress_main.c stress_wrapper.c)
    target_link_libraries(stress PRIVATE tests_runtime_common)
    target_include_directories(stress PRIVATE $<$<NOT:${PARSEC_BUILD_INPLACE}>:${CMAKE_CURRENT_SOURCE_DIR}>)
    target_ptg_sources(stress PRIVATE "stress.jdf")
    target_link_libraries(stress PRIVATE CUDA::cublas)

    # A GEMM on tiles so small that the manager of the device is the bottleneck
    parsec_addtest_executable(C gemm_small_tiles)
    target_include_directories(gemm_small_tiles PRIVATE $<$<NOT:${PARSEC_BUILD_INPLACE}>:${CMAKE_CURRENT_SOURCE_DIR}>)
    target_ptg_sources(gemm_small_tiles PRIVATE "gemm_small_tiles.jdf")
    target_link_libraries(gemm_small_tiles PRIVATE tests_runtime_common CUDA::cublas)

    parsec_addtest_executable(C new_staging)
    target_include_directories(new_staging PRIVATE $<$<NOT:${PARSEC_BUILD_INPLACE}>:${CMAKE_CURRENT_SOURCE_DIR}>)
    target_ptg_sources(new_staging PRIVATE "new_staging.jdf")
    target_link_libraries(new_staging PRIVATE CUDA::cublas)

    parsec_addtest_executable(C stage SOURCES stage_main.c)
    target_link_libraries(stage PRIVATE tests_runtime_common)
    target_include_directories(stage PRIVATE $<$<NOT:${PARSEC_BUILD_INPLACE}>:${CMAKE_CURRENT_SOURCE_DIR}>)
    target_ptg_sources(stage PRIVATE "stage_custom.jdf")
    target_link_libraries(stage PRIVATE CUDA::cublas)

    parsec_addtest_executable(C bodyless_batch)
    target_include_directories(bodyless_batch PRIVATE $<$<NOT:${PARSEC_BUILD_INPLACE}>:${CMAKE_CURRENT_SOURCE_DIR}>)
    target_ptg_sources(bodyless_batch PRIVATE "bodyless_batch.jdf")
    target_link_libraries(bodyless_batch PRIVATE tests_runtime_common CUDA::cublas)

    # two task classes implement the interface DSCAL, with one CUDA kernel for both
    parsec_addtest_executable(C iface_cuda)
    target_include_directories(iface_cuda PRIVATE $<$<NOT:${PARSEC_BUILD_INPLACE}>:${CMAKE_CURRENT_SOURCE_DIR}>)
    target_ptg_interfaces(iface_cuda PRIVATE "dscal.jdfi")
    target_ptg_sources(iface_cuda PRIVATE "iface_cuda.jdf")
    target_link_libraries(iface_cuda PRIVATE tests_runtime_common CUDA::cublas)

  endif( NOT TARGET CUDA::cublas )

  # Testing for getting best device
  parsec_addtest_executable(C testing_get_best_device SOURCES "testing_get_best_device.c")
  target_link_libraries(testing_get_best_device PRIVATE tests_runtime_common)
  target_include_directories(testing_get_best_device PRIVATE $<$<NOT:${PARSEC_BUILD_INPLACE}>:${CMAKE_CURRENT_SOURCE_DIR}>)
  target_ptg_sources(testing_get_best_device PRIVATE "get_best_device_check.jdf")

  if(CMAKE_CUDA_COMPILER)
    set_source_files_properties(ping_kernel.cu PROPERTIES LANGUAGE CUDA)
    list(APPEND PINGPONG_GPU_KERNEL_SOURCES ping_kernel.cu)

    # The prefetch advice and the device queues (see prefetch_advice.c)
    set_source_files_properties(prefetch_advice_kernels.cu PROPERTIES LANGUAGE CUDA)
    parsec_addtest_executable(C prefetch_advice SOURCES prefetch_advice.c prefetch_advice_kernels.cu)
    target_link_libraries(prefetch_advice PRIVATE tests_common tests_runtime_common)

    # Can the kernels this build produces run on the device the tests will use?
    set_source_files_properties(arch_probe_kernel.cu PROPERTIES LANGUAGE CUDA)
    parsec_addtest_executable(C cuda_arch_probe SOURCES arch_probe_main.c arch_probe_kernel.cu)
    target_include_directories(cuda_arch_probe PRIVATE $<$<NOT:${PARSEC_BUILD_INPLACE}>:${CMAKE_CURRENT_SOURCE_DIR}>)
  endif(CMAKE_CUDA_COMPILER)
  if(NOT PARSEC_GPU_ALLOC_PER_TILE)
    parsec_addtest_executable(C gpu_info_fini SOURCES gpu_info_fini.c)
    target_link_libraries(gpu_info_fini PRIVATE CUDA::cudart)
  endif()
  # A CUDA body that fails must stop the run with parsec_fatal()'s message
  parsec_addtest_executable(C gpu_body_error)
  target_include_directories(gpu_body_error PRIVATE $<$<NOT:${PARSEC_BUILD_INPLACE}>:${CMAKE_CURRENT_SOURCE_DIR}>)
  target_ptg_sources(gpu_body_error PRIVATE "gpu_body_error.jdf")
  # A CUDA task whose data is empty (span 0) must get a device copy and run
  parsec_addtest_executable(C gpu_empty_flow)
  target_include_directories(gpu_empty_flow PRIVATE $<$<NOT:${PARSEC_BUILD_INPLACE}>:${CMAKE_CURRENT_SOURCE_DIR}>)
  target_ptg_sources(gpu_empty_flow PRIVATE "gpu_empty_flow.jdf")
  # Empty data keep their version and ownership when the device evicts
  parsec_addtest_executable(C gpu_empty_evict)
  target_include_directories(gpu_empty_evict PRIVATE $<$<NOT:${PARSEC_BUILD_INPLACE}>:${CMAKE_CURRENT_SOURCE_DIR}>)
  target_ptg_sources(gpu_empty_evict PRIVATE "gpu_empty_evict.jdf")
  target_link_libraries(gpu_empty_evict PRIVATE tests_runtime_common)

  # The output of a GPU task that is pushed to the host stays the copy on the device
  parsec_addtest_executable(C gpu_output_copy)
  target_include_directories(gpu_output_copy PRIVATE $<$<NOT:${PARSEC_BUILD_INPLACE}>:${CMAKE_CURRENT_SOURCE_DIR}>)
  target_ptg_sources(gpu_output_copy PRIVATE "gpu_output_copy.jdf")
  target_link_libraries(gpu_output_copy PRIVATE tests_runtime_common)

  # The completion of a GPU task run by a worker thread instead of the device
  parsec_addtest_executable(C gpu_shift_completion)
  target_include_directories(gpu_shift_completion PRIVATE $<$<NOT:${PARSEC_BUILD_INPLACE}>:${CMAKE_CURRENT_SOURCE_DIR}>)
  target_ptg_sources(gpu_shift_completion PRIVATE "gpu_shift_completion.jdf")
  target_link_libraries(gpu_shift_completion PRIVATE tests_runtime_common)

  # A flow that reads and writes data the runtime creates: RW <- NEW
  parsec_addtest_executable(C gpu_rw_new)
  target_include_directories(gpu_rw_new PRIVATE $<$<NOT:${PARSEC_BUILD_INPLACE}>:${CMAKE_CURRENT_SOURCE_DIR}>)
  target_ptg_sources(gpu_rw_new PRIVATE "gpu_rw_new.jdf")
  target_link_libraries(gpu_rw_new PRIVATE tests_runtime_common)

  # A GPU output written back to another tile, with a multithreaded MPI. Without
  # MPI the runtime does not write the output of a task to another tile at all
  # (see jdf_generate_code_complete_hook), so there is nothing to test.
  if(PARSEC_HAVE_MPI)
    parsec_addtest_executable(C gpu_writeback_other)
    target_include_directories(gpu_writeback_other PRIVATE $<$<NOT:${PARSEC_BUILD_INPLACE}>:${CMAKE_CURRENT_SOURCE_DIR}>)
    target_ptg_sources(gpu_writeback_other PRIVATE "gpu_writeback_other.jdf")
    target_link_libraries(gpu_writeback_other PRIVATE tests_runtime_common)
  endif(PARSEC_HAVE_MPI)

  # The tile an output is written back to is a new version of it for the devices
  parsec_addtest_executable(C gpu_writeback_version)
  target_include_directories(gpu_writeback_version PRIVATE $<$<NOT:${PARSEC_BUILD_INPLACE}>:${CMAKE_CURRENT_SOURCE_DIR}>)
  target_ptg_sources(gpu_writeback_version PRIVATE "gpu_writeback_version.jdf")
  target_link_libraries(gpu_writeback_version PRIVATE tests_runtime_common CUDA::cudart)

  # Tasks whose data is in memory the user allocated on the device must not be counted as oversized
  parsec_addtest_executable(C user_gpu_copy)
  target_include_directories(user_gpu_copy PRIVATE $<$<NOT:${PARSEC_BUILD_INPLACE}>:${CMAKE_CURRENT_SOURCE_DIR}>)
  target_ptg_sources(user_gpu_copy PRIVATE "user_gpu_copy.jdf")
  target_link_libraries(user_gpu_copy PRIVATE CUDA::cudart)

  # GPU tasks on matrices with LAPACK storage, through the default stage in and out
  parsec_addtest_executable(C lapack_copy)
  target_include_directories(lapack_copy PRIVATE $<$<NOT:${PARSEC_BUILD_INPLACE}>:${CMAKE_CURRENT_SOURCE_DIR}>)
  target_ptg_sources(lapack_copy PRIVATE "lapack_copy.jdf")
  target_link_libraries(lapack_copy PRIVATE tests_runtime_common CUDA::cudart)

  # A reshape of data that sits on an accelerator
  parsec_addtest_executable(C gpu_reshape)
  target_include_directories(gpu_reshape PRIVATE $<$<NOT:${PARSEC_BUILD_INPLACE}>:${CMAKE_CURRENT_SOURCE_DIR}>)
  target_ptg_sources(gpu_reshape PRIVATE "gpu_reshape.jdf")
  target_link_libraries(gpu_reshape PRIVATE tests_runtime_common)

  # Testing for communications to and from GPU
  parsec_addtest_executable(C cuda_rtt SOURCES rtt_main.c)
  target_include_directories(cuda_rtt PRIVATE $<$<NOT:${PARSEC_BUILD_INPLACE}>:${CMAKE_CURRENT_SOURCE_DIR}>)
  target_link_libraries(cuda_rtt PRIVATE m)
  target_ptg_sources(cuda_rtt PRIVATE "${PROJECT_SOURCE_DIR}/tests/apps/pingpong/rtt.jdf")
endif(PARSEC_HAVE_CUDA)

if(PARSEC_HAVE_HIP)
  check_language(HIP)
  if(CMAKE_HIP_COMPILER)
    enable_language(HIP)
    include(ParsecCompilePTG)
    set_source_files_properties(ping_kernel.hip.c PROPERTIES LANGUAGE HIP)
    list(APPEND PINGPONG_GPU_KERNEL_SOURCES ping_kernel.hip.c)
  endif(CMAKE_HIP_COMPILER)
endif(PARSEC_HAVE_HIP)

if(PARSEC_HAVE_CUDA OR PARSEC_HAVE_HIP)
  include(ParsecCompilePTG)

  # The application registers the memory of a collection, a taskpool only checks it
  parsec_addtest_executable(C dc_memory_register)
  target_include_directories(dc_memory_register PRIVATE $<$<NOT:${PARSEC_BUILD_INPLACE}>:${CMAKE_CURRENT_SOURCE_DIR}>)
  target_ptg_sources(dc_memory_register PRIVATE "dc_memory_register.jdf")
  target_link_libraries(dc_memory_register PRIVATE tests_runtime_common)

  # Testing device statistics reported over application-chosen intervals
  parsec_addtest_executable(C device_statistics)
  target_include_directories(device_statistics PRIVATE $<$<NOT:${PARSEC_BUILD_INPLACE}>:${CMAKE_CURRENT_SOURCE_DIR}>)
  target_ptg_sources(device_statistics PRIVATE "device_statistics.jdf")
  target_link_libraries(device_statistics PRIVATE tests_runtime_common)
endif()

# Build a single pingpong pair and add the kernels for every enabled GPU
# backend, so CUDA+HIP builds do not define the same test targets twice.
if(PINGPONG_GPU_KERNEL_SOURCES)
  parsec_addtest_executable(C dtd_pingpong SOURCES dtd_pingpong.c ${PINGPONG_GPU_KERNEL_SOURCES})
  target_include_directories(dtd_pingpong PRIVATE $<$<NOT:${PARSEC_BUILD_INPLACE}>:${CMAKE_CURRENT_SOURCE_DIR}>)

  parsec_addtest_executable(C ptg_pingpong SOURCES ${PINGPONG_GPU_KERNEL_SOURCES})
  target_include_directories(ptg_pingpong PRIVATE $<$<NOT:${PARSEC_BUILD_INPLACE}>:${CMAKE_CURRENT_SOURCE_DIR}>)
  target_ptg_sources(ptg_pingpong PRIVATE "ptg_pingpong.jdf")
endif()

if(PARSEC_HAVE_CUDA)
  # A DTD task reading on one GPU what a task on another GPU wrote
  parsec_addtest_executable(C dtd_multigpu_read SOURCES dtd_multigpu_read.c)
  target_link_libraries(dtd_multigpu_read PRIVATE CUDA::cudart)
  # A DTD task inserted once the GPU task that wrote its input is done
  parsec_addtest_executable(C dtd_gpu_late_successor SOURCES dtd_gpu_late_successor.c)
  target_link_libraries(dtd_gpu_late_successor PRIVATE CUDA::cudart)

  # A GPU writer waits for the message that still reads what the previous one wrote
  parsec_addtest_executable(C dtd_gpu_remote_reader SOURCES dtd_gpu_remote_reader.c)
  target_link_libraries(dtd_gpu_remote_reader PRIVATE tests_common tests_runtime_common CUDA::cudart)
endif(PARSEC_HAVE_CUDA)

parsec_addtest_executable(C zonemalloc SOURCES zonemalloc.c)
