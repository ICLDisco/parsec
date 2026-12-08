!
! Copyright (c) 2026      NVIDIA Corporation.  All rights reserved.
!
! The configurations from Fortran: the store (keys, values, the copies that share their
! keys), a context created from a configuration with the generic parsec_init, and the
! configuration of a taskpool.

#define CHECK(condition) if(.not.(condition)) call failed(__LINE__)

SUBROUTINE failed(line)
  integer, intent(in) :: line
  write(*,*) 'kv_config_f.F90:', line, ': check failed'
  stop 1
END SUBROUTINE failed

PROGRAM KV_CONFIG_F

  use, INTRINSIC :: ISO_C_BINDING, only : c_int, c_intptr_t, c_associated
  use parsec_f08_interfaces

interface
  function touch_initialize_f08(block, n) BIND(C, name="touch_initialize")
    use, INTRINSIC :: ISO_C_BINDING, only : c_int
    use parsec_f08_interfaces
    implicit none
    integer(kind=c_int), INTENT(IN), VALUE :: block
    integer(kind=c_int), INTENT(IN), VALUE :: n
    type(parsec_taskpool_t)  :: touch_initialize_f08
  end function touch_initialize_f08

  function touch_finalize_f08() BIND(C, name="touch_finalize")
    use, INTRINSIC :: ISO_C_BINDING, only : c_int
    integer(kind=c_int) :: touch_finalize_f08
  end function touch_finalize_f08
end interface

  integer BLOCK, N
  parameter (BLOCK=10, N=100)

  type(parsec_config_t)   :: config, copy, init_config, from_context, from_taskpool, task_config
  type(parsec_context_t)  :: context
  type(parsec_taskpool_t) :: tp
  integer(c_int)          :: ierr, nkeys, ret
  integer(c_intptr_t)     :: handle
  character(len=64)       :: text
  character(len=1)        :: tiny

  ! The store
  call parsec_config_create(config, ierr)
  CHECK(ierr == 0)
  call parsec_config_get_nkeys(config, nkeys, ierr)
  CHECK(ierr == 0 .and. nkeys == 0)
  text = 'untouched'
  call parsec_config_get(config, 'runtime_num_cores', text, ierr)
  CHECK(ierr /= 0)
  CHECK(trim(text) == 'untouched')

  call parsec_config_set(config, 'runtime_num_cores', '1', ierr)
  CHECK(ierr == 0)
  call parsec_config_get(config, 'runtime_num_cores', text, ierr)
  CHECK(ierr == 0 .and. trim(text) == '1')
  call parsec_config_set(config, 'long_key', 'a longer value', ierr)
  CHECK(ierr == 0)
  call parsec_config_get(config, 'long_key', tiny, ierr)    ! the value is cut to the buffer
  CHECK(ierr == 0 .and. tiny == 'a')
  handle = -42
  call parsec_config_set_intptr(config, 'handle_key', handle, ierr)
  CHECK(ierr == 0)
  call parsec_config_get(config, 'handle_key', text, ierr)
  CHECK(ierr == 0 .and. trim(text) == '-42')

  call parsec_config_get_nkeys(config, nkeys, ierr)
  CHECK(ierr == 0 .and. nkeys == 3)
  call parsec_config_get_nthkey(config, 0, text, ierr)       ! in order of first set, from 0
  CHECK(ierr == 0 .and. trim(text) == 'runtime_num_cores')
  call parsec_config_get_nthkey(config, 2, text, ierr)
  CHECK(ierr == 0 .and. trim(text) == 'handle_key')
  call parsec_config_get_nthkey(config, 3, text, ierr)
  CHECK(ierr /= 0)

  ! A copy shares the keys, and a change is not seen through the other handle
  call parsec_config_dup(config, copy, ierr)
  CHECK(ierr == 0)
  call parsec_config_set(copy, 'runtime_num_cores', '7', ierr)
  CHECK(ierr == 0)
  call parsec_config_get(copy, 'runtime_num_cores', text, ierr)
  CHECK(ierr == 0 .and. trim(text) == '7')
  call parsec_config_get(config, 'runtime_num_cores', text, ierr)
  CHECK(ierr == 0 .and. trim(text) == '1')
  call parsec_config_delete(copy, 'long_key', ierr)
  CHECK(ierr == 0)
  call parsec_config_delete(copy, 'long_key', ierr)          ! once
  CHECK(ierr /= 0)
  call parsec_config_get(config, 'long_key', text, ierr)
  CHECK(ierr == 0)
  call parsec_config_free(copy, ierr)
  CHECK(ierr == 0 .and. .not. c_associated(copy%PTR))
  call parsec_config_free(config, ierr)
  CHECK(ierr == 0)

  ! A context from a configuration, through the generic parsec_init
  call parsec_config_create(init_config, ierr)
  CHECK(ierr == 0)
  call parsec_config_set(init_config, 'runtime_num_cores', '2', ierr)
  CHECK(ierr == 0)
  call parsec_init(init_config, context, ierr)
  CHECK(ierr == 0 .and. c_associated(context%PTR))
  call parsec_config_free(init_config, ierr)                 ! the context holds its own keys

  call parsec_context_get_config(context, from_context, ierr)
  CHECK(ierr == 0)
  call parsec_config_get(from_context, 'runtime_num_cores', text, ierr)
  CHECK(ierr == 0 .and. trim(text) == '2')
  call parsec_config_free(from_context, ierr)

  ! The configuration of a taskpool
  tp = touch_initialize_f08(BLOCK, N)
  call parsec_config_create(task_config, ierr)
  call parsec_config_set(task_config, 'runtime_warn_slow_binding', '0', ierr)
  CHECK(ierr == 0)
  call parsec_taskpool_set_config(tp, task_config, ierr)
  CHECK(ierr == 0)
  call parsec_config_free(task_config, ierr)
  call parsec_taskpool_get_config(tp, from_taskpool, ierr)
  CHECK(ierr == 0)
  call parsec_config_get(from_taskpool, 'runtime_warn_slow_binding', text, ierr)
  CHECK(ierr == 0 .and. trim(text) == '0')
  call parsec_config_free(from_taskpool, ierr)

  call parsec_context_start(context, ret)
  CHECK(ret == 0)
  call parsec_context_add_taskpool(context, tp, ret)
  CHECK(ret == 0)
  call parsec_context_wait(context, ret)
  CHECK(ret == 0)

  ! once started, a taskpool is not configured any more
  call parsec_config_create(task_config, ierr)
  call parsec_taskpool_set_config(tp, task_config, ierr)
  CHECK(ierr /= 0)
  call parsec_config_free(task_config, ierr)

  ret = touch_finalize_f08()
  CHECK(ret == 0)
  call parsec_taskpool_free(tp)
  call parsec_fini(context)
END PROGRAM KV_CONFIG_F
