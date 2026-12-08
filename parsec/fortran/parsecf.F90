! -*- f90 -*-
! Copyright (c) 2013-2020 The University of Tennessee and The University
!                         of Tennessee Research Foundation.  All rights
!                         reserved.
! $COPYRIGHT$

module parsec_f08_interfaces
    use, intrinsic :: ISO_C_BINDING
    IMPLICIT NONE

    type, BIND(C) :: parsec_taskpool_t
      TYPE(C_PTR) :: PTR
    end type parsec_taskpool_t

    type, BIND(C) :: parsec_context_t
      TYPE(C_PTR) :: PTR
    end type parsec_context_t

    ! A set of key/value pairs given to the routine that creates an object. The keys
    ! are the names of the MCA parameters; see parsec_config_t in runtime.h.
    type, BIND(C) :: parsec_config_t
      TYPE(C_PTR) :: PTR
    end type parsec_config_t

    INTERFACE parsec_init
      MODULE PROCEDURE parsec_init_cores, parsec_init_config
    END INTERFACE parsec_init

ABSTRACT INTERFACE
SUBROUTINE parsec_event_cb(tp, cbdata) BIND(C)
    USE, intrinsic :: ISO_C_BINDING, only : C_PTR
    IMPORT parsec_taskpool_t
    IMPLICIT NONE
    TYPE(parsec_taskpool_t), INTENT(IN) :: tp
    TYPE(C_PTR), INTENT(IN)          :: cbdata
END SUBROUTINE
END INTERFACE

INTERFACE
FUNCTION parsec_version_f08(major, minor, patch) &
         BIND(C, name="parsec_version")
    USE, intrinsic :: ISO_C_BINDING, only : C_INT
    IMPLICIT NONE
    INTEGER(KIND=c_int), INTENT(OUT)        :: major
    INTEGER(KIND=c_int), INTENT(OUT)        :: minor
    INTEGER(KIND=c_int), INTENT(OUT)        :: patch
    INTEGER(KIND=c_int)                     :: parsec_version_f08
END FUNCTION parsec_version_f08

FUNCTION parsec_version_ex_f08(len, version_string) &
         BIND(C, name="parsec_version_ex")
    USE, intrinsic :: ISO_C_BINDING, only : C_INT, C_CHAR
    IMPLICIT NONE
    INTEGER(KIND=c_int), INTENT(IN)         :: len
    CHARACTER(KIND=c_char), INTENT(OUT)     :: version_string(*)
    INTEGER(KIND=c_int)                     :: parsec_version_ex_f08
END FUNCTION parsec_version_ex_f08

SUBROUTINE parsec_init_f08(nbcores, ctx, ierr) &
         BIND(C, name="parsec_init_f08")
    USE, intrinsic :: ISO_C_BINDING, only : C_INT
    IMPORT parsec_context_t
    IMPLICIT NONE
    INTEGER(KIND=c_int), VALUE, INTENT(IN)  :: nbcores
    TYPE(parsec_context_t), INTENT(OUT)     :: ctx
    INTEGER(KIND=c_int), INTENT(OUT)        :: ierr
END SUBROUTINE parsec_init_f08

SUBROUTINE parsec_init_config_f08(config, ctx, ierr) &
         BIND(C, name="parsec_init_config_f08")
    USE, intrinsic :: ISO_C_BINDING, only : C_INT
    IMPORT parsec_context_t, parsec_config_t
    IMPLICIT NONE
    TYPE(parsec_config_t), INTENT(IN)       :: config
    TYPE(parsec_context_t), INTENT(OUT)     :: ctx
    INTEGER(KIND=c_int), INTENT(OUT)        :: ierr
END SUBROUTINE parsec_init_config_f08

SUBROUTINE parsec_config_create_f08(config, ierr) &
         BIND(C, name="parsec_config_create_f08")
    USE, intrinsic :: ISO_C_BINDING, only : C_INT
    IMPORT parsec_config_t
    IMPLICIT NONE
    TYPE(parsec_config_t), INTENT(OUT)      :: config
    INTEGER(KIND=c_int), INTENT(OUT)        :: ierr
END SUBROUTINE parsec_config_create_f08

SUBROUTINE parsec_config_dup_f08(config, dup, ierr) &
         BIND(C, name="parsec_config_dup_f08")
    USE, intrinsic :: ISO_C_BINDING, only : C_INT
    IMPORT parsec_config_t
    IMPLICIT NONE
    TYPE(parsec_config_t), INTENT(IN)       :: config
    TYPE(parsec_config_t), INTENT(OUT)      :: dup
    INTEGER(KIND=c_int), INTENT(OUT)        :: ierr
END SUBROUTINE parsec_config_dup_f08

SUBROUTINE parsec_config_free_f08(config, ierr) &
         BIND(C, name="parsec_config_free_f08")
    USE, intrinsic :: ISO_C_BINDING, only : C_INT
    IMPORT parsec_config_t
    IMPLICIT NONE
    TYPE(parsec_config_t), INTENT(INOUT)    :: config
    INTEGER(KIND=c_int), INTENT(OUT)        :: ierr
END SUBROUTINE parsec_config_free_f08

SUBROUTINE parsec_config_set_f08(config, key, value, ierr) &
         BIND(C, name="parsec_config_set_f08")
    USE, intrinsic :: ISO_C_BINDING, only : C_INT, C_CHAR
    IMPORT parsec_config_t
    IMPLICIT NONE
    TYPE(parsec_config_t), INTENT(IN)       :: config
    CHARACTER(KIND=c_char), INTENT(IN)      :: key(*)
    CHARACTER(KIND=c_char), INTENT(IN)      :: value(*)
    INTEGER(KIND=c_int), INTENT(OUT)        :: ierr
END SUBROUTINE parsec_config_set_f08

SUBROUTINE parsec_config_set_intptr_f08(config, key, value, ierr) &
         BIND(C, name="parsec_config_set_intptr_f08")
    USE, intrinsic :: ISO_C_BINDING, only : C_INT, C_CHAR, C_INTPTR_T
    IMPORT parsec_config_t
    IMPLICIT NONE
    TYPE(parsec_config_t), INTENT(IN)       :: config
    CHARACTER(KIND=c_char), INTENT(IN)      :: key(*)
    INTEGER(KIND=c_intptr_t), INTENT(IN)    :: value
    INTEGER(KIND=c_int), INTENT(OUT)        :: ierr
END SUBROUTINE parsec_config_set_intptr_f08

SUBROUTINE parsec_config_set_comm_f08(config, comm, ierr) &
         BIND(C, name="parsec_config_set_comm_f08")
    USE, intrinsic :: ISO_C_BINDING, only : C_INT
    IMPORT parsec_config_t
    IMPLICIT NONE
    TYPE(parsec_config_t), INTENT(IN)       :: config
    INTEGER(KIND=c_int), INTENT(IN)         :: comm
    INTEGER(KIND=c_int), INTENT(OUT)        :: ierr
END SUBROUTINE parsec_config_set_comm_f08

SUBROUTINE parsec_config_delete_f08(config, key, ierr) &
         BIND(C, name="parsec_config_delete_f08")
    USE, intrinsic :: ISO_C_BINDING, only : C_INT, C_CHAR
    IMPORT parsec_config_t
    IMPLICIT NONE
    TYPE(parsec_config_t), INTENT(IN)       :: config
    CHARACTER(KIND=c_char), INTENT(IN)      :: key(*)
    INTEGER(KIND=c_int), INTENT(OUT)        :: ierr
END SUBROUTINE parsec_config_delete_f08

SUBROUTINE parsec_config_get_f08(config, key, value, value_len, ierr) &
         BIND(C, name="parsec_config_get_f08")
    USE, intrinsic :: ISO_C_BINDING, only : C_INT, C_CHAR
    IMPORT parsec_config_t
    IMPLICIT NONE
    TYPE(parsec_config_t), INTENT(IN)       :: config
    CHARACTER(KIND=c_char), INTENT(IN)      :: key(*)
    CHARACTER(KIND=c_char), INTENT(INOUT)   :: value(*)
    INTEGER(KIND=c_int), INTENT(IN)         :: value_len
    INTEGER(KIND=c_int), INTENT(OUT)        :: ierr
END SUBROUTINE parsec_config_get_f08

SUBROUTINE parsec_config_get_nkeys_f08(config, nkeys, ierr) &
         BIND(C, name="parsec_config_get_nkeys_f08")
    USE, intrinsic :: ISO_C_BINDING, only : C_INT
    IMPORT parsec_config_t
    IMPLICIT NONE
    TYPE(parsec_config_t), INTENT(IN)       :: config
    INTEGER(KIND=c_int), INTENT(OUT)        :: nkeys
    INTEGER(KIND=c_int), INTENT(OUT)        :: ierr
END SUBROUTINE parsec_config_get_nkeys_f08

SUBROUTINE parsec_config_get_nthkey_f08(config, n, key, key_len, ierr) &
         BIND(C, name="parsec_config_get_nthkey_f08")
    USE, intrinsic :: ISO_C_BINDING, only : C_INT, C_CHAR
    IMPORT parsec_config_t
    IMPLICIT NONE
    TYPE(parsec_config_t), INTENT(IN)       :: config
    INTEGER(KIND=c_int), INTENT(IN)         :: n
    CHARACTER(KIND=c_char), INTENT(INOUT)   :: key(*)
    INTEGER(KIND=c_int), INTENT(IN)         :: key_len
    INTEGER(KIND=c_int), INTENT(OUT)        :: ierr
END SUBROUTINE parsec_config_get_nthkey_f08

SUBROUTINE parsec_context_get_config_f08(ctx, config, ierr) &
         BIND(C, name="parsec_context_get_config_f08")
    USE, intrinsic :: ISO_C_BINDING, only : C_INT
    IMPORT parsec_context_t, parsec_config_t
    IMPLICIT NONE
    TYPE(parsec_context_t), INTENT(IN)      :: ctx
    TYPE(parsec_config_t), INTENT(OUT)      :: config
    INTEGER(KIND=c_int), INTENT(OUT)        :: ierr
END SUBROUTINE parsec_context_get_config_f08

SUBROUTINE parsec_taskpool_set_config_f08(tp, config, ierr) &
         BIND(C, name="parsec_taskpool_set_config_f08")
    USE, intrinsic :: ISO_C_BINDING, only : C_INT
    IMPORT parsec_taskpool_t, parsec_config_t
    IMPLICIT NONE
    TYPE(parsec_taskpool_t), INTENT(IN)     :: tp
    TYPE(parsec_config_t), INTENT(IN)       :: config
    INTEGER(KIND=c_int), INTENT(OUT)        :: ierr
END SUBROUTINE parsec_taskpool_set_config_f08

SUBROUTINE parsec_taskpool_get_config_f08(tp, config, ierr) &
         BIND(C, name="parsec_taskpool_get_config_f08")
    USE, intrinsic :: ISO_C_BINDING, only : C_INT
    IMPORT parsec_taskpool_t, parsec_config_t
    IMPLICIT NONE
    TYPE(parsec_taskpool_t), INTENT(IN)     :: tp
    TYPE(parsec_config_t), INTENT(OUT)      :: config
    INTEGER(KIND=c_int), INTENT(OUT)        :: ierr
END SUBROUTINE parsec_taskpool_get_config_f08

SUBROUTINE parsec_fini_f08(context,ierr) &
           BIND(C, name="parsec_fini_f08")
    USE, intrinsic :: ISO_C_BINDING, only : C_INT
    IMPORT parsec_context_t
    IMPLICIT NONE
    TYPE(parsec_context_t), INTENT(INOUT)   :: context
    INTEGER(KIND=c_int), INTENT(OUT)        :: ierr
END SUBROUTINE parsec_fini_f08

FUNCTION parsec_compose_f08(start, next) &
         BIND(C, name="parsec_compose")
    IMPORT parsec_taskpool_t
    IMPLICIT NONE
    TYPE(parsec_taskpool_t), VALUE, INTENT(IN) :: start
    TYPE(parsec_taskpool_t), VALUE, INTENT(IN) :: next
    TYPE(parsec_taskpool_t)                    :: parsec_compose_f08
END FUNCTION parsec_compose_f08

SUBROUTINE parsec_taskpool_free_f08(ctx) &
         BIND(C, name="parsec_taskpool_free")
    USE, intrinsic :: ISO_C_BINDING, only : C_INT
    IMPORT parsec_taskpool_t
    IMPLICIT NONE
    TYPE(parsec_taskpool_t), VALUE, INTENT(IN) :: ctx
END SUBROUTINE parsec_taskpool_free_f08

FUNCTION parsec_context_add_taskpool_f08(ctx, tp) &
           BIND(C, name="parsec_context_add_taskpool")
    USE, intrinsic :: ISO_C_BINDING, only : C_INT
    IMPORT parsec_taskpool_t, parsec_context_t
    IMPLICIT NONE
    TYPE(parsec_context_t), VALUE, INTENT(IN)  :: ctx
    TYPE(parsec_taskpool_t), VALUE, INTENT(IN) :: tp
    INTEGER(KIND=c_int)                        :: parsec_context_add_taskpool_f08
END FUNCTION parsec_context_add_taskpool_f08

FUNCTION parsec_context_wait_f08(context) &
           BIND(C, name="parsec_context_wait")
    USE, intrinsic :: ISO_C_BINDING, only : C_INT
    IMPORT parsec_context_t
    IMPLICIT NONE
    TYPE(parsec_context_t), VALUE, INTENT(IN)   :: context
    INTEGER(KIND=c_int)                         :: parsec_context_wait_f08
END FUNCTION parsec_context_wait_f08

FUNCTION parsec_context_start_f08(context) &
           BIND(C, name="parsec_context_start")
    USE, intrinsic :: ISO_C_BINDING, only : C_INT
    IMPORT parsec_context_t
    IMPLICIT NONE
    TYPE(parsec_context_t), VALUE, INTENT(IN)   :: context
    INTEGER(KIND=c_int)                         :: parsec_context_start_f08
END FUNCTION parsec_context_start_f08

FUNCTION parsec_context_test_f08(context) &
           BIND(C, name="parsec_context_test")
    USE, intrinsic :: ISO_C_BINDING, only : C_INT
    IMPORT parsec_context_t
    IMPLICIT NONE
    TYPE(parsec_context_t), VALUE, INTENT(IN)   :: context
    INTEGER(KIND=c_int)                         :: parsec_context_test_f08
END FUNCTION parsec_context_test_f08

SUBROUTINE parsec_taskpool_set_complete_callback_f08(tp, complete_cb, &
                                                     complete_data, ierr) &
           BIND( C, name="parsec_taskpool_set_complete_callback_f08")
    USE, intrinsic :: ISO_C_BINDING, only : C_PTR, C_INT, C_FUNPTR
    IMPORT parsec_taskpool_t
    IMPLICIT NONE
    TYPE(parsec_taskpool_t), VALUE, INTENT(IN) :: tp
    TYPE(C_FUNPTR), INTENT(IN)              :: complete_cb
    TYPE(C_PTR), INTENT(IN)                 :: complete_data
    INTEGER(KIND=C_INT), INTENT(OUT)        :: ierr
END SUBROUTINE parsec_taskpool_set_complete_callback_f08

SUBROUTINE parsec_taskpool_get_complete_callback_f08(tp, complete_cb, &
                                                     complete_data, ierr) &
           BIND(C, name="parsec_taskpool_get_complete_callback_f08")
    USE, intrinsic :: ISO_C_BINDING, only : C_PTR, C_INT, C_FUNPTR
    IMPORT parsec_taskpool_t
    IMPLICIT NONE
    TYPE(parsec_taskpool_t), VALUE, INTENT(IN) :: tp
    TYPE(C_FUNPTR), INTENT(OUT)             :: complete_cb
    TYPE(C_PTR), INTENT(OUT)                :: complete_data
    INTEGER(KIND=C_INT), INTENT(OUT)        :: ierr
END SUBROUTINE parsec_taskpool_get_complete_callback_f08

SUBROUTINE parsec_taskpool_set_enqueue_callback_f08(tp, enqueue_cb, &
                                                    enqueue_data, ierr) &
           BIND( C, name="parsec_taskpool_set_enqueue_callback_f08")
    USE, intrinsic :: ISO_C_BINDING, only : C_PTR, C_INT, C_FUNPTR
    IMPORT parsec_taskpool_t
    IMPLICIT NONE
    TYPE(parsec_taskpool_t), VALUE, INTENT(IN) :: tp
    TYPE(C_FUNPTR), INTENT(IN)              :: enqueue_cb
    TYPE(C_PTR), INTENT(IN)                 :: enqueue_data
    INTEGER(KIND=C_INT), INTENT(OUT)        :: ierr
END SUBROUTINE parsec_taskpool_set_enqueue_callback_f08

SUBROUTINE parsec_taskpool_get_enqueue_callback_f08(tp, enqueue_cb, &
                                                    enqueue_data, ierr) &
           BIND(C, name="parsec_taskpool_get_enqueue_callback_f08")
    USE, intrinsic :: ISO_C_BINDING, only : C_PTR, C_INT, C_FUNPTR
    IMPORT parsec_taskpool_t
    IMPLICIT NONE
    TYPE(parsec_taskpool_t), VALUE, INTENT(IN) :: tp
    TYPE(C_FUNPTR), INTENT(OUT)             :: enqueue_cb
    TYPE(C_PTR), INTENT(OUT)                :: enqueue_data
    INTEGER(KIND=C_INT), INTENT(OUT)        :: ierr
END SUBROUTINE parsec_taskpool_get_enqueue_callback_f08

SUBROUTINE parsec_taskpool_set_priority_f08(tp, priority, &
           ierr) BIND( C, name="parsec_taskpool_set_priority_f08")
    USE, intrinsic :: ISO_C_BINDING, only : C_INT
    IMPORT parsec_taskpool_t
    IMPLICIT NONE
    TYPE(parsec_taskpool_t), VALUE, INTENT(IN) :: tp
    INTEGER(KIND=C_INT), VALUE, INTENT(IN)  :: priority
    INTEGER(KIND=C_INT), INTENT(OUT)        :: ierr
END SUBROUTINE parsec_taskpool_set_priority_f08
END INTERFACE

CONTAINS

! parsec_init(nbcores, ctx, ierr) or parsec_init(config, ctx, ierr): the generic
! selects on the type of its first argument, as parsec_init() does in C.
SUBROUTINE parsec_init_cores(nbcores, ctx, ierr)
    USE, intrinsic :: ISO_C_BINDING, only : C_INT
    IMPLICIT NONE
    INTEGER(KIND=c_int), VALUE, INTENT(IN)     :: nbcores
    TYPE(parsec_context_t), INTENT(OUT)        :: ctx
    INTEGER(KIND=c_int), OPTIONAL, INTENT(OUT) :: ierr
    INTEGER(KIND=c_int)                        :: c_err

    call parsec_init_f08(nbcores, ctx, c_err)
    if(present(ierr)) ierr = c_err
END SUBROUTINE parsec_init_cores

! The context is created from the keys of the configuration, which the caller keeps.
SUBROUTINE parsec_init_config(config, ctx, ierr)
    USE, intrinsic :: ISO_C_BINDING, only : C_INT
    IMPLICIT NONE
    TYPE(parsec_config_t), INTENT(IN)          :: config
    TYPE(parsec_context_t), INTENT(OUT)        :: ctx
    INTEGER(KIND=c_int), OPTIONAL, INTENT(OUT) :: ierr
    INTEGER(KIND=c_int)                        :: c_err

    call parsec_init_config_f08(config, ctx, c_err)
    if(present(ierr)) ierr = c_err
END SUBROUTINE parsec_init_config

SUBROUTINE parsec_config_create(config, ierr)
    USE, intrinsic :: ISO_C_BINDING, only : C_INT
    IMPLICIT NONE
    TYPE(parsec_config_t), INTENT(OUT)         :: config
    INTEGER(KIND=c_int), OPTIONAL, INTENT(OUT) :: ierr
    INTEGER(KIND=c_int)                        :: c_err

    call parsec_config_create_f08(config, c_err)
    if(present(ierr)) ierr = c_err
END SUBROUTINE parsec_config_create

! A handle on the same keys: nothing is copied until one of them is modified.
SUBROUTINE parsec_config_dup(config, dup, ierr)
    USE, intrinsic :: ISO_C_BINDING, only : C_INT
    IMPLICIT NONE
    TYPE(parsec_config_t), INTENT(IN)          :: config
    TYPE(parsec_config_t), INTENT(OUT)         :: dup
    INTEGER(KIND=c_int), OPTIONAL, INTENT(OUT) :: ierr
    INTEGER(KIND=c_int)                        :: c_err

    call parsec_config_dup_f08(config, dup, c_err)
    if(present(ierr)) ierr = c_err
END SUBROUTINE parsec_config_dup

SUBROUTINE parsec_config_free(config, ierr)
    USE, intrinsic :: ISO_C_BINDING, only : C_INT
    IMPLICIT NONE
    TYPE(parsec_config_t), INTENT(INOUT)       :: config
    INTEGER(KIND=c_int), OPTIONAL, INTENT(OUT) :: ierr
    INTEGER(KIND=c_int)                        :: c_err

    call parsec_config_free_f08(config, c_err)
    if(present(ierr)) ierr = c_err
END SUBROUTINE parsec_config_free

! The key and the value are taken without their trailing blanks.
SUBROUTINE parsec_config_set(config, key, value, ierr)
    USE, intrinsic :: ISO_C_BINDING, only : C_INT, C_NULL_CHAR
    IMPLICIT NONE
    TYPE(parsec_config_t), INTENT(IN)          :: config
    CHARACTER(LEN=*), INTENT(IN)               :: key
    CHARACTER(LEN=*), INTENT(IN)               :: value
    INTEGER(KIND=c_int), OPTIONAL, INTENT(OUT) :: ierr
    INTEGER(KIND=c_int)                        :: c_err

    call parsec_config_set_f08(config, trim(key)//C_NULL_CHAR, trim(value)//C_NULL_CHAR, c_err)
    if(present(ierr)) ierr = c_err
END SUBROUTINE parsec_config_set

! A value as wide as a pointer, like the handle of a communicator
SUBROUTINE parsec_config_set_intptr(config, key, value, ierr)
    USE, intrinsic :: ISO_C_BINDING, only : C_INT, C_INTPTR_T, C_NULL_CHAR
    IMPLICIT NONE
    TYPE(parsec_config_t), INTENT(IN)          :: config
    CHARACTER(LEN=*), INTENT(IN)               :: key
    INTEGER(KIND=c_intptr_t), INTENT(IN)       :: value
    INTEGER(KIND=c_int), OPTIONAL, INTENT(OUT) :: ierr
    INTEGER(KIND=c_int)                        :: c_err

    call parsec_config_set_intptr_f08(config, trim(key)//C_NULL_CHAR, value, c_err)
    if(present(ierr)) ierr = c_err
END SUBROUTINE parsec_config_set_intptr

! Run the context on a communicator, instead of a duplicate of MPI_COMM_WORLD: comm is an
! MPI communicator of Fortran (an INTEGER, or the MPI_VAL of a TYPE(MPI_Comm)). The
! result is PARSEC_ERR_NOT_SUPPORTED if there is no MPI.
SUBROUTINE parsec_config_set_comm(config, comm, ierr)
    USE, intrinsic :: ISO_C_BINDING, only : C_INT
    IMPLICIT NONE
    TYPE(parsec_config_t), INTENT(IN)          :: config
    INTEGER(KIND=c_int), INTENT(IN)            :: comm
    INTEGER(KIND=c_int), OPTIONAL, INTENT(OUT) :: ierr
    INTEGER(KIND=c_int)                        :: c_err

    call parsec_config_set_comm_f08(config, comm, c_err)
    if(present(ierr)) ierr = c_err
END SUBROUTINE parsec_config_set_comm

SUBROUTINE parsec_config_delete(config, key, ierr)
    USE, intrinsic :: ISO_C_BINDING, only : C_INT, C_NULL_CHAR
    IMPLICIT NONE
    TYPE(parsec_config_t), INTENT(IN)          :: config
    CHARACTER(LEN=*), INTENT(IN)               :: key
    INTEGER(KIND=c_int), OPTIONAL, INTENT(OUT) :: ierr
    INTEGER(KIND=c_int)                        :: c_err

    call parsec_config_delete_f08(config, trim(key)//C_NULL_CHAR, c_err)
    if(present(ierr)) ierr = c_err
END SUBROUTINE parsec_config_delete

! The value, padded with blanks (cut if value is too short). ierr is not 0 if the key is not
! set, and value is then unchanged.
SUBROUTINE parsec_config_get(config, key, value, ierr)
    USE, intrinsic :: ISO_C_BINDING, only : C_INT, C_NULL_CHAR
    IMPLICIT NONE
    TYPE(parsec_config_t), INTENT(IN)          :: config
    CHARACTER(LEN=*), INTENT(IN)               :: key
    CHARACTER(LEN=*), INTENT(INOUT)            :: value
    INTEGER(KIND=c_int), OPTIONAL, INTENT(OUT) :: ierr
    INTEGER(KIND=c_int)                        :: c_err

    call parsec_config_get_f08(config, trim(key)//C_NULL_CHAR, value, int(len(value), C_INT), c_err)
    if(present(ierr)) ierr = c_err
END SUBROUTINE parsec_config_get

SUBROUTINE parsec_config_get_nkeys(config, nkeys, ierr)
    USE, intrinsic :: ISO_C_BINDING, only : C_INT
    IMPLICIT NONE
    TYPE(parsec_config_t), INTENT(IN)          :: config
    INTEGER(KIND=c_int), INTENT(OUT)           :: nkeys
    INTEGER(KIND=c_int), OPTIONAL, INTENT(OUT) :: ierr
    INTEGER(KIND=c_int)                        :: c_err

    call parsec_config_get_nkeys_f08(config, nkeys, c_err)
    if(present(ierr)) ierr = c_err
END SUBROUTINE parsec_config_get_nkeys

! The name of the n-th key, in order of first set; n starts at 0, like MPI_Info_get_nthkey
SUBROUTINE parsec_config_get_nthkey(config, n, key, ierr)
    USE, intrinsic :: ISO_C_BINDING, only : C_INT
    IMPLICIT NONE
    TYPE(parsec_config_t), INTENT(IN)          :: config
    INTEGER(KIND=c_int), INTENT(IN)            :: n
    CHARACTER(LEN=*), INTENT(INOUT)            :: key
    INTEGER(KIND=c_int), OPTIONAL, INTENT(OUT) :: ierr
    INTEGER(KIND=c_int)                        :: c_err

    call parsec_config_get_nthkey_f08(config, n, key, int(len(key), C_INT), c_err)
    if(present(ierr)) ierr = c_err
END SUBROUTINE parsec_config_get_nthkey

! The keys of the context, as a handle to release with parsec_config_free
SUBROUTINE parsec_context_get_config(ctx, config, ierr)
    USE, intrinsic :: ISO_C_BINDING, only : C_INT
    IMPLICIT NONE
    TYPE(parsec_context_t), INTENT(IN)         :: ctx
    TYPE(parsec_config_t), INTENT(OUT)         :: config
    INTEGER(KIND=c_int), OPTIONAL, INTENT(OUT) :: ierr
    INTEGER(KIND=c_int)                        :: c_err

    call parsec_context_get_config_f08(ctx, config, c_err)
    if(present(ierr)) ierr = c_err
END SUBROUTINE parsec_context_get_config

! Only before the taskpool is added to a context; the configuration is copied
SUBROUTINE parsec_taskpool_set_config(tp, config, ierr)
    USE, intrinsic :: ISO_C_BINDING, only : C_INT
    IMPLICIT NONE
    TYPE(parsec_taskpool_t), INTENT(IN)        :: tp
    TYPE(parsec_config_t), INTENT(IN)          :: config
    INTEGER(KIND=c_int), OPTIONAL, INTENT(OUT) :: ierr
    INTEGER(KIND=c_int)                        :: c_err

    call parsec_taskpool_set_config_f08(tp, config, c_err)
    if(present(ierr)) ierr = c_err
END SUBROUTINE parsec_taskpool_set_config

SUBROUTINE parsec_taskpool_get_config(tp, config, ierr)
    USE, intrinsic :: ISO_C_BINDING, only : C_INT
    IMPLICIT NONE
    TYPE(parsec_taskpool_t), INTENT(IN)        :: tp
    TYPE(parsec_config_t), INTENT(OUT)         :: config
    INTEGER(KIND=c_int), OPTIONAL, INTENT(OUT) :: ierr
    INTEGER(KIND=c_int)                        :: c_err

    call parsec_taskpool_get_config_f08(tp, config, c_err)
    if(present(ierr)) ierr = c_err
END SUBROUTINE parsec_taskpool_get_config

SUBROUTINE parsec_fini(context, ierr)
    USE, intrinsic :: ISO_C_BINDING, only : C_INT
    IMPLICIT NONE
    TYPE(parsec_context_t), INTENT(INOUT)      :: context
    INTEGER(KIND=C_INT), OPTIONAL, INTENT(OUT) :: ierr
    INTEGER(KIND=C_INT)                        :: c_err

    call parsec_fini_f08(context, c_err)
    if(present(ierr)) ierr = c_err
END SUBROUTINE parsec_fini

SUBROUTINE parsec_taskpool_free(ctx, ierr)
    USE, intrinsic :: ISO_C_BINDING, only : C_INT
    IMPLICIT NONE
    TYPE(parsec_taskpool_t), INTENT(IN) :: ctx
    INTEGER(KIND=C_INT), OPTIONAL, INTENT(OUT) :: ierr

    call parsec_taskpool_free_f08(ctx)
    if(present(ierr)) ierr = 0
END SUBROUTINE parsec_taskpool_free

SUBROUTINE parsec_context_add_taskpool(ctx, tp, ierr)
    USE, intrinsic :: ISO_C_BINDING, only : C_INT
    IMPLICIT NONE
    TYPE(parsec_context_t), INTENT(IN)          :: ctx
    TYPE(parsec_taskpool_t), INTENT(IN)         :: tp
    INTEGER(KIND=C_INT), OPTIONAL, INTENT(OUT)  :: ierr
    INTEGER(KIND=C_INT)                         :: c_err

    c_err = parsec_context_add_taskpool_f08(ctx, tp)
    if(present(ierr)) ierr = c_err
END SUBROUTINE parsec_context_add_taskpool

! This function should be deprecated in same time as it's C counterpart.
! The correct name should be parsec_context_add_taskpool.
SUBROUTINE parsec_enqueue(ctx, tp, ierr)
    USE, intrinsic :: ISO_C_BINDING, only : C_INT
    IMPLICIT NONE
    TYPE(parsec_context_t), INTENT(IN)          :: ctx
    TYPE(parsec_taskpool_t), INTENT(IN)         :: tp
    INTEGER(KIND=C_INT), OPTIONAL, INTENT(OUT)  :: ierr

    call parsec_context_add_taskpool(ctx, tp, ierr)
END SUBROUTINE parsec_enqueue

SUBROUTINE parsec_context_wait(context, ierr)
    USE, intrinsic :: ISO_C_BINDING, only : C_INT
    IMPLICIT NONE
    TYPE(parsec_context_t), INTENT(IN)         :: context
    INTEGER(KIND=C_INT), OPTIONAL, INTENT(OUT) :: ierr
    INTEGER(KIND=C_INT)                        :: c_err

    c_err = parsec_context_wait_f08(context)
    if(present(ierr)) ierr = c_err
END SUBROUTINE parsec_context_wait

SUBROUTINE parsec_context_start(context, ierr)
    USE, intrinsic :: ISO_C_BINDING, only : C_INT
    IMPLICIT NONE
    TYPE(parsec_context_t), INTENT(IN)         :: context
    INTEGER(KIND=C_INT), OPTIONAL, INTENT(OUT) :: ierr
    INTEGER(KIND=C_INT)                        :: c_err

    c_err = parsec_context_start_f08(context)
    if(present(ierr)) ierr = c_err
END SUBROUTINE parsec_context_start

SUBROUTINE parsec_context_test(context, ierr)
    USE, intrinsic :: ISO_C_BINDING, only : C_INT
    IMPLICIT NONE
    TYPE(parsec_context_t), INTENT(IN)         :: context
    INTEGER(KIND=C_INT), INTENT(OUT)           :: ierr

    ierr = parsec_context_test_f08(context)
END SUBROUTINE parsec_context_test

SUBROUTINE parsec_taskpool_set_complete_callback(tp, complete_cb, &
                                                 complete_data, ierr)
    USE, intrinsic :: ISO_C_BINDING, only : C_PTR, C_INT, C_FUNPTR
    IMPLICIT NONE
    TYPE(parsec_taskpool_t)                    :: tp
    PROCEDURE(parsec_event_cb), BIND(C)        :: complete_cb
    TYPE(C_PTR), INTENT(IN)                    :: complete_data
    INTEGER(KIND=C_INT), OPTIONAL, INTENT(OUT) :: ierr
    TYPE(C_FUNPTR)                             :: c_fct
    INTEGER(KIND=C_INT)                        :: c_err

    c_fct = C_FUNLOC(complete_cb)
    call parsec_taskpool_set_complete_callback_f08(tp, c_fct, &
                                                   complete_data, c_err)
    if(present(ierr)) ierr = c_err
END SUBROUTINE parsec_taskpool_set_complete_callback

SUBROUTINE parsec_taskpool_get_complete_callback(tp, complete_cb, &
                                                 complete_data, ierr)
    USE, intrinsic :: ISO_C_BINDING, only : C_PTR, C_INT
    IMPLICIT NONE
    TYPE(parsec_taskpool_t)                     :: tp
    PROCEDURE(parsec_event_cb), POINTER, INTENT(OUT) :: complete_cb
    TYPE(C_PTR), INTENT(OUT)                    :: complete_data
    INTEGER(KIND=C_INT), OPTIONAL, INTENT(OUT)  :: ierr
    TYPE(C_FUNPTR)                              :: c_fun
    INTEGER(KIND=C_INT)                         :: c_err

    call parsec_taskpool_get_complete_callback_f08(tp, c_fun, &
                                                   complete_data, c_err)
    call C_F_PROCPOINTER(c_fun, complete_cb)
    if(present(ierr)) ierr = c_err
END SUBROUTINE parsec_taskpool_get_complete_callback

SUBROUTINE parsec_taskpool_set_enqueue_callback(tp, enqueue_cb, &
                                                enqueue_data, ierr)
    USE, intrinsic :: ISO_C_BINDING, only : C_PTR, C_INT, C_FUNPTR
    IMPLICIT NONE
    TYPE(parsec_taskpool_t)                    :: tp
    PROCEDURE(parsec_event_cb), BIND(C)        :: enqueue_cb
    TYPE(C_PTR), INTENT(IN)                    :: enqueue_data
    INTEGER(KIND=C_INT), OPTIONAL, INTENT(OUT) :: ierr
    TYPE(C_FUNPTR)                             :: c_fct
    INTEGER(KIND=C_INT)                        :: c_err

    c_fct = C_FUNLOC(enqueue_cb)
    call parsec_taskpool_set_enqueue_callback_f08(tp, c_fct, &
                                                  enqueue_data, c_err)
    if(present(ierr)) ierr = c_err
END SUBROUTINE parsec_taskpool_set_enqueue_callback

SUBROUTINE parsec_taskpool_get_enqueue_callback(tp, enqueue_cb, &
                                                enqueue_data, ierr)
    USE, intrinsic :: ISO_C_BINDING, only : C_PTR, C_INT
    IMPLICIT NONE
    TYPE(parsec_taskpool_t)                     :: tp
    PROCEDURE(parsec_event_cb), POINTER, INTENT(OUT) :: enqueue_cb
    TYPE(C_PTR), INTENT(OUT)                    :: enqueue_data
    INTEGER(KIND=C_INT), OPTIONAL, INTENT(OUT)  :: ierr
    TYPE(C_FUNPTR)                              :: c_fun
    INTEGER(KIND=C_INT)                         :: c_err

    call parsec_taskpool_get_enqueue_callback_f08(tp, c_fun, &
                                                  enqueue_data, c_err)
    call C_F_PROCPOINTER(c_fun, enqueue_cb)
    if(present(ierr)) ierr = c_err
END SUBROUTINE parsec_taskpool_get_enqueue_callback

SUBROUTINE parsec_taskpool_set_priority(tp, priority, ierr)
    USE, intrinsic :: ISO_C_BINDING, only : C_INT
    IMPLICIT NONE
    TYPE(parsec_taskpool_t)                    :: tp
    INTEGER(KIND=C_INT), VALUE, INTENT(IN)     :: priority
    INTEGER(KIND=C_INT), OPTIONAL, INTENT(OUT) :: ierr
    INTEGER(KIND=C_INT)                        :: c_err

    call parsec_taskpool_set_priority_f08(tp, priority, c_err)
    if(present(ierr)) ierr = c_err
END SUBROUTINE parsec_taskpool_set_priority

end module parsec_f08_interfaces

