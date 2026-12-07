/*
 * Copyright (c) 2026      NVIDIA Corporation.  All rights reserved.
 */

/**
 * PARSEC_DATA_COPY_RELEASE on a self-contained data: a data without a data
 * collection, one attached host copy, and several users of the copy that each
 * give their reference back at the same time.
 *
 * The copy starts with the reference of the data and one per user, so the last
 * user to release it finds the data held by its copy only, and has to release
 * the pair. A release that is not the last one must never keep a reference on
 * the data while it leaves: the last one counts every reference it finds on the
 * data, concludes that one of them is still in use, and, since the other has
 * gone, nobody looks again. The data and its copy then hold one another, and
 * the chunk never goes back to the arena.
 *
 * Each round checks that the chunk is back in the arena (arena->used) once all
 * the users are done. The race needs the users to run together: it is a stress
 * test, that cannot fail when the release is right, and that fails reliably (a
 * few rounds in a thousand) when it is not.
 *
 * It spins, so it must not depend on having a core for each thread (a shared CI machine does
 * not): the waits give the core back regularly, and a series stops after a time budget even when
 * it has not done all of its rounds.
 *
 * Options, after "--" (the rest is for PaRSEC):
 *   -n=N   number of rounds of each series (default 300000)
 *   -t=S   time budget of each series, in seconds (default 10)
 */

#define _GNU_SOURCE
#include <sched.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <pthread.h>
#include <unistd.h>

#include "parsec.h"
#include "parsec/arena.h"
#include "parsec/data_internal.h"
#include "tests/tests_runtime.h"

#define MAX_USERS 3

typedef struct {
    int                    id;
    _Atomic(int)          *stop;
    _Atomic(long)         *round;       /* the round the main thread is asking for */
    _Atomic(long)         *done;        /* [id]: the last round this user finished */
    parsec_data_copy_t   **copy;        /* the copy of the current round */
    int                    cpu;         /* where to run it, -1 anywhere */
} user_t;

/* The cores this process may use, before PaRSEC binds the calling thread to one of them (and
 * the threads it creates would all inherit that single core). The users spin: they need a core
 * of their own to run together, which is what exposes the race. */
#if defined(__linux__)
static cpu_set_t allowed_cpus;
static int have_allowed_cpus = 0;

static void remember_cpus(void)
{
    have_allowed_cpus = (0 == sched_getaffinity(0, sizeof(allowed_cpus), &allowed_cpus));
}

static void restore_cpus(void)
{
    if( have_allowed_cpus )
        pthread_setaffinity_np(pthread_self(), sizeof(allowed_cpus), &allowed_cpus);
}

static int nb_cpus(void)
{
    return have_allowed_cpus ? CPU_COUNT(&allowed_cpus) : 0;
}

static int nth_cpu(int nth)
{
    for( int cpu = 0; cpu < CPU_SETSIZE; cpu++ ) {
        if( CPU_ISSET(cpu, &allowed_cpus) && (0 == nth--) ) return cpu;
    }
    return -1;
}

static void bind_to(int cpu)
{
    cpu_set_t set;
    if( cpu < 0 ) return;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
}
#else
static void remember_cpus(void) { }
static void restore_cpus(void) { }
static int nb_cpus(void) { return 0; }
static int nth_cpu(int nth) { (void)nth; return -1; }
static void bind_to(int cpu) { (void)cpu; }
#endif

/* One step of a wait. A wait spins, since the race needs the users to be at it together, and
 * gives the core back only after it has been going on for much longer than the rounds take, which
 * means that the threads share fewer cores than there are of them (a busy machine, a CI runner
 * with a quota): they would otherwise wait for a scheduler time slice at each round. */
#define SPINS_BEFORE_YIELD (1u << 19)

static inline void relax(unsigned *spins)
{
    if( ++(*spins) > SPINS_BEFORE_YIELD ) sched_yield();
}

static double now_seconds(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

static void *user_main(void *arg)
{
    user_t *user = (user_t *)arg;
    long last = 0;
    unsigned spins = 0;

    bind_to(user->cpu);
    while( !atomic_load_explicit(user->stop, memory_order_acquire) ) {
        long round = atomic_load_explicit(user->round, memory_order_acquire);
        if( round == last ) {
            relax(&spins);
            continue;
        }
        parsec_data_copy_t *copy = *user->copy;
        PARSEC_DATA_COPY_RELEASE(copy);
        last = round;
        spins = 0;
        atomic_store_explicit(&user->done[user->id], round, memory_order_release);
    }
    return NULL;
}

/* A series of rounds with this many users of the copy, each releasing its reference.
 * Stops early when the budget (seconds) is used up. Returns the number of rounds that kept the
 * chunk out of the arena, and in done_rounds the number of rounds it did. */
static long series(parsec_arena_t *arena, int nb_users, long rounds, double budget, long *done_rounds)
{
    _Atomic(int)         stop = 0;
    _Atomic(long)        round = 0;
    _Atomic(long)        done[MAX_USERS];
    parsec_data_copy_t  *shared = NULL;
    user_t               users[MAX_USERS];
    pthread_t            threads[MAX_USERS];
    long                 leaks = 0;
    int32_t              expected = arena->used;  /* chunks out when no round leaks */
    double               start = now_seconds();
    long                 r;
    /* a core for the main thread and for each user, when there are enough of them */
    int                  pin = (nb_cpus() >= nb_users + 1);

    bind_to(pin ? nth_cpu(0) : -1);

    for( int i = 0; i < nb_users; i++ ) {
        atomic_init(&done[i], 0);
        users[i] = (user_t){ .id = i, .cpu = pin ? nth_cpu(1 + i) : -1, .stop = &stop, .round = &round,
                             .done = done, .copy = &shared };
        pthread_create(&threads[i], NULL, user_main, &users[i]);
    }

    for( r = 1; r <= rounds; r++ ) {
        if( (0 == (r & 0x3ff)) && (now_seconds() - start > budget) ) break;
        /* the copy holds the reference of the data and one for the first user */
        parsec_data_copy_t *copy = parsec_arena_get_new_copy(arena, 1, 0, PARSEC_DATATYPE_NULL);
        if( NULL == copy ) {
            fprintf(stderr, "data_copy_release_race: no copy from the arena\n");
            exit(EXIT_FAILURE);
        }
        for( int i = 1; i < nb_users; i++ ) {
            PARSEC_DATA_COPY_RETAIN(copy);   /* one more user */
        }
        shared = copy;
        atomic_store_explicit(&round, r, memory_order_release);
        for( int i = 0; i < nb_users; i++ ) {
            unsigned spins = 0;
            while( atomic_load_explicit(&done[i], memory_order_acquire) != r ) relax(&spins);
        }
        if( arena->used != expected ) {
            leaks++;
            if( 1 == leaks ) {
                fprintf(stderr, "data_copy_release_race: round %ld with %d users: the data and its copy"
                                " were never released (arena->used %d, expected %d)\n",
                        r, nb_users, (int)arena->used, (int)expected);
            }
            expected = arena->used;  /* count each lost round once */
        }
    }
    atomic_store_explicit(&stop, 1, memory_order_release);
    for( int i = 0; i < nb_users; i++ ) {
        pthread_join(threads[i], NULL);
    }
    *done_rounds = r - 1;
    return leaks;
}

int main(int argc, char **argv)
{
    parsec_context_t *parsec = NULL;
    parsec_arena_t *arena;
    long rounds = 300000, leaks = 0;
    double budget = 10.0;
    int rank, world, rc;

    remember_cpus();
    rc = parsec_tests_context_init(1, PARSEC_TEST_THREAD_SERIALIZED, &argc, &argv,
                                   &parsec, &rank, &world);
    PARSEC_CHECK_ERROR(rc, "parsec_tests_context_init");
    restore_cpus();
    for( int i = 1; i < argc; i++ ) {
        if( 0 == strncmp(argv[i], "-n=", 3) ) rounds = atol(argv[i] + 3);
        if( 0 == strncmp(argv[i], "-t=", 3) ) budget = atof(argv[i] + 3);
    }

    /* no cache: arena->used counts the chunks that are out */
    arena = PARSEC_OBJ_NEW(parsec_arena_t);
    rc = parsec_arena_construct_ex(arena, 64, PARSEC_ARENA_ALIGNMENT_SSE, (size_t)1 << 30, 0);
    PARSEC_CHECK_ERROR(rc, "parsec_arena_construct_ex");

    for( int nb_users = 2; nb_users <= MAX_USERS; nb_users++ ) {
        long ran = 0, lost = series(arena, nb_users, rounds, budget, &ran);
        printf("data_copy_release_race: %d users, %ld rounds, %ld lost\n", nb_users, ran, lost);
        leaks += lost;
    }

    /* a lost round leaves its chunk out, which the arena would complain about on release */
    if( 0 == leaks ) PARSEC_OBJ_RELEASE(arena);
    rc = parsec_tests_context_fini(&parsec);
    PARSEC_CHECK_ERROR(rc, "parsec_tests_context_fini");
    if( 0 != leaks ) {
        fprintf(stderr, "data_copy_release_race: FAILED (%ld rounds)\n", leaks);
        return EXIT_FAILURE;
    }
    printf("data_copy_release_race: PASS\n");
    return EXIT_SUCCESS;
}
