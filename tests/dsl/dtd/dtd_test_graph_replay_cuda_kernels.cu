/*
 * Copyright (c) 2026      NVIDIA Corporation.  All rights reserved.
 */
#include <stdint.h>
#include <cuda_runtime.h>

/* The same arithmetic as the CPU bodies of dtd_test_graph_replay_cuda.c */
extern "C" {
void graph_replay_cuda_mix(uint32_t *written, const uint32_t *first, const uint32_t *second, int salt, void *stream);
void graph_replay_cuda_inc(uint32_t *written, int salt, void *stream);
void graph_replay_cuda_aw_init(uint32_t *shared, void *stream);
void graph_replay_cuda_aw_write(uint32_t *shared, int slot, void *stream);
void graph_replay_cuda_aw_verify(uint32_t *shared, int expected_members, int nb_slots, void *stream);
}

__global__ void graph_replay_mix_kernel(uint32_t *written, const uint32_t *first, const uint32_t *second, int salt)
{
    *written = *written * 31u + *first * 17u + *second * 13u + (uint32_t)salt;
}

__global__ void graph_replay_inc_kernel(uint32_t *written, int salt)
{
    *written = *written * 3u + (uint32_t)salt;
}

void graph_replay_cuda_mix(uint32_t *written, const uint32_t *first, const uint32_t *second, int salt, void *stream)
{
    graph_replay_mix_kernel<<<1, 1, 0, (cudaStream_t)stream>>>(written, first, second, salt);
}

void graph_replay_cuda_inc(uint32_t *written, int salt, void *stream)
{
    graph_replay_inc_kernel<<<1, 1, 0, (cudaStream_t)stream>>>(written, salt);
}

/* A run of PARSEC_ATOMIC_WRITE tasks: word 0 is a counter, word 1 + slot the mark of a member,
 * word nb_slots + 1 the number of mismatches the task after the run found. */
#define AW_TILE_INTS 64

__global__ void graph_replay_aw_init_kernel(uint32_t *shared)
{
    for( int word = 0; word < AW_TILE_INTS; word++ ) {
        shared[word] = 0;
    }
}

__global__ void graph_replay_aw_write_kernel(uint32_t *shared, int slot)
{
    atomicAdd(&shared[0], 1u);
    shared[1 + slot] = (uint32_t)(slot + 1);
}

__global__ void graph_replay_aw_verify_kernel(uint32_t *shared, int expected_members, int nb_slots)
{
    uint32_t mismatches = (shared[0] != (uint32_t)expected_members);
    for( int slot = 0; slot < nb_slots; slot++ ) {
        mismatches += (shared[1 + slot] != (uint32_t)(slot + 1));
    }
    shared[nb_slots + 1] = mismatches;
}

void graph_replay_cuda_aw_init(uint32_t *shared, void *stream)
{
    graph_replay_aw_init_kernel<<<1, 1, 0, (cudaStream_t)stream>>>(shared);
}

void graph_replay_cuda_aw_write(uint32_t *shared, int slot, void *stream)
{
    graph_replay_aw_write_kernel<<<1, 1, 0, (cudaStream_t)stream>>>(shared, slot);
}

void graph_replay_cuda_aw_verify(uint32_t *shared, int expected_members, int nb_slots, void *stream)
{
    graph_replay_aw_verify_kernel<<<1, 1, 0, (cudaStream_t)stream>>>(shared, expected_members, nb_slots);
}
