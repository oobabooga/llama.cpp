// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

#include "common.cuh"

// Clock keep-alive for multi-GPU splits.
//
// With a layer split each GPU computes only its share of every token and then waits for the others.
// On Windows (WDDM) the driver can read that as idle and keep the GPU in a low P-state with a low memory clock,
// which makes bandwidth-bound decode many times slower. While two or more CUDA devices are computing, a
// one-thread kernel fills those waits and ends as soon as the device has work of its own:
//
// - after each graph, a tail kernel on a side stream (it waits for every compute stream of the device) spins
//   until the host queues the next graph on that device;
// - on a cross-device copy, a bridge kernel on the destination stream spins until the source stream has
//   finished the copy, so the destination stays busy while the source computes.
//
// Both poll a word in mapped host memory and stop after 50 ms at most. Neither stays resident next to the
// device's own kernels, so it cannot hold an SM that a kernel needing every SM (a cooperative launch) is
// waiting for, and nothing is recorded behind a spinning kernel, so a queue shared with a compute stream
// never stalls on it. There is no worker thread and no queue polling. A compute stream that cannot run
// next to the side stream (the driver serializes them) turns the keep-alive off for that device.
//
// GGML_CUDA_KEEPALIVE: unset or 0 = off, 1 = on while 2+ CUDA devices compute.
// GGML_CUDA_KEEPALIVE=2 also engages it with one device, for testing.

// at the start of every graph compute, with the physical CUDA device id: also ends the device's tail kernel
void ggml_cuda_keepalive_touch(int physical_device);

// the host is about to queue other work on the device (uploads, memsets): end its tail kernel first, so a kernel
// that the driver loads lazily for that work does not wait for the tail
void ggml_cuda_keepalive_wake(int physical_device);

// after a graph compute was queued on stream
void ggml_cuda_keepalive_graph_done(int physical_device, cudaStream_t stream);

// a copy from src to dst was just queued on src_stream, and dst_stream is about to wait for it
void ggml_cuda_keepalive_bridge(int src_physical, cudaStream_t src_stream, int dst_physical, cudaStream_t dst_stream);
