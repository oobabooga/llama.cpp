// SPDX-License-Identifier: AGPL-3.0-only
#include "keepalive.cuh"

#include <atomic>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <vector>

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

static __device__ __forceinline__ uint64_t keepalive_globaltimer_ns() {
    uint64_t t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

static __device__ __forceinline__ void keepalive_pause() {
#if __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA
    __nanosleep(500);
#endif // __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA
}

// one thread, no memory traffic beyond one polled word: spins until the host moves *word off armed
static __global__ void keepalive_tail(const volatile uint32_t * word, const uint32_t armed, const uint64_t max_ns) {
    const uint64_t t0 = keepalive_globaltimer_ns();
    while (*word == armed && keepalive_globaltimer_ns() - t0 < max_ns) {
        keepalive_pause();
    }
}

// spins until the source stream has released seq (wrap-safe compare)
static __global__ void keepalive_bridge(const volatile uint32_t * word, const uint32_t seq, const uint64_t max_ns) {
    const uint64_t t0 = keepalive_globaltimer_ns();
    while ((int32_t) (*word - seq) < 0 && keepalive_globaltimer_ns() - t0 < max_ns) {
        keepalive_pause();
    }
}

static __global__ void keepalive_release(volatile uint32_t * word, const uint32_t seq) {
    *word = seq;
    __threadfence_system();
}

static __global__ void keepalive_spin(const uint64_t ns) {
    const uint64_t t0 = keepalive_globaltimer_ns();
    while (keepalive_globaltimer_ns() - t0 < ns) {}
}

static constexpr int64_t  KEEPALIVE_WINDOW_US = 200000;    // a device counts as active this long after its last graph
static constexpr uint64_t KEEPALIVE_MAX_NS    = 50000000;  // longest a tail or bridge kernel spins
static constexpr uint64_t KEEPALIVE_PROBE_NS  = 2000000;   // probe spin on the side stream
static constexpr int64_t  KEEPALIVE_PROBE_US  = 1000;      // an event behind the probe for longer: serialized

// a compute stream seen on a device
struct ggml_cuda_keepalive_stream {
    cudaStream_t stream   = nullptr;
    cudaEvent_t  done     = nullptr; // recorded after each graph, the side stream waits for it
    bool         recorded = false;
    bool         probed   = false;
    uint32_t   * words    = nullptr; // mapped host memory, one release word per destination device
    uint32_t     seq[GGML_CUDA_MAX_DEVICES] = {};
    uint64_t     graphs   = 0;       // graphs queued on this stream
    uint64_t     bridged[GGML_CUDA_MAX_DEVICES] = {}; // graphs value at the last bridge to each device
};

struct ggml_cuda_keepalive_device {
    cudaStream_t      side     = nullptr;
    volatile uint32_t * tail   = nullptr; // mapped host memory, written only by the host
    std::atomic<bool> armed{false};
    bool              disabled = false;
    std::vector<ggml_cuda_keepalive_stream *> streams;
};

struct ggml_cuda_keepalive {
    int mode    = 0; // 0 = off, 1 = on
    int min_dev = 2;

    std::atomic<int64_t>       last_us[GGML_CUDA_MAX_DEVICES] = {};
    std::mutex                 mutex;
    ggml_cuda_keepalive_device dev[GGML_CUDA_MAX_DEVICES];
    uint32_t                 * tail_words = nullptr;
    bool                       logged     = false;

    ggml_cuda_keepalive() {
        const char * env = getenv("GGML_CUDA_KEEPALIVE");
        if (env != nullptr) {
            mode    = atoi(env) != 0 ? 1 : 0;
            min_dev = atoi(env) >= 2 ? 1 : 2;
        }
    }

    // 2+ devices computing within the window, or 1 with GGML_CUDA_KEEPALIVE=2
    int min_devices() const {
        return min_dev;
    }

    bool engaged(int64_t now) {
        int n = 0;
        for (int d = 0; d < GGML_CUDA_MAX_DEVICES; ++d) {
            const int64_t t = last_us[d].load(std::memory_order_relaxed);
            n += t != 0 && now - t < KEEPALIVE_WINDOW_US;
        }
        return n >= min_devices();
    }

    static uint32_t * alloc_words() {
        void * p = nullptr;
        if (cudaHostAlloc(&p, GGML_CUDA_MAX_DEVICES*sizeof(uint32_t), cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
            (void) cudaGetLastError();
            return nullptr;
        }
        memset(p, 0, GGML_CUDA_MAX_DEVICES*sizeof(uint32_t));
        return (uint32_t *) p;
    }

    void disable(int d, const char * why) {
        dev[d].disabled = true;
        (void) cudaGetLastError();
        GGML_LOG_WARN("ggml_cuda_keepalive: keep-alive off on device %d: %s\n", d, why);
    }

    // caller holds the mutex and has made d the current device
    bool init_device(int d) {
        ggml_cuda_keepalive_device & kd = dev[d];
        if (kd.disabled) {
            return false;
        }
        if (kd.side != nullptr) {
            return true;
        }
        if (tail_words == nullptr && (tail_words = alloc_words()) == nullptr) {
            disable(d, "no mapped host memory");
            return false;
        }
        if (cudaStreamCreateWithFlags(&kd.side, cudaStreamNonBlocking) != cudaSuccess) {
            kd.side = nullptr;
            disable(d, "no side stream");
            return false;
        }
        kd.tail = tail_words + d;
        // load every keep-alive kernel now: a lazy load waits for the device to go idle, which a spinning tail delays
        cudaFuncAttributes attr;
        if (cudaFuncGetAttributes(&attr, keepalive_tail) != cudaSuccess || cudaFuncGetAttributes(&attr, keepalive_bridge) != cudaSuccess ||
                cudaFuncGetAttributes(&attr, keepalive_release) != cudaSuccess || cudaFuncGetAttributes(&attr, keepalive_spin) != cudaSuccess) {
            disable(d, "kernels not loadable");
            return false;
        }
        if (!logged) {
            logged = true;
            GGML_LOG_INFO("ggml_cuda_keepalive: multi-GPU keep-alive on: a 1-thread kernel fills the waits of computing "
                          "CUDA devices (GGML_CUDA_KEEPALIVE=0 disables)\n");
        }
        return true;
    }

    // caller holds the mutex and has made d the current device
    ggml_cuda_keepalive_stream * get_stream(int d, cudaStream_t stream) {
        for (ggml_cuda_keepalive_stream * s : dev[d].streams) {
            if (s->stream == stream) {
                return s;
            }
        }
        ggml_cuda_keepalive_stream * s = new ggml_cuda_keepalive_stream();
        s->stream = stream;
        if (cudaEventCreateWithFlags(&s->done, cudaEventDisableTiming) != cudaSuccess || (s->words = alloc_words()) == nullptr) {
            (void) cudaGetLastError();
            delete s;
            return nullptr;
        }
        dev[d].streams.push_back(s);
        return s;
    }

    // a side-stream kernel only helps if the compute stream can run past it: check once per stream
    bool probe(int d, ggml_cuda_keepalive_stream * s) {
        s->probed = true;
        if (cudaStreamSynchronize(s->stream) != cudaSuccess) {
            return false;
        }
        keepalive_spin<<<1, 1, 0, dev[d].side>>>(KEEPALIVE_PROBE_NS);
        keepalive_spin<<<1, 1, 0, s->stream>>>(0); // an event alone on an idle stream can complete without the queue
        if (cudaGetLastError() != cudaSuccess || cudaEventRecord(s->done, s->stream) != cudaSuccess) {
            return false;
        }
        const int64_t t0 = ggml_time_us();
        if (cudaEventSynchronize(s->done) != cudaSuccess) {
            return false;
        }
        const int64_t dt = ggml_time_us() - t0;
        if (cudaStreamSynchronize(dev[d].side) != cudaSuccess) {
            return false;
        }
        if (dt >= KEEPALIVE_PROBE_US) {
            disable(d, "the driver runs its compute stream behind the side stream");
            return false;
        }
        return true;
    }

    void wake(int d) {
        ggml_cuda_keepalive_device & kd = dev[d];
        if (!kd.armed.load(std::memory_order_acquire)) {
            return;
        }
        std::lock_guard<std::mutex> lock(mutex);
        if (kd.armed.exchange(false)) {
            *kd.tail = *kd.tail + 1;
            std::atomic_thread_fence(std::memory_order_seq_cst);
        }
    }

    void touch(int d) {
        if (mode == 0 || d < 0 || d >= GGML_CUDA_MAX_DEVICES) {
            return;
        }
        last_us[d].store(ggml_time_us(), std::memory_order_relaxed);
        wake(d);
    }

    void wake_external(int d) {
        if (mode == 0 || d < 0 || d >= GGML_CUDA_MAX_DEVICES) {
            return;
        }
        wake(d);
    }

    void graph_done(int d, cudaStream_t stream) {
        if (mode == 0 || d < 0 || d >= GGML_CUDA_MAX_DEVICES || dev[d].disabled || !engaged(ggml_time_us())) {
            return;
        }
        cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &capture) != cudaSuccess || capture != cudaStreamCaptureStatusNone) {
            (void) cudaGetLastError();
            return;
        }
        std::lock_guard<std::mutex> lock(mutex);
        ggml_cuda_keepalive_device & kd = dev[d];
        int prev = -1;
        if (cudaGetDevice(&prev) != cudaSuccess || cudaSetDevice(d) != cudaSuccess) {
            (void) cudaGetLastError();
            return;
        }
        ggml_cuda_keepalive_stream * s = init_device(d) ? get_stream(d, stream) : nullptr;
        bool ok = s != nullptr && (s->probed || probe(d, s));
        if (ok) {
            s->graphs++;
            // the tail starts once every compute stream of the device has finished its last graph
            ok = cudaEventRecord(s->done, stream) == cudaSuccess;
            s->recorded = ok;
            for (ggml_cuda_keepalive_stream * o : kd.streams) {
                ok = ok && (!o->recorded || cudaStreamWaitEvent(kd.side, o->done, 0) == cudaSuccess);
            }
        }
        if (ok) {
            keepalive_tail<<<1, 1, 0, kd.side>>>(kd.tail, *kd.tail, KEEPALIVE_MAX_NS);
            ok = cudaGetLastError() == cudaSuccess;
            kd.armed.store(ok, std::memory_order_release);
        }
        if (!ok && !kd.disabled) {
            disable(d, cudaGetErrorString(cudaGetLastError()));
        }
        (void) cudaSetDevice(prev);
    }

    void bridge(int src, cudaStream_t src_stream, int dst, cudaStream_t dst_stream) {
        if (mode == 0 || src == dst || src < 0 || dst < 0 || src >= GGML_CUDA_MAX_DEVICES || dst >= GGML_CUDA_MAX_DEVICES ||
                dev[src].disabled || dev[dst].disabled || !engaged(ggml_time_us())) {
            return;
        }
        std::lock_guard<std::mutex> lock(mutex);
        int prev = -1;
        if (cudaGetDevice(&prev) != cudaSuccess || cudaSetDevice(src) != cudaSuccess) {
            (void) cudaGetLastError();
            return;
        }
        ggml_cuda_keepalive_stream * s = init_device(src) ? get_stream(src, src_stream) : nullptr;
        // one bridge per source graph and destination: the copies that follow it land microseconds later
        if (s != nullptr && s->bridged[dst] != s->graphs + 1) {
            s->bridged[dst] = s->graphs + 1;
            const uint32_t seq = ++s->seq[dst];
            keepalive_release<<<1, 1, 0, src_stream>>>(s->words + dst, seq);
            if (cudaGetLastError() == cudaSuccess && cudaSetDevice(dst) == cudaSuccess) {
                keepalive_bridge<<<1, 1, 0, dst_stream>>>(s->words + dst, seq, KEEPALIVE_MAX_NS);
            }
            (void) cudaGetLastError();
        }
        (void) cudaSetDevice(prev);
    }
};

static ggml_cuda_keepalive & ggml_cuda_keepalive_get() {
    // intentionally leaked: a tail kernel may still poll its word at exit, so the mapped memory is never freed
    static ggml_cuda_keepalive * ka = new ggml_cuda_keepalive();
    return *ka;
}

void ggml_cuda_keepalive_touch(int physical_device) {
    ggml_cuda_keepalive_get().touch(physical_device);
}

void ggml_cuda_keepalive_wake(int physical_device) {
    ggml_cuda_keepalive_get().wake_external(physical_device);
}

void ggml_cuda_keepalive_graph_done(int physical_device, cudaStream_t stream) {
    ggml_cuda_keepalive_get().graph_done(physical_device, stream);
}

void ggml_cuda_keepalive_bridge(int src_physical, cudaStream_t src_stream, int dst_physical, cudaStream_t dst_stream) {
    ggml_cuda_keepalive_get().bridge(src_physical, src_stream, dst_physical, dst_stream);
}

#else

void ggml_cuda_keepalive_touch(int physical_device) {
    GGML_UNUSED(physical_device);
}

void ggml_cuda_keepalive_wake(int physical_device) {
    GGML_UNUSED(physical_device);
}

void ggml_cuda_keepalive_graph_done(int physical_device, cudaStream_t stream) {
    GGML_UNUSED_VARS(physical_device, stream);
}

void ggml_cuda_keepalive_bridge(int src_physical, cudaStream_t src_stream, int dst_physical, cudaStream_t dst_stream) {
    GGML_UNUSED_VARS(src_physical, src_stream, dst_physical, dst_stream);
}

#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
