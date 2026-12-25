#include <cuda/barrier>
#include <cuda/ptx>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

constexpr int threads = 128;
constexpr int tile_size = 4096;
constexpr int tiles = 64;
using Barrier = cuda::barrier<cuda::thread_scope_block>;

void check(cudaError_t error) {
    if (error != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(error));
        std::exit(1);
    }
}

// 每个线程累加自己的 32 个元素，再做一条有数据依赖的 FMA 链。
__device__ float fake_compute(const float* tile, float acc, int rounds) {
    #pragma unroll
    for (int i = 0; i < tile_size; i += threads)
        acc += tile[i + threadIdx.x];

    #pragma unroll 8
    for (int i = 0; i < rounds; ++i)
        acc = __fmaf_rn(acc, 0.9999f, 0.001f);
    return acc;
}

template<int num_buffers>
__global__ void tma(const float* input, float* output, int rounds) {
    __shared__ __align__(128) float data[num_buffers][tile_size];
    #pragma nv_diag_suppress static_var_with_dynamic_init
    __shared__ Barrier ready[num_buffers];

    if (threadIdx.x == 0) {
        for (int i = 0; i < num_buffers; ++i)
            init(&ready[i], threads);
        cuda::ptx::fence_proxy_async(cuda::ptx::space_shared);
    }
    __syncthreads();

    const float* base = input + blockIdx.x * tiles * tile_size;
    auto load = [&](int tile) {
        if (threadIdx.x == 0) {
            int slot = tile % num_buffers;
            cuda::memcpy_async(data[slot], base + tile * tile_size,
                               cuda::aligned_size_t<16>(sizeof(data[slot])), ready[slot]);
        }
    };

    float acc = 0;
    load(0);
    for (int tile = 0; tile < tiles; ++tile) {
        int current = tile % num_buffers;
        ready[current].arrive_and_wait();
        if (num_buffers == 2 && tile + 1 < tiles)
            load(tile + 1);

        acc = fake_compute(data[current], acc, rounds);
        __syncthreads();  // 所有线程读完后才能复用这个 buffer。

        if (num_buffers == 1 && tile + 1 < tiles)
            load(tile + 1);
    }
    output[blockIdx.x * threads + threadIdx.x] = acc;
}

int main() {
    cudaDeviceProp gpu{};
    check(cudaGetDeviceProperties(&gpu, 0));
    if (gpu.major < 9) {
        std::fprintf(stderr, "TMA requires SM90+\n");
        return 1;
    }
    const int blocks = gpu.multiProcessorCount;
    std::printf("%s, %d blocks, %d tiles/block, %d bytes/tile\n",
                gpu.name, blocks, tiles, int(tile_size * sizeof(float)));

    std::vector<float> input(blocks * tiles * tile_size);
    std::vector<float> single_result(blocks * threads), double_result(blocks * threads);
    const size_t output_bytes = single_result.size() * sizeof(float);
    std::mt19937 rng(42);
    for (float& x : input)
        x = float(rng() % 1024) / 1024;

    float *src, *dst;
    check(cudaMalloc(&src, input.size() * sizeof(float)));
    check(cudaMalloc(&dst, output_bytes));
    check(cudaMemcpy(src, input.data(), input.size() * sizeof(float), cudaMemcpyHostToDevice));
    cudaEvent_t start, stop;
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&stop));

    for (int rounds : {0, 64, 128, 256, 512}) {
        auto launch = [&](int num_buffers) {
            if (num_buffers == 1)
                tma<1><<<blocks, threads>>>(src, dst, rounds);
            else
                tma<2><<<blocks, threads>>>(src, dst, rounds);
            check(cudaGetLastError());
        };
        auto run = [&](int num_buffers, std::vector<float>& result) {
            check(cudaMemset(dst, 0xff, output_bytes));
            launch(num_buffers);
            check(cudaMemcpy(result.data(), dst, output_bytes, cudaMemcpyDeviceToHost));
        };
        run(1, single_result);
        run(2, double_result);
        if (single_result != double_result) {
            std::fprintf(stderr, "Single and double buffer outputs differ at rounds=%d\n", rounds);
            return 1;
        }

        auto benchmark = [&](int num_buffers) {
            for (int i = 0; i < 10; ++i)
                launch(num_buffers);

            constexpr int repeats = 100;
            constexpr int samples = 11;
            float times_us[samples];
            for (float& us : times_us) {
                check(cudaEventRecord(start));
                for (int i = 0; i < repeats; ++i)
                    launch(num_buffers);
                check(cudaEventRecord(stop));
                check(cudaEventSynchronize(stop));
                float ms;
                check(cudaEventElapsedTime(&ms, start, stop));
                us = ms * 1000 / repeats;
            }
            std::sort(times_us, times_us + samples);
            return times_us[samples / 2];
        };

        float single = benchmark(1);
        float dual = benchmark(2);
        std::printf("PASS rounds=%3d  single=%.2f us  double=%.2f us  speedup=%.3fx\n",
                    rounds, single, dual, single / dual);
    }
    check(cudaEventDestroy(start));
    check(cudaEventDestroy(stop));
    check(cudaFree(src));
    check(cudaFree(dst));
}
