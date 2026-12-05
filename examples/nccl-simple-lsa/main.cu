#include <cuda_runtime.h>
#include <nccl.h>
#include <pthread.h>

#include <algorithm>
#include <array>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>

#include "simple_lsa.cuh"

#define CHECK(call)                                                \
  do {                                                             \
    const int status = (call);                                     \
    if (status != 0) {                                             \
      std::fprintf(stderr, "%s failed (%d)\n", #call, status);       \
      std::_Exit(EXIT_FAILURE);                                    \
    }                                                              \
  } while (false)

constexpr int ranks = 8;
constexpr int blocks = 16;
constexpr int threads_per_block = 512;
constexpr int warmup = 5;
constexpr int samples = 21;
constexpr std::array<size_t, 3> counts{1024, 256 * 1024, 4 * 1024 * 1024};
using Timings = std::array<std::array<float, samples>, counts.size()>;

static Timings measure(int rank, ncclComm_t comm, float* buffer, cudaStream_t stream,
                       pthread_barrier_t& ready, const ncclDevComm& device_comm,
                       ncclWindow_t window) {
  // 每轮恢复原输入，再单独计时一次 in-place AllReduce。
  cudaEvent_t start, stop;
  CHECK(cudaEventCreate(&start));
  CHECK(cudaEventCreate(&stop));
  Timings timings{};
  for (size_t size_index = 0; size_index < counts.size(); ++size_index) {
    const size_t count = counts[size_index];
    const size_t bytes = count * sizeof(float);
    std::vector<float> input(count), output(count);
    for (size_t i = 0; i < count; ++i) input[i] = rank + 1 + i % 17;

    for (int sample = -warmup; sample < samples; ++sample) {
      CHECK(cudaMemcpyAsync(buffer, input.data(), bytes, cudaMemcpyHostToDevice, stream));
      CHECK(cudaStreamSynchronize(stream));
      pthread_barrier_wait(&ready);
      CHECK(cudaEventRecord(start, stream));
      if (window) {
        inPlaceAllReduceKernel<float><<<blocks, threads_per_block, 0, stream>>>(device_comm, window,
                                                                               0, count);
        CHECK(cudaGetLastError());
      } else {
        CHECK(ncclAllReduce(buffer, buffer, count, ncclFloat, ncclSum, comm, stream));
      }
      CHECK(cudaEventRecord(stop, stream));
      CHECK(cudaEventSynchronize(stop));
      if (sample >= 0) {
        CHECK(cudaEventElapsedTime(&timings[size_index][sample], start, stop));
      }
      pthread_barrier_wait(&ready);
    }

    CHECK(cudaMemcpy(output.data(), buffer, bytes, cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < count; ++i) {
      const float expected = ranks * (ranks + 1) / 2 + ranks * (i % 17);
      if (output[i] != expected) {
        std::fprintf(stderr, "rank=%d path=%s bytes=%zu element=%zu got=%g expected=%g\n", rank,
                     window ? "lsa" : "nccl", bytes, i, output[i], expected);
        std::_Exit(EXIT_FAILURE);
      }
    }
  }
  CHECK(cudaEventDestroy(stop));
  CHECK(cudaEventDestroy(start));
  return timings;
}

int main() {
  int devices;
  CHECK(cudaGetDeviceCount(&devices));
  assert(devices == ranks);

  ncclUniqueId id;
  CHECK(ncclGetUniqueId(&id));
  pthread_barrier_t ready;
  CHECK(pthread_barrier_init(&ready, nullptr, ranks));
  std::array<Timings, ranks> baseline{}, lsa{};
  std::array<std::thread, ranks> workers;
  for (int rank = 0; rank < ranks; ++rank) {
    workers[rank] = std::thread([&, rank] {
      CHECK(cudaSetDevice(rank));
      ncclComm_t comm;
      CHECK(ncclCommInitRank(&comm, ranks, id, rank));
      cudaStream_t stream;
      CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
      void* memory;
      const size_t bytes = counts.back() * sizeof(float);
      CHECK(ncclMemAlloc(&memory, bytes));
      auto* buffer = static_cast<float*>(memory);

      ncclDevComm device_comm{};
      baseline[rank] = measure(rank, comm, buffer, stream, ready, device_comm, nullptr);

      ncclWindow_t window;
      CHECK(ncclCommWindowRegister(comm, buffer, bytes, &window, NCCL_WIN_COLL_SYMMETRIC));
      assert(window);
      ncclDevCommRequirements requirements{};
      requirements.lsaBarrierCount = blocks;
      CHECK(ncclDevCommCreate(comm, &requirements, &device_comm));
      assert(device_comm.lsaSize == ranks);
      lsa[rank] = measure(rank, comm, buffer, stream, ready, device_comm, window);
      std::printf("rank=%d lsa_size=%d check=OK\n", rank, device_comm.lsaSize);

      CHECK(ncclDevCommDestroy(comm, &device_comm));
      CHECK(ncclCommWindowDeregister(comm, window));
      CHECK(ncclMemFree(memory));
      CHECK(cudaStreamDestroy(stream));
      CHECK(ncclCommDestroy(comm));
    });
  }
  for (auto& worker : workers) worker.join();
  CHECK(pthread_barrier_destroy(&ready));

  int version;
  CHECK(ncclGetVersion(&version));
  std::printf("nccl_version=%d ranks=%d samples=%d\n", version, ranks, samples);
  for (size_t size_index = 0; size_index < counts.size(); ++size_index) {
    // 每次取最慢 rank，最后对 21 个样本取中位数。
    auto median_us = [size_index](const std::array<Timings, ranks>& times) {
      std::array<float, samples> slowest{};
      for (const auto& rank_times : times) {
        for (int i = 0; i < samples; ++i) {
          slowest[i] = std::max(slowest[i], rank_times[size_index][i]);
        }
      }
      std::sort(slowest.begin(), slowest.end());
      return 1000 * slowest[samples / 2];
    };
    std::printf("bytes=%zu nccl_us=%.2f lsa_us=%.2f\n", counts[size_index] * sizeof(float),
                median_us(baseline), median_us(lsa));
  }
}
