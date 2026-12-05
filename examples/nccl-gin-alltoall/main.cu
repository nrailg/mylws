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

#include "pure_gin.cuh"

#define CHECK(call)                                          \
  do {                                                       \
    const int status = (call);                               \
    if (status != 0) {                                       \
      std::fprintf(stderr, "%s failed (%d)\n", #call, status); \
      std::_Exit(EXIT_FAILURE);                              \
    }                                                        \
  } while (false)

constexpr int ranks = 8;
constexpr int blocks = 16;
constexpr int threads_per_block = 512;
constexpr int warmup = 5;
constexpr int samples = 21;
constexpr std::array<size_t, 3> counts{1024, 16 * 1024, 256 * 1024};
using Timings = std::array<std::array<float, samples>, counts.size()>;

static float value(int source, int destination, size_t element) {
  return (source * ranks + destination) * counts.back() + element + 1;
}

static Timings measure(int rank, ncclComm_t comm, void* send, void* recv, cudaStream_t stream,
                       pthread_barrier_t& ready, const ncclDevComm& device_comm,
                       ncclWindow_t send_window, ncclWindow_t recv_window) {
  // 每个 peer 的分片大小相同。接收 buffer 按 source rank 排列。
  cudaEvent_t start, stop;
  CHECK(cudaEventCreate(&start));
  CHECK(cudaEventCreate(&stop));
  Timings timings{};
  for (size_t size_index = 0; size_index < counts.size(); ++size_index) {
    const size_t count = counts[size_index];
    const size_t bytes = ranks * count * sizeof(float);
    std::vector<float> input(ranks * count), output(ranks * count);
    for (int peer = 0; peer < ranks; ++peer) {
      for (size_t i = 0; i < count; ++i) input[peer * count + i] = value(rank, peer, i);
    }
    CHECK(cudaMemcpyAsync(send, input.data(), bytes, cudaMemcpyHostToDevice, stream));
    CHECK(cudaStreamSynchronize(stream));

    for (int sample = -warmup; sample < samples; ++sample) {
      CHECK(cudaMemsetAsync(recv, 0, bytes, stream));
      CHECK(cudaStreamSynchronize(stream));
      pthread_barrier_wait(&ready);
      CHECK(cudaEventRecord(start, stream));
      if (send_window) {
        PureGinAlltoAllKernel<float><<<blocks, threads_per_block, 0, stream>>>(
            send_window, 0, recv_window, 0, count, device_comm);
        CHECK(cudaGetLastError());
      } else {
        CHECK(ncclAlltoAll(send, recv, count, ncclFloat, comm, stream));
      }
      CHECK(cudaEventRecord(stop, stream));
      CHECK(cudaEventSynchronize(stop));
      if (sample >= 0) {
        CHECK(cudaEventElapsedTime(&timings[size_index][sample], start, stop));
      }
      pthread_barrier_wait(&ready);
    }

    CHECK(cudaMemcpy(output.data(), recv, bytes, cudaMemcpyDeviceToHost));
    for (int peer = 0; peer < ranks; ++peer) {
      for (size_t i = 0; i < count; ++i) {
        const float expected = value(peer, rank, i);
        if (output[peer * count + i] != expected) {
          std::fprintf(stderr, "rank=%d path=%s peer=%d element=%zu got=%g expected=%g\n", rank,
                       send_window ? "gin" : "nccl", peer, i, output[peer * count + i], expected);
          std::_Exit(EXIT_FAILURE);
        }
      }
    }
  }
  CHECK(cudaEventDestroy(stop));
  CHECK(cudaEventDestroy(start));
  return timings;
}

int main() {
  int devices, version;
  CHECK(cudaGetDeviceCount(&devices));
  CHECK(ncclGetVersion(&version));
  assert(devices == ranks && version == NCCL_VERSION_CODE);
  std::printf("nccl_version=%d ranks=%d samples=%d\n", version, ranks, samples);

  ncclUniqueId id;
  CHECK(ncclGetUniqueId(&id));
  pthread_barrier_t ready;
  CHECK(pthread_barrier_init(&ready, nullptr, ranks));
  std::array<Timings, ranks> baseline{}, gin{};
  std::array<std::thread, ranks> workers;
  for (int rank = 0; rank < ranks; ++rank) {
    workers[rank] = std::thread([&, rank] {
      CHECK(cudaSetDevice(rank));
      ncclComm_t comm;
      CHECK(ncclCommInitRank(&comm, ranks, id, rank));
      ncclCommProperties_t properties = NCCL_COMM_PROPERTIES_INITIALIZER;
      CHECK(ncclCommQueryProperties(comm, &properties));
      assert(properties.deviceApiSupport && properties.ginType != NCCL_GIN_TYPE_NONE);
      std::printf("rank=%d available_gin_type=%d\n", rank, static_cast<int>(properties.ginType));

      cudaStream_t stream;
      CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
      const size_t bytes = ranks * counts.back() * sizeof(float);
      void* send;
      void* recv;
      CHECK(ncclMemAlloc(&send, bytes));
      CHECK(ncclMemAlloc(&recv, bytes));
      ncclDevComm device_comm{};
      baseline[rank] = measure(rank, comm, send, recv, stream, ready, device_comm, nullptr,
                               nullptr);

      ncclDevCommRequirements requirements = NCCL_DEV_COMM_REQUIREMENTS_INITIALIZER;
      requirements.worldGinBarrierCount = blocks;
      requirements.ginSignalCount = blocks;
      requirements.ginConnectionType = NCCL_GIN_CONNECTION_FULL;
      CHECK(ncclDevCommCreate(comm, &requirements, &device_comm));
      ncclWindow_t send_window, recv_window;
      CHECK(ncclCommWindowRegister(comm, send, bytes, &send_window, NCCL_WIN_GIN_ONLY));
      CHECK(ncclCommWindowRegister(comm, recv, bytes, &recv_window, NCCL_WIN_GIN_ONLY));
      gin[rank] = measure(rank, comm, send, recv, stream, ready, device_comm, send_window,
                          recv_window);
      std::printf("rank=%d check=OK\n", rank);

      CHECK(ncclCommWindowDeregister(comm, recv_window));
      CHECK(ncclCommWindowDeregister(comm, send_window));
      CHECK(ncclDevCommDestroy(comm, &device_comm));
      CHECK(ncclMemFree(recv));
      CHECK(ncclMemFree(send));
      CHECK(cudaStreamDestroy(stream));
      CHECK(ncclCommDestroy(comm));
    });
  }
  for (auto& worker : workers) worker.join();
  CHECK(pthread_barrier_destroy(&ready));

  for (size_t size_index = 0; size_index < counts.size(); ++size_index) {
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
    std::printf("bytes_per_peer=%zu nccl_us=%.2f gin_us=%.2f\n", counts[size_index] * sizeof(float),
                median_us(baseline), median_us(gin));
  }
}
