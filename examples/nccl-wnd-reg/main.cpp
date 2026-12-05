#include <cuda_runtime_api.h>
#include <mpi.h>
#include <nccl.h>

#include <array>
#include <cassert>
#include <cstdio>
#include <cstring>

#define CHECK(call)                                             \
  do {                                                          \
    const int status = (call);                                  \
    if (status != 0) {                                          \
      std::fprintf(stderr, "%s failed (%d)\n", #call, status);   \
      MPI_Abort(MPI_COMM_WORLD, status);                         \
    }                                                           \
  } while (false)

int main(int argc, char** argv) {
  assert(argc == 2 && (std::strcmp(argv[1], "0") == 0 || std::strcmp(argv[1], "1") == 0));
  const bool register_window = argv[1][0] == '1';
  constexpr int ranks = 8;
  constexpr int count = 32;
  constexpr int warmup = 50;
  constexpr int iterations = 500;

  MPI_Init(&argc, &argv);
  int rank, world_size;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &world_size);
  assert(world_size == ranks);
  CHECK(cudaSetDevice(rank));

  ncclUniqueId id;
  if (rank == 0) CHECK(ncclGetUniqueId(&id));
  MPI_Bcast(&id, sizeof(id), MPI_BYTE, 0, MPI_COMM_WORLD);
  ncclComm_t comm;
  CHECK(ncclCommInitRank(&comm, ranks, id, rank));

  void* send;
  void* recv;
  std::array<float, count> input;
  std::array<float, ranks * count> output;
  CHECK(ncclMemAlloc(&send, sizeof(input)));
  CHECK(ncclMemAlloc(&recv, sizeof(output)));
  for (int i = 0; i < count; ++i) input[i] = rank * count + i;
  CHECK(cudaMemcpy(send, input.data(), sizeof(input), cudaMemcpyHostToDevice));

  ncclWindow_t send_window{}, recv_window{};
  if (register_window) {
    CHECK(ncclCommWindowRegister(comm, send, sizeof(input), &send_window, NCCL_WIN_COLL_SYMMETRIC));
    CHECK(ncclCommWindowRegister(comm, recv, sizeof(output), &recv_window, NCCL_WIN_COLL_SYMMETRIC));
    assert(send_window && recv_window);
  }

  cudaStream_t stream;
  cudaEvent_t start, stop;
  CHECK(cudaStreamCreate(&stream));
  CHECK(cudaEventCreate(&start));
  CHECK(cudaEventCreate(&stop));
  for (int i = 0; i < warmup; ++i) {
    CHECK(ncclAllGather(send, recv, count, ncclFloat, comm, stream));
  }
  CHECK(cudaStreamSynchronize(stream));
  MPI_Barrier(MPI_COMM_WORLD);

  // CUDA events 只围住热身后的 AllGather batch。
  CHECK(cudaEventRecord(start, stream));
  for (int i = 0; i < iterations; ++i) {
    CHECK(ncclAllGather(send, recv, count, ncclFloat, comm, stream));
  }
  CHECK(cudaEventRecord(stop, stream));
  CHECK(cudaEventSynchronize(stop));
  float elapsed_ms;
  CHECK(cudaEventElapsedTime(&elapsed_ms, start, stop));

  CHECK(cudaMemcpy(output.data(), recv, sizeof(output), cudaMemcpyDeviceToHost));
  for (int i = 0; i < ranks * count; ++i) assert(output[i] == i);

  float max_ms;
  MPI_Reduce(&elapsed_ms, &max_ms, 1, MPI_FLOAT, MPI_MAX, 0, MPI_COMM_WORLD);
  if (rank == 0) {
    std::printf("window=%d latency_us=%.2f check=OK\n", register_window,
                max_ms * 1000 / iterations);
  }

  if (register_window) {
    CHECK(ncclCommWindowDeregister(comm, recv_window));
    CHECK(ncclCommWindowDeregister(comm, send_window));
  }
  CHECK(ncclMemFree(recv));
  CHECK(ncclMemFree(send));
  CHECK(cudaEventDestroy(stop));
  CHECK(cudaEventDestroy(start));
  CHECK(cudaStreamDestroy(stream));
  CHECK(ncclCommDestroy(comm));
  MPI_Finalize();
}
