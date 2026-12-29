// Compile two cuda-gemm-study kernels.cu revisions against one kernels.cuh.
// One process owns the CUDA context for one square matrix size.
#include "identity.h"
#include "kernels.cuh"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cublas_v2.h>
#include <random>
#include <vector>

namespace baseline {
#include "base.cu"
}
namespace candidate {
#include "candidate.cu"
}

#define CHECK(call)                                                            \
  do {                                                                         \
    if ((call) != 0) {                                                         \
      fprintf(stderr, "Failed: %s\n", #call);                                  \
      exit(2);                                                                 \
    }                                                                          \
  } while (0)

struct Errors {
  double relative, absolute;
};

int main(int argc, char **argv) {
  if (argc == 2 && !strcmp(argv[1], "--identity")) {
    puts(build_info);
    return 0;
  }
  if (argc != 1)
    return 2;
  int n, count, stages[2], variants[2];
  double tolerance;
  if (scanf("%d%d%d%d%d%d%lf", &n, &count, stages, stages + 1, variants,
            variants + 1, &tolerance) != 7 ||
      (n != 1024 && n != 2048 && n != 4096) || count < 1 || count > 100000 ||
      !std::isfinite(tolerance) || tolerance <= 0)
    return 2;
  for (int i = 0; i < 2; ++i)
    if (stages[i] < 0 || stages[i] > 4 || variants[i] < 0 || variants[i] > 1)
      return 2;

  cudaDeviceProp device;
  CHECK(cudaGetDeviceProperties(&device, 0));
  cublasHandle_t handle;
  CHECK(cublasCreate(&handle));
  CHECK(cublasSetMathMode(handle, CUBLAS_PEDANTIC_MATH));
  const int elements = n * n;
  const size_t bytes = elements * sizeof(float);
  std::mt19937 rng(42);
  std::uniform_real_distribution<float> uniform(-1, 1);
  std::vector<float> a(elements), b(elements), ref(elements), got(elements);
  for (auto &x : a)
    x = uniform(rng);
  for (auto &x : b)
    x = uniform(rng);
  float *A, *B, *C, *sample, *last;
  CHECK(cudaMalloc(&A, bytes));
  CHECK(cudaMalloc(&B, bytes));
  CHECK(cudaMalloc(&C, bytes));
  CHECK(cudaMalloc(&sample, bytes));
  CHECK(cudaMalloc(&last, bytes));
  CHECK(cudaMemcpy(A, a.data(), bytes, cudaMemcpyHostToDevice));
  CHECK(cudaMemcpy(B, b.data(), bytes, cudaMemcpyHostToDevice));
  const float one = 1, zero = 0;
  CHECK(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &one, B, n, A, n,
                    &zero, C, n));
  CHECK(cudaMemcpy(ref.data(), C, bytes, cudaMemcpyDeviceToHost));

  cudaEvent_t start, stop;
  CHECK(cudaEventCreate(&start));
  CHECK(cudaEventCreate(&stop));

  auto batch = [&](int side, int launches, int pick, int block, int role,
                   float &ms) -> Errors {
    auto run = variants[side] ? candidate::launch : baseline::launch;
    CHECK(cudaMemset(C, 0xff, bytes));
    CHECK(cudaMemset(last, 0xff, bytes));
    CHECK(cudaMemset(sample, 0xff, bytes));
    CHECK(cudaEventRecord(start));
    for (int i = 0; i < launches; ++i)
      run(static_cast<Stage>(stages[side]), A, B,
          i == launches - 1 ? last : (i == pick ? sample : C), n, n, n, 0);
    CHECK(cudaEventRecord(stop));
    CHECK(cudaEventSynchronize(stop));
    CHECK(cudaGetLastError());
    CHECK(cudaEventElapsedTime(&ms, start, stop));
    ms /= launches;
    Errors worst{};
    for (int slot = 0; slot < (launches > 1 ? 2 : 1); ++slot) {
      CHECK(cudaMemcpy(got.data(), slot ? sample : last, bytes,
                       cudaMemcpyDeviceToHost));
      double err = 0, norm = 0, peak = 0;
      for (int i = 0; i < elements; ++i) {
        double delta = double(ref[i]) - got[i];
        err += delta * delta;
        norm += double(ref[i]) * ref[i];
        peak = std::max(peak, std::abs(delta));
      }
      double relative = std::sqrt(err / norm);
      if (!(relative < 1e-4 && peak <= tolerance)) {
        fprintf(stderr,
                "Wrong output block %d role %d launch %d: relative %g absolute "
                "%g\n",
                block, role, slot ? pick : launches - 1, relative, peak);
        exit(3);
      }
      worst.relative = std::max(worst.relative, relative);
      worst.absolute = std::max(worst.absolute, peak);
    }
    return worst;
  };
  // Read the full schedule before warming either kernel.
  struct Request {
    int block, role, pick;
  };
  std::vector<Request> requests;
  Request r;
  while (scanf("%d%d%d", &r.block, &r.role, &r.pick) == 3) {
    if (count == 1 ? r.pick != -1 : (r.pick < 0 || r.pick >= count - 1))
      return 2;
    if (r.role < 0 || r.role > 2 || requests.size() >= 3000)
      return 2;
    requests.push_back(r);
  }
  if (requests.empty() || !feof(stdin))
    return 2;
  float ms;
  Errors warm[2];
  for (int i = 0; i < 10; ++i)
    for (int side = 0; side < 2; ++side)
      warm[side] =
          batch(side, count, count == 1 ? -1 : i % (count - 1), -1, side, ms);
  for (auto req : requests) {
    int side = req.role == 2;
    Errors timed = batch(side, count, req.pick, req.block, req.role, ms);
    printf("%d,%d,%d,%d,%d,%d,%.9g,%.17g,%.17g,%.17g,%.17g,%s,%d,%s\n",
           req.block, req.role, n, count, variants[side], stages[side], ms,
           warm[side].relative, warm[side].absolute, timed.relative,
           timed.absolute, revisions[variants[side]], req.pick, device.name);
    if (fflush(stdout))
      return 2;
  }
  CHECK(cudaEventDestroy(start));
  CHECK(cudaEventDestroy(stop));
  CHECK(cudaFree(A));
  CHECK(cudaFree(B));
  CHECK(cudaFree(C));
  CHECK(cudaFree(sample));
  CHECK(cudaFree(last));
  CHECK(cublasDestroy(handle));
  return fflush(stdout) == 0 ? 0 : 2;
}
