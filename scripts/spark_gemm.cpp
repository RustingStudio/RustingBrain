// Optional standalone CUDA 13.1 reference for the grouped Spark limits report.
// Compile with cl /O2 /EHsc, CUDA headers and cudart.lib. Requires device 0.
#include <algorithm>
#include <cstdio>
#include <cublasLt.h>
#include <cuda_runtime_api.h>
#include <stdexcept>
#include <vector>
#include <windows.h>

static HMODULE lt = LoadLibraryA("cublasLt64_13.dll");
template <class T> T entry(const char *name) {
  auto address = GetProcAddress(lt, name);
  if (!address)
    throw std::runtime_error(name);
  return reinterpret_cast<T>(address);
}
#define LT(name) entry<decltype(&name)>(#name)
#define CK(fn)                                                                 \
  do {                                                                         \
    int rc = (int)(fn);                                                        \
    if (rc) {                                                                  \
      fprintf(stderr, "error %d line %d\n", rc, __LINE__);                     \
      return 1;                                                                \
    }                                                                          \
  } while (false)
int main() {
  if (!lt)
    return 3;
  CK(cudaSetDevice(0));
  cudaDeviceProp p;
  CK(cudaGetDeviceProperties(&p, 0));
  printf("GPU %s SM %d.%d units %d L2_bytes %d\n", p.name, p.major, p.minor,
         p.multiProcessorCount, p.l2CacheSize);
  if (p.major != 12 || p.minor != 0)
    return 4;
  cudaStream_t s;
  CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
  cudaEvent_t e1, e2;
  CK(cudaEventCreate(&e1));
  CK(cudaEventCreate(&e2));
  cublasLtHandle_t handle;
  CK(LT(cublasLtCreate)(&handle));
  void *a, *b, *d;
  float *scale;
  const size_t bytes = 512ull << 20;
  CK(cudaMalloc(&a, bytes));
  CK(cudaMalloc(&b, bytes));
  CK(cudaMalloc(&d, bytes));
  CK(cudaMalloc((void **)&scale, 4));
  float alpha = 1, beta = 0;
  CK(cudaMemset(a, 0x3c, bytes));
  CK(cudaMemset(b, 0x38, bytes));
  CK(cudaMemset(d, 0, bytes));
  CK(cudaMemcpy(scale, &alpha, 4, cudaMemcpyHostToDevice));
  CK(cudaDeviceSynchronize());
  cublasLtMatmulPreference_t pref;
  CK(LT(cublasLtMatmulPreferenceCreate)(&pref));
  for (int step = 0; step < 2; step++) {
    std::vector<float> times;
    for (int turn = 0; turn < 6; turn++) {
      CK(cudaEventRecord(e1, s));
      for (int i = 0; i < 16; i++) {
        if (step == 0) {
          CK(cudaMemcpyAsync(a, b, bytes, cudaMemcpyDeviceToDevice, s));
        } else {
          CK(cudaMemcpyAsync(b, a, bytes, cudaMemcpyDeviceToDevice, s));
        }
      }
      CK(cudaEventRecord(e2, s));
      CK(cudaEventSynchronize(e2));
      float ms;
      CK(cudaEventElapsedTime(&ms, e1, e2));
      if (turn)
        times.push_back(ms / 16);
    }
    std::sort(times.begin(), times.end());
    printf("d2d read+write %.2f GB/s (median %.5f ms per 512 MiB copy)\n",
           2.0 * bytes / times[2] / 1e6, times[2]);
  }
  CK(cudaMemset(a, 0x3c, bytes));
  CK(cudaDeviceSynchronize());
  for (int route = 0; route < 3; route++) {
    auto dtype = route == 0   ? CUDA_R_8F_E4M3
                 : route == 1 ? CUDA_R_16BF
                              : CUDA_R_32F;
    auto compute =
        route == 2 ? CUBLAS_COMPUTE_32F_FAST_TF32 : CUBLAS_COMPUTE_32F;
    cublasLtMatmulDesc_t op;
    CK(LT(cublasLtMatmulDescCreate)(&op, compute, CUDA_R_32F));
    int t = 1;
    CK(LT(cublasLtMatmulDescSetAttribute)(op, CUBLASLT_MATMUL_DESC_TRANSA, &t,
                                          4));
    if (!route) {
      signed char fast = 0;
      CK(LT(cublasLtMatmulDescSetAttribute)(op, CUBLASLT_MATMUL_DESC_FAST_ACCUM,
                                            &fast, 1));
      CK(LT(cublasLtMatmulDescSetAttribute)(
          op, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &scale, sizeof(scale)));
      CK(LT(cublasLtMatmulDescSetAttribute)(
          op, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &scale, sizeof(scale)));
    }
    for (int dim : {4096, 6144}) {
      cublasLtMatrixLayout_t A, B, D;
      CK(LT(cublasLtMatrixLayoutCreate)(&A, dtype, dim, dim, dim));
      CK(LT(cublasLtMatrixLayoutCreate)(&B, dtype, dim, dim, dim));
      CK(LT(cublasLtMatrixLayoutCreate)(&D, CUDA_R_32F, dim, dim, dim));
      cublasLtMatmulHeuristicResult_t h = {};
      int cnt = 0;
      CK(LT(cublasLtMatmulAlgoGetHeuristic)(handle, op, A, B, D, D, pref, 1, &h,
                                            &cnt));
      if (!cnt || h.state != CUBLAS_STATUS_SUCCESS)
        return 5;
      std::vector<float> times;
      for (int turn = 0; turn < 6; turn++) {
        CK(cudaEventRecord(e1, s));
        for (int z = 0; z < 12; z++) {
          CK(LT(cublasLtMatmul)(handle, op, &alpha, a, A, b, B, &beta, d, D, d,
                                D, &h.algo, nullptr, 0, s));
        }
        CK(cudaEventRecord(e2, s));
        CK(cudaEventSynchronize(e2));
        float ms;
        CK(cudaEventElapsedTime(&ms, e1, e2));
        if (turn)
          times.push_back(ms / 12);
      }
      std::sort(times.begin(), times.end());
      float sample;
      CK(cudaMemcpy(&sample, d, sizeof(float), cudaMemcpyDeviceToHost));
      printf("%s %d median_ms %.6f sustained_TFLOPS %.3f sample %.7g\n",
             route == 0   ? "E4M3"
             : route == 1 ? "BF16"
                          : "TF32",
             dim, times[2], 2.0 * dim * dim * dim / times[2] / 1e9, sample);
      fflush(stdout);
      if (!(sample > 0 && sample < 1.e30f))
        return 6;
      for (auto x : {A, B, D}) {
        CK(LT(cublasLtMatrixLayoutDestroy)(x));
      }
    }
    CK(LT(cublasLtMatmulDescDestroy)(op));
  }
  CK(LT(cublasLtMatmulPreferenceDestroy)(pref));
  CK(LT(cublasLtDestroy)(handle));
  CK(cudaFree(a));
  CK(cudaFree(b));
  CK(cudaFree(d));
  CK(cudaFree(scale));
  CK(cudaEventDestroy(e1));
  CK(cudaEventDestroy(e2));
  CK(cudaStreamDestroy(s));
  FreeLibrary(lt);
  return 0;
}