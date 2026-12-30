// What would a cuBLAS-composed attention cost? Times ONLY the two GEMMs (no gather, no dequant,
// no softmax, no masking) at (a) the square peak shape and (b) the authors' sparse-decode perf shape
// b=128 s_q=2 h=128 topk=2048: QK = [128 x 576] x [576 x 2048], PV = [128 x 2048] x [2048 x 512],
// batch 256, via cublasGemmStridedBatchedEx bf16 (fp32 compute). Also asks cuBLAS for an e4m3 GEMM.
#include <cstdio>
#include <vector>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#define CK(c) do { cudaError_t e_=(c); if(e_!=cudaSuccess){printf("[FAILED] %s @%d\n",cudaGetErrorString(e_),__LINE__); return 1;} } while(0)

static float time_ms(cudaEvent_t e0, cudaEvent_t e1) { float ms; cudaEventElapsedTime(&ms, e0, e1); return ms; }

int main() {
    cudaDeviceProp p; CK(cudaGetDeviceProperties(&p, 0));
    cublasHandle_t h; if (cublasCreate(&h) != CUBLAS_STATUS_SUCCESS) { printf("[FAILED] cublasCreate\n"); return 1; }
    int ver = 0; cublasGetVersion(h, &ver);
    printf("[ENV] %s  cuBLAS %d\n", p.name, ver);
    cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    const float one = 1.f, zero = 0.f;

    {   // (a) square bf16 GEMM
        const int n = 8192; void *A, *B, *C;
        CK(cudaMalloc(&A, (size_t)n * n * 2)); CK(cudaMalloc(&B, (size_t)n * n * 2)); CK(cudaMalloc(&C, (size_t)n * n * 2));
        CK(cudaMemset(A, 0x3c, (size_t)n * n * 2)); CK(cudaMemset(B, 0x3c, (size_t)n * n * 2));
        float best = 1e30f; cublasStatus_t st = CUBLAS_STATUS_SUCCESS;
        for (int it = 0; it < 6; ++it) {
            cudaEventRecord(e0);
            st = cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &one, A, CUDA_R_16BF, n, B, CUDA_R_16BF, n, &zero, C, CUDA_R_16BF, n,
                              CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
            cudaEventRecord(e1); cudaEventSynchronize(e1);
            if (it > 0 && time_ms(e0, e1) < best) best = time_ms(e0, e1);
        }
        if (st != CUBLAS_STATUS_SUCCESS) printf("[FAILED] square bf16 gemm status %d\n", (int)st);
        else printf("[SQUARE] bf16 %d^3: %.3f ms  %.1f TFLOPS\n", n, best, 2.0 * n * (double)n * n / best / 1e9);
        cudaFree(A); cudaFree(B); cudaFree(C);
    }
    {   // (b) decode shape, batched
        const int nb = 256, hq = 128, d = 576, dv = 512, tk = 2048;
        void *Q, *K, *S, *V, *O;   // column-major: S[hq x tk] = Q[hq x d] * Kt[d x tk]; O[hq x dv] = P[hq x tk] * V[tk x dv]
        CK(cudaMalloc(&Q, (size_t)nb * hq * d * 2)); CK(cudaMalloc(&K, (size_t)nb * d * tk * 2));
        CK(cudaMalloc(&S, (size_t)nb * hq * tk * 2)); CK(cudaMalloc(&V, (size_t)nb * tk * dv * 2)); CK(cudaMalloc(&O, (size_t)nb * hq * dv * 2));
        CK(cudaMemset(Q, 0x3c, (size_t)nb * hq * d * 2)); CK(cudaMemset(K, 0x3c, (size_t)nb * d * tk * 2));
        CK(cudaMemset(S, 0x3c, (size_t)nb * hq * tk * 2)); CK(cudaMemset(V, 0x3c, (size_t)nb * tk * dv * 2));
        float bq = 1e30f, bp = 1e30f; cublasStatus_t s1 = CUBLAS_STATUS_SUCCESS, s2 = CUBLAS_STATUS_SUCCESS;
        for (int it = 0; it < 8; ++it) {
            cudaEventRecord(e0);
            s1 = cublasGemmStridedBatchedEx(h, CUBLAS_OP_N, CUBLAS_OP_N, hq, tk, d, &one, Q, CUDA_R_16BF, hq, (long long)hq * d,
                                            K, CUDA_R_16BF, d, (long long)d * tk, &zero, S, CUDA_R_16BF, hq, (long long)hq * tk, nb,
                                            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
            cudaEventRecord(e1); cudaEventSynchronize(e1);
            if (it > 1 && time_ms(e0, e1) < bq) bq = time_ms(e0, e1);
            cudaEventRecord(e0);
            s2 = cublasGemmStridedBatchedEx(h, CUBLAS_OP_N, CUBLAS_OP_N, hq, dv, tk, &one, S, CUDA_R_16BF, hq, (long long)hq * tk,
                                            V, CUDA_R_16BF, tk, (long long)tk * dv, &zero, O, CUDA_R_16BF, hq, (long long)hq * dv, nb,
                                            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
            cudaEventRecord(e1); cudaEventSynchronize(e1);
            if (it > 1 && time_ms(e0, e1) < bp) bp = time_ms(e0, e1);
        }
        const double fq = 2.0 * nb * hq * (double)d * tk, fp = 2.0 * nb * hq * (double)tk * dv;
        if (s1 != CUBLAS_STATUS_SUCCESS || s2 != CUBLAS_STATUS_SUCCESS) printf("[FAILED] batched status %d %d\n", (int)s1, (int)s2);
        else printf("[DECODE-SHAPE] QK %.3f ms (%.0f TF)  PV %.3f ms (%.0f TF)  GEMMs-only total %.3f ms (%.0f TF)\n",
                    bq, fq / bq / 1e9, bp, fp / bp / 1e9, bq + bp, (fq + fp) / (bq + bp) / 1e9);
        cudaFree(Q); cudaFree(K); cudaFree(S); cudaFree(V); cudaFree(O);
    }
#if HAS_E4M3
    {   // (c) does cuBLAS run an e4m3 GEMM at all?
        const int n = 4096; void *A, *B, *C;
        CK(cudaMalloc(&A, (size_t)n * n)); CK(cudaMalloc(&B, (size_t)n * n)); CK(cudaMalloc(&C, (size_t)n * n * 4));
        CK(cudaMemset(A, 0x38, (size_t)n * n)); CK(cudaMemset(B, 0x38, (size_t)n * n));
        const cudaDataType outs[2] = {CUDA_R_32F, CUDA_R_16BF}; const char* on[2] = {"f32", "bf16"};
        for (int o = 0; o < 2; ++o) {
            float best = 1e30f; cublasStatus_t st = CUBLAS_STATUS_SUCCESS;
            for (int it = 0; it < 5 && st == CUBLAS_STATUS_SUCCESS; ++it) {
                cudaEventRecord(e0);
                st = cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &one, A, CUDA_R_8F_E4M3, n, B, CUDA_R_8F_E4M3, n, &zero, C, outs[o], n,
                                  CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
                cudaEventRecord(e1); cudaEventSynchronize(e1);
                if (it > 0 && time_ms(e0, e1) < best) best = time_ms(e0, e1);
            }
            if (st != CUBLAS_STATUS_SUCCESS) printf("[E4M3] cublasGemmEx e4m3 x e4m3 -> %s: NOT SUPPORTED (status %d)\n", on[o], (int)st);
            else printf("[E4M3] cublasGemmEx e4m3 x e4m3 -> %s %d^3: %.3f ms  %.1f TFLOPS\n", on[o], n, best, 2.0 * n * (double)n * n / best / 1e9);
        }
    }
#else
    printf("[E4M3] this toolkit's library_types.h has no CUDA_R_8F_E4M3 enum\n");
#endif
    cublasDestroy(h);
    return 0;
}
