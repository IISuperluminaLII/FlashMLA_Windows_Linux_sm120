// CTA turnover probe (PRO 6000, sm_120): how much SM time is lost BETWEEN CTAs?
// A 256-thread CTA spins `iters` mma.sync groups (8 warps) and adds its clock64 span to a counter.
// For a fixed total amount of work we vary (#CTAs, iters per CTA) and the dynamic smem size, and
// report: wall ms, sum(CTA cycles)/nSM/wall = "implied clock" (== the real SM clock when the SMs
// never idle), and the per-CTA overhead in cycles relative to the longest-CTA configuration.
#include <cstdio>
#include <cstdint>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#define CK(c) do { cudaError_t e_=(c); if(e_!=cudaSuccess){printf("[FAILED] %s @%d\n",cudaGetErrorString(e_),__LINE__); return 1;} } while(0)
__device__ unsigned long long g_cyc;

__global__ void __launch_bounds__(256) spin(float* out, int iters, uint32_t a0, int touch_smem) {
    extern __shared__ char sm[];
    const long long t0 = clock64();
    if (touch_smem) { for (int i = threadIdx.x * 4; i < touch_smem; i += 1024) sm[i] = 1; __syncthreads(); }
    uint32_t a[4] = {a0 ^ threadIdx.x, a0 + 1u, a0 + 2u, a0 + 3u}, b[2] = {a0, a0 + 7u};
    float c[4][4] = {};
    for (int it = 0; it < iters; ++it) {
        #pragma unroll
        for (int i = 0; i < 4; ++i)
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                : "+f"(c[i][0]), "+f"(c[i][1]), "+f"(c[i][2]), "+f"(c[i][3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
    }
    float s = c[0][0] + c[1][1] + c[2][2] + c[3][3];
    if (s == 123.456f) out[threadIdx.x] = s;
    if (threadIdx.x == 0) atomicAdd(&g_cyc, (unsigned long long)(clock64() - t0));
}

// Pure mma.sync with REALISTIC switching activity: 4 distinct random bf16 A/B fragment sets per thread, used
// round-robin, so consecutive tensor-core operations see different operands (the constant-operand spin above
// toggles almost nothing and understates the power the tensor path draws). Reports the real SM clock
// (clock64 / globaltimer) and TFLOPS over a multi-second run: the board's sustained pure-GEMM ceiling.
__device__ unsigned long long g_ns;
__global__ void __launch_bounds__(256) spin_rand(float* out, int iters) {
    const long long t0 = clock64(); unsigned long long n0; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(n0));
    uint32_t a[4][4], b[4][2]; uint32_t x = (blockIdx.x * 2654435761u) ^ (threadIdx.x * 40503u) ^ 0x9e3779b9u;
    auto rnd = [&]() { x ^= x << 13; x ^= x >> 17; x ^= x << 5;
        const __nv_bfloat162 v = __floats2bfloat162_rn((float)(int)(x & 0xffff) / 32768.f - 1.f, (float)(int)(x >> 16) / 32768.f - 1.f);
        return *reinterpret_cast<const uint32_t*>(&v); };
    for (int i = 0; i < 4; ++i) { for (int j = 0; j < 4; ++j) a[i][j] = rnd(); b[i][0] = rnd(); b[i][1] = rnd(); }
    float c[4][4] = {};
    for (int it = 0; it < iters; ++it) {
        #pragma unroll
        for (int i = 0; i < 4; ++i)
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                : "+f"(c[i][0]), "+f"(c[i][1]), "+f"(c[i][2]), "+f"(c[i][3]) : "r"(a[i][0]), "r"(a[i][1]), "r"(a[i][2]), "r"(a[i][3]), "r"(b[i][0]), "r"(b[i][1]));
    }
    float s = c[0][0] + c[1][1] + c[2][2] + c[3][3];
    if (s == 123.456f) out[threadIdx.x] = s;
    if (threadIdx.x == 0) { unsigned long long n1; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(n1));
        atomicAdd(&g_cyc, (unsigned long long)(clock64() - t0)); atomicAdd(&g_ns, n1 - n0); }
}

// Does clock64 advance while EVERY warp of the SM is stalled on memory? Dependent random global loads over a
// 4 GB table (TLB + DRAM misses), all 256 threads; implied clock << real clock => the cycle counter (or the SM
// clock) stops during whole-SM memory stalls, i.e. clock64 phase timings under-report memory waits.
__global__ void __launch_bounds__(256) chase(const uint32_t* tbl, uint32_t mask, int steps, float* out) {
    const long long t0 = clock64();
    uint32_t x = (blockIdx.x * 2654435761u) ^ (threadIdx.x * 40503u);
    for (int i = 0; i < steps; ++i) x = tbl[(x * 2654435761u + i) & mask] + x;
    if (x == 0x12345u) out[0] = 1.f;
    if (threadIdx.x == 0) atomicAdd(&g_cyc, (unsigned long long)(clock64() - t0));
}
int main() {
    cudaDeviceProp p; CK(cudaGetDeviceProperties(&p, 0));
    const int nsm = p.multiProcessorCount;
    printf("[ENV] %s SMs=%d\n", p.name, nsm);
    float* out; CK(cudaMalloc(&out, 1024));
    cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    const long long total_iters = 1LL << 22;           // per SM
    const int smems[3] = {0, 48 * 1024, 99 * 1024};
    for (int si = 0; si < 3; ++si) {
        const int smem = smems[si];
        CK(cudaFuncSetAttribute(spin, cudaFuncAttributeMaxDynamicSharedMemorySize, 99 * 1024));
        for (int per_sm = 1; per_sm <= 4096; per_sm *= 8) {     // CTAs per SM (sequential waves when smem = 99 KB)
            const int iters = (int)(total_iters / per_sm);
            const int grid = nsm * per_sm;
            float best = 1e30f; unsigned long long cyc = 0;
            for (int rep = 0; rep < 4; ++rep) {
                unsigned long long z = 0; CK(cudaMemcpyToSymbol(g_cyc, &z, 8));
                CK(cudaEventRecord(e0));
                spin<<<grid, 256, smem>>>(out, iters, 0x3f803f80u, 0);
                CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
                float ms; CK(cudaEventElapsedTime(&ms, e0, e1));
                if (rep > 0 && ms < best) { best = ms; CK(cudaMemcpyFromSymbol(&cyc, g_cyc, 8)); }
            }
            printf("[TURNOVER] smem %3d KB  CTAs/SM %5d  iters/CTA %8d  CTA ~%7.1f us | wall %8.3f ms | cycles/CTA %10.0f | implied clock %6.0f MHz\n",
                   smem / 1024, per_sm, iters, best * 1e3 / per_sm, best, (double)cyc / grid, (double)cyc / nsm / (best * 1e-3) / 1e6);
        }
    }
    {
        const size_t n = 1ull << 30; uint32_t* tbl; CK(cudaMalloc(&tbl, n * 4)); CK(cudaMemset(tbl, 1, n * 4));
        for (int steps = 2000; steps <= 8000; steps *= 4) {
            float best = 1e30f; unsigned long long cyc = 0;
            for (int rep = 0; rep < 3; ++rep) {
                unsigned long long z = 0; CK(cudaMemcpyToSymbol(g_cyc, &z, 8));
                CK(cudaEventRecord(e0)); chase<<<nsm, 256>>>(tbl, (uint32_t)(n - 1), steps, out); CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
                float ms; CK(cudaEventElapsedTime(&ms, e0, e1)); if (rep > 0 && ms < best) { best = ms; CK(cudaMemcpyFromSymbol(&cyc, g_cyc, 8)); }
            }
            printf("[STALL] pointer-chase steps %5d: wall %8.3f ms | cycles/CTA %10.0f | implied clock %6.0f MHz (1 CTA/SM, memory-stalled)\n",
                   steps, best, (double)cyc / nsm, (double)cyc / nsm / (best * 1e-3) / 1e6);
        }
    }
    {   // sustained pure-mma load with random operands, 1 CTA/SM (99 KB smem), ~12 s
        CK(cudaFuncSetAttribute(spin_rand, cudaFuncAttributeMaxDynamicSharedMemorySize, 99 * 1024));
        const int iters = 1 << 22;
        for (int rep = 0; rep < 64; ++rep) {
            unsigned long long z = 0, cyc = 0, ns = 0; CK(cudaMemcpyToSymbol(g_cyc, &z, 8)); CK(cudaMemcpyToSymbol(g_ns, &z, 8));
            CK(cudaEventRecord(e0)); spin_rand<<<nsm, 256, 99 * 1024>>>(out, iters); CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
            float ms; CK(cudaEventElapsedTime(&ms, e0, e1)); CK(cudaMemcpyFromSymbol(&cyc, g_cyc, 8)); CK(cudaMemcpyFromSymbol(&ns, g_ns, 8));
            if (rep % 8 == 7) printf("[RANDMMA] rep %2d: %7.2f ms | real clock %5.0f MHz | %6.1f TF\n", rep, ms, (double)cyc / (double)ns * 1e3,
                                     (double)nsm * 8 * 4 * iters * 4096.0 / (ms * 1e-3) / 1e12);
        }
    }
    {   // sustained pure-mma load: does the SM clock sag as the board reaches its power cap?
        for (int rep = 0; rep < 24; ++rep) {
            unsigned long long z = 0, cyc = 0; CK(cudaMemcpyToSymbol(g_cyc, &z, 8));
            CK(cudaEventRecord(e0)); spin<<<nsm * 8, 256, 0>>>(out, 1 << 20, 0x3f803f80u, 0); CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
            float ms; CK(cudaEventElapsedTime(&ms, e0, e1)); CK(cudaMemcpyFromSymbol(&cyc, g_cyc, 8));
            if (rep % 4 == 3) printf("[SUSTAINED] rep %2d (%.0f ms each) 8 CTAs/SM pure mma: clock %6.0f MHz\n", rep, ms, (double)cyc / 8 / nsm / (ms * 1e-3) / 1e6);
        }
    }
    printf("TURNOVER_DONE\n");
    return 0;
}
