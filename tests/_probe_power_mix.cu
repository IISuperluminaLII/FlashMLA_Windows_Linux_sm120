// Power-mix probe (PRO 6000, sm_120): the board is 600 W capped, so a kernel's sustained throughput is set by
// joules per FLOP. Which NON-tensor activity of the dense backward tile costs the clock?
// One 256-thread CTA per SM (99 KB smem, 8 warps), every thread runs `iters` groups of 4 mma.sync with random
// operands, plus per group, selectable:
//   ldm   : number of ldmatrix.x4 fragment loads from random swizzled smem rows feeding the mma (0, 1, 2)
//   red   : one red.global.add.v4.f32 every `red` groups into a per-CTA window of a workspace (0 = none)
//   ws_mb : workspace size (MB): small = L2-resident, large = DRAM
//   cp    : one 16-B cp.async global->shared every `cp` groups (0 = none)
//   sts   : one 4-B shared store every `sts` groups (0 = none)
// Reports, over ~6 s per variant: real SM clock (clock64 / globaltimer), TFLOPS, and TFLOPS / clock-GHz.
// The backward CFG=9 tile at 128/128 per thread per q-tile: 160 mma (40 groups), ~96 ldmatrix.x4 (2.4 / group),
// 8 red.v4 (1 / 5 groups), 16 slab stores (1 / 2.5 groups); Q/dO arrive by TMA.
#include <cstdio>
#include <cstdint>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#define CK(c) do { cudaError_t e_=(c); if(e_!=cudaSuccess){printf("[FAILED] %s @%d\n",cudaGetErrorString(e_),__LINE__); return 1;} } while(0)
__device__ unsigned long long g_cyc, g_ns;

__device__ __forceinline__ void ldm4(uint32_t (&r)[4], uint32_t a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
__device__ __forceinline__ void mma(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// kLdm: ldmatrix.x4 per 4-mma group (0/1/2). kRed: 0 none, 1 = red.v4 every 4th group into a fixed per-CTA 32 KB
// window (L2-resident), 2 = the window walks a 1 GB workspace (DRAM). kSts: one 4-B shared store every 2nd group.
// All loop addresses are base + shift/mask of the iteration (no division), so the mix is tensor-rate limited.
template <int kLdm, int kRed, int kSts>
__global__ void __launch_bounds__(256) mix(float* out, float* ws, int iters) {
    extern __shared__ char sm[];
    const int tid = threadIdx.x, lane = tid % 32;
    constexpr int kRows = 384;                                   // 384 x 128 bf16 = 98,304 B
    __nv_bfloat16* S = reinterpret_cast<__nv_bfloat16*>(sm);
    uint32_t x = (blockIdx.x * 2654435761u) ^ (tid * 40503u) ^ 0x9e3779b9u;
    auto rnd = [&]() { x ^= x << 13; x ^= x >> 17; x ^= x << 5; return x; };
    for (int i = tid; i < kRows * 128; i += 256) S[i] = __float2bfloat16((float)(int)(rnd() & 0xffff) / 32768.f - 1.f);
    __syncthreads();
    const long long t0 = clock64(); unsigned long long n0; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(n0));
    uint32_t a[2][4], b[2][4];
    for (int i = 0; i < 2; ++i) for (int j = 0; j < 4; ++j) {
        const __nv_bfloat162 v = __floats2bfloat162_rn((float)(int)(rnd() & 0xffff) / 32768.f - 1.f, (float)(int)(rnd() & 0xffff) / 32768.f - 1.f);
        const __nv_bfloat162 w = __floats2bfloat162_rn((float)(int)(rnd() & 0xffff) / 32768.f - 1.f, (float)(int)(rnd() & 0xffff) / 32768.f - 1.f);
        a[i][j] = *reinterpret_cast<const uint32_t*>(&v); b[i][j] = *reinterpret_cast<const uint32_t*>(&w);
    }
    float c[4][4] = {};
    const uint32_t sbase = static_cast<uint32_t>(__cvta_generic_to_shared(sm));
    const uint32_t r0 = lane % 16, cA = (lane / 16) * 8, cB = 64 + (lane / 16) * 8 + 16;
    const uint32_t abase = sbase + 2u * (r0 * 128 + (cA ^ ((r0 & 7) << 3))), bbase = sbase + 2u * (r0 * 128 + 64 + ((cB & 63) ^ ((r0 & 7) << 3)));
    float* wwin = ws + (long long)blockIdx.x * 8192 + tid * 4;
    for (int it = 0; it < iters; ++it) {
        if constexpr (kLdm >= 1) ldm4(a[0], abase + ((static_cast<uint32_t>(it) & 15u) << 12));
        if constexpr (kLdm >= 2) ldm4(b[0], bbase + (((static_cast<uint32_t>(it) + 7u) & 15u) << 12));
        mma(c[0], a[0], b[0][0], b[0][1]);
        mma(c[1], a[0], b[0][2], b[0][3]);
        mma(c[2], a[1], b[1][0], b[1][1]);
        mma(c[3], a[1], b[1][2], b[1][3]);
        if constexpr (kRed >= 1) {
            if ((it & 3) == 0) {
                float* g = wwin + ((it >> 2) & 7) * 1024;
                if constexpr (kRed == 2) g += (static_cast<long long>((static_cast<uint32_t>(it) >> 5) & 127u) * (188LL * 8192));   // 128 windows x 6 MB = 770 MB walk
                asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};\n" :: "l"(g), "f"(c[0][0]), "f"(c[1][0]), "f"(c[2][0]), "f"(c[3][0]) : "memory");
            }
        }
        if constexpr (kSts == 1) {
            if ((it & 1) == 0) asm volatile("st.shared.b32 [%0], %1;\n" :: "r"(abase + 8192u * 8u + ((static_cast<uint32_t>(it) & 15u) << 10)), "r"(a[1][it & 3]) : "memory");
        }
    }
    float s = c[0][0] + c[1][1] + c[2][2] + c[3][3];
    if (s == 123.456f) out[tid] = s;
    if (tid == 0) { unsigned long long n1; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(n1));
        atomicAdd(&g_cyc, (unsigned long long)(clock64() - t0)); atomicAdd(&g_ns, n1 - n0); }
}

template <int kLdm, int kRed, int kSts>
static int run(const char* name, int nsm, float* out, float* ws, int iters) {
    cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    CK(cudaFuncSetAttribute(mix<kLdm, kRed, kSts>, cudaFuncAttributeMaxDynamicSharedMemorySize, 99 * 1024));
    double tf = 0, clk = 0; float ms = 0;
    for (float total = 0; total < 8000.f;) {
        unsigned long long z = 0, cyc = 0, ns = 0; CK(cudaMemcpyToSymbol(g_cyc, &z, 8)); CK(cudaMemcpyToSymbol(g_ns, &z, 8));
        CK(cudaEventRecord(e0)); mix<kLdm, kRed, kSts><<<nsm, 256, 99 * 1024>>>(out, ws, iters); CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
        CK(cudaEventElapsedTime(&ms, e0, e1)); CK(cudaMemcpyFromSymbol(&cyc, g_cyc, 8)); CK(cudaMemcpyFromSymbol(&ns, g_ns, 8));
        total += ms; clk = (double)cyc / (double)ns * 1e3; tf = (double)nsm * 256.0 / 32.0 * 4.0 * iters * 4096.0 / ((double)ns / nsm * 1e-9) / 1e12;
    }
    printf("[MIX] %-34s clock %5.0f MHz | %6.1f TF | %4.0f%% of the 4-cycles/mma tensor rate\n", name, clk, tf, 100.0 * tf / (188.0 * 1024.0 * clk * 1e-6));
    fflush(stdout);
    return 0;
}

int main() {
    cudaDeviceProp p; CK(cudaGetDeviceProperties(&p, 0));
    const int nsm = p.multiProcessorCount;
    printf("[ENV] %s SMs=%d\n", p.name, nsm);
    float* out; CK(cudaMalloc(&out, 1024));
    const size_t ws_bytes = (size_t)1100 << 20;
    float* ws; CK(cudaMalloc(&ws, ws_bytes)); CK(cudaMemset(ws, 0, ws_bytes));
    const int it = 1 << 21;
    if (run<0, 0, 0>("mma only", nsm, out, ws, it)) return 1;
    if (run<1, 0, 0>("mma + 1 ldmatrix.x4 / 4 mma", nsm, out, ws, it)) return 1;
    if (run<2, 0, 0>("mma + 2 ldmatrix.x4 / 4 mma", nsm, out, ws, it)) return 1;
    if (run<2, 0, 1>("2 ldm + st.shared / 8 mma", nsm, out, ws, it)) return 1;
    if (run<0, 1, 0>("mma + red.v4 / 16 mma (L2)", nsm, out, ws, it)) return 1;
    if (run<0, 2, 0>("mma + red.v4 / 16 mma (DRAM walk)", nsm, out, ws, it)) return 1;
    if (run<2, 1, 1>("ALL: 2 ldm + sts + red (L2)", nsm, out, ws, it)) return 1;
    if (run<2, 2, 1>("ALL: 2 ldm + sts + red (DRAM)", nsm, out, ws, it)) return 1;
    printf("POWER_MIX_DONE\n");
    return 0;
}
