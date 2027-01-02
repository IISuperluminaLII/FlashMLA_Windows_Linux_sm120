// nvcc -std=c++17 -arch=sm_120 -O3 rank4.cu -o rank4
// Compare the existing per-chunk TMA loads with one rank-4 load. Each
// must produce exactly the same [chunk][row][64] SWIZZLE_128B image.
#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#define CHECK(call) do {                                                     \
    const cudaError_t status_ = (call);                                      \
    if (status_ != cudaSuccess) {                                            \
        std::fprintf(stderr, "%s failed: %s\n", #call, cudaGetErrorString(status_)); \
        return 1;                                                            \
    }                                                                        \
} while (0)

using Encode = CUresult (*)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*,
                            const cuuint64_t*, const cuuint64_t*, const cuuint32_t*,
                            const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
                            CUtensorMapL2promotion, CUtensorMapFloatOOBfill);

template<int Rank>
__global__ void load_image(const __grid_constant__ CUtensorMap map, uint16_t* out,
                           int rows, int dim, int h, int start) {
    extern __shared__ uint16_t raw[];
    __shared__ __align__(8) uint64_t barrier;
    // Dynamic storage plus 1024 B allows a full 128x192 BF16 box and an
    // aligned swizzle origin even with static shared storage for the barrier.
    const auto addr = reinterpret_cast<uintptr_t>(raw);
    auto* image = reinterpret_cast<uint16_t*>((addr + 1023) & ~uintptr_t(1023));
    const uint32_t base = static_cast<uint32_t>(__cvta_generic_to_shared(image));
    const uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&barrier));
    if (threadIdx.x == 0) {
        asm volatile("mbarrier.init.shared.b64 [%0], 1;" :: "r"(mb) : "memory");
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;"
                     :: "r"(mb), "r"(rows * dim * 2) : "memory");
        if constexpr (Rank == 4) {
            asm volatile("cp.async.bulk.tensor.4d.shared::cluster.global.mbarrier::complete_tx::bytes "
                         "[%0], [%1, {%2, %3, %4, %5}], [%6];"
                         :: "r"(base), "l"(&map), "r"(0), "r"(h), "r"(start), "r"(0), "r"(mb)
                         : "memory");
        } else {
            for (int c = 0; c < dim; c += 64) {
                asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes "
                             "[%0], [%1, {%2, %3, %4}], [%5];"
                             :: "r"(base + c * rows * 2), "l"(&map), "r"(c), "r"(h), "r"(start), "r"(mb)
                             : "memory");
            }
        }
    }
    uint32_t done;
    do {
        asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared.b64 p, [%1], 0; "
                     "selp.u32 %0, 1, 0, p; }" : "=r"(done) : "r"(mb) : "memory");
    } while (!done);
    for (int i = threadIdx.x; i < rows * dim; i += blockDim.x) out[i] = image[i];
}

constexpr int tokens = 251, heads = 3;
constexpr int max_image = 128 * 192;
constexpr int max_dynamic = max_image * 2 + 1024;

int main() {
    cudaDeviceProp gpu{};
    CHECK(cudaGetDeviceProperties(&gpu, 0));
    std::printf("Device 0 %s sm_%d%d\n", gpu.name, gpu.major, gpu.minor);
    if (gpu.major != 12 || gpu.minor != 0 || !std::strstr(gpu.name, "RTX PRO 6000 Blackwell")) {
        std::fprintf(stderr, "Expected RTX PRO 6000 Blackwell sm_120\n");
        return 1;
    }
    void* entry = nullptr;
    cudaDriverEntryPointQueryResult query{};
    CHECK(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &entry, 12000, cudaEnableDefault, &query));
    if (!entry || query != cudaDriverEntryPointSuccess) {
        std::fprintf(stderr, "No cuTensorMapEncodeTiled entry point\n");
        return 1;
    }
    const auto encode = reinterpret_cast<Encode>(entry);
    CHECK(cudaFuncSetAttribute(load_image<3>, cudaFuncAttributeMaxDynamicSharedMemorySize, max_dynamic));
    CHECK(cudaFuncSetAttribute(load_image<4>, cudaFuncAttributeMaxDynamicSharedMemorySize, max_dynamic));

    std::vector<uint16_t> src(tokens * heads * 3 * 192);
    for (size_t i = 0; i < src.size(); ++i) {
        // Distinct finite, nonzero BF16 bit patterns make zero-filled rows visible.
        const uint32_t x = static_cast<uint32_t>(i) * 2654435761u;
        src[i] = static_cast<uint16_t>(0x0080u + ((x ^ (x >> 16)) % 0x7e80u));
    }
    uint16_t *device = nullptr, *out = nullptr;
    CHECK(cudaMalloc(&device, src.size() * 2));
    CHECK(cudaMalloc(&out, 2 * max_image * 2));
    CHECK(cudaMemcpy(device, src.data(), src.size() * 2, cudaMemcpyHostToDevice));
    std::vector<uint16_t> ref(max_image), test(max_image);
    struct Layout { const char* name; int head_step, token_step, offset; };
    struct Tile { int h, start; };
    int failures = 0, checked = 0;
    for (int dim : {128, 192}) {
        const Layout layouts[] = {
            {"THD", dim, heads * dim, 0},
            {"T3HD", dim, 3 * heads * dim, heads * dim},
            {"TH3D", 3 * dim, 3 * heads * dim, dim}
        };
        for (int rows : {32, 64, 128}) for (const auto& l : layouts) {
            alignas(64) CUtensorMap map3{}, map4{};
            const auto d = static_cast<cuuint64_t>(dim);
            const auto r = static_cast<cuuint32_t>(rows);
            const cuuint64_t dims3[] = {d, heads, tokens};
            const cuuint64_t dims4[] = {64, heads, tokens, d / 64};
            // The final coordinate steps by one 128-byte chunk. This is
            // intentionally smaller than the head and token strides.
            const cuuint64_t strides[] = {2ull * l.head_step, 2ull * l.token_step, 128};
            const cuuint32_t box[] = {64, 1, r, static_cast<cuuint32_t>(dim / 64)};
            const cuuint32_t unit[] = {1, 1, 1, 1};
            auto make = [&](CUtensorMap* m, int rank, const cuuint64_t* dims) {
                return encode(m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, rank, device + l.offset,
                              dims, strides, box, unit, CU_TENSOR_MAP_INTERLEAVE_NONE,
                              CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
                              CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
            };
            const auto rc3 = make(&map3, 3, dims3);
            const auto rc4 = make(&map4, 4, dims4);
            if (rc3 != CUDA_SUCCESS || rc4 != CUDA_SUCCESS) {
                std::printf("FAILED encode D=%d BM=%d layout=%s rc3=%d rc4=%d\n",
                            dim, rows, l.name, int(rc3), int(rc4));
                ++failures;
                continue;
            }
            const int bytes = rows * dim * 2;
            const Tile tiles[] = {{1, 13}, {0, tokens - rows}, {2, tokens - 13}};
            for (const auto& t : tiles) {
                load_image<3><<<1, 128, bytes + 1024>>>(map3, out, rows, dim, t.h, t.start);
                CHECK(cudaGetLastError());
                load_image<4><<<1, 128, bytes + 1024>>>(map4, out + max_image, rows, dim, t.h, t.start);
                CHECK(cudaGetLastError());
                CHECK(cudaMemcpy(ref.data(), out, bytes, cudaMemcpyDeviceToHost));
                CHECK(cudaMemcpy(test.data(), out + max_image, bytes, cudaMemcpyDeviceToHost));
                int bad3 = 0, bad4 = 0, diff = 0;
                for (int row = 0; row < rows; ++row) for (int c = 0; c < dim; ++c) {
                    const int token = t.start + row;
                    const uint16_t expected = token < tokens
                        ? src[l.offset + token * l.token_step + t.h * l.head_step + c] : 0;
                    const int i = ((c / 64) * rows + row) * 64 + ((c & 63) ^ ((row & 7) << 3));
                    if ((ref[i] != expected || test[i] != expected) && bad3 + bad4 == 0)
                        std::printf("  row=%d c=%d expected=%04x rank3=%04x rank4=%04x\n",
                                    row, c, unsigned(expected), unsigned(ref[i]), unsigned(test[i]));
                    bad3 += ref[i] != expected;
                    bad4 += test[i] != expected;
                    diff += ref[i] != test[i];
                }
                const bool bad = bad3 || bad4 || diff;
                std::printf("%s D=%d BM=%d layout=%s h=%d start=%d words=%d bad3=%d bad4=%d diff=%d\n",
                            bad ? "FAILED" : "OK", dim, rows, l.name, t.h, t.start, rows * dim, bad3, bad4, diff);
                ++checked;
                failures += bad;
            }
        }
    }
    CHECK(cudaFree(out));
    CHECK(cudaFree(device));
    std::printf("TMA_RANK4 %s checked=%d/54 failures=%d\n", failures ? "FAILED" : "PASSED", checked, failures);
    return failures || checked != 54;
}
