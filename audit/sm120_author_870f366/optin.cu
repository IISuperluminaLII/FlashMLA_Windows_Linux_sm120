#include <cuda_runtime.h>
#include <cstdio>

__global__ void touch(unsigned char* out, int n) {
    extern __shared__ volatile unsigned char buf[];
    for (int i = threadIdx.x; i < n; i += blockDim.x)
        buf[i] = (i % 251);
    __syncthreads();
    if (!threadIdx.x) *out = buf[n - 1];
}
int main() {
    cudaDeviceProp p{};
    int n = 0;
    if (cudaGetDeviceCount(&n)!=cudaSuccess || n!=1 || cudaGetDeviceProperties(&p,0)!=cudaSuccess ||
        p.major!=12 || p.minor!=0) return 1;
    cudaFuncAttributes attr{};
    if (cudaFuncGetAttributes(&attr,touch)!=cudaSuccess) return 1;
    printf("%s, before request, dynamic bytes=%d\n",p.name,attr.maxDynamicSharedSizeBytes);
    int bytes = int(p.sharedMemPerBlockOptin);
    if (cudaFuncSetAttribute(touch,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes)!=cudaSuccess)
        return 1;
    if (cudaFuncGetAttributes(&attr,touch)!=cudaSuccess) return 1;
    printf("After request, dynamic bytes=%d\n",attr.maxDynamicSharedSizeBytes);
    unsigned char *out=nullptr, scalar=0;
    if (cudaMalloc(&out,1)!=cudaSuccess) return 1;
    touch<<<1,256,bytes>>>(out,bytes);
    if (cudaGetLastError()!=cudaSuccess || cudaMemcpy(&scalar,out,1,cudaMemcpyDeviceToHost)!=cudaSuccess ||
        scalar!=((bytes-1)%251)) return 1;
    cudaFree(out);
    printf("PASS wrote all %d bytes in one block, verified final byte\n",bytes);
    auto rc=cudaFuncSetAttribute(touch,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes+1);
    printf("%d bytes attribute request returned %s\n",bytes+1,cudaGetErrorName(rc));
    return rc==cudaErrorInvalidValue ? 0 : 1;
}
