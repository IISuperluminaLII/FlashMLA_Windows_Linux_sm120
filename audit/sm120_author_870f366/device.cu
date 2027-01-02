#include <cstdio>
#include <cuda_runtime.h>
int main(){
    cudaDeviceProp p{};
    int n = 0;
    if (cudaGetDeviceCount(&n)!=cudaSuccess || n!=1 || cudaGetDeviceProperties(&p,0)!=cudaSuccess || p.major!=12 || p.minor!=0) return 1;
    printf("%s sm_%d%d SMs=%d\n",p.name,p.major,p.minor,p.multiProcessorCount);
    printf("sharedMemPerBlock=%zu sharedMemPerBlockOptin=%zu sharedMemPerMultiprocessor=%zu reservedSharedMemPerBlock=%zu registersPerSM=%d maxThreadsPerSM=%d\n",
           p.sharedMemPerBlock,p.sharedMemPerBlockOptin,p.sharedMemPerMultiprocessor,p.reservedSharedMemPerBlock,p.regsPerMultiprocessor,p.maxThreadsPerMultiProcessor);
}
