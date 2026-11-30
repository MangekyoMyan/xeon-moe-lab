#include <cuda_runtime.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <thread>
namespace fs=std::filesystem;
void ck(cudaError_t c){if(c!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(c));}
__global__ void independent_work(unsigned *dst,unsigned long long clocks){
    auto begin=clock64();unsigned val=1+threadIdx.x;
    do {val=1664525u*val+1013904223u;} while(clock64()-begin<clocks);
    dst[threadIdx.x]=val|1u;
}
void waitfile(fs::path path){auto stop=std::chrono::steady_clock::now()+std::chrono::seconds(45);
    while(!fs::exists(path)){if(fs::exists(path.parent_path()/"failed.json")||std::chrono::steady_clock::now()>stop)throw std::runtime_error("observer failed");std::this_thread::sleep_for(std::chrono::milliseconds(10));}}
int main()try{
    fs::path dir=std::getenv("X9_TRACE_DIR");constexpr size_t size=64*1024*1024;
    char *h=nullptr,*dest=nullptr;unsigned *scratch=nullptr;unsigned verify[64]={};cudaStream_t kernel,copy;
    ck(cudaSetDevice(0));ck(cudaHostAlloc(&h,size,0));ck(cudaMalloc(&dest,size));ck(cudaMalloc(&scratch,sizeof(verify)));
    ck(cudaStreamCreateWithFlags(&kernel,cudaStreamNonBlocking));ck(cudaStreamCreateWithFlags(&copy,cudaStreamNonBlocking));
    for(size_t i=0;i<size;i++)h[i]=char((i*29u+31u)%251u);
    independent_work<<<1,64,0,kernel>>>(scratch,1000);ck(cudaGetLastError());ck(cudaDeviceSynchronize());
    waitfile(dir/"loaded.json");std::ofstream(dir/"start").close();waitfile(dir/"armed.json");
    independent_work<<<1,64,0,kernel>>>(scratch,45000000);ck(cudaGetLastError());
    ck(cudaMemcpyAsync(dest,h,size,cudaMemcpyHostToDevice,copy));
    ck(cudaStreamSynchronize(copy));ck(cudaStreamSynchronize(kernel));
    std::ofstream(dir/"stop").close();waitfile(dir/"complete.json");
    std::memset(h,0,size);ck(cudaMemcpy(h,dest,size,cudaMemcpyDeviceToHost));ck(cudaMemcpy(verify,scratch,sizeof(verify),cudaMemcpyDeviceToHost));
    for(size_t i=0;i<size;i++)if((unsigned char)h[i]!=(i*29u+31u)%251u)throw std::runtime_error("copy mismatch");
    for(auto v:verify)if(!(v&1))throw std::runtime_error("kernel mismatched");
    ck(cudaFree(scratch));ck(cudaFree(dest));ck(cudaFreeHost(h));ck(cudaStreamDestroy(copy));ck(cudaStreamDestroy(kernel));return 0;
}catch(const std::exception&e){std::fprintf(stderr,"positive: %s\n",e.what());return 1;}
