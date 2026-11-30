#include <cuda_runtime.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <thread>
namespace fs=std::filesystem;
static void check(cudaError_t v) { if(v!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(v)); }
__global__ void twice(float *d) { unsigned i=blockIdx.x*blockDim.x+threadIdx.x;d[i]*=2; }
static void wait_file(const fs::path &p) {
    auto until=std::chrono::steady_clock::now()+std::chrono::seconds(30);
    while(!fs::exists(p)) {
        if(fs::exists(p.parent_path()/"failed.json") || std::chrono::steady_clock::now()>until) throw std::runtime_error("CUPTI smoke control failed");
        std::this_thread::sleep_for(std::chrono::milliseconds(15));
    }
}
int main() {
    fs::path dir=std::getenv("X9_TRACE_DIR");
    try {
        constexpr size_t count=65536,bytes=count*sizeof(float);
        float *h,*d;cudaStream_t s,t;cudaEvent_t event;
        check(cudaSetDevice(0));check(cudaHostAlloc(&h,bytes,0));check(cudaMalloc(&d,bytes));
        check(cudaStreamCreate(&s));check(cudaStreamCreate(&t));check(cudaEventCreate(&event));
        for(size_t i=0;i<count;++i)h[i]=float(i);
        wait_file(dir/"loaded.json");std::ofstream(dir/"start").close();wait_file(dir/"armed.json");
        check(cudaMemcpyAsync(d,h,bytes,cudaMemcpyHostToDevice,s));check(cudaEventRecord(event,s));check(cudaStreamWaitEvent(t,event,0));
        twice<<<count/128,128,0,t>>>(d);check(cudaGetLastError());
        check(cudaMemcpyAsync(h,d,bytes,cudaMemcpyDeviceToHost,t));check(cudaStreamSynchronize(t));
        for(size_t i=0;i<count;++i)if(h[i]!=float(i)*2)throw std::runtime_error("incorrect GPU result");
        std::ofstream(dir/"stop").close();wait_file(dir/"complete.json");
        check(cudaEventDestroy(event));check(cudaStreamDestroy(t));check(cudaStreamDestroy(s));check(cudaFree(d));check(cudaFreeHost(h));
        return 0;
    } catch(const std::exception &e) { std::fprintf(stderr,"smoke: %s\n",e.what());return 1; }
}
