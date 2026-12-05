// Optional native kernel worker. Input and output are bounded binary messages
// supplied by the Rust orchestrator; no paths, shell or model access.
#if defined(OJON_CUDA)
#include <cuda_runtime.h>
#else
#include <sycl/sycl.hpp>
#endif
#include "pq25_device.hpp"
#include <iostream>
#include <vector>
#include <chrono>
#include <stdexcept>
#include <cstring>
#include <cmath>
#ifdef _WIN32
#include <io.h>
#include <fcntl.h>
#endif
#if defined(OJON_CUDA)
static void check(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
__global__ void kernel(const RowInput* in,const Tables<Acc>* t,RowOutput* out,uint32_t n) {
    uint32_t i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n)encode_row(in[i],*t,out[i]);
}
#endif
template<class T> void read_exact(T* p,size_t count) {
    if(!std::cin.read(reinterpret_cast<char*>(p),sizeof(T)*count))throw std::runtime_error("truncated worker input");
}
int main(){
    try{
#ifdef _WIN32
        _setmode(_fileno(stdin),_O_BINARY);_setmode(_fileno(stdout),_O_BINARY);
#endif
        char magic[8];uint32_t n,backend;
        read_exact(magic,8);read_exact(&n,1);read_exact(&backend,1);
#if defined(OJON_CUDA)
        if(backend!=1)throw std::runtime_error("wrong CUDA worker selection");
#else
        if(backend!=2)throw std::runtime_error("wrong Intel worker selection");
#endif
        if(std::memcmp(magic,"KSPQGPU1",8)||n==0||n>32768)throw std::runtime_error("invalid worker request");
        Tables<double> wire{};read_exact(&wire,1);
        Tables<Acc> t{};
        std::memcpy(t.bits,wire.bits,sizeof(t.bits));std::memcpy(t.centers,wire.centers,sizeof(t.centers));
        std::memcpy(t.metrics,wire.metrics,sizeof(t.metrics));std::memcpy(t.gram,wire.gram,sizeof(t.gram));
        std::memcpy(t.residual,wire.residual,sizeof(t.residual));
        unsigned bits=0;for(auto b:t.bits){if(b!=5&&b!=6)throw std::runtime_error("invalid book bits");bits+=b;}
        if(bits!=168)throw std::runtime_error("invalid bit budget");
        for(int j=0;j<4;++j)for(int k=0;k<16;++k){
#if defined(OJON_CUDA) || defined(OJON_INTEL_FP32)
            t.norms[j][k]=Acc(wire.norms[j][k]);
#else
            t.norms[j][k]=Wide::from_double(wire.norms[j][k]);
#endif
        }
        std::vector<RowInput> in(n);std::vector<RowOutput> out(n);read_exact(in.data(),n);
        if(std::cin.peek()!=EOF)throw std::runtime_error("trailing worker input");
        for(const auto& row:in){if(!row.scale||row.scale>0x7bff)throw std::runtime_error("invalid scale");for(float f:row.x)if(!std::isfinite(f))throw std::runtime_error("invalid source value");}
        auto start=std::chrono::steady_clock::now();
#if defined(OJON_CUDA)
        cudaDeviceProp prop{};check(cudaGetDeviceProperties(&prop,0));check(cudaSetDevice(0));
        std::cerr<<"backend=cuda device="<<prop.name<<" reductions=fp64\n";
        RowInput* di=nullptr;RowOutput* dout=nullptr;Tables<Acc>* dt=nullptr;
        check(cudaMalloc(&di,n*sizeof(RowInput)));check(cudaMalloc(&dout,n*sizeof(RowOutput)));check(cudaMalloc(&dt,sizeof(t)));
        check(cudaMemcpy(di,in.data(),n*sizeof(RowInput),cudaMemcpyHostToDevice));check(cudaMemcpy(dt,&t,sizeof(t),cudaMemcpyHostToDevice));
        auto tick=std::chrono::steady_clock::now();
        kernel<<<(n+63)/64,64>>>(di,dt,dout,n);check(cudaGetLastError());check(cudaDeviceSynchronize());
        auto done=std::chrono::steady_clock::now();
        check(cudaMemcpy(out.data(),dout,n*sizeof(RowOutput),cudaMemcpyDeviceToHost));
        check(cudaFree(di));check(cudaFree(dt));check(cudaFree(dout));
#else
        sycl::queue q(sycl::gpu_selector_v,[](sycl::exception_list es){for(auto e:es)std::rethrow_exception(e);});
        std::cerr<<"backend=intel device="<<q.get_device().get_info<sycl::info::device::name>()<<
#if defined(OJON_INTEL_FP32)
            " reductions=fp32\n";
#else
            " reductions=paired-fp32\n";
#endif
        if(q.get_device().get_info<sycl::info::device::vendor_id>()!=0x8086)throw std::runtime_error("Intel GPU required");
        auto di=sycl::malloc_device<RowInput>(n,q);auto dout=sycl::malloc_device<RowOutput>(n,q);auto dt=sycl::malloc_device<Tables<Acc>>(1,q);
        if(!di||!dout||!dt)throw std::runtime_error("device allocation failed");
        q.memcpy(di,in.data(),n*sizeof(RowInput)).wait_and_throw();q.memcpy(dt,&t,sizeof(t)).wait_and_throw();
        auto tick=std::chrono::steady_clock::now();
        q.parallel_for(sycl::range<1>(n),[=](sycl::id<1> i){encode_row(di[i[0]],*dt,dout[i[0]]);}).wait_and_throw();
        auto done=std::chrono::steady_clock::now();
        q.memcpy(out.data(),dout,n*sizeof(RowOutput)).wait_and_throw();
        sycl::free(di,q);sycl::free(dt,q);sycl::free(dout,q);
#endif
        double kernel_ms=std::chrono::duration<double,std::milli>(done-tick).count();
        double total_ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
        std::cerr<<"GPU_ENCODE_COMPLETE rows="<<n<<" kernel_ms="<<kernel_ms<<" device_total_ms="<<total_ms<<"\n";
        std::cout.write(reinterpret_cast<const char*>(out.data()),out.size()*sizeof(RowOutput));
        if(!std::cout)throw std::runtime_error("worker output error");
        return 0;
    }catch(const std::exception& e){std::cerr<<"GPU_ENCODE_FAILED "<<e.what()<<"\n";return 1;}
}
