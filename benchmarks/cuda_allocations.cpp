// LD_PRELOAD diagnostic. Counts runtime allocations in the process, including
// temporary storage requested by Thrust. Public driver-only allocations are not intercepted.
#include <cuda_runtime_api.h>
#include <cstdio>
#include <cinttypes>
#include <dlfcn.h>
#include <mutex>
#include <unordered_map>
struct Allocations{
    std::mutex lock;std::unordered_map<void*,size_t> items;
    size_t live=0,peak=0,minimum_free=SIZE_MAX,first_free=0;
    unsigned calls=0,unknown_free=0,async_alloc=0,async_free=0;
};
static Allocations& state(){static auto* s=new Allocations;return *s;}
static void sample(Allocations& s){
    using F=cudaError_t(*)(size_t*,size_t*);static auto fn=(F)dlsym(RTLD_NEXT,"cudaMemGetInfo");
    size_t free=0,total=0;if(fn && fn(&free,&total)==cudaSuccess){if(!s.first_free)s.first_free=free;s.minimum_free=std::min(s.minimum_free,free);}
}
static void allocated(void* p,size_t bytes,bool async){
    if(!p)return;auto& s=state();std::lock_guard<std::mutex> guard(s.lock);
    ++s.calls;s.async_alloc+=async;s.items[p]=bytes;s.live+=bytes;s.peak=std::max(s.peak,s.live);sample(s);
}
static void released(void* p,bool async){
    if(!p)return;auto& s=state();std::lock_guard<std::mutex> guard(s.lock);
    auto x=s.items.find(p);if(x==s.items.end()){++s.unknown_free;return;}
    s.async_free+=async;s.live-=x->second;s.items.erase(x);
}
extern "C" cudaError_t cudaMalloc(void** p,size_t n){
    using F=cudaError_t(*)(void**,size_t);static auto fn=(F)dlsym(RTLD_NEXT,"cudaMalloc");
    auto e=fn(p,n);if(e==cudaSuccess)allocated(*p,n,false);return e;
}
extern "C" cudaError_t cudaFree(void* p){
    using F=cudaError_t(*)(void*);static auto fn=(F)dlsym(RTLD_NEXT,"cudaFree");
    auto e=fn(p);if(e==cudaSuccess)released(p,false);return e;
}
extern "C" cudaError_t cudaMallocAsync(void** p,size_t n,cudaStream_t stream){
    using F=cudaError_t(*)(void**,size_t,cudaStream_t);static auto fn=(F)dlsym(RTLD_NEXT,"cudaMallocAsync");
    auto e=fn(p,n,stream);if(e==cudaSuccess)allocated(*p,n,true);return e;
}
extern "C" cudaError_t cudaFreeAsync(void* p,cudaStream_t stream){
    using F=cudaError_t(*)(void*,cudaStream_t);static auto fn=(F)dlsym(RTLD_NEXT,"cudaFreeAsync");
    auto e=fn(p,stream);if(e==cudaSuccess)released(p,true);return e;
}
__attribute__((destructor)) static void report(){
    const auto& s=state();std::fprintf(stderr,"MEMORY_TRACE %zu %zu %u %u %u %u %zu %zu\n",s.peak,s.live,s.calls,s.unknown_free,s.async_alloc,s.async_free,s.first_free,s.minimum_free);
}
