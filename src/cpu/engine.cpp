// CPU implementation of the existing synchronous RP-tree graph merge.
#include "../internal.hpp"
#include "ggm/multi.hpp"
#include <parlay/primitives.h>
#include <array>
#include <functional>
#include <parlay/parallel.h>
#include <hwy/contrib/sort/vqsort.h>
#include <cblas.h>
#include <immintrin.h>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <limits>
#include <numeric>
#ifdef GGM_CPU_VALIDATE
#include <cerrno>
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/vfs.h>
#endif

namespace ggm {
namespace {
using U = unsigned;
using Q = uint64_t;
constexpr U nil = ~U(0);
template<class T> struct Buffer {
    T* p = nullptr;
    size_t n;
    explicit Buffer(size_t count): n(count) {
        if (count && posix_memalign(reinterpret_cast<void**>(&p), 64, count * sizeof(T)))
            throw std::bad_alloc();
    }
    void release() { free(p); p=nullptr; n=0; }
    ~Buffer() { free(p); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    T& operator[](size_t i) { return p[i]; }
    const T& operator[](size_t i) const { return p[i]; }
};
struct Entry { float d; U id; };
struct Pool {
    Buffer<Entry> e;
    Buffer<U> w;
    int pitch;
    Pool(U n, int k): e(size_t(n)*k), w(n), pitch(k) {}
};
struct alignas(64) Counts {
    int64_t edges=0;
    Q proposed=0, unique=0, full=0, cached=0, forward=0, reverse=0, overflow=0, gemm=0;
};
struct Seen {
    U keys[512], stamp[512]{}, epoch=0;
    void clear() { if (!++epoch) { std::fill(stamp, stamp+512, 0); epoch=1; } }
    bool insert(U id) {
        U j=(id*2654435761u)&511;
        while (stamp[j]==epoch) { if (keys[j]==id) return false; j=(j+1)&511; }
        keys[j]=id; stamp[j]=epoch; return true;
    }
};
// A slot is either unvisited, in the previous history, or already proposed this round.
struct HistoryVisits {
    U keys[512], stamp[512]{}, epoch=0;
    void clear() {
        epoch+=2;
        if (!epoch) { std::fill(stamp,stamp+512,0); epoch=2; }
    }
    U slot(U id) const {
        U j=(id*2654435761u)&511;
        while (stamp[j]>=epoch && keys[j]!=id) j=(j+1)&511;
        return j;
    }
    void seed(U id,bool proposed) {
        U j=slot(id); keys[j]=id; stamp[j]=epoch+U(proposed);
    }
    // 0: already proposed; 1: first proposal of old history; 2: first new proposal.
    U propose(U id) {
        U j=slot(id);
        if (stamp[j]==epoch+1) return 0;
        bool old=stamp[j]==epoch;
        keys[j]=id; stamp[j]=epoch+1;
        return old ? 1 : 2;
    }
};
U hash32(U x) { x^=x>>16; x*=0x7feb352du; x^=x>>15; x*=0x846ca68bu; return x^(x>>16); }
U float_key(float v) {
    U b; std::memcpy(&b,&v,4);
    return b^((b&0x80000000u)?0xffffffffu:0x80000000u);
}
float reduce8(__m256 v) {
    __m128 s=_mm_add_ps(_mm256_castps256_ps128(v),_mm256_extractf128_ps(v,1));
    s=_mm_add_ps(s,_mm_movehl_ps(s,s));
    return _mm_cvtss_f32(_mm_add_ss(s,_mm_shuffle_ps(s,s,_MM_SHUFFLE(1,1,1,1))));
}
// Preserve the original eight-lane propagation accumulation and reduction order.
float distance8(const float* a,const float* b,int dim) {
    __m256 acc=_mm256_setzero_ps(); int j=0;
    for (;j+8<=dim;j+=8) {
        auto z=_mm256_sub_ps(_mm256_loadu_ps(a+j),_mm256_loadu_ps(b+j));
        acc=_mm256_add_ps(acc,_mm256_mul_ps(z,z));
    }
    if (j<dim) {
        alignas(32) float aa[8]{},bb[8]{};
        std::memcpy(aa,a+j,(dim-j)*4); std::memcpy(bb,b+j,(dim-j)*4);
        auto z=_mm256_sub_ps(_mm256_load_ps(aa),_mm256_load_ps(bb));
        acc=_mm256_add_ps(acc,_mm256_mul_ps(z,z));
    }
    return reduce8(acc);
}
float distance32(const float* a,const float* b,int dim) {
#if defined(__AVX512F__) && defined(__AVX512DQ__)
    if (dim%32==0) {
        __m512 l=_mm512_setzero_ps(),h=l;
        for (int j=0;j<dim;j+=32) {
            auto x=_mm512_sub_ps(_mm512_loadu_ps(a+j),_mm512_loadu_ps(b+j));
            auto y=_mm512_sub_ps(_mm512_loadu_ps(a+j+16),_mm512_loadu_ps(b+j+16));
            l=_mm512_add_ps(l,_mm512_mul_ps(x,x)); h=_mm512_add_ps(h,_mm512_mul_ps(y,y));
        }
        auto s=_mm512_add_ps(l,h);
        return reduce8(_mm256_add_ps(_mm512_castps512_ps256(s),_mm512_extractf32x8_ps(s,1)));
    }
#endif
    float sum[32]{};
    for (int j=0;j<dim;j++) sum[j%32]+=(a[j]-b[j])*(a[j]-b[j]);
    for (int step=16;step;step/=2) for (int j=0;j<step;j++) sum[j]+=sum[j+step];
    return sum[0];
}
template<int D>
float project_fixed(const float* x,const float* y) {
#if defined(__AVX512F__) && defined(__AVX512DQ__)
    __m512 a=_mm512_setzero_ps(),b=a;
    for (int j=0;j<D;j+=32) {
        a=_mm512_add_ps(a,_mm512_mul_ps(_mm512_loadu_ps(x+j),_mm512_loadu_ps(y+j)));
        b=_mm512_add_ps(b,_mm512_mul_ps(_mm512_loadu_ps(x+j+16),_mm512_loadu_ps(y+j+16)));
    }
    auto v=_mm512_add_ps(a,b);
    return reduce8(_mm256_add_ps(_mm512_castps512_ps256(v),_mm512_extractf32x8_ps(v,1)));
#else
    float sum[32]{};
    for(int j=0;j<D;j++) sum[j%32]+=x[j]*y[j];
    for(int d=16;d;d/=2) for(int j=0;j<d;j++) sum[j]+=sum[j+d];
    return sum[0];
#endif
}
float projected(const float* x,const float* axis,int dim) {
    float sum[32]{};
    for (int j=0;j<dim;j+=32) {
        int end=std::min(32,dim-j);
#pragma omp simd
        for (int l=0;l<end;l++) sum[l]+=x[j+l]*axis[j+l];
    }
    for (int step=16;step;step/=2) for (int l=0;l<step;l++) sum[l]+=sum[l+step];
    return sum[0];
}
// Native rows interleave 260 bytes of adjacency, the vector and an 8-byte label.
// While we own a shard, use its label space to align a block of consecutive vectors.
// Native labels are dense after Index::load, and are reconstructed on output.
struct RecordLayout {
    static constexpr U block_rows=64;
    static constexpr size_t adj_bytes=65*sizeof(U);
    const Index &input;
    char *owned;
    size_t stride,vector_bytes,padding,step,block_gap;
    const char *vectors;
    RecordLayout(const Index& index,Index* owner): input(index),
        owned(owner?reinterpret_cast<char*>(IndexBuilder::mutable_row(*owner,0)):nullptr),
        stride(index.stride()),vector_bytes(index.dimension()*sizeof(float)) {
        auto align_gap=(0-reinterpret_cast<uintptr_t>(input.records()))&63;
        U tail=(input.size()-1)%block_rows+1;
        padding=align_gap<=sizeof(uint64_t)*tail?align_gap:0;
        vectors=input.records()+(owned?padding:adj_bytes);
        step=owned?vector_bytes:stride;
        block_gap=owned?block_rows*(adj_bytes+sizeof(uint64_t)):0;
    }
    const float* vec(U id) const {
        return reinterpret_cast<const float*>(vectors+size_t(id)*step+(id/block_rows)*block_gap);
    }
    U* owned_row(U id) const {
        U start=id & ~(block_rows-1),length=std::min(block_rows,input.size()-start);
        return reinterpret_cast<U*>(owned+size_t(start)*stride+padding+length*vector_bytes+
                                    (id-start)*adj_bytes);
    }
    const U* row(U id) const { return owned?owned_row(id):input.row(id); }
    void transpose(bool to_native,U label_offset=0) {
        if (!owned) return;
        U blocks=(input.size()+block_rows-1)/block_rows;
        parlay::parallel_for(0,blocks,[&](size_t block) {
            U start=block*block_rows,length=std::min(block_rows,input.size()-start);
            auto base=owned+size_t(start)*stride;
            thread_local std::vector<char> copy;
            copy.resize(length*stride);
            std::memcpy(copy.data(),base,copy.size());
            for (U j=0;j<length;j++) {
                size_t native=j*stride,vector=padding+j*vector_bytes;
                size_t adj=padding+length*vector_bytes+j*adj_bytes;
                if (to_native) {
                    std::memcpy(base+native,copy.data()+adj,adj_bytes);
                    std::memcpy(base+native+adj_bytes,copy.data()+vector,vector_bytes);
                    uint64_t label=label_offset+start+j;
                    std::memcpy(base+native+adj_bytes+vector_bytes,&label,sizeof(label));
                } else {
                    std::memcpy(base+adj,copy.data()+native,adj_bytes);
                    std::memcpy(base+vector,copy.data()+native+adj_bytes,vector_bytes);
                }
            }
        },16);
    }
};
struct Context {
    const Index& a; const Index& b;
    U ns,nb,n; int dim;
    RecordLayout first_records, second_records;
    std::vector<U> order,leaf_ends;
    std::vector<Counts> counts;
    Context(const Index& aa,const Index& bb,Index* owned_a,Index* owned_b):
        a(aa),b(bb),ns(a.size()),nb(b.size()),n(ns+nb),dim(a.dimension()),
        first_records(a,owned_a),second_records(b,owned_b),counts(parlay::num_workers()) {}
    // The multigraph uses one global address space for both propagation views.
    explicit Context(const Index& graph): Context(graph,graph,nullptr,nullptr) { n=ns; }
    const float* local_vec(const RecordLayout& records,U id) const { return records.vec(id); }
    const float* vec(U id) const {
        return id<ns?local_vec(first_records,id):local_vec(second_records,id-ns);
    }
    const U* row(U id) const { return id<ns?first_records.row(id):second_records.row(id-ns); }
    float dist(U u,U v) const { return distance32(vec(u),vec(v),dim); }
};
// Every query exclusively owns two disjoint unused tails. The degree and all
// live arcs remain accessible to the original graph traversal at all times.
struct TailHistory {
    Context& c;
    // low bits hold dB(7), dA(7), valid history width(6). The rest is the
    // spill offset in entries; with 32-bit node IDs even 40*N fits in 38 bits.
    Buffer<Q> metadata;
    std::unique_ptr<Entry[]> spill;
    size_t spill_count=0;
    bool embedded;
    U width(U q) const { return (metadata[q]>>14)&63; }
    void set_width(U q,U w) { metadata[q]=(metadata[q]&~(Q(63)<<14))|(Q(w)<<14); }
    explicit TailHistory(Context& ctx):c(ctx),metadata(c.ns),embedded(c.first_records.owned!=nullptr) {
        parlay::parallel_for(0,c.ns,[&](size_t q) {
            U da=embedded?(c.first_records.row(q)[0]&65535):64;
            U db=embedded?(c.second_records.row(q)[0]&65535):64;
            U capacity=std::min(40u,(64-da)/2+(64-db)/2);
            metadata[q]=(Q(40-capacity)<<20)|(da<<7)|db;
        },512);
        for (U q=0;q<c.ns;q++) {
            Q packed=metadata[q],need=packed>>20;
            metadata[q]=(Q(spill_count)<<20)|(packed&16383);
            spill_count+=need;
        }
        spill.reset(new Entry[spill_count]);

    }
    template<bool writing> void transfer(U q,Entry *entries,U count) const {
        static_assert(sizeof(Entry)==2*sizeof(U),"adjacency slot size");
        if (!count) return;
        Q meta=metadata[q]; U da=(meta>>7)&127,db=meta&127;
        auto part=[&](void* p,U n) {
            if constexpr (writing) std::memcpy(p,entries,n*sizeof(Entry));
            else std::memcpy(entries,p,n*sizeof(Entry));
            entries+=n; count-=n;
        };
        U ca=std::min(count,(64-da)/2);
        if (ca) part(c.first_records.owned_row(q)+1+da,ca);
        U cb=std::min(count,(64-db)/2);
        if (cb) part(c.second_records.owned_row(q)+1+db,cb);
        if (count) part(spill.get()+(meta>>20),count);
    }
    void release() { spill.reset(); metadata.release(); }
};
struct Candidate { float d; U id; };
// Four independent exact distances share each query load and overlap target loads.
template<int D>
void score_native(const Context& c,const float* q,Candidate* begin,Candidate* end) {
    // Resolve each target once. Prefetch the first line of each 128-byte sector to L2
    // before its first SIMD use; neither distance slots nor arithmetic order change.
    const float* addresses[200];
    for (int i=0;i<end-begin;i++) {
        auto p=c.local_vec(c.second_records,begin[i].id);
        addresses[i]=p;
        for (int j=0;j<D;j+=32) _mm_prefetch(reinterpret_cast<const char*>(p+j),_MM_HINT_T1);
    }
    const float** x=addresses;
    while (end-begin>=4) {
        __m256 acc[4]{};
        for (int j=0;j<D;j+=8) {
            __m256 a=_mm256_loadu_ps(q+j);
            for (int k=0;k<4;k++) {
                __m256 z=_mm256_sub_ps(a,_mm256_loadu_ps(x[k]+j));
                acc[k]=_mm256_add_ps(acc[k],_mm256_mul_ps(z,z));
            }
        }
        for (int k=0;k<4;k++) begin[k].d=reduce8(acc[k]);
        begin+=4; x+=4;
    }
    for (;begin!=end;++begin,++x) begin->d=distance8(q,*x,D);
}
void top(Candidate* c,int count,int k,Q* keys,Candidate* out) {
    // Slot is the tie breaker: execution scheduling must not reorder candidates.
    for (int j=0;j<count;j++) keys[j]=(Q(float_key(c[j].d))<<32)|U(j);
    if (count>k) hwy::VQPartialSort(keys,count,k,hwy::SortAscending());
    else hwy::VQSort(keys,count,hwy::SortAscending());
    for (int j=0;j<std::min(count,k);j++) out[j]=c[U(keys[j])];
}
// Once there are at least as many disjoint RP subtrees as workers, finish
// each subtree depth first. The global node/level numbers and rank tie keys
// still define exactly the same RP permutation as the breadth-first passes.
void project_subtree(Context& c,const MergeConfig& cfg,int tree,U level,U depth,U group,
                     U* current,Q* keys,float* axis) {
    U groups=1u<<level,seed=cfg.seed+tree*104729u+level*7919u;
    U lo=(Q(group)*c.n+groups-1)/groups,hi=(Q(group+1)*c.n+groups-1)/groups;
    U ia=lo+hash32(seed+group*17)%(hi-lo),ib=lo+hash32(seed+group*17+1)%(hi-lo);
    if (ia==ib) ib=lo+(ib-lo+1)%(hi-lo);
    {
        auto x=c.vec(current[ia]),y=c.vec(current[ib]);
        for (int k=0;k<c.dim;k++) axis[k]=x[k]-y[k];
        for (U pos=lo;pos<hi;pos++) {
            auto point=c.vec(current[pos]);
            float v=c.dim==96?project_fixed<96>(point,axis):c.dim==128?
                    project_fixed<128>(point,axis):projected(point,axis,c.dim);
            keys[pos]=(Q(float_key(v))<<32)|pos;
        }
    }
    hwy::VQSort(keys+lo,hi-lo,hwy::SortAscending());
    for (U pos=lo;pos<hi;pos++) keys[pos]=current[U(keys[pos])];
    for (U pos=lo;pos<hi;pos++) current[pos]=U(keys[pos]);
    if (level+1<depth) {
        project_subtree(c,cfg,tree,level+1,depth,2*group,current,keys,axis);
        project_subtree(c,cfg,tree,level+1,depth,2*group+1,current,keys,axis);
    }
}
void project_tree(Context& c,const MergeConfig& cfg,int tree,U depth,U* perm,Q* keys) {
    if (!depth) parlay::parallel_for(0,c.n,[&](size_t i) { perm[i]=i; },4096);
    for (U lev=0;lev<depth;lev++) {
        U gcount=1u<<lev,seed=cfg.seed+tree*104729u+lev*7919u;
        if (lev && gcount>=parlay::num_workers()) {
            parlay::parallel_for(0,gcount,[&](size_t g) {
                alignas(64) float axis[1024];
                project_subtree(c,cfg,tree,lev,depth,g,perm,keys,axis);
            },1);
            break;
        }
        Buffer<float> axes(size_t(gcount)*c.dim);
        parlay::parallel_for(0,gcount,[&](size_t g) {
            U lo=(Q(g)*c.n+gcount-1)/gcount,hi=(Q(g+1)*c.n+gcount-1)/gcount;
            U ia=lo+hash32(seed+g*17)%(hi-lo),ib=lo+hash32(seed+g*17+1)%(hi-lo);
            if (ia==ib) ib=lo+(ib-lo+1)%(hi-lo);
            auto va=c.vec(lev?perm[ia]:ia),vb=c.vec(lev?perm[ib]:ib);
            for (int j=0;j<c.dim;j++) axes[g*c.dim+j]=va[j]-vb[j];
        },1);
        constexpr size_t tile=1024;
        parlay::parallel_for(0,(size_t(c.n)+tile-1)/tile,[&](size_t task) {
            U lo=U(task*tile),end=std::min<size_t>(lo+tile,c.n);
            U g=Q(lo)*gcount/c.n;
            while (lo<end) {
                U hi=std::min<Q>(end,(Q(g+1)*c.n+gcount-1)/gcount);
                auto axis=axes.p+size_t(g)*c.dim;
                for (U pos=lo;pos<hi;pos++) {
                    auto x=c.vec(lev?perm[pos]:pos);
                    float projection=c.dim==96?project_fixed<96>(x,axis):
                        c.dim==128?project_fixed<128>(x,axis):projected(x,axis,c.dim);
                    keys[pos]=(Q(float_key(projection))<<32)|pos;
                }
                lo=hi; ++g;
            }
        },1);
        parlay::parallel_for(0,gcount,[&](size_t g) {
            U lo=(Q(g)*c.n+gcount-1)/gcount,hi=(Q(g+1)*c.n+gcount-1)/gcount;
            hwy::VQSort(keys+lo,hi-lo,hwy::SortAscending());
        },1);
        if (lev) parlay::parallel_for(0,c.n,[&](size_t pos) { keys[pos]=perm[U(keys[pos])]; },4096);
        parlay::parallel_for(0,c.n,[&](size_t pos) { perm[pos]=U(keys[pos]); },4096);
    }
}
void initialize(Context& c,const MergeConfig& cfg,TailHistory& hist,BuildStats& st) {
    U groups=1,depth=0;
    while ((Q(c.n)+groups-1)/groups>U(cfg.leaf_size)) { groups*=2; depth++; }
    Buffer<U> perm(c.n); Buffer<Q> keys(c.n);
    parlay::parallel_for(0,c.ns,[&](size_t q) { hist.set_width(q,0); },1024);
    alignas(64) const float zeros[1024]{};
    for (int tree=0;tree<cfg.trees;tree++) {
        project_tree(c,cfg,tree,depth,perm.p,keys.p);
        const bool last=tree+1==cfg.trees;
        if (last) c.leaf_ends.resize(groups);
        parlay::parallel_for(0,groups,[&](size_t g) {
            thread_local std::vector<float> aa,bb,score,na,nb;
            thread_local std::vector<U> ai,bi;
            ai.clear(); bi.clear();
            U lo=(Q(g)*c.n+groups-1)/groups,hi=(Q(g+1)*c.n+groups-1)/groups;
            for (U j=lo;j<hi;j++) (perm[j]<c.ns?ai:bi).push_back(perm[j]);
            if (last) {
                std::copy(ai.begin(),ai.end(),perm.p+lo);
                c.leaf_ends[g]=ai.size();
            }
            if (ai.empty()||bi.empty()) return;
            aa.resize(ai.size()*c.dim); bb.resize(bi.size()*c.dim);
            na.resize(ai.size()); nb.resize(bi.size()); score.resize(ai.size()*bi.size());
            for (size_t i=0;i<ai.size();i++) {
                std::memcpy(aa.data()+i*c.dim,c.vec(ai[i]),c.dim*4);
                na[i]=distance32(c.vec(ai[i]),zeros,c.dim);
            }
            for (size_t j=0;j<bi.size();j++) {
                std::memcpy(bb.data()+j*c.dim,c.vec(bi[j]),c.dim*4);
                nb[j]=distance32(c.vec(bi[j]),zeros,c.dim);
            }
            cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,ai.size(),bi.size(),c.dim,1,
                        aa.data(),c.dim,bb.data(),c.dim,0,score.data(),bi.size());
            c.counts[parlay::worker_id()].gemm+=ai.size()*bi.size();
            for (size_t i=0;i<ai.size();i++) {
                U q=ai[i]; Candidate cand[296],chosen[40]; Q rank[296]; int nc=0;
                int keep=cfg.rounds?8:40;
                Entry entries[40]; U previous=hist.width(q);
                hist.transfer<false>(q,entries,previous);
                for (U j=0;j<previous;j++) cand[nc++]={entries[j].d,entries[j].id};
                for (size_t j=0;j<bi.size();j++)
                    cand[nc++]={std::max(0.f,(na[i]+nb[j])-2*score[i*bi.size()+j]),bi[j]-c.ns};
                for (int j=0;j<nc;j++) rank[j]=(Q(float_key(cand[j].d))<<32)|U(j);
                // An old ID can duplicate at most one ID from this RP leaf.
                U limit=std::min<U>(nc,keep+previous);
                if (limit<U(nc)) hwy::VQPartialSort(rank,nc,limit,hwy::SortAscending());
                else hwy::VQSort(rank,nc,hwy::SortAscending());
                Seen seen; if (previous) seen.clear(); U used=0;
                for (U j=0;j<limit&&used<U(keep);j++) {
                    auto v=cand[U(rank[j])];
                    if (!previous || seen.insert(v.id)) entries[used++]={v.d,v.id};
                }
                hist.transfer<true>(q,entries,used);
                hist.set_width(q,used);
            }
        },1);
        if (last) {
            U total=0;
            for (U& end:c.leaf_ends) { total+=end; end=total; }
            c.order.resize(c.ns);
            parlay::parallel_for(0,groups,[&](size_t g) {
                U first=g?c.leaf_ends[g-1]:0,end=c.leaf_ends[g];
                U lo=(Q(g)*c.n+groups-1)/groups;
                std::copy_n(perm.p+lo,end-first,c.order.begin()+first);
            },128);
            auto begin=std::upper_bound(c.leaf_ends.begin(),c.leaf_ends.end(),0u);
            c.leaf_ends.erase(c.leaf_ends.begin(),begin);
            c.leaf_ends.erase(std::unique(c.leaf_ends.begin(),c.leaf_ends.end()),c.leaf_ends.end());
        }
    }
    for (auto& z:c.counts) { st.gemm_pairs+=z.gemm; z.gemm=0; }
}
#ifdef GGM_CPU_VALIDATE
#include "../../tests/cpu_trace.hpp"
#endif
void forward_one(Context& c,U q,const Entry* history,U width,float factor,U* out);
void propagate(Context& c,const MergeConfig& cfg,TailHistory& hist,BuildStats& st) {
    float factor=cfg.pruning.forward==ForwardPruning::relaxed?cfg.pruning.relaxed_squared_factor:1;
    Buffer<U> snapshot(size_t(c.ns)*8),flags(c.ns);
    Buffer<uint8_t> widths(c.ns);
    for (int round=0;round<cfg.rounds;round++) {
        // Every receiver always uses the same A neighbors. After exact scoring a
        // candidate's rank in the cumulative, stable history can only get worse.
        // Publish an ID only on its first entry into the active prefix.
        parlay::parallel_for(0,c.ns,[&](size_t q) {
            U width=std::min(8u,hist.width(q));
            if (!round) flags[q]=0;
            U novel=round?(flags[q]>>8):((1u<<width)-1);
            U n=0;
            if (novel) {
                Entry active[8];hist.transfer<false>(q,active,width);
                while (novel) {
                    U j=__builtin_ctz(novel);
                    snapshot[q*8+n++]=active[j].id;
                    novel&=novel-1;
                }
            }
            widths[q]=static_cast<uint8_t>(n);
        },256);
        bool final_owned=c.first_records.owned && round+1==cfg.rounds;
#ifdef GGM_CPU_VALIDATE
        Pool full(c.ns,40);
#endif
        // A complete RP leaf stays on one worker; q order within it is unchanged.
        parlay::parallel_for(0,c.leaf_ends.size(),[&](size_t leaf) {
            U lo=leaf?c.leaf_ends[leaf-1]:0,hi=c.leaf_ends[leaf];
            thread_local HistoryVisits seen;
            for (U qi=lo;qi<hi;qi++) {
                U q=c.order[qi],own[8],mask=flags[q]&255u,expanded[2]; int en=0,nc=0;
                Candidate cand[200],chosen[40]; Q rank[200];
                U all=hist.width(q),ow=std::min(8u,all),hw=round?all:0;
                Entry history[40]; hist.transfer<false>(q,history,round?all:ow);
                for (U j=0;j<ow;j++) own[j]=history[j].id;
                for (U j=0;j<ow&&en<cfg.target_expansions;j++) if (!(mask&(1u<<j))) {
                    expanded[en++]=own[j]; mask|=1u<<j;
                }
                auto& count=c.counts[parlay::worker_id()]; seen.clear();
                U cached=round?ow:0, proposed=ow;
                for (U j=0;j<hw;j++) seen.seed(history[j].id,j<ow);
                // Round zero owns GEMM scores, which must be recomputed in propagation order.
                if (!round) for (U j=0;j<ow;j++) {
                    seen.seed(own[j],true); cand[nc++]={0,own[j]};
                }
                auto add=[&](U b) {
                    U status=seen.propose(b);
                    if (status==2) cand[nc++]={0,b};
                    else if (status==1) cached++;
                };
                for (int t=0;t<en;t++) {
                    auto row=c.second_records.row(expanded[t]);
                    U degree=row[0]&65535; proposed+=degree;
                    for (U j=1;j<=degree;j++) add(row[j]);
                }
                auto row=c.first_records.row(q); U degree=row[0]&65535;
                for (U k=0;k<std::min<U>(degree,cfg.source_neighbors);k++) {
                    U a=row[degree-k];
                    U aw=widths[a]; proposed+=aw;
                    for (U j=0;j<aw;j++) add(snapshot[size_t(a)*8+j]);
                }
                const float* query=c.local_vec(c.first_records,q);
                if (c.dim==96) score_native<96>(c,query,cand,cand+nc);
                else if (c.dim==128) score_native<128>(c,query,cand,cand+nc);
                else for (int j=0;j<nc;j++) {
                    auto& e=cand[j];
                    e.d=distance8(query,c.local_vec(c.second_records,e.id),c.dim);
                }
                count.full+=nc; count.proposed+=proposed; count.unique+=nc+cached; count.cached+=cached;
                // Equal old scores precede every new one, including at the 40th boundary.
                if (hw==40) {
                    int kept=0;
                    for (int j=0;j<nc;j++) if (cand[j].d<history[39].d) cand[kept++]=cand[j];
                    nc=kept;
                }
                int width=std::min(nc,40);
                if (width) top(cand,nc,width,rank,chosen);
                Entry merged[40]; U i=0,j=0,k=0;
                while ((i<hw||j<U(width))&&k<40) {
                    bool take=i<hw&&(j==U(width)||history[i].d<=chosen[j].d);
                    merged[k++]=take?history[i++]:Entry{chosen[j].d,chosen[j++].id};
                }
                if (final_owned) {
                    // Preserve the diagnostic snapshot outside the A tail now reused
                    // for outgoing arcs. Successive queries read only frozen frontiers.
#ifdef GGM_CPU_VALIDATE
                    full.w[q]=k; std::copy_n(merged,k,full.e.p+size_t(q)*40);
#endif
                    forward_one(c,q,merged,k,factor,c.first_records.owned_row(q));
#ifndef GGM_CPU_VALIDATE
                    continue;
#endif
                } else {
                    hist.set_width(q,k); hist.transfer<true>(q,merged,k);
                }
                U fm=0,novel=0,prev=0;
                for (U slot=0;slot<std::min<U>(k,8);slot++) {
                    U old=ow;
                    if (!round) {
                        // GEMM and exact distances may reorder previous seeds.
                        for (U j=0;j<ow;j++) if (own[j]==merged[slot].id) {old=j;break;}
                    } else if (prev<ow && merged[slot].id==own[prev]) {
                        // In a stable merge surviving old active items form a prefix.
                        old=prev++;
                    }
                    if (old==ow) novel|=1u<<slot;
                    else fm|=((mask>>old)&1u)<<slot;
                }
                flags[q]=fm|(novel<<8);
            }
        },1);
#ifdef GGM_CPU_VALIDATE
        Pool active(c.ns,8); Buffer<U> trace_flags(c.ns);
        parlay::parallel_for(0,c.ns,[&](size_t q) {
            trace_flags[q]=flags[q]&255u;
            if (!final_owned) {
                full.w[q]=hist.width(q); hist.transfer<false>(q,full.e.p+q*40,full.w[q]);
            }
            active.w[q]=std::min(full.w[q],8u);
            std::copy_n(full.e.p+q*40,active.w[q],active.e.p+q*8);
        },256);
        check_round(full,active,trace_flags,c.ns,cfg.rounds,round);
#endif

    }
    for (auto z:c.counts) {
        st.propagation_proposals+=z.proposed; st.propagation_unique+=z.unique;
        st.propagation_distances+=z.full; st.propagation_cache_hits+=z.cached;
    }
}
void push(Entry* a,int& n,Entry v) {
    int hole=n++;
    while (hole>0) { int p=(hole-1)/2; if (!(a[p].d<v.d)) break; a[hole]=a[p]; hole=p; }
    a[hole]=v;
}
Entry pop(Entry* a,int& n) {
    Entry root=a[0],v=a[--n]; if (!n) return root;
    int hole=0,child=2;
    while (child<n) { if (a[child].d<a[child-1].d) --child; a[hole]=a[child]; hole=child; child=2*(hole+1); }
    if (child==n) { a[hole]=a[child-1]; hole=child-1; }
    while (hole>0) { int p=(hole-1)/2; if (!(a[p].d<v.d)) break; a[hole]=a[p]; hole=p; }
    a[hole]=v; return root;
}
bool geometry_less(const Entry& a,const Entry& b) { return a.d<b.d||(a.d==b.d&&a.id>b.id); }
// Only accepted vectors can reject a candidate. Keep their resolved addresses in
// selection order and hold the current candidate address fixed across comparisons.
template<int Dim>
int prune_ordered(const Context& c,const Entry* cand,size_t n,Entry* chosen,int cap,float factor,Q& work) {
    const float* accepted[64];
    int selected=0;
    Q comparisons=0;
    for (size_t j=0;j<n&&selected<cap;j++) {
        const float* x=c.vec(cand[j].id);
        int k=0;
        for (;k<selected;k++) {
            if (distance32(x,accepted[k],Dim?Dim:c.dim)*factor<cand[j].d) break;
        }
        comparisons+=k+(k<selected);
        if (k==selected) {
            accepted[selected]=x;
            chosen[selected++]=cand[j];
        }
    }
    work+=comparisons;
    return selected;
}
int prune_sorted(const Context& c,const Entry* cand,size_t n,Entry* chosen,int cap,float factor,Q& work) {
    if (c.dim==96) return prune_ordered<96>(c,cand,n,chosen,cap,factor,work);
    if (c.dim==128) return prune_ordered<128>(c,cand,n,chosen,cap,factor,work);
    return prune_ordered<0>(c,cand,n,chosen,cap,factor,work);
}
void emit(const Entry* chosen,int n,U* out) {
    // A strict nearest-first selection has exactly one farthest-first heap order.
    bool increasing=true;
    for (int j=1;j<n;j++) increasing &= chosen[j-1].d<chosen[j].d;
    if (increasing) {
        out[0]=n;
        for (int j=0;j<n;j++) out[j+1]=chosen[n-1-j].id;
        return;
    }
    Entry heap[64]; int hn=0;
    for (int j=0;j<n;j++) push(heap,hn,chosen[j]);
    out[0]=n;
    for (int j=0;j<n;j++) out[j+1]=pop(heap,hn).id;
}
void forward_one(Context& c,U q,const Entry* history,U width,float factor,U* out) {
    Entry cand[104],chosen[32]; int n=0,selected=0;
    auto& count=c.counts[parlay::worker_id()];
    for (U j=0;j<width;j++) { auto e=history[j]; cand[n++]={e.d,c.ns+e.id}; }
    auto row=c.first_records.row(q);
    for (U j=0;j<(row[0]&65535);j++) { U v=row[j+1]; cand[n++]={c.dist(q,v),v}; count.forward++; }
    if (n<32) { selected=n; std::copy(cand,cand+n,chosen); }
    else {
        std::sort(cand,cand+n,geometry_less);
        selected=prune_sorted(c,cand,n,chosen,32,factor,count.forward);
    }
    emit(chosen,selected,out);
}
void select(Context& c,const MergeConfig& cfg,TailHistory& hist,bool swapped,MergeResult& result,OutputShards* shards) {
    auto& st=result.stats;
    constexpr size_t forward_stride=33; // degree plus at most 32 forward neighbors
    Buffer<U> fwd(shards?0:size_t(c.ns)*forward_stride);
    // After propagation, only q reads its original A row. Reuse it for forward
    // nominations until the reverse CSR is complete and final pruning begins.
    auto forward_row=[&](U q) {
        return shards?c.first_records.owned_row(q):fwd.p+size_t(q)*forward_stride;
    };
    if (!(shards && cfg.rounds)) {
        float factor=cfg.pruning.forward==ForwardPruning::relaxed?cfg.pruning.relaxed_squared_factor:1;
        parlay::parallel_for(0,c.ns,[&](size_t qi) {
            U q=c.order[qi],width=hist.width(q);
            Entry previous[40]; hist.transfer<false>(q,previous,width);
            forward_one(c,q,previous,width,factor,forward_row(q));
        },64);
    }
    double release_start=now();
    hist.release();
    st.cleanup_seconds+=now()-release_start;
    Buffer<U> counts(c.n);
    parlay::parallel_for(0,c.n,[&](size_t u){counts[u]=0;},4096);
    parlay::parallel_for(0,c.ns,[&](size_t q){
        U* dst=forward_row(q);
        for (U j=0;j<dst[0];j++) {
            U ticket=__atomic_fetch_add(counts.p+dst[j+1],1u,__ATOMIC_RELAXED);
            if (shards) dst[64-j]=ticket;
        }
    },256);
    Buffer<U> starts(c.n);
    constexpr U rows_per_task=1024;
    const size_t tasks=(size_t(c.n)+rows_per_task-1)/rows_per_task;
    Buffer<U> spill_base(tasks+1),recipients(tasks);
    parlay::parallel_for(0,tasks,[&](size_t task) {
        U spill=0,touched=0;
        for (size_t u=task*rows_per_task;u<std::min<size_t>(c.n,(task+1)*rows_per_task);++u) {
            U incoming=counts[u];
            auto base=u<c.ns?forward_row(u):c.second_records.row(u-c.ns);
            U occupied=(base[0]&65535)*(u<c.ns?2:1);
            if (shards&&incoming<=64-occupied) starts[u]=nil;
            else { starts[u]=spill; spill+=incoming; }
            touched+=u>=c.ns&&incoming;
        }
        spill_base[task]=spill;recipients[task]=touched;
    },1);
    U spill=0,touched=0;
    for (size_t task=0;task<tasks;++task) {
        U count=spill_base[task];spill_base[task]=spill;spill+=count;touched+=recipients[task];
    }
    parlay::parallel_for(0,tasks,[&](size_t task) {
        for (size_t u=task*rows_per_task;u<std::min<size_t>(c.n,(task+1)*rows_per_task);++u)
            if (starts[u]!=nil) starts[u]+=spill_base[task];
    },1);
    Buffer<U> incoming(spill),cursor(shards?0:c.n);
    if (!shards) parlay::parallel_for(0,c.n,[&](size_t u){cursor[u]=0;},4096);
    parlay::parallel_for(0,c.ns,[&](size_t q) {
        const U* row=forward_row(q);
        for (U j=0;j<row[0];++j) {
            U v=row[j+1],p=shards?row[64-j]:__atomic_fetch_add(cursor.p+v,1u,__ATOMIC_RELAXED);
            if (starts[v]!=nil) incoming[starts[v]+p]=q;
            else {
                U* dst=v<c.ns?c.first_records.owned_row(v):c.second_records.owned_row(v-c.ns);
                dst[1+(dst[0]&65535)+p]=q;
            }
        }
    },256);
    cursor.release();
    bool sparse=cfg.pruning.receiver==Receiver::sparse||
        (cfg.pruning.receiver==Receiver::automatic&&Q(touched)*2<c.nb);
    std::vector<U> labels;
    if (sparse) {
        labels.reserve(touched);
        for (U u=c.ns;u<c.n;u++) if (counts[u]) labels.push_back(u);
    }
    U active=sparse?c.ns+touched:c.n;
    double init=now();
    const Index &first=swapped?c.b:c.a, &second=swapped?c.a:c.b;
    if (shards) result.index=IndexBuilder::flat_metadata(first,second);
    else result.index=IndexBuilder::initialize(first,second,st.output_edges);
    // A sparse receiver still needs canonical global IDs in every untouched native row.
    if (shards && sparse) {
        parlay::parallel_for(0,c.nb,[&](size_t id) {
            if (counts[c.ns+id]) return;
            auto *dst=c.second_records.owned_row(id);
            for (U j=1;j<=dst[0];++j) dst[j]+=swapped?0:c.ns;
            std::fill(dst+1+dst[0],dst+65,0u);
            c.counts[parlay::worker_id()].edges+=dst[0];
        },256);
    }
    st.initialize_seconds=now()-init;
    // Keep only one batch of final rows between pruning and native ID relabeling.
    constexpr U batch_size=65536;
    Buffer<U> rows(shards?0:size_t(std::min(batch_size,active))*65);
    size_t batch=shards?active:std::min(batch_size,active);
    auto owned_row=[&](U u) {
        return u<c.ns?c.first_records.owned_row(u):c.second_records.owned_row(u-c.ns);
    };
    auto vertex=[&](size_t at)->U {
        if (at<c.ns) return c.order[at];
        return sparse?labels[at-c.ns]:U(at);
    };
    st.sparse=sparse; st.recipient_rows=touched; st.materialized_rows=active;
    for (size_t start=0; start<active; start+=batch) {
        size_t length=std::min(batch,size_t(active)-start);
        parlay::parallel_for(0,length,[&](size_t slot) {
            U u=vertex(start+slot);
            auto base=u<c.ns?forward_row(u):c.second_records.row(u-c.ns);
            U degree=base[0]&65535;
            U* out=shards?owned_row(u):rows.p+slot*65;
            const size_t incoming_count=counts[u];
            const U* nominations=nullptr;
            if (incoming_count) nominations=starts[u]==nil?base+1+degree:incoming.p+starts[u];
            if (degree+incoming_count<=64) {
                U length=degree;
                if (u>=c.ns) {
                    // Every incoming ID is in A, every base neighbor in B.
                    for (U k=0;k<degree;k++) out[k+1]=c.ns+base[k+1];
                    if (incoming_count && nominations!=out+1+degree) std::copy_n(nominations,incoming_count,out+1+degree);
                    length+=incoming_count;
                } else {
                    if (out!=base) std::copy_n(base+1,degree,out+1);
                    for (size_t j=0;j<incoming_count;j++) {
                        U v=nominations[j]; bool duplicate=false;
                        for (U k=1;k<=degree;k++) duplicate|=base[k]==v;
                        if (!duplicate) out[++length]=v;
                    }
                }
                // The native row keeps base order and then increasing source IDs.
                std::sort(out+1+degree,out+1+length);
                out[0]=length;
                return;
            }
            thread_local std::vector<Entry> cand;
            cand.clear(); cand.reserve(std::max<size_t>(128,degree+incoming_count));
            for (U j=0;j<degree;j++) cand.push_back({0,base[j+1]+(u<c.ns?0:c.ns)});
            for (size_t j=0;j<incoming_count;j++) {
                U v=nominations[j]; bool seen=false;
                if (u<c.ns) for (U k=0;k<degree;k++) seen|=cand[k].id==v;
                if (!seen) cand.push_back({0,v});
            }
            if (cand.size()<=64) {
                std::sort(cand.begin()+degree,cand.end(),[](Entry x,Entry y){return x.id<y.id;});
                out[0]=cand.size();
                for (size_t j=0;j<cand.size();j++) out[j+1]=cand[j].id;
                return;
            }
            auto& count=c.counts[parlay::worker_id()]; count.overflow++;
            for (auto& e:cand) { e.d=c.dist(u,e.id); count.reverse++; }
            std::sort(cand.begin(),cand.end(),geometry_less);
            Entry chosen[64];
            int selected=prune_sorted(c,cand.data(),cand.size(),chosen,64,1.f,count.reverse);
            emit(chosen,selected,out);
        },64);
        double copy_start=now();
        parlay::parallel_for(0,length,[&](size_t slot) {
            U u=vertex(start+slot);
            U *dst;
            if (shards) dst=owned_row(u);
            else dst=IndexBuilder::mutable_row(result.index,IndexBuilder::external(u,c.ns,c.n,swapped));
            const U *src=shards?dst:rows.p+slot*65;
            c.counts[parlay::worker_id()].edges+=int64_t(src[0])-(shards?0:dst[0]);
            IndexBuilder::write_row(dst,src,c.ns,c.n,swapped);
        },256);
        st.materialize_seconds+=now()-copy_start;
    }
    for (auto z:c.counts) {
        st.output_edges+=z.edges;
        st.forward_distances+=z.forward; st.reverse_distances+=z.reverse; st.overflow_rows+=z.overflow;
    }
}
} // namespace
void warm_up_gpu() {} // API-compatible no-op for the CPU backend.
void cpu_merge(const Index& first,const Index& second,bool swapped,const MergeConfig& cfg,MergeResult& result,OutputShards* shards) {
    setenv("PARLAY_NUM_THREADS",std::to_string(cfg.threads).c_str(),1);
    openblas_set_num_threads(1);
    auto& st=result.stats;
    double stage3=0,cleanup=0;
    {
        Index *active_owner=shards?(swapped?&shards->second:&shards->first):nullptr;
        Index *target_owner=shards?(swapped?&shards->first:&shards->second):nullptr;
        Context c(swapped?second:first,swapped?first:second,active_owner,target_owner);
        double start=now();
        if (shards) {
            IndexBuilder::release_upper(*active_owner);
            IndexBuilder::release_upper(*target_owner);
        }
        c.first_records.transpose(false); c.second_records.transpose(false);
        TailHistory hist(c);
        initialize(c,cfg,hist,st);
        st.stage1_seconds=now()-start;
        start=now();
        if (cfg.rounds) propagate(c,cfg,hist,st);
        st.stage2_seconds=now()-start;
        stage3=now(); select(c,cfg,hist,swapped,result,shards);
        c.first_records.transpose(true,swapped?first.size():0);
        c.second_records.transpose(true,swapped?0:first.size());
        cleanup=now();
    }
    st.cleanup_seconds+=now()-cleanup;
    st.stage3_seconds=now()-stage3-st.initialize_seconds;
}

namespace {
using ForwardRow = std::array<U, MergeConfig::forward_capacity + 1>;

void multi_seeds(Context &c, const std::vector<U> &owner, const MergeConfig &cfg,
                 TailHistory &hist) {
    U leaves = 1, depth = 0;
    while ((Q(c.n) + leaves - 1) / leaves > U(cfg.leaf_size)) {
        leaves *= 2;
        ++depth;
    }
    c.order.resize(c.n);
    {
        Buffer<Q> keys(c.n);
        project_tree(c, cfg, 0, depth, c.order.data(), keys.p);
    }
    c.leaf_ends.resize(leaves);
    parlay::parallel_for(
        0, leaves,
        [&](size_t leaf) {
            const U lo = (Q(leaf) * c.n + leaves - 1) / leaves;
            const U hi = (Q(leaf + 1) * c.n + leaves - 1) / leaves, count = hi - lo;
            c.leaf_ends[leaf] = hi;
            thread_local std::vector<float> vectors, gram, norm;
            vectors.resize(size_t(count) * c.dim);
            gram.resize(count * count);
            norm.resize(count);
            alignas(64) const float zeros[1024]{};
            for (U j = 0; j < count; ++j) {
                const float *v = c.vec(c.order[lo + j]);
                std::copy_n(v, c.dim, vectors.data() + j * c.dim);
                norm[j] = distance32(v, zeros, c.dim);
            }
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, count, count, c.dim, 1,
                        vectors.data(), c.dim, vectors.data(), c.dim, 0, gram.data(), count);
            for (U i = 0; i < count; ++i) {
                const U u = c.order[lo + i];
                Candidate candidates[256], chosen[8];
                Q rank[256];
                int n = 0;
                for (U j = 0; j < count; ++j) {
                    const U v = c.order[lo + j];
                    if (owner[u] != owner[v])
                        candidates[n++] = {
                            std::max(0.f, (norm[i] + norm[j]) - 2 * gram[i * count + j]), v};
                }
                const int k = std::min(8, n);
                if (k)
                    top(candidates, n, k, rank, chosen);
                Entry entries[8];
                for (int j = 0; j < k; ++j)
                    entries[j] = {chosen[j].d, chosen[j].id};
                hist.transfer<true>(u, entries, k);
                hist.set_width(u, k);
            }
        },
        1);
}

void multi_forward(const Context &c, U u, const Entry *history, U width, float factor, bool overlap,
                   ForwardRow &out) {
    Entry candidates[MergeConfig::history + MergeConfig::final_capacity];
    std::copy_n(history, width, candidates);
    int n = width;
    const U *old = c.row(u);
    for (U j = 1; j <= old[0]; ++j) {
        U v = old[j];
        if (overlap && std::any_of(history, history + width, [v](Entry e) { return e.id == v; }))
            continue;
        candidates[n++] = {c.dist(u, v), v};
    }
    if (n < int(MergeConfig::forward_capacity)) {
        emit(candidates, n, out.data());
        return;
    }
    std::sort(candidates, candidates + n, geometry_less);
    Entry chosen[MergeConfig::forward_capacity];
    Q comparisons = 0;
    int k =
        prune_sorted(c, candidates, n, chosen, MergeConfig::forward_capacity, factor, comparisons);
    emit(chosen, k, out.data());
}

void publish_multi(Index &graph, const Context &c, const std::vector<ForwardRow> &forward) {
    // Each forward row is complete before any worker replaces the previous graph.
    std::vector<size_t> offsets(c.n + 1);
    for (U u = 0; u < c.n; ++u)
        offsets[u + 1] = offsets[u] + forward[u][0];
    std::vector<Q> reverse(offsets.back());
    parlay::parallel_for(
        0, c.n,
        [&](size_t u) {
            const auto &row = forward[u];
            U *dst = IndexBuilder::mutable_row(graph, u);
            std::copy_n(row.data(), row[0] + 1, dst);
            std::fill(dst + row[0] + 1, dst + 65, 0u);
            for (U j = 0; j < row[0]; ++j)
                reverse[offsets[u] + j] = (Q(row[j + 1]) << 32) | u;
        },
        256);
    parlay::sort_inplace(reverse);
    parlay::parallel_for(
        0, reverse.size(),
        [&](size_t i) {
            const U u = reverse[i] >> 32;
            if (i && U(reverse[i - 1] >> 32) == u)
                return;
            U *dst = IndexBuilder::mutable_row(graph, u);
            const U degree = dst[0];
            thread_local std::vector<Entry> candidates;
            candidates.clear();
            for (U j = 1; j <= degree; ++j)
                candidates.push_back({0, dst[j]});
            do {
                const U v = U(reverse[i++]);
                if (std::find(dst + 1, dst + 1 + degree, v) == dst + 1 + degree)
                    candidates.push_back({0, v});
            } while (i < reverse.size() && U(reverse[i] >> 32) == u);
            if (candidates.size() <= MergeConfig::final_capacity) {
                for (size_t j = degree; j < candidates.size(); ++j)
                    dst[j + 1] = candidates[j].id;
                dst[0] = candidates.size();
                return;
            }
            for (auto &e : candidates)
                e.d = c.dist(u, e.id);
            std::sort(candidates.begin(), candidates.end(), geometry_less);
            Entry chosen[MergeConfig::final_capacity];
            Q comparisons = 0;
            const int k = prune_sorted(c, candidates.data(), candidates.size(), chosen,
                                       MergeConfig::final_capacity, 1.f, comparisons);
            emit(chosen, k, dst);
            std::fill(dst + k + 1, dst + 65, 0u);
        },
        512);
}
struct alignas(64) BatchScratch {
    using Item = std::pair<float, U>;
    std::vector<U> seen;
    std::vector<Item> pending, found;
    U epoch = 0;
};

void multi_batch_forward(const Context &c, U u, BatchScratch &scratch, ForwardRow &out) {
    auto &[seen, pending, found, epoch] = scratch;
    if (seen.empty())
        seen.resize(c.n);
    // Per-pass storage visits at most INT32_MAX roots before it is released.
    ++epoch;
    pending.clear();
    found.clear();
    pending.emplace_back(0.f, u);
    seen[u] = epoch;
    const auto nearer = std::greater<BatchScratch::Item>{};
    std::array<U, MultiMergeStats::batch_width> active;
    for (U used = 0; used < MultiMergeStats::expansion_budget && !pending.empty();) {
        const U count = std::min({MultiMergeStats::batch_width,
                                  MultiMergeStats::expansion_budget - used, U(pending.size())});
        // Choose the entire batch before its discoveries become eligible for expansion.
        for (U j = 0; j < count; ++j) {
            std::pop_heap(pending.begin(), pending.end(), nearer);
            active[j] = pending.back().second;
            pending.pop_back();
        }
        for (U i = 0; i < count; ++i) {
            const U *row = c.row(active[i]);
            for (U j = 1; j <= row[0]; ++j) {
                const U v = row[j];
                if (seen[v] == epoch)
                    continue;
                seen[v] = epoch;
                found.emplace_back(c.dist(u, v), v);
                pending.push_back(found.back());
                std::push_heap(pending.begin(), pending.end(), nearer);
            }
        }
        used += count;
    }
    const U k = std::min<size_t>(MergeConfig::history, found.size());
    std::partial_sort(found.begin(), found.begin() + k, found.end());
    Entry entries[MergeConfig::history];
    for (U j = 0; j < k; ++j)
        entries[j] = {found[j].first, found[j].second};
    multi_forward(c, u, entries, k, 1.15f, true, out);
}
} // namespace

void cpu_multi_global(Index &graph, const std::vector<U> &owner) {
    // The source and target views use the same global IDs. All seed candidates
    // are foreign to the source shard throughout propagation on the original rows.
    Context c(graph);
    std::vector<ForwardRow> forward(c.n);
    {
        MergeConfig cfg;
        TailHistory history(c);
        multi_seeds(c, owner, cfg, history);
        BuildStats stats;
        propagate(c, cfg, history, stats);
        parlay::parallel_for(
            0, c.n,
            [&](size_t u) {
                Entry entries[MergeConfig::history];
                const auto width = history.width(u);
                history.transfer<false>(u, entries, width);
                multi_forward(c, u, entries, width, 1.f, false, forward[u]);
            },
            32);
    }
    publish_multi(graph, c, forward);
}

void cpu_multi_refine(Index &graph) {
    Context c(graph);
    std::vector<ForwardRow> forward(c.n);
    {
        std::vector<BatchScratch> workers(parlay::num_workers());
        parlay::parallel_for(
            0, c.n,
            [&](size_t u) { multi_batch_forward(c, u, workers[parlay::worker_id()], forward[u]); },
            24);
    }
    publish_multi(graph, c, forward);
}
} // namespace ggm
