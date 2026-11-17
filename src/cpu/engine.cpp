// CPU implementation of the existing synchronous RP-tree graph merge.
#include "../internal.hpp"
#include <parlay/parallel.h>
#include <hwy/contrib/sort/vqsort.h>
#include <cblas.h>
#include <immintrin.h>
#include <algorithm>
#include <cmath>
#include <cstdlib>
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
struct Context {
    const Index& a; const Index& b;
    U ns,nb,n; int dim;
    Buffer<float> x;
    std::vector<U> order,leaf_ends;
    std::vector<Counts> counts;
    Context(const Index& aa,const Index& bb): a(aa),b(bb),ns(a.size()),nb(b.size()),n(ns+nb),
        dim(a.dimension()),x(size_t(n)*dim),counts(parlay::num_workers()) {
        parlay::parallel_for(0,n,[&](size_t i) {
            std::memcpy(x.p+i*dim,i<ns?a.vector(i):b.vector(i-ns),dim*4);
        },1024);
    }
    const float* vec(U id) const { return x.p+size_t(id)*dim; }
    const U* row(U id) const { return id<ns?a.row(id):b.row(id-ns); }
    float dist(U u,U v) const { return distance32(vec(u),vec(v),dim); }
};
struct Candidate { float d; U id; };
void top(Candidate* c,int count,int k,Q* keys,Candidate* out) {
    // Slot is the tie breaker: execution scheduling must not reorder candidates.
    for (int j=0;j<count;j++) keys[j]=(Q(float_key(c[j].d))<<32)|U(j);
    if (count>k) hwy::VQPartialSort(keys,count,k,hwy::SortAscending());
    else hwy::VQSort(keys,count,hwy::SortAscending());
    for (int j=0;j<std::min(count,k);j++) out[j]=c[U(keys[j])];
}
void initialize(Context& c,const MergeConfig& cfg,Pool& active,Pool& hist,BuildStats& st) {
    U groups=1,depth=0;
    while ((Q(c.n)+groups-1)/groups>U(cfg.leaf_size)) { groups*=2; depth++; }
    Buffer<U> perm(c.n),next(c.n); Buffer<Q> keys(c.n);
    parlay::parallel_for(0,c.ns,[&](size_t q) { active.w[q]=hist.w[q]=0; },1024);
    alignas(64) const float zeros[1024]{};
    for (int tree=0;tree<cfg.trees;tree++) {
        parlay::parallel_for(0,c.n,[&](size_t i) { perm[i]=i; },4096);
        for (U lev=0;lev<depth;lev++) {
            U gcount=1u<<lev,seed=cfg.seed+tree*104729u+lev*7919u;
            Buffer<float> axes(size_t(gcount)*c.dim);
            parlay::parallel_for(0,gcount,[&](size_t g) {
                U lo=(Q(g)*c.n+gcount-1)/gcount,hi=(Q(g+1)*c.n+gcount-1)/gcount;
                U ia=lo+hash32(seed+g*17)%(hi-lo),ib=lo+hash32(seed+g*17+1)%(hi-lo);
                if (ia==ib) ib=lo+(ib-lo+1)%(hi-lo);
                auto va=c.vec(perm[ia]),vb=c.vec(perm[ib]);
                for (int j=0;j<c.dim;j++) axes[g*c.dim+j]=va[j]-vb[j];
            },1);
            parlay::parallel_for(0,c.n,[&](size_t pos) {
                U g=Q(pos)*gcount/c.n;
                keys[pos]=(Q(float_key(projected(c.vec(perm[pos]),axes.p+size_t(g)*c.dim,c.dim)))<<32)|U(pos);
            },2048);
            parlay::parallel_for(0,gcount,[&](size_t g) {
                U lo=(Q(g)*c.n+gcount-1)/gcount,hi=(Q(g+1)*c.n+gcount-1)/gcount;
                hwy::VQSort(keys.p+lo,hi-lo,hwy::SortAscending());
            },1);
            parlay::parallel_for(0,c.n,[&](size_t pos) { next[pos]=perm[U(keys[pos])]; },4096);
            std::swap(perm.p,next.p);
        }
        if (tree==cfg.trees-1) {
            c.order.reserve(c.ns); c.leaf_ends.reserve(groups);
            for (U g=0;g<groups;g++) {
                U lo=(Q(g)*c.n+groups-1)/groups,hi=(Q(g+1)*c.n+groups-1)/groups;
                for (U j=lo;j<hi;j++) if (perm[j]<c.ns) c.order.push_back(perm[j]);
                if (!c.leaf_ends.empty() && c.leaf_ends.back()==c.order.size()) continue;
                if (!c.order.empty()) c.leaf_ends.push_back(c.order.size());
            }
        }
        parlay::parallel_for(0,groups,[&](size_t g) {
            thread_local std::vector<float> aa,bb,score,na,nb;
            thread_local std::vector<U> ai,bi;
            ai.clear(); bi.clear();
            U lo=(Q(g)*c.n+groups-1)/groups,hi=(Q(g+1)*c.n+groups-1)/groups;
            for (U j=lo;j<hi;j++) (perm[j]<c.ns?ai:bi).push_back(perm[j]);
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
                int keep=cfg.rounds?8:40; Pool& dest=cfg.rounds?active:hist;
                for (U j=0;j<dest.w[q];j++) { auto e=dest.e[size_t(q)*dest.pitch+j]; cand[nc++]={e.d,e.id}; }
                for (size_t j=0;j<bi.size();j++)
                    cand[nc++]={std::max(0.f,(na[i]+nb[j])-2*score[i*bi.size()+j]),bi[j]-c.ns};
                for (int j=0;j<nc;j++) rank[j]=(Q(float_key(cand[j].d))<<32)|U(j);
                hwy::VQSort(rank,nc,hwy::SortAscending()); Seen seen; seen.clear(); U used=0;
                for (int j=0;j<nc&&used<U(keep);j++) {
                    auto v=cand[U(rank[j])];
                    if (seen.insert(v.id)) dest.e[size_t(q)*dest.pitch+used++]={v.d,v.id};
                }
                dest.w[q]=used;
            }
        },1);
    }
    for (auto& z:c.counts) { st.gemm_pairs+=z.gemm; z.gemm=0; }
}
#ifdef GGM_CPU_VALIDATE
#include "../../tests/cpu_trace.hpp"
#endif
void propagate(Context& c,const MergeConfig& cfg,Pool& seed,Pool& hist,BuildStats& st) {
    Pool other(c.ns,8); Pool* old=&seed; Pool* next=&other;
    Buffer<U> flags(c.ns),nf(c.ns);
    parlay::parallel_for(0,c.ns,[&](size_t q) { flags[q]=0; },1024);
    for (int round=0;round<cfg.rounds;round++) {
        // A complete RP leaf stays on one worker; q order within it is unchanged.
        parlay::parallel_for(0,c.leaf_ends.size(),[&](size_t leaf) {
            U lo=leaf?c.leaf_ends[leaf-1]:0,hi=c.leaf_ends[leaf];
            thread_local Seen seen;
            for (U qi=lo;qi<hi;qi++) {
                U q=c.order[qi],own[8],mask=flags[q],expanded[2]; int en=0,nc=0,nd=0;
                Candidate cand[200],chosen[40]; U distance_slots[200]; Q rank[200];
                for (U j=0;j<8;j++) own[j]=j<old->w[q]?old->e[size_t(q)*8+j].id:nil;
                for (U j=0;j<old->w[q]&&en<cfg.target_expansions;j++) if (!(mask&(1u<<j))) {
                    expanded[en++]=own[j]; mask|=1u<<j;
                }
                auto& count=c.counts[parlay::worker_id()]; seen.clear();
                auto add=[&](U b,float d,bool cached) {
                    count.proposed++;
                    if (!seen.insert(b)) return;
                    cand[nc]={d,b};
                    if (cached) count.cached++; else distance_slots[nd++]=nc;
                    nc++; count.unique++;
                };
                // Generate and deduplicate first, retaining original candidate slots.
                for (U j=0;j<old->w[q];j++) add(own[j],old->e[size_t(q)*8+j].d,round>0);
                for (int t=0;t<en;t++) {
                    auto row=c.b.row(expanded[t]);
                    for (U j=1;j<=(row[0]&65535);j++) add(row[j],0,false);
                }
                auto row=c.a.row(q); U degree=row[0]&65535;
                for (U k=0;k<std::min<U>(degree,cfg.source_neighbors);k++) {
                    U a=row[degree-k];
                    for (U j=0;j<old->w[a];j++) add(old->e[size_t(a)*8+j].id,0,false);
                }
                for (int j=0;j<nd;j++) {
                    auto& e=cand[distance_slots[j]];
                    e.d=distance8(c.vec(q),c.vec(c.ns+e.id),c.dim);
                }
                count.full+=nd;
                int width=std::min(nc,40); top(cand,nc,width,rank,chosen);
                next->w[q]=std::min(width,8); U fm=0;
                for (U j=0;j<next->w[q];j++) {
                    next->e[size_t(q)*8+j]={chosen[j].d,chosen[j].id};
                    for (U k=0;k<8;k++) if (own[k]==chosen[j].id && (mask&(1u<<k))) fm|=1u<<j;
                }
                nf[q]=fm;
                Entry merged[40]; U i=0,j=0,k=0,hw=round?hist.w[q]:0; seen.clear();
                while ((i<hw||j<U(width))&&k<40) {
                    bool take=i<hw&&(j==U(width)||hist.e[size_t(q)*40+i].d<=chosen[j].d);
                    Entry v=take?hist.e[size_t(q)*40+i++]:Entry{chosen[j].d,chosen[j++].id};
                    if (seen.insert(v.id)) merged[k++]=v;
                }
                hist.w[q]=k; std::copy(merged,merged+k,hist.e.p+size_t(q)*40);
            }
        },1);
#ifdef GGM_CPU_VALIDATE
        check_round(hist,*next,nf,c.ns,cfg.rounds,round);
#endif
        std::swap(old,next); std::swap(flags.p,nf.p);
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
void emit(const Entry* chosen,int n,U* out) {
    Entry heap[64]; int hn=0;
    for (int j=0;j<n;j++) push(heap,hn,chosen[j]);
    out[0]=n;
    for (int j=0;j<n;j++) out[j+1]=pop(heap,hn).id;
}
SelectedRows select(Context& c,const MergeConfig& cfg,Pool& hist,BuildStats& st) {
    Buffer<U> fwd(size_t(c.ns)*65);
    float factor=cfg.pruning.forward==ForwardPruning::relaxed?cfg.pruning.relaxed_squared_factor:1;
    parlay::parallel_for(0,c.ns,[&](size_t qi) {
        U q=c.order[qi]; Entry cand[104],chosen[32]; int n=0,selected=0;
        auto& count=c.counts[parlay::worker_id()];
        for (U j=0;j<hist.w[q];j++) { auto e=hist.e[size_t(q)*40+j]; cand[n++]={e.d,c.ns+e.id}; }
        auto row=c.a.row(q);
        for (U j=0;j<(row[0]&65535);j++) { U v=row[j+1]; cand[n++]={c.dist(q,v),v}; count.forward++; }
        if (n<32) { selected=n; std::copy(cand,cand+n,chosen); }
        else {
            std::sort(cand,cand+n,geometry_less);
            for (int j=0;j<n&&selected<32;j++) {
                bool good=true;
                for (int k=0;k<selected;k++) {
                    count.forward++;
                    if (c.dist(cand[j].id,chosen[k].id)*factor<cand[j].d) { good=false; break; }
                }
                if (good) chosen[selected++]=cand[j];
            }
        }
        emit(chosen,selected,fwd.p+size_t(q)*65);
    },64);
    Buffer<U> counts(c.n),cursor(c.n); Buffer<size_t> offset(size_t(c.n)+1);
    parlay::parallel_for(0,c.n,[&](size_t u) { counts[u]=0; },4096);
    parlay::parallel_for(0,c.ns,[&](size_t q) {
        auto row=fwd.p+q*65;
        for (U j=0;j<row[0];j++) __atomic_fetch_add(counts.p+row[j+1],1u,__ATOMIC_RELAXED);
    },256);
    offset[0]=0; U touched=0;
    for (U u=0;u<c.n;u++) { offset[u+1]=offset[u]+counts[u]; if (u>=c.ns&&counts[u]) touched++; }
    Buffer<U> incoming(offset[c.n]);
    parlay::parallel_for(0,c.n,[&](size_t u) { cursor[u]=0; },4096);
    parlay::parallel_for(0,c.ns,[&](size_t q) {
        auto row=fwd.p+q*65;
        for (U j=0;j<row[0];j++) {
            U v=row[j+1],p=__atomic_fetch_add(cursor.p+v,1u,__ATOMIC_RELAXED);
            incoming[offset[v]+p]=q;
        }
    },256);
    parlay::parallel_for(0,c.n,[&](size_t u) {
        if (counts[u]>1) std::sort(incoming.p+offset[u],incoming.p+offset[u+1]);
    },256);
    bool sparse=cfg.pruning.receiver==Receiver::sparse||
        (cfg.pruning.receiver==Receiver::automatic&&Q(touched)*2<c.nb);
    SelectedRows result;
    if (sparse) {
        result.labels.reserve(touched);
        for (U u=c.ns;u<c.n;u++) if (counts[u]) result.labels.push_back(u);
    }
    U active=sparse?c.ns+touched:c.n;
    result.uninitialized_size=size_t(active)*65;
    // Every row writes its degree and valid prefix; the suffix is never read.
    result.uninitialized_records.reset(new U[result.uninitialized_size]);
    U* selected_data=result.record_data();
    st.sparse=sparse; st.recipient_rows=touched; st.materialized_rows=active;
    parlay::parallel_for(0,active,[&](size_t at) {
        U u,slot;
        if (at<c.ns) { u=c.order[at]; slot=u; }
        else { u=sparse?result.labels[at-c.ns]:U(at); slot=at; }
        auto base=u<c.ns?fwd.p+size_t(u)*65:c.b.row(u-c.ns);
        U degree=base[0]&65535;
        thread_local std::vector<Entry> cand;
        cand.clear(); cand.reserve(std::max<size_t>(128,degree+counts[u]));
        for (U j=0;j<degree;j++) cand.push_back({0,base[j+1]+(u<c.ns?0:c.ns)});
        for (size_t j=offset[u];j<offset[u+1];j++) {
            U v=incoming[j]; bool seen=false;
            if (u<c.ns) for (U k=0;k<degree;k++) seen|=cand[k].id==v;
            if (!seen) cand.push_back({0,v});
        }
        U* out=selected_data+size_t(slot)*65;
        if (cand.size()<=64) {
            out[0]=cand.size();
            for (size_t j=0;j<cand.size();j++) out[j+1]=cand[j].id;
            return;
        }
        auto& count=c.counts[parlay::worker_id()]; count.overflow++;
        for (auto& e:cand) { e.d=c.dist(u,e.id); count.reverse++; }
        std::sort(cand.begin(),cand.end(),geometry_less);
        Entry chosen[64]; int selected=0;
        for (auto& e:cand) {
            bool good=true;
            for (int k=0;k<selected;k++) {
                count.reverse++;
                if (c.dist(e.id,chosen[k].id)<e.d) { good=false; break; }
            }
            if (good) { chosen[selected++]=e; if (selected==64) break; }
        }
        emit(chosen,selected,out);
    },64);
    for (auto z:c.counts) {
        st.forward_distances+=z.forward; st.reverse_distances+=z.reverse; st.overflow_rows+=z.overflow;
    }
    return result;
}
} // namespace
void warm_up_gpu() {} // API-compatible no-op for the CPU backend.
SelectedRows gpu_select(const Index& a,const Index& b,const MergeConfig& cfg,BuildStats& st) {
    setenv("PARLAY_NUM_THREADS",std::to_string(cfg.threads).c_str(),1);
    openblas_set_num_threads(1);
    double tick=0,cleanup=0,free_clock=0; SelectedRows result;
    {
        Context c(a,b); Pool active(c.ns,8),hist(c.ns,40);
        tick=now(); initialize(c,cfg,active,hist,st); st.stage1_seconds=now()-tick;
        tick=now();
        if (cfg.rounds) propagate(c,cfg,active,hist,st);
        st.stage2_seconds=now()-tick;
        cleanup=now(); result=select(c,cfg,hist,st); free_clock=now();
    }
    st.cleanup_seconds=now()-free_clock; st.stage3_seconds=now()-cleanup;
    return result;
}
} // namespace ggm
