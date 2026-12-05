// gfx936 routed-expert kernel. One cooperative dispatch per rank.
#include "tiles.hpp"
#include <hip/hip_cooperative_groups.h>
namespace cg = cooperative_groups;
using U64 = uint64_t;
struct Args {
    U64 *peers, *signals;
    int *counts, *offsets, *routes, *experts, *error;
    char *x, *act, *w1, *w2, *r1, *r2;
    float *scale, *act_scale, *s1, *s2, *rs1, *rs2;
    bhalf_t *gate, *out;
    const int *group;
    U64 xo, so, io, wo, co;
    int rank, tokens, capacity, max_rows, epoch;
    unsigned long long *ticks;
    int *inverse;
    const char *sw1,*sw2; const float *swscale1,*swscale2;
    bhalf_t *sg,*sd; char *sq;float *ss;int *recv_stats;char* shared_pack; bhalf_t* audit_shared_raw;
};
constexpr int K=6, H=5120, I=2304, E=49;
#ifndef MEGA_N_LOOPS
#define MEGA_N_LOOPS 4
#endif
#define TILE_ARGS bhalf_t,char,4,64,128,64,64,32,64,1,1,2,MEGA_N_LOOPS,true,true,false
constexpr int GatePanels=2*I/(128*MEGA_N_LOOPS),DownPanels=H/(128*MEGA_N_LOOPS);
constexpr int SharedBytes=16*128*MEGA_N_LOOPS*sizeof(bhalf_t);
#include "shared_expert.hpp"
__device__ void rendezvous(Args &a, int phase) {
    const int t=threadIdx.x;
    if(blockIdx.x==0 && t<8) {
        auto *remote=reinterpret_cast<int*>(a.signals[t]);
        if(phase==0) remote[16+a.rank]=a.tokens;
        __hip_atomic_store(remote+phase*8+a.rank,a.epoch,__ATOMIC_RELEASE,__HIP_MEMORY_SCOPE_SYSTEM);
        auto *local=reinterpret_cast<int*>(a.signals[a.rank])+phase*8+t;
        auto start=clock64();
        while(__hip_atomic_load(local,__ATOMIC_ACQUIRE,__HIP_MEMORY_SCOPE_SYSTEM)<a.epoch) {
            if(clock64()-start>(a.epoch==1?60000000000ull:6000000000ull)) {atomicExch(a.error,phase+1);break;}
        }
    }
    if(phase==0 && (blockIdx.x>0 || gridDim.x==1)){
        using V8=vec<char,8>;
        const int participating=max(1,int(gridDim.x)-1);
        const int first=(gridDim.x==1?0:int(blockIdx.x)-1)*int(blockDim.x)+threadIdx.x;
        const auto* input=reinterpret_cast<const V8*>(a.peers[a.rank]+a.xo);
        auto* output=reinterpret_cast<V8*>(a.shared_pack);
        for(int i=first;i<((a.tokens+15)/16)*16*(H/8);i+=participating*int(blockDim.x)){
            const int r=i/(H/8),k=i%(H/8);
            V8 value={};if(r<a.tokens)value=input[i];
            const int dest=((r/16*(H/32)+k/4)*4+k%4)*16+r%16;
            output[dest]=value;
        }
    }
    cg::this_grid().sync();
    asm volatile("buffer_wbinvl1_vol" ::: "memory");
}
__device__ void gate_tile(Args &a,int m,int n,int rows) {
    W4A8_I8_PERCHANNEL_MARLIN_HIP_NT_CONTIGUOUS_compact<TILE_ARGS>(
        m,n,a.x,a.w1,a.gate,a.scale,a.s1,a.experts,rows,2*I,H,1,2*I,1,1,a.r1,a.rs1,E);
}
__device__ void down_tile(Args &a,int m,int n,int rows) {
    scnet_p3_down_scheduled<TILE_ARGS>(m,n,a.act,a.w2,nullptr,a.act_scale,a.s2,a.experts,
        rows,H,I,1,H,1,1,a.r2,a.rs2,nullptr,E,a.peers,a.routes,a.capacity,a.co);
}
__device__ void gather_row(Args &a,int row) {
    int task=a.routes[row]; if(task<0)return;
    int token=task/K%a.capacity;
    U64 peer=a.peers[task/(a.capacity*K)];
    auto *src=reinterpret_cast<const int4*>(peer+a.xo)+token*(H/16);
    auto *dst=reinterpret_cast<int4*>(a.x)+row*(H/16);
    for(int c=threadIdx.x;c<H/16;c+=blockDim.x)dst[c]=src[c];
    if(threadIdx.x==0)a.scale[row]=reinterpret_cast<const float*>(peer+a.so)[token];
}
// A wave owns one source token. Fetch each 16-byte activation vector once,
// then replicate it locally to all routes on this GPU that use that token.
__device__ void gather_source_token(Args &a,int task) {
    int lane=threadIdx.x%64,src=(task+a.rank)&7,token=task/8;
    if(a.tokens%4096!=0 && a.capacity%64==0){
        src=(task/64+a.rank)&7;
        token=task/(8*64)*64+task%64;
    }
    int row=(lane<K)?a.inverse[(src*a.capacity+token)*K+lane]:-1;
    unsigned mask=(unsigned)__ballot(row>=0);
    if(!mask)return;
    U64 peer=a.peers[src];const auto *input=reinterpret_cast<const int4*>(peer+a.xo)+token*(H/16);
    if(row>=0)a.scale[row]=reinterpret_cast<const float*>(peer+a.so)[token];
    for(int c=lane;c<H/16;c+=64){
        int4 value=input[c];unsigned bits=mask;
        while(bits){int s=__builtin_ctz(bits);bits&=bits-1;int dest=__shfl(row,s,64);
            reinterpret_cast<int4*>(a.x)[dest*(H/16)+c]=value;}
    }
}

__device__ __forceinline__ void gather_expert_wave(Args &a,int row){
    const int lane=threadIdx.x%64;
    const int route=a.routes[row];
    if(route<0)return;
    const int origin=route/(a.capacity*K),token=route/K%a.capacity;
    U64 peer=a.peers[origin];
    const int4* src=reinterpret_cast<const int4*>(peer+a.xo)+token*(H/16);
    int4* dst=reinterpret_cast<int4*>(a.x)+row*(H/16);
    if(lane==0)a.scale[row]=reinterpret_cast<const float*>(peer+a.so)[token];
    for(int c=lane;c<H/16;c+=64)dst[c]=src[c];
}
__device__ void combine(Args &a,int v) {
    int token=v/(H/8),col=v%(H/8);
    U64 local=a.peers[a.rank];
    const auto *ids=reinterpret_cast<const int64_t*>(local+a.io)+token*K;
    const auto *weights=reinterpret_cast<const float*>(local+a.wo)+token*K;
    const auto *buf=reinterpret_cast<const uint4*>(local+a.co);
    U64 mask=reinterpret_cast<const U64*>(a.offsets+50)[token];
    float total[8]={};
    union Pack{uint4 vec;uint16_t bits[8];};
    for(int g=0;g<8;g++){
        unsigned slots=(mask>>(g*8))&63;
        if(!slots)continue;
        float partial[8]={};
        while(slots){int s=__builtin_ctz(slots);slots&=slots-1;
            Pack p;p.vec=buf[(s*a.capacity+token)*(H/8)+col];
            for(int i=0;i<8;i++)partial[i]=fmaf(from_bf16(p.bits[i]),weights[s],partial[i]);}
        for(int i=0;i<8;i++) total[i]+=round_bf16(partial[i]);
    }
    const uint4 s=reinterpret_cast<const uint4*>(a.sd)[v];
    const bool right=bool(v&1);
    const uint32_t send0=right?s.x:s.y, send1=right?s.z:s.w;
    const uint32_t recv0=__shfl_xor(send0,1,64),recv1=__shfl_xor(send1,1,64);
    const uint32_t words[4]={right?recv0:s.x,right?recv1:s.z,right?s.y:recv0,right?s.w:recv1};
    Pack p;for(int i=0;i<8;i++)p.bits[i]=__float_as_uint(round_bf16(round_bf16(1.5f*round_bf16(total[i]))+from_bf16(uint16_t(words[i%4]>>(16*(i/4))))))>>16;
    reinterpret_cast<uint4*>(a.out)[v]=p.vec;
}
// A cooperative launch guarantees that every worker of a resident tile
// team can run. Monotonic arrivals allow a faster CTA to enter the next
// barrier while the slower CTA is still leaving the previous barrier.
__device__ __forceinline__ void team_sync(int *counter,int target) {
    __threadfence_block(); __syncthreads();
    if(threadIdx.x==0){
        __threadfence();
        __hip_atomic_fetch_add(counter,1,__ATOMIC_ACQ_REL,__HIP_MEMORY_SCOPE_AGENT);
        while(__hip_atomic_load(counter,__ATOMIC_ACQUIRE,__HIP_MEMORY_SCOPE_AGENT)<target) {}
    }
    __syncthreads();
}

// Transpose each complete local M-group. The short final group uses
// row-major order. Each input task maps bijectively to a single output tile.
template<int Panels,int Group>
__device__ __forceinline__ void panel_coordinates(int task,int count,int &m,int &n){
    const int group=task/(Group*Panels);
    const int local=task-group*(Group*Panels);
    if((group+1)*(Group*Panels)<=count){
        m=group*Group+local%Group;n=local/Group;
    }else{
        m=task/Panels;n=task%Panels;
    }
}
template<int Pipeline>
#if defined(MEGA_FOUR_RESIDENT)
__global__ __launch_bounds__(256,4) __attribute__((amdgpu_num_vgpr(128)))
#else
__global__ __launch_bounds__(256,1)
#endif
void routed_moe(Args a) {
    auto grid=cg::this_grid();
    int idx=blockIdx.x*blockDim.x+threadIdx.x,stride=gridDim.x*blockDim.x;
    auto mark=[&](int n){if(a.ticks && !idx)a.ticks[n]=clock64();};
    mark(0);
    if(idx<E)a.counts[idx]=0;
    if constexpr(Pipeline==2)if(idx<gridDim.x/4)a.counts[E+idx]=0;
    if(idx==0){*a.error=0;a.counts[E+1]=0;}
    grid.sync();
    for(int token=idx;token<a.tokens;token+=stride){
        auto ids=reinterpret_cast<const int64_t*>(a.peers[a.rank]+a.io)+token*K;
    U64 mask=0;
    for(int s=0;s<K;s++) if(ids[s]>=0 && ids[s]<E*8)
        mask |= U64(1)<<(a.group[ids[s]]*8+s);
        reinterpret_cast<U64*>(a.offsets+50)[token]=mask;
    }
    rendezvous(a,0);
    mark(1);
    if(*a.error)return;
    auto *lens=reinterpret_cast<const int*>(a.signals[a.rank])+16;
    const int cap=a.capacity;
    for(int pass=0;pass<2;pass++){
        for(int t=idx;t<8*cap*K;t+=stride){
            if constexpr(Pipeline>=3)if(pass)a.inverse[t]=-1;
            int src=t/(cap*K),slot=t%(cap*K);
            if(slot/K>=lens[src])continue;
            int e=reinterpret_cast<const int64_t*>(a.peers[src]+a.io)[slot]-a.rank*E;
            if(unsigned(e)>=E)continue;
            int p=atomicAdd(a.counts+e,1);
            if(pass){int row=a.offsets[e]+p;a.routes[row]=t;a.experts[row]=e;
                if constexpr(Pipeline>=3)a.inverse[t]=row;}
        }
        grid.sync();
        if(!pass){
            if(idx==0){int rows=0;for(int e=0;e<E;e++){a.offsets[e]=rows;rows=(rows+a.counts[e]+63)&~63;a.counts[e]=0;}
                a.offsets[E]=rows;if(rows>a.max_rows)*a.error=3;}
            grid.sync();
            if(*a.error)return;
            for(int row=idx;row<a.offsets[E];row+=stride){a.experts[row]=-1;a.routes[row]=-1;}
            grid.sync();
        }
    }
    int rows=a.offsets[E],tiles=rows/64;
    mark(2);
    if constexpr(Pipeline==2){
        constexpr int team=4;
        const int owner=blockIdx.x/team,worker=blockIdx.x%team;
        int target=0;
        for(int m=owner;m<tiles;m+=gridDim.x/team){
            for(int row=m*64+worker;row<(m+1)*64;row+=team)gather_row(a,row);
            team_sync(a.counts+E+owner,target+=team);
            for(int n=worker;n<GatePanels;n+=team){gate_tile(a,m,n,rows);__syncthreads();}
            team_sync(a.counts+E+owner,target+=team);
            wave_swiglu<true>((BF16x4*)a.gate,(I8x4*)a.act,a.act_scale,nullptr,m*64+worker*4,(m+1)*64,team*4,10.f);
            team_sync(a.counts+E+owner,target+=team);
            for(int n=worker;n<DownPanels;n+=team){down_tile(a,m,n,rows);__syncthreads();}
        }
    }else if constexpr(Pipeline==1){
        for(int m=blockIdx.x;m<tiles;m+=gridDim.x){
            for(int row=m*64;row<(m+1)*64;row++)gather_row(a,row);
            __syncthreads();
            for(int n=0;n<GatePanels;n++){gate_tile(a,m,n,rows);__syncthreads();}
            wave_swiglu<true>((BF16x4*)a.gate,(I8x4*)a.act,a.act_scale,nullptr,m*64,(m+1)*64,4,10.0f);
            __syncthreads();
            for(int n=0;n<DownPanels;n++){down_tile(a,m,n,rows);__syncthreads();}
        }
    }else{
        const int first_width=(tiles?(tiles-1)%80+1:0);
        if constexpr(Pipeline>=3){
            for(int row=idx/64;row<first_width*64;row+=stride/64)gather_expert_wave(a,row);
        }else{
            for(int row=blockIdx.x;row<rows;row+=gridDim.x)gather_row(a,row);
        }
        grid.sync();
        mark(3);


        // Issue next-slab Gate with previous-slab Down after activation is ready.
        // The first iteration has no Down work. The last drains the last Down.
        __shared__ int work_ticket;
        int passes=tiles ? 1+(tiles-first_width+79)/80 : 0;
        for(int pass=0;pass<=passes;pass++){
            const int width=pass?80:first_width;
            const int prev_width=pass<=1?first_width:80;
            const int next=pass?first_width+(pass-1)*80:0;
            const int prev=pass>1?first_width+(pass-2)*80:0;
            int ng=pass<passes ? min(tiles-next,width)*GatePanels : 0;
            int nd=pass ? min(tiles-prev,prev_width)*DownPanels : 0;
            const int gather_first=(next+width)*64;
            const int gather_end=min(rows,gather_first+80*64);
            const int transfer_ctas=gather_end>gather_first ? (int(gridDim.x)+7)/8 : 0;
            const bool transferring=transfer_ctas && blockIdx.x%8==0;
            const int workers=max(1,int(gridDim.x)-transfer_ctas);
            const int prefix=transfer_ctas==int(gridDim.x)?0:max(0,(ng+nd)/workers-1)*workers;
            int task=prefix;
            if(transferring){
                const int wave=(blockIdx.x/8)*4+threadIdx.x/64;
                for(int r=gather_first+wave;r<gather_end;r+=transfer_ctas*4)
                    gather_expert_wave(a,r);
                __syncthreads();
            }else{
                task=int(blockIdx.x)-(transfer_ctas?int(blockIdx.x/8)+1:0);
            }
            for(;;task+=workers){
                if(task>=prefix){
                    if(threadIdx.x==0)work_ticket=atomicAdd(a.counts+E+1,1);
                    __syncthreads();
                    task=prefix+work_ticket;
                    if(task>=ng+nd)break;
                }
                if(task<ng)gate_tile(a,next+task/GatePanels,task%GatePanels,rows);
                else {int m,n;panel_coordinates<DownPanels,16>(task-ng,nd,m,n);down_tile(a,prev+m,n,rows);}
                __syncthreads();
            }
            grid.sync();
            if(ng){
                if(idx==0)a.counts[E+1]=0;
                wave_swiglu<true>((BF16x4*)a.gate,(I8x4*)a.act,a.act_scale,nullptr,
                    next*64+blockIdx.x*4,min(next+width,tiles)*64,gridDim.x*4,10.0f);
                grid.sync();
            }
        }
    }
    if(idx<E) atomicAdd(a.recv_stats+idx,a.counts[idx]);
    __threadfence_system();grid.sync();
    mark(6);
    if(blockIdx.x==0 && threadIdx.x<8){
        int* peer=(int*)a.signals[threadIdx.x];
        __hip_atomic_store(peer+8+a.rank,a.epoch,__ATOMIC_RELEASE,__HIP_MEMORY_SCOPE_SYSTEM);
    }

    mark(7);
    if(*a.error)return;
    shared_projection<H,2*I,4,8>(a.shared_pack,
        (const float*)(a.peers[a.rank]+a.so),a.sw1,a.swscale1,a.sg,a.tokens,a.audit_shared_raw);
    grid.sync();shared_activation(a);grid.sync();
    
    shared_projection<I,H,4,8>(a.sq,a.ss,a.sw2,a.swscale2,a.sd,a.tokens);
    grid.sync();
    if(blockIdx.x==0 && threadIdx.x<8){
        int* peer=(int*)a.signals[a.rank]+8+threadIdx.x;
        auto start=clock64();
        while(__hip_atomic_load(peer,__ATOMIC_ACQUIRE,__HIP_MEMORY_SCOPE_SYSTEM)<a.epoch){
            if(clock64()-start>(a.epoch==1?60000000000ull:6000000000ull)){atomicExch(a.error,2);break;}
        }
    }
    grid.sync();
    asm volatile("buffer_wbinvl1_vol" ::: "memory");
    if(*a.error)return;
    for(int v=idx;v<a.tokens*(H/8);v+=stride)combine(a,v);
    if(a.ticks){grid.sync();mark(8);}
}
struct Limits{int blocks,regs,local;};
static auto selected_kernel(int path) {
    using KPtr=decltype(&routed_moe<0>);
    static const KPtr paths[]={routed_moe<3>,routed_moe<3>,routed_moe<3>,routed_moe<3>,routed_moe<3>,routed_moe<3>};
    return paths[path];
}
extern "C" int prepare_moe(int pipeline,Limits *out) {
    if(pipeline<0 || pipeline>5)return hipErrorInvalidValue;
    auto kernel=selected_kernel(pipeline);
    int active,dev; hipDeviceProp_t props{};
    auto err=hipGetDevice(&dev); if(err)return err;
    if((err=hipGetDeviceProperties(&props,dev)))return err;
    if(!props.cooperativeLaunch)return hipErrorNotSupported;
    if((err=hipOccupancyMaxActiveBlocksPerMultiprocessor(&active,kernel,256,SharedBytes)))return err;
    hipFuncAttributes attrs{};
    if((err=hipFuncGetAttributes(&attrs,(const void*)kernel)))return err;
    *out={active*props.multiProcessorCount,attrs.numRegs,(int)attrs.localSizeBytes};
    return hipSuccess;
}
extern "C" int launch_moe(Args *host,int pipeline,int desired,hipStream_t stream,int *used) {
    if(pipeline<0 || pipeline>5)return hipErrorInvalidValue;
    auto kernel=selected_kernel(pipeline);
    static thread_local Limits cache[6]={};
    if(!cache[pipeline].blocks) {int rc=prepare_moe(pipeline,cache+pipeline);if(rc)return rc;}
    int blocks=std::min(desired,cache[pipeline].blocks);if(!blocks)return hipErrorInvalidConfiguration;
    if(pipeline==2 && (blocks<4||blocks%4))return hipErrorInvalidConfiguration;
    *used=blocks;void *args[]={host};
    return hipLaunchCooperativeKernel((const void*)kernel,dim3(blocks),dim3(256),args,SharedBytes,stream);
}

extern "C" int emits_packed_activation(){return 1;}

extern "C" int shared_weight_panel_8(){return 1;}

extern "C" int initialize_exact_bf16_silu(hipStream_t stream,void* host){
    hipLaunchKernelGGL(populate_silu_bf16,dim3(256),dim3(256),0,stream);
    auto status=hipGetLastError();
    if(status!=hipSuccess)return status;
    status=hipStreamSynchronize(stream);
    if(status!=hipSuccess)return status;
    return hipMemcpyFromSymbol(host,HIP_SYMBOL(silu_bf16_values),sizeof(silu_bf16_values),0,hipMemcpyDeviceToHost);
}

extern "C" int emits_shared_product(){return 1;}

extern "C" int pairs_shared_panels(){return 1;}

extern "C" int shared_wave_product_layout(){return 1;}

extern "C" int emits_shared_down_transposed_four(){return 1;}

extern "C" int pairs_w8_fragments_gate(){return 1;}

extern "C" int pairs_w8_fragments_down(){return 1;}
