// S296 mode 31, fixed balanced tree 2. Only the mapping of complete INT8
// words to their DOT4 consumers varies. Mode 13 has precomputed codes.
#include "down_tail.hip"
namespace {
template<int lane>
__device__ __forceinline__ unsigned quad(unsigned a) {
    return __builtin_amdgcn_mov_dpp(a,lane*85,15,15,false);
}

template<int kind>
__device__ __forceinline__ float rowmax(float x) {
    if constexpr(kind>=15) {
        unsigned k=__float_as_uint(x);
        k=max(k,(unsigned)__builtin_amdgcn_mov_dpp(k,0xb1,15,15,false));
        k=max(k,(unsigned)__builtin_amdgcn_mov_dpp(k,0x4e,15,15,false));
        k=max(k,(unsigned)__builtin_amdgcn_mov_dpp(k,0x124,15,15,false));
        k=max(k,(unsigned)__builtin_amdgcn_mov_dpp(k,0x128,15,15,false));
        k=max(k,(unsigned)__builtin_amdgcn_ds_swizzle(k,(16<<10)|31));
        k=max(k,__shfl_xor(k,32,64));
        return __uint_as_float(k);
    } else {
        #pragma unroll
        for(int i=32;i;i>>=1) x=fmaxf(x,__shfl_xor(x,i,64));
        return x;
    }
}

// One 16-lane group per N columns. If 4*N does not divide 2048,
// shift the last panel left but suppress all overlapping stores.
template<int kind,int N,int Sector,int Tune,int Planes=1>
__device__ __forceinline__ void tail_body(Task t, int tile, float* publish=nullptr) {
    using V=unsigned __attribute__((ext_vector_type(4)));
    using Four=uint16_t __attribute__((ext_vector_type(4)));
    int tid=threadIdx.x, lane=tid%64, route=tid/64;
    // M176. Each plane contains a disjoint subtree of S296's tree 2.
    // Splitting a pair uses (0,2),(1,3),(4,6),(5,7) in that order.
    static_assert(Planes==1 || ((Planes==2 || Planes==4 || Planes==8)
                  && kind==60 && Sector==5 && N==4 && Tune==0));
    int row=route;
    int p=blockIdx.y;
    if constexpr(Planes==2) route+=p*4;
    if constexpr(Planes==4) route=4*(p/2)+(p%2)+row*2;
    if constexpr(Planes==8) route=4*(p/4)+((p/2)%2)+2*(p%2);
    static_assert(!Tune || (kind==60 && Sector==5 && N==4));
    // M134. Keep the 64-byte strip of the weight stationary. Transpose
    // the four activation words and their four consumers within each row.
    // M153. Change which 256-byte strip or 1 KiB K panel each wave
    // requests first. The physical N16 K64 panel remains unchanged.
    // An xor of two or four subgroups is its own inverse. Dot partials
    // are exact int32 so the mirrored permutation of activation words
    // leaves the scales and all routed BF16 results unchanged.
    constexpr bool rotate_col=(Tune&4)!=0;
    constexpr bool rotate_k=(Tune&8)!=0;
    static_assert(!(rotate_col||rotate_k) || !(Tune&3));
    const int cphase=rotate_col?(route&3):0;
    const int kphase=rotate_k?((route>>1)&3):0;
    const int source=(Tune&1)?(lane&48)+4*(lane&3)+((lane>>2)&3):lane^(kphase<<4);
    constexpr bool Compact=kind>=60;
    constexpr bool Eight=Sector==3 || Sector==4 || Sector==6;
    constexpr bool Single=Sector==7;
    constexpr bool Stripe=Sector==1 || Sector==2 || (Sector>=4 && Sector<=9);
    constexpr int Groups=Single?16:(Eight?8:4);
    constexpr bool Partial=kind==60 && Sector==5 && (N==2 || N==3);
    static_assert(N==4 || (kind==18 && N>0 && N<=16) || (Eight && N==2) || (Single && N==1) || Partial);
    static_assert(!Sector || (((kind>=19 && kind<=21) || Compact) && N*Groups==16) || Partial);
    constexpr int Width=Groups*N;
    int expert=t.ids[route],base=tile*Width,first=base;
    // M171. Each expert and route is constant within a wave. The original
    // form did not issue the probability read until *after* the DOT4 tree.
    float route_p;
    if constexpr(Tune&16) route_p=t.prob[route];
    if constexpr(Tune&128) expert=__builtin_amdgcn_readfirstlane(expert);
    if constexpr(Tune&32) __builtin_amdgcn_sched_barrier(0);
    if constexpr(2048%Width) first=min(base,2048-Width);
    constexpr bool Quad=kind==16 || kind==17 || Sector>=8;
    constexpr bool Early=kind==17 || kind>=18;
    int sub=Quad?lane/4:lane%16, group=Quad?lane%4:lane/16;
    if constexpr(Sector==2) { sub=(lane&7)+8*(lane>>5); group=lane/8%4; }
    if constexpr(Eight) { sub=lane%8; group=lane/8; }
    if constexpr(Sector>=5 && !Quad) { sub=(lane&3)+4*(lane/(4*Groups)); group=(lane/4)%Groups; }
    constexpr int Step=Stripe?Groups:1;
    int col=first+(Stripe?group:N*group);
    constexpr int Fetch=Single?12:(Eight?6:3);
    V v[N][Fetch];
    // M85. Fold the K-panel index into the GEMV address. Loading a
    // different physical weight must not change the order of the DOT4s.
    constexpr int P=Compact?(kind==60?16:(kind==61?32:(kind==62?128:2048))):
            (kind==19?16:((kind==20||kind==22||kind==24)?128:(kind>=21?2048:1)));
    constexpr int Q=kind<=18?48:(kind<=21?8:(kind<=23?16:4));
    const V* weight=reinterpret_cast<const V*>(t.weight)+expert*2048*48;
    if constexpr(P==1) weight=reinterpret_cast<const V*>(t.weight)+(expert*2048+col)*48+sub;
    float step;
    if constexpr(Early) step=t.step[expert*2048+col+Step*((sub%N)^cphase)];
    #pragma unroll
    for(int i=0;i<N;i++)
        #pragma unroll
        for(int k=0;k<Fetch;k++) {
            if constexpr(P==1) v[i][k]=weight[i*48+k*16];
            else {
                int word=k*(Single?4:(Eight?8:16))+(sub^(kphase<<2));
                int offset;
                if constexpr(Partial && N==3) {
                    int c=col+i*Step;
                    offset=(c/P)*(P*48)+(word/Q)*(P*Q)+(c%P)*Q+word%Q;
                } else {
                    offset=(col/P)*(P*48)+(word/Q)*(P*Q)+(col%P+(i^cphase)*Step)*Q+word%Q;
                }
                v[i][k]=weight[offset];
            }
        }
    // Compile-time scheduling fence only. No extra work-group barrier.
    if constexpr(Tune&64) __builtin_amdgcn_sched_barrier(0);
    float scale;
    unsigned z[3];
    if constexpr(kind==13) {
        scale=t.scales[route];
        #pragma unroll
        for(int k=0;k<3;k++) z[k]=t.codes[route*192+lane+k*64];
    } else {
        auto src=reinterpret_cast<const Four*>(t.gate)+route*384+source;
        float peak=0.f,val[3][4];
        #pragma unroll
        for(int k=0;k<3;k++){
            auto x=src[k*64];
            Four u;
            if constexpr(!(Tune&256)) u=src[192+k*64];
            #pragma unroll
            for(int j=0;j<4;j++){
                if constexpr(Tune&256) val[k][j]=f32(x[j]);
                else val[k][j]=activation<7>(x[j],u[j]);
                peak=fmaxf(peak,fabsf(val[k][j]));
            }
        }
#ifndef BW_STEP_EXPERIMENT
        scale=rowmax<kind>(peak)*(1.f/127.f);
#else
        peak=rowmax<kind>(peak);
        scale=peak*(1.f/127.f);
        // Both branches run on the same 64-lane group. Use the original
        // arithmetic whenever the selected test is outside its proof.
        if constexpr(Tune&512) {
            constexpr bool use_fma=(Tune&1024)!=0;
            if ((Tune&2048) || shared_step::domain<use_fma>(scale))
                shared_step::packed<use_fma>(val,z,peak,scale>0.f?scale:1.f);
        }
        if (!(Tune&512) || (!(Tune&2048) && !shared_step::domain<(Tune&1024)!=0>(scale))) {
#endif
        float div=scale>0?scale:1.f;
        if(div<0x1p-119f){
            div*=0x1p24f;
            #pragma unroll
            for(int k=0;k<3;k++)
              #pragma unroll
              for(int j=0;j<4;j++) val[k][j]*=0x1p24f;
        }
        float inv=__builtin_amdgcn_rcpf(div);
        #pragma unroll
        for(int k=0;k<3;k++){
            unsigned word=0;
            #pragma unroll
            for(int j=0;j<4;j++){
                float value=val[k][j],q=value*inv;
                q=__builtin_fmaf(__builtin_fmaf(-div,q,value),inv,q);
                word|=(__float_as_uint(q+12582912.f)&255u)<<(8*j);
            }
            z[k]=word;
        }
#ifdef BW_STEP_EXPERIMENT
        }
#endif
        if(!blockIdx.x && t.log_code){
            #pragma unroll
            for(int k=0;k<3;k++) t.log_code[route*192+source+k*64]=z[k];
            if(!lane) t.log_scale[route]=scale;
        }
    }
    int acc[N]={};
    #pragma unroll
    for(int k=0;k<Fetch;k++) {
        #pragma unroll
        for(int p=0;p<4;p++) {
            unsigned a;
            if constexpr(Tune&1) {
                if(p==0) a=__builtin_amdgcn_ds_swizzle(z[k],19);
                else if(p==1) a=__builtin_amdgcn_ds_swizzle(z[k],19|(1<<7));
                else if(p==2) a=__builtin_amdgcn_ds_swizzle(z[k],19|(2<<7));
                else a=__builtin_amdgcn_ds_swizzle(z[k],19|(3<<7));
            } else if constexpr(Quad && Sector!=9 && Sector!=11) {
                if(p==0) a=quad<0>(z[k]);
                else if(p==1) a=quad<1>(z[k]);
                else if(p==2) a=quad<2>(z[k]);
                else a=quad<3>(z[k]);
            } else if constexpr(Single) a=__shfl(z[k/4],4*(sub+4*(k%4))+p,64);
            else if constexpr(Eight) a=__shfl(z[k/2],4*(sub+8*(k%2))+p,64);
            else a=__shfl(z[k],4*sub+p,64);
            #pragma unroll
            for(int i=0;i<N;i++) acc[i]=dot(a,v[i][k][p],acc[i]);
        }
    }
    if constexpr(Tune&2) {
        // Integer dot sums fit in int32. Only sub=0..3 need results,
        // each for its own column. Discard the other columns as we go.
        int r[2];
        #pragma unroll
        for(int b=0;b<2;b++) {
            int mine=(lane&1)?acc[2*b+1]:acc[2*b];
            int send=(lane&1)?acc[2*b]:acc[2*b+1];
            r[b]=mine+__builtin_amdgcn_ds_swizzle(send,(1<<10)|31);
        }
        int q=((lane&2)?r[1]:r[0])+__builtin_amdgcn_ds_swizzle((lane&2)?r[0]:r[1],(2<<10)|31);
        q+=__builtin_amdgcn_ds_swizzle(q,(16<<10)|31);
        acc[0]=q+__shfl_xor(q,32,64);
    } else {
    #pragma unroll
    for(int i=0;i<N;i++) {
        int a=acc[i];
        if constexpr(Quad) {
            a+=__shfl_xor(a,32,64);
            a+=__builtin_amdgcn_ds_swizzle(a,(16<<10)|31);
        }
        if constexpr(kind<15) {
            #pragma unroll
            for(int j=8;j;j>>=1) a+=__shfl_xor(a,j,16);
        } else {
            if constexpr(Sector>=5 && !Quad) {
                if constexpr(Sector==5 || Sector==6) a+=__shfl_xor(a,32,64);
                if constexpr(Sector==5) a+=__builtin_amdgcn_ds_swizzle(a,(16<<10)|31);
            } else {
                if constexpr(Sector==2) a+=__shfl_xor(a,32,64);
                else if constexpr(!Eight) a+=__builtin_amdgcn_mov_dpp(a,0x128,15,15,false);
                // The two 8-lane subgroups may own different columns.
                // Rotate-4 across 16 lanes would leak a neighbor into the sum.
                if constexpr(Eight || Sector==2) a+=__builtin_amdgcn_ds_swizzle(a,(4<<10)|31);
                else a+=__builtin_amdgcn_mov_dpp(a,0x124,15,15,false);
            }
            if constexpr(!Quad) {
                a+=__builtin_amdgcn_mov_dpp(a,0x4e,15,15,false);
                a+=__builtin_amdgcn_mov_dpp(a,0xb1,15,15,false);
            }
        }
        acc[i]=a;
    }
    }
    __shared__ float values[8/Planes][Width];
    if(sub<N){
        if constexpr(!Early) step=t.step[expert*2048+col+sub];
        int dotval=acc[0];
        if constexpr(!(Tune&2)) {
            #pragma unroll
            for(int i=1;i<N;i++) if(sub==i) dotval=acc[i];
        }
        if constexpr(Planes==8)
            publish[p*2048+col+Step*sub]=f32(bf((float(dotval)*scale)*step))*t.prob[route];
        else if constexpr(Tune&16)
            values[route][col-first+Step*(sub^cphase)]=f32(bf((float(dotval)*scale)*step))*route_p;
        else
            values[row][col-first+Step*(sub^cphase)]=f32(bf((float(dotval)*scale)*step))*t.prob[route];
    }
    if constexpr(Planes<8) {
        __syncthreads();
        if(tid<Width && (!(2048%Width) || first+tid>=base)) {
            if constexpr(Planes==4)
                publish[p*2048+first+tid]=values[0][tid]+values[1][tid];
            else {
                float a=values[0][tid]+values[2][tid];
                float b=values[1][tid]+values[3][tid];
                if constexpr(Planes==2) publish[p*2048+first+tid]=a+b;
                else {
                    float c=values[4][tid]+values[6][tid];
                    float d=values[5][tid]+values[7][tid];
                    t.y[first+tid]=bf(((a+b)+(c+d))*t.factor);
                }
            }
        }
    }
    return;
}

template<int kind,int N=4,int Sector=0,int Tune=0>
__global__ __launch_bounds__(512) void tail16(Task t) {
    tail_body<kind,N,Sector,Tune>(t,blockIdx.x);
}

template<int Planes>
__global__ __launch_bounds__(512/Planes) void tail_planes(Task t,float* out) {
    tail_body<60,4,5,0,Planes>(t,blockIdx.x,out);
}

// M154. 96 full panels and 32 panels in halves. 160 workgroups
// correspond to two per CU on the reference board. No grid sync.
// Change launch order without changing the mathematical partition.
__global__ __launch_bounds__(512) void balanced_tail(Task t, int order) {
    int i=blockIdx.x;
    int slot=order==0 ? i : order==1 ? (i+96)%160 : (i%5)*32+i/5;
    if(slot<96) tail_body<60,4,5,0>(t,slot);
    else tail_body<60,2,5,0>(t,192+slot-96);
}

// M105. Producer waves still see entire 768-channel rows. Across the
// barrier, give each consumer wave two columns from all eight experts.
// This moves the block barrier from after the last weight read to the
// activation handoff. Each expert contributes a contiguous 128-byte
// sector on a fetch. Use the exact S296 FP32 sum tree in the final wave.
template<int Waves,int Pad,bool ReadFirst>
__global__ __launch_bounds__(64*Waves) void cohort(Task t) {
    using V=unsigned __attribute__((ext_vector_type(4)));
    using Four=uint16_t __attribute__((ext_vector_type(4)));
    static_assert(Waves==4 || Waves==8);
    constexpr int Pitch=192+Pad;
    __shared__ V tile[8][Pitch/4];
    __shared__ float steps[8];
    const int wave=threadIdx.x/64, lane=threadIdx.x%64;
    const int expertSlot=lane/8, sub=lane%8;
    const int col=blockIdx.x*(Waves*2)+wave*2;
    const int expert=t.ids[expertSlot];
    const V* w=reinterpret_cast<const V*>(t.weight)+(expert*2048+col)*48+sub;
    V weight[2][6];
    float ws=t.step[expert*2048+col+(sub&1)],prob=t.prob[expertSlot];
    auto read=[&](){
        #pragma unroll
        for(int i=0;i<2;i++)
            #pragma unroll
            for(int k=0;k<6;k++) weight[i][k]=w[i*48+k*8];
    };
    if constexpr(ReadFirst) read();
    #pragma unroll
    for(int a=0;a<8;a+=Waves) {
        int r=wave+a;
        auto src=reinterpret_cast<const Four*>(t.gate)+r*384+lane;
        float peak=0.f,val[3][4];
        #pragma unroll
        for(int k=0;k<3;k++) {
            auto x=src[k*64],u=src[192+k*64];
            #pragma unroll
            for(int p=0;p<4;p++) {
                val[k][p]=activation<7>(x[p],u[p]);
                peak=fmaxf(peak,fabsf(val[k][p]));
            }
        }
        if constexpr(!ReadFirst) if(!a) read();
        float scale=rowmax<18>(peak)*(1.f/127.f);
        if(!lane) {
            steps[r]=scale;
            if(!blockIdx.x && t.log_scale) t.log_scale[r]=scale;
        }
        float d=scale>0?scale:1.f;
        if(d<0x1p-119f) {
            d*=0x1p24f;
            #pragma unroll
            for(int i=0;i<3;i++)
                #pragma unroll
                for(int j=0;j<4;j++) val[i][j]*=0x1p24f;
        }
        float inv=__builtin_amdgcn_rcpf(d);
        #pragma unroll
        for(int k=0;k<3;k++) {
            unsigned z=0;
            #pragma unroll
            for(int p=0;p<4;p++) {
                float v=val[k][p],q=v*inv;
                q=__builtin_fmaf(__builtin_fmaf(-d,q,v),inv,q);
                z|=(__float_as_uint(q+12582912.f)&255u)<<(8*p);
            }
            reinterpret_cast<unsigned*>(tile[r])[k*64+lane]=z;
            if(!blockIdx.x && t.log_code) t.log_code[r*192+k*64+lane]=z;
        }
    }
    __syncthreads();
    int dotval[2]={};
    #pragma unroll
    for(int k=0;k<6;k++) {
        auto a=tile[expertSlot][k*8+sub];
        #pragma unroll
        for(int p=0;p<4;p++)
            #pragma unroll
            for(int i=0;i<2;i++) dotval[i]=dot(a[p],weight[i][k][p],dotval[i]);
    }
    #pragma unroll
    for(int i=0;i<2;i++) {
        int a=dotval[i];
        a+=__builtin_amdgcn_ds_swizzle(a,(4<<10)|31);
        a+=__builtin_amdgcn_mov_dpp(a,0x4e,15,15,false);
        a+=__builtin_amdgcn_mov_dpp(a,0xb1,15,15,false);
        dotval[i]=a;
    }
    float f=f32(bf((float(dotval[sub&1])*steps[expertSlot])*ws))*prob;
    f+=__uint_as_float(__builtin_amdgcn_ds_swizzle(__float_as_uint(f),(16<<10)|31));
    f+=__uint_as_float(__builtin_amdgcn_ds_swizzle(__float_as_uint(f),(8<<10)|31));
    f+=__shfl_xor(f,32,64);
    if(lane<2) t.y[col+lane]=bf(f*t.factor);
}
}

// Separate entry point and FP32 destination. Never accepts a BF16 output buffer.
extern "C" int ffn_planes(const uint16_t* gate,const unsigned* weight,const float* step,
    const int* ids,const float* prob,float* out,unsigned* log_code,float* log_scale,
    int planes,hipStream_t stream) {
    Task t{gate,nullptr,nullptr,weight,step,ids,prob,nullptr,log_code,log_scale,1.f,2};
    if(!out || (!!log_code!=!!log_scale)) return hipErrorInvalidValue;
    switch(planes){
        case 2: tail_planes<2><<<dim3(128,2),256,0,stream>>>(t,out);break;
        case 4: tail_planes<4><<<dim3(128,4),128,0,stream>>>(t,out);break;
        case 8: tail_planes<8><<<dim3(128,8),64,0,stream>>>(t,out);break;
        default:return hipErrorInvalidValue;
    }
    return int(hipGetLastError());
}

extern "C" int ffn_tail(const uint16_t* gate,const unsigned* code,const float* scale,
    const unsigned* weight,const float* step,const int* ids,const float* prob,
    uint16_t* y,unsigned* log_code,float* log_scale,float factor,int mode,int tree,hipStream_t stream) {
    if(tree!=2 || (mode==13&&(!code||!scale)))return hipErrorInvalidValue;
    Task t{gate,code,scale,weight,step,ids,prob,y,log_code,log_scale,factor,tree};
    switch(mode) {
        case 12: tail_wave_mv<16,64,true,4,7><<<128,512,0,stream>>>(t);break;
        #define C(I) case I: tail16<I><<<128,512,0,stream>>>(t);break
        C(13);C(14);C(15);C(16);C(17);C(18);
        C(19);C(20);C(21);C(22);C(23);C(24);C(25);
        #undef C
        #define WIDTH(I,N) case I: tail16<18,N><<<(2048+4*N-1)/(4*N),512,0,stream>>>(t);break
        WIDTH(26,2);WIDTH(27,3);WIDTH(28,6);
        #undef WIDTH
        // K128 columns shared by Prefill and Decode. One wave always
        // produces a 16-column panel, changing only its lane assignment.
        #define S(I,K,N,G) case I: tail16<K,N,G><<<128,512,0,stream>>>(t);break
        #define THREE(I,N,G) S(I,19,N,G);S(I+1,20,N,G);S(I+2,21,N,G)
        THREE(40,4,1); THREE(43,4,2);
        THREE(46,2,3); THREE(49,2,4);
        #undef THREE
        // M108. 64 contiguous bytes per output column, 16 columns/CTA.
        // The physical tile is selected independently of the lane stripe.
        #define FOUR(I,N,G) S(I,60,N,G);S(I+1,61,N,G);S(I+2,62,N,G);S(I+3,63,N,G)
        FOUR(60,4,0);FOUR(64,4,5);FOUR(68,2,6);FOUR(72,1,7);FOUR(76,4,1);
        // M117. Keep the same 16 columns in a CTA. A quad now sees
        // one packed activation word per lane. Vary only DPP vs bpermute
        // and whether the four column owners are adjacent.
        FOUR(80,4,8); FOUR(84,4,9); FOUR(88,4,10); FOUR(92,4,11);
        case 96: tail16<60,4,5,1><<<128,512,0,stream>>>(t);break;
        case 100:tail16<60,4,5,2><<<128,512,0,stream>>>(t);break;
        case 104:tail16<60,4,5,3><<<128,512,0,stream>>>(t);break;
        case 108:tail16<60,4,5,4><<<128,512,0,stream>>>(t);break;
        case 112:tail16<60,4,5,8><<<128,512,0,stream>>>(t);break;
        case 116:tail16<60,4,5,12><<<128,512,0,stream>>>(t);break;
        case 120:tail16<60,2,5,0><<<256,512,0,stream>>>(t);break;
        case 124:tail16<60,3,5,0><<<171,512,0,stream>>>(t);break;
        case 128:balanced_tail<<<160,512,0,stream>>>(t,0);break;
        case 132:balanced_tail<<<160,512,0,stream>>>(t,1);break;
        case 136:balanced_tail<<<160,512,0,stream>>>(t,2);break;
        #define CLOCKED(I,B) case I:tail16<60,4,5,B><<<128,512,0,stream>>>(t);break
        CLOCKED(140,16); CLOCKED(144,16+32); CLOCKED(148,16+64);
        CLOCKED(152,16+128); CLOCKED(156,16+32+64);
        // 160+ read only the 768 product values populated by ffn_product.
        CLOCKED(160,256); CLOCKED(164,256+16); CLOCKED(168,256+16+64);
#ifdef BW_STEP_EXPERIMENT
        CLOCKED(172,256+16+512); CLOCKED(176,256+16+512+1024);
        CLOCKED(180,256+16+512+64); CLOCKED(184,256+16+512+1024+64);
        // Last two are bounds on an explicit, pre-validated input range.
        CLOCKED(188,256+16+512+2048); CLOCKED(192,256+16+512+1024+2048);
#endif
        #undef CLOCKED
        #undef FOUR
        #undef S
        #define COHORT(I,N,P,F) case I: cohort<N,P,F><<<1024/N,64*N,0,stream>>>(t);break
        COHORT(52,8,0,true);COHORT(53,8,4,true);
        COHORT(54,8,0,false);COHORT(55,8,4,false);
        COHORT(56,4,0,false);COHORT(57,4,4,false);
        #undef COHORT
        default:return hipErrorInvalidValue;
    }
    return int(hipGetLastError());
}
