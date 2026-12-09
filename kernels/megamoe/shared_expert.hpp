// Per-wave W8A8 projection for the replicated shared expert. The W8 weights
// are rearranged once at load, each MMAC fetches 8 consecutive bytes per lane.

template<int D> __device__ __forceinline__ void pack_rows(
    const char* src,char* dst,int n) {
    using V8=vec<char,8>;
    int nt=(n+15)/16;
    for(int v=blockIdx.x*blockDim.x+threadIdx.x;v<nt*16*(D/8);v+=gridDim.x*blockDim.x){
        int k8=v%(D/8),r=v/(D/8);
        V8 value={}; if(r<n)value=reinterpret_cast<const V8*>(src)[v];
        reinterpret_cast<V8*>(dst)[((r/16*(D/32)+k8/4)*4+k8%4)*16+r%16]=value;
    }
}
template<int D, int N, int MT, int NT>
__device__ __forceinline__ void shared_projection(const char* x, const float* xs,
        const char* w,const float* ws,bhalf_t* y,int rows,bhalf_t* raw=nullptr,int logical_task=-1) {
    using V8=vec<char,8>; using V4=vec<int,4>;
    const int lane=threadIdx.x%64;
    const int wave=logical_task<0?(blockIdx.x*blockDim.x+threadIdx.x)/64:logical_task*4+threadIdx.x/64;
    const int stride=logical_task<0?gridDim.x*blockDim.x/64:4;
    const int nt=N/(NT*16);
    const int tile_end=logical_task<0?((rows+16*MT-1)/(16*MT))*nt:min(((rows+16*MT-1)/(16*MT))*nt,(logical_task+1)*4);
    for(int tile=wave;tile<tile_end;tile+=stride){
        const int m0=(tile/nt)*(MT*16),n0=(tile%nt)*NT;
        V4 sum[MT][NT]={};

        constexpr int StageK=8, Banks=1;
        static_assert((D/32)%StageK==0 && (N/(NT*16))%4==0);
        static_assert(MT*StageK*64*sizeof(V8)*Banks<=SharedBytes);
        extern __shared__ char smem[];
        auto* cache=reinterpret_cast<V8*>(smem);
        const int owner=threadIdx.x/64;
        const int row=min(m0+16*owner+lane%16,rows-1);
        const V8* input=reinterpret_cast<const V8*>(x)+((row/16*(D/32))*4+lane/16)*16+row%16;
        __syncthreads();
        #pragma unroll
        for(int s=0;s<StageK;s++)cache[(s*4+owner)*64+lane]=input[s*64];
        __syncthreads();
        for(int base=0;base<D/32;base+=StageK){
            const int current=(base/StageK)%Banks;
            const int next=(current+1)%Banks;
            V8 pending[StageK];
            if(base+StageK<D/32){
                #pragma unroll
                for(int s=0;s<StageK;s++)pending[s]=input[(base+StageK+s)*64];
            }
            __builtin_amdgcn_sched_barrier(0);
            #pragma unroll 1
            for(int sk=0;sk<StageK;sk++){
                int k=base+sk;V8 a[MT],b[NT];
                #pragma unroll
                for(int m=0;m<MT;m++)a[m]=cache[((current*StageK+sk)*4+m)*64+lane];
            if constexpr(true){
                #pragma unroll
                for(int pair=0;pair<NT/2;pair++){
                    int pos=(((n0/NT)*(D/32)+k)*(NT/2)+pair)*64+lane;
                    using Wide=vec<uint32_t,4>;using Sixteen=vec<char,16>;
                    Wide word=reinterpret_cast<const Wide*>(w)[pos];
                    Sixteen v=__builtin_bit_cast(Sixteen,word);
                    b[2*pair]=__builtin_shufflevector(v,v,0,1,2,3,4,5,6,7);
                    b[2*pair+1]=__builtin_shufflevector(v,v,8,9,10,11,12,13,14,15);
                }
            }else{
            #pragma unroll
            for(int n=0;n<NT;n++){
                b[n]=reinterpret_cast<const V8*>(w)[(((n0/NT)*(D/32)+k)*NT+n)*64+lane];
            }
            }
            #pragma unroll
            for(int m=0;m<MT;m++){
                #pragma unroll
                for(int n=0;n<NT;n++)sum[m][n]=mmac<char>(a[m],b[n],sum[m][n]);
            }
            }
            if(base+StageK<D/32){
                if constexpr(Banks==1)__syncthreads();
                #pragma unroll
                for(int s=0;s<StageK;s++)cache[((next*StageK+s)*4+owner)*64+lane]=pending[s];
                __syncthreads();
            }
        }
        #pragma unroll
        for(int m=0;m<MT;m++){
            int row=m0+m*16+lane%16;
            if(row>=rows)continue;
            if constexpr(N==2*I){
            float tile_max=0.f;
            #pragma unroll
            for(int n=0;n<NT/2;n++){
                vec<uint16_t,4> fragment;
                #pragma unroll
                for(int i=0;i<4;i++){
                    const int col=(n0/2+n)*16+lane/16+4*i;
                    bhalf_t g=b32_to_b16<bhalf_t>(float(sum[m][n][i])*(xs[row]*ws[col]));
                    bhalf_t u=b32_to_b16<bhalf_t>(float(sum[m][n+NT/2][i])*(xs[row]*ws[I+col]));
                    if(raw){raw[row*N+col]=g;raw[row*N+I+col]=u;}
                    const float v=round_bf16(read_silu_bf16(float(g))*fminf(10.f,fmaxf(-10.f,float(u))));
                    fragment[i]=uint16_t(__float_as_uint(v)>>16);
                    if(row/16>=rows/16)y[row*I+col]=b32_to_b16<bhalf_t>(v);
                    tile_max=fmaxf(tile_max,fabsf(v));
                }
                if(row/16<rows/16){
                    const int tile=(row/16)*(I/16)+n0/2+n;
                    reinterpret_cast<vec<uint16_t,4>*>(y)[tile*64+lane]=fragment;
                }
            }
            
            tile_max=fmaxf(tile_max,__shfl_xor(tile_max,16,64));
            tile_max=fmaxf(tile_max,__shfl_xor(tile_max,32,64));
            if(lane<16){
                int column=n0/NT;
                int index=row/16<rows/16?((row/16)*(I/64)+column)*16+row%16:
                    (row/16*16)*(I/64)+row%16*(I/64)+column;
                reinterpret_cast<float*>(y+int64_t(rows)*I)[index]=tile_max;
            }

            }else{
            #pragma unroll
            for(int n=0;n<NT;n++){
                const int part=lane/16,base=(n0+n)*16;
                vec<uint16_t,4> frag;
                #pragma unroll
                for(int j=0;j<4;j++){
                    float scaled=float(sum[m][n][j])*(xs[row]*ws[base+part+4*j]);
                    frag[j]=__builtin_bit_cast(uint16_t,b32_to_b16<bhalf_t>(scaled));
                }
                
                reinterpret_cast<vec<uint16_t,4>*>(y+row*N+base)[part]=frag;
            }
            }
        }
    }
}
__device__ __noinline__ void shared_activation(const Args &a,int logical_group=-1){

    using Four=vec<uint16_t,4>;
    const int lane=threadIdx.x%64,wave=threadIdx.x/64,r=lane%16,part=lane/16;
    extern __shared__ char smem[];
    auto* maxima=reinterpret_cast<float*>(smem);
    const auto* partial=reinterpret_cast<const float*>(a.sg+int64_t(a.tokens)*I);
    for(int group=logical_group<0?int(blockIdx.x):logical_group;group<(logical_group<0?(a.tokens+15)/16:logical_group+1);group+=logical_group<0?int(gridDim.x):1){
        const int row=group*16+r;
        const bool full=group<a.tokens/16;
        float high=0.f;
        for(int g=wave*4+part;g<I/64;g+=16){
            int j=full?(group*(I/64)+g)*16+r:group*16*(I/64)+r*(I/64)+g;
            if(row<a.tokens)high=fmaxf(high,partial[j]);
        }
        high=fmaxf(high,__shfl_xor(high,16,64));
        high=fmaxf(high,__shfl_xor(high,32,64));
        if(part==0)maxima[wave*16+r]=high;
        __syncthreads();
        high=fmaxf(1e-10f,fmaxf(fmaxf(maxima[r],maxima[16+r]),fmaxf(maxima[32+r],maxima[48+r])));
        if(row<a.tokens && wave==0 && part==0)a.ss[row]=high/127.f;
        float scale=127.f/high;
        for(int k=wave;k<I/32;k+=4){
            uint32_t vals[2]={};
            #pragma unroll
            for(int p=0;p<2;p++){
                const int col=k*32+p*16;
                Four frag={};
                if(full)frag=reinterpret_cast<const Four*>(a.sg)[(group*(I/16)+k*2+p)*64+lane];
                #pragma unroll
                for(int j=0;j<4;j++){
                    const int c=col+part+4*j;
                    float v=full?from_bf16(frag[j]):(row<a.tokens?float(a.sg[row*I+c]):0.f);
                    const auto q=quantize(v*scale);
                    vals[p]|=uint32_t(uint8_t(q))<<(j*8);
                }
            }
            vec<char,8> out;
            #pragma unroll
            for(int j=0;j<4;j++){
                const uint32_t a0=__shfl(vals[0],r+j*16,64);
                const uint32_t a1=__shfl(vals[1],r+j*16,64);
                const uint32_t pair=(part<2?a0:a1)>>(16*(part%2));
                out[j]=char(pair);out[j+4]=char(pair>>8);
            }
            if(row<a.tokens)reinterpret_cast<vec<char,8>*>(a.sq)[(group*(I/32)+k)*64+lane]=out;
        }
        __syncthreads();
    }
}
