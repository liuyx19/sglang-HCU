// Each cooperating wave owns half of the 512 columns for 32 heads.
// Keep the existing BF16 conversion, then mirror the M77 inverse rotary rounding.
uint32_t words[2][32];
float peak[2];
const float* phase = params.frequencies + params.positions[s_q_idx] * 64;
auto bf_round = [](float v) {
    uint32_t u = __float_as_uint(v);
    return __uint_as_float((u + 0x7fffu + ((u >> 16) & 1u)) & 0xffff0000u);
};
#pragma unroll
for (int i = 0; i < 2; ++i) {
    float amax = 1.e-10f;
    #pragma unroll
    for (int j = 0; j < 32; ++j) {
        uint32_t bits = pack_bf16_pair(acco_f32[i][(j/4)*2][j%4], acco_f32[i][(j/4)*2+1][j%4]);
        float a = __uint_as_float(bits << 16);
        float b = __uint_as_float(bits & 0xffff0000u);
        if (j >= 24 && d_grp == 1) {
            int k = (j-24)*8 + 2*g_epi;
            float cs = phase[k], sn = phase[k+1];
            float ax = bf_round(fmaf(a, cs, b*sn));
            float by = bf_round(fmaf(b, cs, -a*sn));
            a = ax;
            b = by;
            bits = (__float_as_uint(a)>>16) | (__float_as_uint(b)&0xffff0000u);
        }
        words[i][j] = bits;
        amax = fmaxf(amax,fmaxf(fabsf(a),fabsf(b)));
    }
    // XOR 8 would cross an 8-head quantization boundary.
    #pragma unroll
    for (int mask = 1; mask < 64; mask <<= 1)
        if (mask != 8) amax = fmaxf(amax, __shfl_xor(amax,mask,64));
    peak[i] = amax;
}
__syncthreads();
auto* maxima = reinterpret_cast<__attribute__((address_space(3))) float*>(smem_base_u32);
#pragma unroll
for (int i = 0; i < 2; ++i) {
    int group = ((i ? peer_row_base : own_row_base) + t_epi) >> 3;
    if ((lane_idx & 55) == 0) maxima[group*2 + d_grp] = peak[i];
}
__syncthreads();
float inverse[2];
#pragma unroll
for (int i = 0; i < 2; ++i) {
    int group = ((i ? peer_row_base : own_row_base) + t_epi) >> 3;
    float mx = fmaxf(peak[i],maxima[group*2 + (1-d_grp)]);
    // The parent attention TU uses fast math. Avoid its approximate f32
    // reciprocal for the two round-to-nearest divisions used by M77.
    if (d_grp == 0 && (lane_idx & 55) == 0)
        params.woa_scales[s_q_idx*8+group] = float(double(mx)/127.0);
    double ratio = 127.0/double(mx);
    asm volatile("" : "+v"(ratio));
    inverse[i] = float(ratio);
}
__syncthreads();
auto* scratch = reinterpret_cast<__attribute__((address_space(3))) uint16_t*>(tile_base_u32);
auto* dst = reinterpret_cast<int8_t*>(params.out) + s_q_idx*32768 + d_grp*256;
#pragma unroll
for (int i = 0; i < 2; ++i) {
    #pragma unroll
    for (int j = 0; j < 32; ++j) {
        uint32_t bits = words[i][j];
        float x = __uint_as_float(bits << 16)*inverse[i];
        float y = __uint_as_float(bits & 0xffff0000u)*inverse[i];
        // Preserve the FP32 product before roundf extracts its fraction.
        asm volatile("" : "+v"(x), "+v"(y));
        int lo = int(roundf(x));
        int hi = int(roundf(y));
        scratch[t_epi*128+((j*4+g_epi)^((t_epi&7)*8))] = (lo&255) | ((hi&255)<<8);
    }
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        int row = r*4 + g_epi;
        auto* src = scratch + row*128 + ((t_epi^(row&7))*8);
        auto* target = dst + ((i ? peer_row_base : own_row_base)+row)*512 + t_epi*16;
        *reinterpret_cast<uint32x4_t*>(target) =
            *reinterpret_cast<__attribute__((address_space(3))) uint32x4_t*>(src);
    }
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
}
