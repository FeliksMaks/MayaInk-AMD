// src/ik2/ik2_dflash.inc - the DFlash2 block drafter (e.g. incoai/Inkling-2-Mini-DFlash2), included by ik2_draft.cu
// inside namespace ik2::draft, after its safetensors reader and gemm_bf.
//
// After Maya's glm_dflash.cu (beellama's llama_model_dflash, DFlash2 path), on this engine's taps and head:
//   context (each committed position p): g = rms(fc . [tap0 | tap1 | tap2 | tap3]) * hidden_norm; per layer
//     K = rope_p(rms_head(Wk g) * k_norm), V = Wv g into the layer's ring slot p % ring (FP16).
//   block (rows t = 0 .. B-1 at P + t: the anchor's normed embedding, then the mask token's): per layer
//     x = rms(h) * in_norm; c = attn_conv_proj . x; x = conv(x, c, 0); q, k, v (per-head rms * q / k norm, NeoX rope);
//     a = softmax over [ring keys in the window | the block's keys] (non-causal); h += conv(Wo a, c, 1);
//     x = rms(h) * post_norm; c = mlp_conv_proj . x; x = conv(x, c, 0); h += conv(Wdown (silu(Wg x) * Wu x), c, 1)
//   then y = rms(h) * norm for the mask rows; the target's head gives each its top k candidates, selector_hidden . y
//   its gate, and the walk from the anchor scores candidate j after predecessor q: logit_j + sum_r prev[q][r] gate[r]
//   next[cand_j][r] - the argmax a row is its draft.
// conv(x, c, side): out[t][e] = sum_tap (c[t][side][tap][e / group] + base[side][tap][e]) * x[t - tap][e] (rows
// before 0 count 0).  The drafts are proposals: the target verifies every one, so the output is plain greedy's.

namespace {
constexpr int kDfHd = 128, kDfTopKMax = 32, kDfSlices = 64, kDfInj = 512;

__device__ __forceinline__ float df_warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ float df_block_sum(float v, float* red) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = (int) (blockDim.x >> 5);
    v = df_warp_sum(v);
    __syncthreads();
    if (lane == 0) red[w] = v;
    __syncthreads();
    float t = 0.0f;
    for (int i = 0; i < nw; ++i) t += red[i];
    return t;
}
__device__ __forceinline__ uint16_t df_to_bf(float v) {   // round to nearest even
    uint32_t u = __float_as_uint(v);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}
// feat [m][K*C] BF16: the K taps of rows r0 .. r0 + m - 1 side by side
__global__ void df_concat_kernel(const float* taps, size_t tap_stride, int r0, int K, int C, uint16_t* out) {
    const int r = blockIdx.y;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < K * C; i += gridDim.x * blockDim.x) {
        const int j = i / C, c = i % C;
        out[(size_t) r * K * C + i] = df_to_bf(taps[(size_t) j * tap_stride + (size_t) (r0 + r) * C + c]);
    }
}

// feat [m][K*C] F32: the K taps of rows r0 .. side by side (the small context writes' GEMV input)
__global__ void df_concat_f32_kernel(const float* taps, size_t tap_stride, int r0, int K, int C, float* out) {
    const int r = blockIdx.y;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < K * C; i += gridDim.x * blockDim.x) {
        const int j = i / C, c = i % C;
        out[(size_t) r * K * C + i] = taps[(size_t) j * tap_stride + (size_t) (r0 + r) * C + c];
    }
}
__global__ void df_rms_kernel(const float* x, const float* w, float eps, int n, float* y) {
    __shared__ float red[32];
    const float* xr = x + (size_t) blockIdx.x * n;
    float* yr = y + (size_t) blockIdx.x * n;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) ss += xr[i] * xr[i];
    const float r = rsqrtf(df_block_sum(ss, red) / (float) n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) yr[i] = xr[i] * r * w[i];
}
// per head (blockIdx.x) of row blockIdx.y: rms over the head * w, then NeoX rope at pos0 + row
__global__ void df_head_norm_rope_kernel(float* v, int n_heads, const float* w, float eps, int pos0, float theta_base,
                                         const int* p_dev = nullptr) {
    __shared__ float red[32];
    const int h = blockIdx.x, row = blockIdx.y, j = threadIdx.x;
    const int p0 = p_dev ? p_dev[0] : pos0;
    float* p = v + ((size_t) row * n_heads + h) * kDfHd;
    const float x0 = p[j], x1 = p[j + kDfHd / 2];
    const float r = rsqrtf(df_block_sum(x0 * x0 + x1 * x1, red) / (float) kDfHd + eps);
    const float a = x0 * r * w[j], b = x1 * r * w[j + kDfHd / 2];
    const float th = (float) (p0 + row) * powf(theta_base, -2.0f * (float) j / (float) kDfHd);
    float sn, cs;
    sincosf(th, &sn, &cs);
    p[j] = a * cs - b * sn;
    p[j + kDfHd / 2] = a * sn + b * cs;
}
__global__ void df_conv_kernel(const float* x, const float* c, int ldc, const float* base, int side, int E, int taps,
                               int group, float* out) {
    const int t = blockIdx.x, ng = E / group;
    const float* ct = c + (size_t) t * ldc + (size_t) side * taps * ng;
    const float* bs = base + (size_t) side * taps * E;
    for (int e = threadIdx.x; e < E; e += blockDim.x) {
        float acc = 0.0f;
        for (int tap = 0; tap < taps && tap <= t; ++tap)
            acc += (ct[tap * ng + e / group] + bs[(size_t) tap * E + e]) * x[(size_t) (t - tap) * E + e];
        out[(size_t) t * E + e] = acc;
    }
}
__global__ void df_conv_add_kernel(const float* x, const float* c, int ldc, const float* base, int side, int E, int taps,
                                   int group, float* h) {
    const int t = blockIdx.x, ng = E / group;
    const float* ct = c + (size_t) t * ldc + (size_t) side * taps * ng;
    const float* bs = base + (size_t) side * taps * E;
    for (int e = threadIdx.x; e < E; e += blockDim.x) {
        float acc = 0.0f;
        for (int tap = 0; tap < taps && tap <= t; ++tap)
            acc += (ct[tap * ng + e / group] + bs[(size_t) tap * E + e]) * x[(size_t) (t - tap) * E + e];
        h[(size_t) t * E + e] += acc;
    }
}
// (Qwen4-authored + overseer-reviewed) float4-vectorized conv_add + RMS-norm fused kernel (E % 4 == 0, group % 4 == 0)
__global__ void __launch_bounds__(256)
df_conv_add_rms_kernel(const float* __restrict__ o, const float* __restrict__ c, int ldc,
                       const float* __restrict__ base, int side, int E, int taps, int group,
                       float* __restrict__ h, const float* __restrict__ norm_w, float eps,
                       float* __restrict__ x_out, int skip_row0_for_x) {
    __shared__ float red[32];
    const int t = blockIdx.x;
    const int ng = E / group;
    const int E4 = E >> 2;
    const float* ct = c + (size_t) t * ldc + (size_t) side * taps * ng;
    const float* bs = base + (size_t) side * taps * E;
    float* ht = h + (size_t) t * E;
    float ss = 0.0f;
    for (int e4 = threadIdx.x; e4 < E4; e4 += blockDim.x) {
        const int e = e4 << 2;
        const int g = e / group;
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        for (int tap = 0; tap < taps && tap <= t; ++tap) {
            const float cg = ct[tap * ng + g];
            const float4 b4 = reinterpret_cast<const float4*>(bs + (size_t) tap * E + e)[0];
            const float4 o4 = reinterpret_cast<const float4*>(o + (size_t) (t - tap) * E + e)[0];
            acc0 += (cg + b4.x) * o4.x;
            acc1 += (cg + b4.y) * o4.y;
            acc2 += (cg + b4.z) * o4.z;
            acc3 += (cg + b4.w) * o4.w;
        }
        float4 hv = reinterpret_cast<float4*>(ht + e)[0];
        hv.x += acc0; ss += hv.x * hv.x;
        hv.y += acc1; ss += hv.y * hv.y;
        hv.z += acc2; ss += hv.z * hv.z;
        hv.w += acc3; ss += hv.w * hv.w;
        reinterpret_cast<float4*>(ht + e)[0] = hv;
    }
    const float r = rsqrtf(df_block_sum(ss, red) / (float) E + eps);
    if (!skip_row0_for_x || t > 0) {
        float* xo = x_out + (size_t) (t - skip_row0_for_x) * E;
        for (int e4 = threadIdx.x; e4 < E4; e4 += blockDim.x) {
            const int e = e4 << 2;
            const float4 hv = reinterpret_cast<const float4*>(ht + e)[0];
            const float4 wv = reinterpret_cast<const float4*>(norm_w + e)[0];
            float4 ov = {hv.x * r * wv.x, hv.y * r * wv.y, hv.z * r * wv.z, hv.w * r * wv.w};
            reinterpret_cast<float4*>(xo + e)[0] = ov;
        }
    }
}
__global__ void __launch_bounds__(256)
df_conv_kernel_f4(const float* __restrict__ x, const float* __restrict__ c, int ldc,
                  const float* __restrict__ base, int side, int E, int taps, int group,
                  float* __restrict__ out) {
    const int t = blockIdx.x;
    const int ng = E / group;
    const int E4 = E >> 2;
    const float* ct = c + (size_t) t * ldc + (size_t) side * taps * ng;
    const float* bs = base + (size_t) side * taps * E;
    for (int e4 = threadIdx.x; e4 < E4; e4 += blockDim.x) {
        const int e = e4 << 2;
        const int g = e / group;
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        for (int tap = 0; tap < taps && tap <= t; ++tap) {
            const float cg = ct[tap * ng + g];
            const float4 b4 = reinterpret_cast<const float4*>(bs + (size_t) tap * E + e)[0];
            const float4 x4 = reinterpret_cast<const float4*>(x + (size_t) (t - tap) * E + e)[0];
            acc0 += (cg + b4.x) * x4.x;
            acc1 += (cg + b4.y) * x4.y;
            acc2 += (cg + b4.z) * x4.z;
            acc3 += (cg + b4.w) * x4.w;
        }
        float4 ov = {acc0, acc1, acc2, acc3};
        reinterpret_cast<float4*>(out + (size_t) t * E + e)[0] = ov;
    }
}
__global__ void df_add_kernel(float* h, const float* a, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) h[i] += a[i];
}
__global__ void df_silu_mul_kernel(const float* g, const float* u, int n, uint16_t* o) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float x = g[i];
        o[i] = df_to_bf(x / (1.0f + __expf(-x)) * u[i]);
    }
}
__global__ void df_kv_store_kernel(const float* K, const float* V, int kvd, int pos0, int ring, __half* Kr, __half* Vr,
                                   int* kv_pos) {
    const int r = blockIdx.x;
    const size_t slot = (size_t) ((pos0 + r) % ring);
    for (int i = threadIdx.x; i < kvd; i += blockDim.x) {
        Kr[slot * kvd + i] = __float2half(K[(size_t) r * kvd + i]);
        Vr[slot * kvd + i] = __float2half(V[(size_t) r * kvd + i]);
    }
    if (kv_pos && threadIdx.x == 0) kv_pos[slot] = pos0 + r;
}
// one (head, row) a block, kDfHd threads: row i at P = n_past + i reads the ring's positions in
// [max(0, P - window + 1), n_past) whose slot holds that position, and every row of the block (non-causal)
__global__ void df_attn_kernel(const float* Q, const __half* Kr, const __half* Vr, const int* kv_pos, const float* Kb,
                               const float* Vb, int rows, int n_head, int n_kv, int n_past, int ring, int window,
                               float scale, float* out, const int* p_dev = nullptr) {
    extern __shared__ float sc[];
    __shared__ float qs[kDfHd];
    __shared__ float red[32];
    const int h = blockIdx.x, i = blockIdx.y, d = threadIdx.x, lane = d & 31, wid = d >> 5, nw = kDfHd / 32;
    const int kvh = h / (n_head / n_kv), kvd = n_kv * kDfHd;
    const int np = p_dev ? p_dev[0] : n_past;
    const int P = np + i;
    const int lo = P - window + 1 > 0 ? P - window + 1 : 0;
    const int nc = np > lo ? np - lo : 0, nk = nc + rows;
    qs[d] = Q[((size_t) i * n_head + h) * kDfHd + d];
    __syncthreads();
    for (int k = wid; k < nk; k += nw) {
        float acc = 0.0f;
        bool ok = true;
        if (k < nc) {
            const int p = lo + k;
            const size_t slot = (size_t) (p % ring);
            ok = kv_pos[slot] == p;
            const __half* kr = Kr + slot * kvd + (size_t) kvh * kDfHd;
            for (int e = lane; e < kDfHd; e += 32) acc += qs[e] * __half2float(kr[e]);
        } else {
            const float* kb = Kb + (size_t) (k - nc) * kvd + (size_t) kvh * kDfHd;
            for (int e = lane; e < kDfHd; e += 32) acc += qs[e] * kb[e];
        }
        acc = df_warp_sum(acc);
        if (lane == 0) sc[k] = ok ? acc * scale : -INFINITY;
    }
    __syncthreads();
    float m = -INFINITY;
    for (int k = d; k < nk; k += kDfHd) m = fmaxf(m, sc[k]);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if (lane == 0) red[wid] = m;
    __syncthreads();
    m = red[0];
    for (int w = 1; w < nw; ++w) m = fmaxf(m, red[w]);
    __syncthreads();
    float sum = 0.0f;
    for (int k = d; k < nk; k += kDfHd) {
        const float e = sc[k] == -INFINITY ? 0.0f : __expf(sc[k] - m);
        sc[k] = e;
        sum += e;
    }
    sum = df_block_sum(sum, red);
    __syncthreads();
    float acc = 0.0f;
    for (int k = 0; k < nk; ++k) {
        const float pk = sc[k];
        if (pk == 0.0f) continue;
        if (k < nc) {
            const size_t slot = (size_t) ((lo + k) % ring);
            acc += pk * __half2float(Vr[slot * kvd + (size_t) kvh * kDfHd + d]);
        } else {
            acc += pk * Vb[(size_t) (k - nc) * kvd + (size_t) kvh * kDfHd + d];
        }
    }
    out[((size_t) i * n_head + h) * kDfHd + d] = sum > 0.0f ? acc / sum : 0.0f;
}
// y [T][ldy] = x [T][K] (F32, rows K apart) . W [N][K]^T (BF16), T <= 8: a warp an output row, each W row read once
// for all T rows (8 BF16 a lane a step); the drafting step's small products, hipBLAS's launches cost more than them
template <int T>
__global__ void __launch_bounds__(256) df_gemv_kernel(const uint16_t* __restrict__ W, int N, int K,
                                                      const float* __restrict__ x, float* __restrict__ y, int ldy) {
    const int n = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (n >= N) return;
    const uint4* w = (const uint4*) (W + (size_t) n * K);
    float acc[T];
#pragma unroll
    for (int t = 0; t < T; ++t) acc[t] = 0.0f;
    for (int i = lane; i < K / 8; i += 32) {
        const uint4 q = __ldg(w + i);
        const uint32_t u[4] = {q.x, q.y, q.z, q.w};
        float wf[8];
#pragma unroll
        for (int j = 0; j < 4; ++j) wf[2 * j] = __uint_as_float(u[j] << 16), wf[2 * j + 1] = __uint_as_float(u[j] & 0xFFFF0000u);
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const float4 a = __ldg((const float4*) (x + (size_t) t * K) + 2 * i);
            const float4 b = __ldg((const float4*) (x + (size_t) t * K) + 2 * i + 1);
            acc[t] += wf[0] * a.x + wf[1] * a.y + wf[2] * a.z + wf[3] * a.w + wf[4] * b.x + wf[5] * b.y + wf[6] * b.z +
                      wf[7] * b.w;
        }
    }
#pragma unroll
    for (int t = 0; t < T; ++t) {
        const float v = df_warp_sum(acc[t]);
        if (lane == 0) y[(size_t) t * ldy + n] = v;
    }
}


// (split) the same attention with each (head, row)'s keys split over gridDim.z blocks: each its slice's max, sum and
// weighted values (partials [H][rows][S][kDfHd + 2]), then df_attn_merge_kernel; a drafter's long context (up to the
// 2048-key window) in parallel instead of one block walking it
__global__ void df_attn_split_kernel(const float* Q, const __half* Kr, const __half* Vr, const int* kv_pos,
                                     const float* Kb, const float* Vb, int rows, int n_head, int n_kv, int n_past,
                                     int ring, int window, float scale, int per, float* part,
                                     const int* p_dev = nullptr) {
    __shared__ float sc[256];
    __shared__ float qs[kDfHd];
    __shared__ float red[32];
    const int h = blockIdx.x, i = blockIdx.y, sp = blockIdx.z, S = gridDim.z;
    const int d = threadIdx.x, lane = d & 31, wid = d >> 5, nw = kDfHd / 32;
    const int kvh = h / (n_head / n_kv), kvd = n_kv * kDfHd;
    const int np = p_dev ? p_dev[0] : n_past;
    const int P = np + i;
    const int lo = P - window + 1 > 0 ? P - window + 1 : 0;
    const int nc = np > lo ? np - lo : 0, nk = nc + rows;
    const int per_eff = p_dev ? (nk + S - 1) / S : per;
    const int k0 = sp * per_eff, k1 = min(nk, k0 + per_eff);
    float* out = part + (((size_t) h * rows + i) * S + sp) * (kDfHd + 2);
    qs[d] = Q[((size_t) i * n_head + h) * kDfHd + d];
    __syncthreads();
    for (int k = k0 + wid; k < k1; k += nw) {
        float acc = 0.0f;
        bool ok = true;
        if (k < nc) {
            const int p = lo + k;
            const size_t slot = (size_t) (p % ring);
            ok = kv_pos[slot] == p;
            const __half* kr = Kr + slot * kvd + (size_t) kvh * kDfHd;
            for (int e = lane; e < kDfHd; e += 32) acc += qs[e] * __half2float(kr[e]);
        } else {
            const float* kb = Kb + (size_t) (k - nc) * kvd + (size_t) kvh * kDfHd;
            for (int e = lane; e < kDfHd; e += 32) acc += qs[e] * kb[e];
        }
        acc = df_warp_sum(acc);
        if (lane == 0) sc[k - k0] = ok ? acc * scale : -INFINITY;
    }
    __syncthreads();
    float m = -INFINITY;
    for (int k = d; k < k1 - k0; k += kDfHd) m = fmaxf(m, sc[k]);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if (lane == 0) red[wid] = m;
    __syncthreads();
    m = red[0];
    for (int w = 1; w < nw; ++w) m = fmaxf(m, red[w]);
    __syncthreads();
    float sum = 0.0f;
    for (int k = d; k < k1 - k0; k += kDfHd) {
        const float e = (sc[k] == -INFINITY || m == -INFINITY) ? 0.0f : __expf(sc[k] - m);
        sc[k] = e;
        sum += e;
    }
    sum = df_block_sum(sum, red);
    __syncthreads();
    float acc = 0.0f;
    for (int k = k0; k < k1; ++k) {
        const float pk = sc[k - k0];
        if (pk == 0.0f) continue;
        if (k < nc) acc += pk * __half2float(Vr[(size_t) ((lo + k) % ring) * kvd + (size_t) kvh * kDfHd + d]);
        else acc += pk * Vb[(size_t) (k - nc) * kvd + (size_t) kvh * kDfHd + d];
    }
    out[2 + d] = acc;
    if (d == 0) out[0] = m, out[1] = sum;
}
__global__ void df_attn_merge_kernel(const float* part, int rows, int n_head, int S, float* out) {
    const int h = blockIdx.x, i = blockIdx.y, d = threadIdx.x;
    const float* pp = part + ((size_t) h * rows + i) * S * (kDfHd + 2);
    float M = -INFINITY;
    for (int s = 0; s < S; ++s) M = fmaxf(M, pp[(size_t) s * (kDfHd + 2)]);
    float L = 0.0f, a = 0.0f;
    if (M != -INFINITY)
        for (int s = 0; s < S; ++s) {
            const float* q = pp + (size_t) s * (kDfHd + 2);
            if (q[0] == -INFINITY) continue;
            const float f = __expf(q[0] - M);
            L += f * q[1];
            a += f * q[2 + d];
        }
    out[((size_t) i * n_head + h) * kDfHd + d] = L > 0.0f ? a / L : 0.0f;
}
__device__ __forceinline__ bool df_before(float v, int i, float bv, int bi) { return v > bv || (v == bv && i < bi); }
__device__ __forceinline__ bool df_after(float v, int i, float lv, int li) { return v < lv || (v == lv && i > li); }
// the top k of each row (rows ld apart, n valid): each of kDfSlices blocks its slice's top k, then a warp a row merges
__global__ void __launch_bounds__(256) df_topk_part_kernel(const float* x, int ld, int n, int k, int slice, int* part_i,
                                                           float* part_v) {
    extern __shared__ float xs[];
    __shared__ float bv[8];
    __shared__ int bi[8];
    __shared__ float last_v;
    __shared__ int last_i;
    const int lo = blockIdx.x * slice, len = max(0, min(n - lo, slice));
    const float* xr = x + (size_t) blockIdx.y * ld + lo;
    for (int i = threadIdx.x; i < len; i += blockDim.x) xs[i] = xr[i];
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = (int) (blockDim.x >> 5);
    if (threadIdx.x == 0) last_v = INFINITY, last_i = -1;
    __syncthreads();
    const size_t o = ((size_t) blockIdx.y * gridDim.x + blockIdx.x) * k;
    for (int r = 0; r < k; ++r) {
        const float lv = last_v;
        const int li = last_i;
        float v = -INFINITY;
        int vi = 0x7fffffff;
        for (int i = threadIdx.x; i < len; i += blockDim.x) {
            const float y = xs[i];
            if (df_after(y, lo + i, lv, li) && df_before(y, lo + i, v, vi)) v = y, vi = lo + i;
        }
#pragma unroll
        for (int dd = 16; dd > 0; dd >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, v, dd);
            const int oi = __shfl_xor_sync(0xffffffffu, vi, dd);
            if (df_before(ov, oi, v, vi)) v = ov, vi = oi;
        }
        if (lane == 0) bv[w] = v, bi[w] = vi;
        __syncthreads();
        if (threadIdx.x == 0) {
            float b = bv[0];
            int bj = bi[0];
            for (int j = 1; j < nw; ++j)
                if (df_before(bv[j], bi[j], b, bj)) b = bv[j], bj = bi[j];
            part_i[o + r] = bj, part_v[o + r] = b;
            last_v = b, last_i = bj;
        }
        __syncthreads();
    }
}
__global__ void __launch_bounds__(32) df_topk_merge_kernel(const int* part_i, const float* part_v, int k, int* ids,
                                                           float* vals) {
    extern __shared__ float cv[];
    const int c = kDfSlices * k;
    int* ci = (int*) (cv + c);
    const size_t o = (size_t) blockIdx.x * c;
    for (int j = threadIdx.x; j < c; j += 32) cv[j] = part_v[o + j], ci[j] = part_i[o + j];
    __syncwarp();
    float lv = INFINITY;
    int li = -1;
    for (int r = 0; r < k; ++r) {
        float v = -INFINITY;
        int vi = 0x7fffffff;
        for (int j = threadIdx.x; j < c; j += 32)
            if (df_after(cv[j], ci[j], lv, li) && df_before(cv[j], ci[j], v, vi)) v = cv[j], vi = ci[j];
#pragma unroll
        for (int dd = 16; dd > 0; dd >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, v, dd);
            const int oi = __shfl_xor_sync(0xffffffffu, vi, dd);
            if (df_before(ov, oi, v, vi)) v = ov, vi = oi;
        }
        if (threadIdx.x == 0) ids[(size_t) blockIdx.x * k + r] = vi, vals[(size_t) blockIdx.x * k + r] = v;
        lv = v, li = vi;
    }
}
__device__ __forceinline__ float df_bf(const uint16_t* t, size_t i) { return __uint_as_float((unsigned) t[i] << 16); }
// the selector's greedy walk over the mask rows 0 .. n-1: `rank` threads (BF16 tables [V][rank])
__global__ void df_walk_kernel(const int* cand, const float* lg, const float* gate, int k, int rank,
                               const uint16_t* prev_tab, const uint16_t* next_tab, int anchor, int n, int* tok,
                               float* conf, const int* p_dev = nullptr) {
    __shared__ float as[1024];
    __shared__ float sv[kDfTopKMax];
    __shared__ int pred;
    const int r = threadIdx.x, lane = r & 31, w = r >> 5, nw = (int) (blockDim.x >> 5);
    if (r == 0) pred = p_dev ? p_dev[1] : anchor;
    __syncthreads();
    for (int i = 0; i < n; ++i) {
        as[r] = df_bf(prev_tab, (size_t) pred * rank + r) * gate[(size_t) i * rank + r];
        __syncthreads();
        for (int j = w; j < k; j += nw) {
            const int c = cand[(size_t) i * k + j];
            float t = 0.0f;
            for (int e = lane; e < rank; e += 32) t += as[e] * df_bf(next_tab, (size_t) c * rank + e);
            t = df_warp_sum(t);
            if (lane == 0) sv[j] = lg[(size_t) i * k + j] + t;
        }
        __syncthreads();
        if (r == 0) {
            int b = 0;
            for (int j = 1; j < k; ++j)
                if (sv[j] > sv[b]) b = j;
            float z = 0.0f;
            for (int j = 0; j < k; ++j) z += __expf(sv[j] - sv[b]);
            tok[i] = cand[(size_t) i * k + b];
            conf[i] = z > 0.0f ? 1.0f / z : 0.0f;
            pred = tok[i];
        }
        __syncthreads();
    }
}
__global__ void df_silu_mul_f32_kernel(float* g, const float* u, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float x = g[i];
        g[i] = x / (1.0f + __expf(-x)) * u[i];
    }
}
// Fused Q+K+V BF16 GEMV for DFlash2 attention: 1 launch instead of 3, reads x once per output row
template <int T>
__global__ void __launch_bounds__(256) df_gemv_qkv_kernel(const uint16_t* __restrict__ Wq,
                                                          const uint16_t* __restrict__ Wk,
                                                          const uint16_t* __restrict__ Wv, int qd, int kvd, int K,
                                                          const float* __restrict__ x, float* __restrict__ yq,
                                                          float* __restrict__ yk, float* __restrict__ yv) {
    const int g = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    const int tot = qd + 2 * kvd;
    if (g >= tot) return;
    const uint16_t* W;
    float* y;
    int n, ldy;
    if (g < qd) {
        W = Wq; y = yq; n = g; ldy = qd;
    } else if (g < qd + kvd) {
        W = Wk; y = yk; n = g - qd; ldy = kvd;
    } else {
        W = Wv; y = yv; n = g - qd - kvd; ldy = kvd;
    }
    const uint4* w = (const uint4*) (W + (size_t) n * K);
    float acc[T];
#pragma unroll
    for (int t = 0; t < T; ++t) acc[t] = 0.0f;
    for (int i = lane; i < K / 8; i += 32) {
        const uint4 q = __ldg(w + i);
        const uint32_t u[4] = {q.x, q.y, q.z, q.w};
        float wf[8];
#pragma unroll
        for (int j = 0; j < 4; ++j) wf[2 * j] = __uint_as_float(u[j] << 16), wf[2 * j + 1] = __uint_as_float(u[j] & 0xFFFF0000u);
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const float4 a = __ldg((const float4*) (x + (size_t) t * K) + 2 * i);
            const float4 b = __ldg((const float4*) (x + (size_t) t * K) + 2 * i + 1);
            acc[t] += wf[0] * a.x + wf[1] * a.y + wf[2] * a.z + wf[3] * a.w + wf[4] * b.x + wf[5] * b.y + wf[6] * b.z +
                      wf[7] * b.w;
        }
    }
#pragma unroll
    for (int t = 0; t < T; ++t) {
        const float v = df_warp_sum(acc[t]);
        if (lane == 0) y[(size_t) t * ldy + n] = v;
    }
}
void df_mv_qkv(const uint16_t* Wq, const uint16_t* Wk, const uint16_t* Wv, int qd, int kvd, int K, const float* x,
               int T, float* yq, float* yk, float* yv, cudaStream_t s) {
    const dim3 g((unsigned) ((qd + 2 * kvd + 7) / 8)), b(256);
    switch (T) {
        case 1: df_gemv_qkv_kernel<1><<<g, b, 0, s>>>(Wq, Wk, Wv, qd, kvd, K, x, yq, yk, yv); break;
        case 2: df_gemv_qkv_kernel<2><<<g, b, 0, s>>>(Wq, Wk, Wv, qd, kvd, K, x, yq, yk, yv); break;
        case 3: df_gemv_qkv_kernel<3><<<g, b, 0, s>>>(Wq, Wk, Wv, qd, kvd, K, x, yq, yk, yv); break;
        case 4: df_gemv_qkv_kernel<4><<<g, b, 0, s>>>(Wq, Wk, Wv, qd, kvd, K, x, yq, yk, yv); break;
        case 5: df_gemv_qkv_kernel<5><<<g, b, 0, s>>>(Wq, Wk, Wv, qd, kvd, K, x, yq, yk, yv); break;
        case 6: df_gemv_qkv_kernel<6><<<g, b, 0, s>>>(Wq, Wk, Wv, qd, kvd, K, x, yq, yk, yv); break;
        case 7: df_gemv_qkv_kernel<7><<<g, b, 0, s>>>(Wq, Wk, Wv, qd, kvd, K, x, yq, yk, yv); break;
        default: df_gemv_qkv_kernel<8><<<g, b, 0, s>>>(Wq, Wk, Wv, qd, kvd, K, x, yq, yk, yv); break;
    }
}
// Fused gate + up + SiLU for DFlash2 MLP: reads x once, eliminates up buffer traffic and 2 launches per layer
template <int T>
__global__ void __launch_bounds__(256) df_gemv_gu_silu_kernel(const uint16_t* __restrict__ Wg,
                                                              const uint16_t* __restrict__ Wu, int N, int K,
                                                              const float* __restrict__ x, float* __restrict__ y,
                                                              int ldy) {
    const int n = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (n >= N) return;
    const uint4* wg = (const uint4*) (Wg + (size_t) n * K);
    const uint4* wu = (const uint4*) (Wu + (size_t) n * K);
    float ag[T], au[T];
#pragma unroll
    for (int t = 0; t < T; ++t) ag[t] = 0.0f, au[t] = 0.0f;
    for (int i = lane; i < K / 8; i += 32) {
        const uint4 qg = __ldg(wg + i);
        const uint4 qu = __ldg(wu + i);
        const uint32_t ug[4] = {qg.x, qg.y, qg.z, qg.w};
        const uint32_t uu[4] = {qu.x, qu.y, qu.z, qu.w};
        float wgf[8], wuf[8];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            wgf[2 * j] = __uint_as_float(ug[j] << 16), wgf[2 * j + 1] = __uint_as_float(ug[j] & 0xFFFF0000u);
            wuf[2 * j] = __uint_as_float(uu[j] << 16), wuf[2 * j + 1] = __uint_as_float(uu[j] & 0xFFFF0000u);
        }
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const float4 a = __ldg((const float4*) (x + (size_t) t * K) + 2 * i);
            const float4 b = __ldg((const float4*) (x + (size_t) t * K) + 2 * i + 1);
            ag[t] += wgf[0] * a.x + wgf[1] * a.y + wgf[2] * a.z + wgf[3] * a.w + wgf[4] * b.x + wgf[5] * b.y +
                     wgf[6] * b.z + wgf[7] * b.w;
            au[t] += wuf[0] * a.x + wuf[1] * a.y + wuf[2] * a.z + wuf[3] * a.w + wuf[4] * b.x + wuf[5] * b.y +
                     wuf[6] * b.z + wuf[7] * b.w;
        }
    }
#pragma unroll
    for (int t = 0; t < T; ++t) {
        const float vg = df_warp_sum(ag[t]);
        const float vu = df_warp_sum(au[t]);
        if (lane == 0) y[(size_t) t * ldy + n] = (vg / (1.0f + __expf(-vg))) * vu;
    }
}
__global__ void df_init_h_kernel(const float* __restrict__ anchor_h, const float* __restrict__ mask_h, int E, int B,
                                 float* __restrict__ h) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= E) return;
    h[i] = anchor_h[i];
    const float mv = mask_h[i];
    for (int t = 1; t < B; ++t) h[(size_t) t * E + i] = mv;
}
void df_mv_gu_silu(const uint16_t* Wg, const uint16_t* Wu, int N, int K, const float* x, int T, float* y, int ldy,
                   cudaStream_t s) {
    const dim3 g((unsigned) ((N + 7) / 8)), b(256);
    switch (T) {
        case 1: df_gemv_gu_silu_kernel<1><<<g, b, 0, s>>>(Wg, Wu, N, K, x, y, ldy); break;
        case 2: df_gemv_gu_silu_kernel<2><<<g, b, 0, s>>>(Wg, Wu, N, K, x, y, ldy); break;
        case 3: df_gemv_gu_silu_kernel<3><<<g, b, 0, s>>>(Wg, Wu, N, K, x, y, ldy); break;
        case 4: df_gemv_gu_silu_kernel<4><<<g, b, 0, s>>>(Wg, Wu, N, K, x, y, ldy); break;
        case 5: df_gemv_gu_silu_kernel<5><<<g, b, 0, s>>>(Wg, Wu, N, K, x, y, ldy); break;
        case 6: df_gemv_gu_silu_kernel<6><<<g, b, 0, s>>>(Wg, Wu, N, K, x, y, ldy); break;
        case 7: df_gemv_gu_silu_kernel<7><<<g, b, 0, s>>>(Wg, Wu, N, K, x, y, ldy); break;
        default: df_gemv_gu_silu_kernel<8><<<g, b, 0, s>>>(Wg, Wu, N, K, x, y, ldy); break;
    }
}
// IK2_DF_GEMV=0: the drafting step's products through hipBLAS (BF16 inputs) as before
bool df_gemv_on() {
    static const bool on = !(getenv("IK2_DF_GEMV") && !atoi(getenv("IK2_DF_GEMV")));
    return on;
}
void df_mv(const uint16_t* W, int N, int K, const float* x, int T, float* y, int ldy, cudaStream_t s) {
    const dim3 g((unsigned) ((N + 7) / 8)), b(256);
    switch (T) {
        case 1: df_gemv_kernel<1><<<g, b, 0, s>>>(W, N, K, x, y, ldy); break;
        case 2: df_gemv_kernel<2><<<g, b, 0, s>>>(W, N, K, x, y, ldy); break;
        case 3: df_gemv_kernel<3><<<g, b, 0, s>>>(W, N, K, x, y, ldy); break;
        case 4: df_gemv_kernel<4><<<g, b, 0, s>>>(W, N, K, x, y, ldy); break;
        case 5: df_gemv_kernel<5><<<g, b, 0, s>>>(W, N, K, x, y, ldy); break;
        case 6: df_gemv_kernel<6><<<g, b, 0, s>>>(W, N, K, x, y, ldy); break;
        case 7: df_gemv_kernel<7><<<g, b, 0, s>>>(W, N, K, x, y, ldy); break;
        default: df_gemv_kernel<8><<<g, b, 0, s>>>(W, N, K, x, y, ldy); break;
    }
}
}  // namespace

struct Df {
    int E = 0, L = 0, H = 0, KV = 0, F = 0, block = 8, taps = 2, group = 16, rank = 256, top_k = 16, window = 2048;
    int K = 4, ring = 0, cdyn = 0, mask_tok = -1;
    float eps = 1e-6f, theta = 1e4f;
    struct Ly {
        float *in_norm, *post_norm, *q_norm, *k_norm, *attn_base, *mlp_base;
        uint16_t *wq, *wk, *wv, *wo, *wac, *wmc, *wg, *wu, *wd;   // BF16 [out][in]
    };
    std::vector<Ly> Ls;
    uint16_t *fc, *sel_hidden, *sel_prev, *sel_next;
    float *hidden_norm, *norm;
    __half *Kr, *Vr;
    int* kv_pos;
    uint16_t *feat16, *x16, *act16;
    float *g, *gn, *kc, *vc, *h, *x, *xc, *cbuf, *q, *kb, *vb, *a, *o, *gt, *up, *sg, *sel_lg, *part_lg, *conf;
    float* attn_part = nullptr;   // the split attention's partials
    float* featf = nullptr;       // F32 taps of <= kBlock context rows (the small writes)
    int *sel_id, *part_id, *tok;
    float* mask_h = nullptr;
    float* conf_h = nullptr;
    int* tok_h = nullptr;
    int* d_params = nullptr;   // [0] = P, [1] = anchor (for HIP Graph capture)
    int* h_params = nullptr;
    cudaGraphExec_t graph_exec[2] = {nullptr, nullptr};   // 0: nk<=256 (single), 1: nk>256 (split S=16)
    int graph_n[2] = {0, 0}, graph_nr[2] = {0, 0}, graph_nv[2] = {0, 0};
};

namespace {
bool is_dflash2(const std::string& path, std::string& st_path, std::string& cfg) {
    std::string dir = path;
    if (path.size() > 12 && path.substr(path.size() - 12) == ".safetensors") {
        const size_t sl = dir.find_last_of("/\\");
        dir = sl == std::string::npos ? "." : dir.substr(0, sl);
    }
    FILE* f = std::fopen((dir + "/config.json").c_str(), "rb");
    if (!f) return false;
    std::string s;
    char buf[4096];
    size_t n;
    while ((n = std::fread(buf, 1, sizeof buf, f)) > 0) s.append(buf, n);
    std::fclose(f);
    if (s.find("DFlash2DraftModel") == std::string::npos) return false;
    cfg = s;
    st_path = dir + "/model.safetensors";
    return true;
}
double cfg_num(const std::string& s, const char* key, double dflt) {
    const size_t a = s.find(std::string("\"") + key + "\"");
    if (a == std::string::npos) return dflt;
    const char* p = s.c_str() + s.find(':', a) + 1;
    while (*p == ' ' || *p == '\n' || *p == '\r' || *p == '\t') ++p;
    if (*p == 'n') return dflt;   // null
    return std::strtod(p, nullptr);
}
std::vector<int> cfg_ints(const std::string& s, const char* key) {
    std::vector<int> v;
    const size_t a = s.find(std::string("\"") + key + "\"");
    if (a == std::string::npos) return v;
    const size_t b0 = s.find('[', a), b1 = s.find(']', b0);
    const std::string list = s.substr(b0 + 1, b1 - b0 - 1);
    for (const char* p = list.c_str(); *p;) {
        while (*p == ' ' || *p == ',' || *p == '\n' || *p == '\r' || *p == '\t') ++p;
        if (!*p) break;
        v.push_back((int) std::strtol(p, (char**) &p, 10));
    }
    return v;
}

Drafter* df_load(const std::string& st_path, const std::string& cfg, int C, int ctx, cublasHandle_t blas,
                 cudaStream_t s) {
    const StFile f = st_open(st_path);
    auto* d = new Drafter;
    d->C = C, d->ctx = ctx, d->blas = blas, d->s = s, d->taps = 4;
    auto* m = new Df;
    d->df = m;
    m->E = (int) cfg_num(cfg, "hidden_size", 0);
    if (m->E != C)
        throw std::runtime_error("drafter (DFlash2): hidden size " + std::to_string(m->E) + ", the target's " +
                                 std::to_string(C));
    m->L = (int) cfg_num(cfg, "num_hidden_layers", 0);
    m->H = (int) cfg_num(cfg, "num_attention_heads", 0);
    m->KV = (int) cfg_num(cfg, "num_key_value_heads", 0);
    m->F = (int) cfg_num(cfg, "intermediate_size", 0);
    m->eps = (float) cfg_num(cfg, "rms_norm_eps", 1e-6);
    m->theta = (float) cfg_num(cfg, "rope_theta", 1e4);
    m->window = (int) cfg_num(cfg, "sliding_window", 2048);
    m->block = (int) cfg_num(cfg, "block_size", 8);
    m->taps = (int) cfg_num(cfg, "conv_kernel_size", 2);
    m->group = (int) cfg_num(cfg, "conv_group_size", 16);
    m->rank = (int) cfg_num(cfg, "selector_rank", 256);
    m->top_k = (int) cfg_num(cfg, "selector_top_k", 16);
    m->mask_tok = (int) cfg_num(cfg, "mask_token_id", -1);
    const auto tl = cfg_ints(cfg, "target_layer_ids");
    m->K = (int) tl.size();
    if ((int) cfg_num(cfg, "head_dim", 128) != kDfHd || m->block != kBlock || m->K != 4 || m->top_k > kDfTopKMax ||
        m->rank > 1024 || m->rank % 32 || m->mask_tok < 0 || m->E % m->group || m->H % m->KV)
        throw std::runtime_error("drafter (DFlash2): an unsupported geometry (head 128, block 8, 4 target layers, "
                                 "top k <= 32, rank <= 1024)");
    if (tl != std::vector<int>{5, 23, 41, 48})
        throw std::runtime_error("drafter (DFlash2): target layers other than 5, 23, 41, 48 (this engine's taps)");
    const int E = m->E, qd = m->H * kDfHd, kvd = m->KV * kDfHd, Kx = m->K * E;
    m->cdyn = 2 * m->taps * (E / m->group);
    m->ring = m->window + 2 * kBlock;
    const auto bf_up = [&](const std::string& n, const std::vector<int64_t>& sh) { return up16(d, st_bf16(f, n, sh)); };
    const auto f_up = [&](const std::string& n, const std::vector<int64_t>& sh) { return up32(d, st_bf16(f, n, sh)); };
    m->fc = bf_up("fc.weight", {E, Kx});
    m->hidden_norm = f_up("hidden_norm.weight", {E});
    m->norm = f_up("norm.weight", {E});
    m->sel_hidden = bf_up("candidate_selector.hidden_projection.weight", {m->rank, E});
    {
        auto it = f.t.find("candidate_selector.predecessor_codebook");
        if (it == f.t.end() || it->second.shape.size() != 2)
            throw std::runtime_error("drafter (DFlash2): no candidate selector tables");
        d->V = (int) it->second.shape[0];
    }
    m->sel_prev = bf_up("candidate_selector.predecessor_codebook", {d->V, m->rank});
    m->sel_next = bf_up("candidate_selector.successor_codebook", {d->V, m->rank});
    m->Ls.resize((size_t) m->L);
    for (int i = 0; i < m->L; ++i) {
        auto& l = m->Ls[(size_t) i];
        const std::string b = "layers." + std::to_string(i) + ".";
        l.in_norm = f_up(b + "input_layernorm.weight", {E});
        l.post_norm = f_up(b + "post_attention_layernorm.weight", {E});
        l.q_norm = f_up(b + "self_attn.q_norm.weight", {kDfHd});
        l.k_norm = f_up(b + "self_attn.k_norm.weight", {kDfHd});
        l.attn_base = f_up(b + "attention_conv.base_kernel", {2, m->taps, E});
        l.mlp_base = f_up(b + "mlp_conv.base_kernel", {2, m->taps, E});
        l.wac = bf_up(b + "attention_conv.kernel_projection.weight", {m->cdyn, E});
        l.wmc = bf_up(b + "mlp_conv.kernel_projection.weight", {m->cdyn, E});
        l.wq = bf_up(b + "self_attn.q_proj.weight", {qd, E});
        l.wk = bf_up(b + "self_attn.k_proj.weight", {kvd, E});
        l.wv = bf_up(b + "self_attn.v_proj.weight", {kvd, E});
        l.wo = bf_up(b + "self_attn.o_proj.weight", {E, qd});
        l.wg = bf_up(b + "mlp.gate_proj.weight", {m->F, E});
        l.wu = bf_up(b + "mlp.up_proj.weight", {m->F, E});
        l.wd = bf_up(b + "mlp.down_proj.weight", {E, m->F});
    }
    const size_t rk = (size_t) m->L * m->ring * kvd;
    m->Kr = (__half*) dalloc<uint16_t>(rk), m->Vr = (__half*) dalloc<uint16_t>(rk);
    m->kv_pos = dalloc<int>(m->ring);
    cu(cudaMemset(m->kv_pos, 0xff, (size_t) m->ring * 4), "kv_pos");
    d->vram += rk * 4 + (size_t) m->ring * 4;
    const int B = kBlock, R = kDfInj;
    m->feat16 = dalloc<uint16_t>((size_t) R * Kx);
    m->g = dalloc<float>((size_t) R * E), m->gn = dalloc<float>((size_t) R * E);
    m->x16 = dalloc<uint16_t>((size_t) std::max(R * E, B * std::max(qd, m->F)));
    m->kc = dalloc<float>((size_t) R * kvd), m->vc = dalloc<float>((size_t) R * kvd);
    m->h = dalloc<float>((size_t) B * E), m->x = dalloc<float>((size_t) B * E), m->xc = dalloc<float>((size_t) B * E);
    m->cbuf = dalloc<float>((size_t) B * m->cdyn);
    m->q = dalloc<float>((size_t) B * qd), m->a = dalloc<float>((size_t) B * qd);
    m->kb = dalloc<float>((size_t) B * kvd), m->vb = dalloc<float>((size_t) B * kvd);
    m->o = dalloc<float>((size_t) B * E);
    m->gt = dalloc<float>((size_t) B * m->F), m->up = dalloc<float>((size_t) B * m->F);
    m->act16 = dalloc<uint16_t>((size_t) B * m->F);
    m->sg = dalloc<float>((size_t) B * m->rank);
    m->sel_lg = dalloc<float>((size_t) B * m->top_k), m->sel_id = dalloc<int>((size_t) B * m->top_k);
    m->part_lg = dalloc<float>((size_t) B * kDfSlices * m->top_k);
    m->part_id = dalloc<int>((size_t) B * kDfSlices * m->top_k);
    m->tok = dalloc<int>(B), m->conf = dalloc<float>(B);
    m->attn_part = dalloc<float>((size_t) m->H * B * 16 * (kDfHd + 2));
    m->featf = dalloc<float>((size_t) B * Kx);
    cu(cudaHostAlloc(&m->tok_h, B * sizeof(int), cudaHostAllocDefault), "tok_h");
    cu(cudaHostAlloc(&m->conf_h, B * sizeof(float), cudaHostAllocDefault), "conf_h");
    m->d_params = dalloc<int>(2);
    cu(cudaHostAlloc(&m->h_params, 2 * sizeof(int), cudaHostAllocDefault), "df_params");
    d->x16 = (__half*) dalloc<uint16_t>((size_t) B * E);
    std::fprintf(stderr,
                 "drafter: DFlash2, %d layers, hidden %d, %d heads (%d kv), block %d, window %d, selector top-%d rank "
                 "%d, mask token %d\n",
                 m->L, E, m->H, m->KV, m->block, m->window, m->top_k, m->rank, m->mask_tok);
    return d;
}

void df_write_context(Drafter* d, const float* taps, int ld, int r0, int n_rows, int pos0) {
    Df* m = d->df;
    const int E = m->E, kvd = m->KV * kDfHd, Kx = m->K * E;
    if (n_rows > m->window) {   // (only the window's last positions are read)
        const int skip = n_rows - m->window;
        r0 += skip, pos0 += skip, n_rows = m->window;
    }
    for (int a = 0; a < n_rows;) {
        const int n = std::min(kDfInj, n_rows - a);
        // (a step's few rows: the BF16 GEMV on F32 inputs - hipBLAS's launches cost more than such small products;
        //  the prompt's rows: hipBLAS.  IK2_DF_GEMV=0: hipBLAS always)
        const bool small = n <= kBlock && df_gemv_on();
        if (small) {
            df_concat_f32_kernel<<<dim3(64, (unsigned) n), 256, 0, d->s>>>(taps, (size_t) ld * E, r0 + a, m->K, E, m->featf);
            df_mv(m->fc, E, Kx, m->featf, n, m->g, E, d->s);
        } else {
            df_concat_kernel<<<dim3(64, (unsigned) n), 256, 0, d->s>>>(taps, (size_t) ld * E, r0 + a, m->K, E, m->feat16);
            gemm_bf(d, m->fc, E, Kx, m->feat16, n, m->g, E);
        }
        df_rms_kernel<<<n, 256, 0, d->s>>>(m->g, m->hidden_norm, m->eps, E, m->gn);
        if (!small) k::to_bf16(m->gn, (size_t) n * E, m->x16, d->s);
        for (int il = 0; il < m->L; ++il) {
            const auto& l = m->Ls[(size_t) il];
            if (small) {
                df_mv(l.wk, kvd, E, m->gn, n, m->kc, kvd, d->s);
                df_mv(l.wv, kvd, E, m->gn, n, m->vc, kvd, d->s);
            } else {
                gemm_bf(d, l.wk, kvd, E, m->x16, n, m->kc, kvd);
                gemm_bf(d, l.wv, kvd, E, m->x16, n, m->vc, kvd);
            }
            df_head_norm_rope_kernel<<<dim3(m->KV, n), kDfHd / 2, 0, d->s>>>(m->kc, m->KV, l.k_norm, m->eps, pos0 + a,
                                                                              m->theta);
            const size_t lay = (size_t) il * m->ring * kvd;
            // (the slot's position: one table for all the layers - written with the last layer's rows)
            df_kv_store_kernel<<<n, 256, 0, d->s>>>(m->kc, m->vc, kvd, pos0 + a, m->ring, m->Kr + lay, m->Vr + lay,
                                                    il == m->L - 1 ? m->kv_pos : nullptr);
        }
        a += n;
    }
}

void df_propose(Drafter* d, int anchor, const float* anchor_h, int P, int n_rows, int n_vocab, int* out,
                int proposals) {
    Df* m = d->df;
    const int n = std::min(proposals, kBlock - 1), B = n + 1, E = m->E, qd = m->H * kDfHd, kvd = m->KV * kDfHd,
              cd = m->cdyn;
    if (n < 1) return;
    if (!m->mask_h) throw std::runtime_error("drafter (DFlash2): no mask row (set_mask_row)");
    df_init_h_kernel<<<(E + 255) / 256, 256, 0, d->s>>>(anchor_h, m->mask_h, E, B, m->h);
    const float scale = 1.0f / std::sqrt((float) kDfHd);
    const int lo0 = std::max(0, P - m->window + 1);
    const size_t smem = (size_t) (P - lo0 + B) * sizeof(float);
    (void) cudaGetLastError();   // (the window's scores: at most (window + block) floats, ~8 KiB - no attribute needed)
    const int nb = (B * E + 255) / 256;
    const bool gv = df_gemv_on();
    static const bool split = !(getenv("IK2_DF_ATTN_SPLIT") && !atoi(getenv("IK2_DF_ATTN_SPLIT")));
    static const bool use_graph = !(getenv("IK2_DF_GRAPH") && !atoi(getenv("IK2_DF_GRAPH")));
    const int nk = P - lo0 + B;
    const bool can_graph = use_graph && gv && (split || nk <= 256);
    const int gmode = (split && nk > 256) ? 1 : 0;

    // y = x . W^T for the block's float rows
    const auto prod = [&](const uint16_t* W, int N, int K, const float* x, int T, float* y, int ldy) {
        if (gv) return df_mv(W, N, K, x, T, y, ldy, d->s);
        k::to_bf16(x, (size_t) T * K, m->x16, d->s);
        gemm_bf(d, W, N, K, m->x16, T, y, ldy);
    };
    static const bool fuse_rms_env = (getenv("IK2_DF_FUSE_RMS") && atoi(getenv("IK2_DF_FUSE_RMS")));
    const bool fuse_rms = fuse_rms_env && (E % 4 == 0) && (m->group % 4 == 0);
    const auto emit_body = [&](const int* p_dev, bool force_split, size_t attn_smem) {
        for (int il = 0; il < m->L; ++il) {
            const auto& l = m->Ls[(size_t) il];
            if (!fuse_rms || il == 0)
                df_rms_kernel<<<B, 256, 0, d->s>>>(m->h, l.in_norm, m->eps, E, m->x);
            prod(l.wac, cd, E, m->x, B, m->cbuf, cd);
            if (fuse_rms)
                df_conv_kernel_f4<<<B, 256, 0, d->s>>>(m->x, m->cbuf, cd, l.attn_base, 0, E, m->taps, m->group, m->xc);
            else
                df_conv_kernel<<<B, 256, 0, d->s>>>(m->x, m->cbuf, cd, l.attn_base, 0, E, m->taps, m->group, m->xc);
            if (gv) {
                df_mv_qkv(l.wq, l.wk, l.wv, qd, kvd, E, m->xc, B, m->q, m->kb, m->vb, d->s);
            } else {
                prod(l.wq, qd, E, m->xc, B, m->q, qd);
                prod(l.wk, kvd, E, m->xc, B, m->kb, kvd);
                prod(l.wv, kvd, E, m->xc, B, m->vb, kvd);
            }
            df_head_norm_rope_kernel<<<dim3(m->H, B), kDfHd / 2, 0, d->s>>>(m->q, m->H, l.q_norm, m->eps, P, m->theta,
                                                                            p_dev);
            df_head_norm_rope_kernel<<<dim3(m->KV, B), kDfHd / 2, 0, d->s>>>(m->kb, m->KV, l.k_norm, m->eps, P,
                                                                             m->theta, p_dev);
            const size_t lay = (size_t) il * m->ring * kvd;
            if (force_split) {
                const int S = p_dev ? 16 : std::min(16, (nk + 255) / 256);
                const int per = (nk + S - 1) / S;
                df_attn_split_kernel<<<dim3(m->H, B, S), kDfHd, 0, d->s>>>(m->q, m->Kr + lay, m->Vr + lay, m->kv_pos,
                                                                           m->kb, m->vb, B, m->H, m->KV, P, m->ring,
                                                                           m->window, scale, per, m->attn_part, p_dev);
                df_attn_merge_kernel<<<dim3(m->H, B), kDfHd, 0, d->s>>>(m->attn_part, B, m->H, S, m->a);
            } else {
                df_attn_kernel<<<dim3(m->H, B), kDfHd, attn_smem, d->s>>>(m->q, m->Kr + lay, m->Vr + lay, m->kv_pos,
                                                                          m->kb, m->vb, B, m->H, m->KV, P, m->ring,
                                                                          m->window, scale, m->a, p_dev);
            }
            prod(l.wo, E, qd, m->a, B, m->o, E);
            if (fuse_rms) {
                df_conv_add_rms_kernel<<<B, 256, 0, d->s>>>(m->o, m->cbuf, cd, l.attn_base, 1, E, m->taps, m->group,
                                                            m->h, l.post_norm, m->eps, m->x, 0);
            } else {
                df_conv_add_kernel<<<B, 256, 0, d->s>>>(m->o, m->cbuf, cd, l.attn_base, 1, E, m->taps, m->group, m->h);
                df_rms_kernel<<<B, 256, 0, d->s>>>(m->h, l.post_norm, m->eps, E, m->x);
            }
            prod(l.wmc, cd, E, m->x, B, m->cbuf, cd);
            if (fuse_rms)
                df_conv_kernel_f4<<<B, 256, 0, d->s>>>(m->x, m->cbuf, cd, l.mlp_base, 0, E, m->taps, m->group, m->xc);
            else
                df_conv_kernel<<<B, 256, 0, d->s>>>(m->x, m->cbuf, cd, l.mlp_base, 0, E, m->taps, m->group, m->xc);
            if (gv) {
                df_mv_gu_silu(l.wg, l.wu, m->F, E, m->xc, B, m->gt, m->F, d->s);
                df_mv(l.wd, E, m->F, m->gt, B, m->o, E, d->s);
            } else {
                prod(l.wg, m->F, E, m->xc, B, m->gt, m->F);
                prod(l.wu, m->F, E, m->xc, B, m->up, m->F);
                df_silu_mul_kernel<<<(B * m->F + 255) / 256, 256, 0, d->s>>>(m->gt, m->up, B * m->F, m->act16);
                gemm_bf(d, l.wd, E, m->F, m->act16, B, m->o, E);
            }
            if (fuse_rms) {
                const bool last = (il + 1 == m->L);
                const float* nw = last ? m->norm : m->Ls[(size_t) (il + 1)].in_norm;
                df_conv_add_rms_kernel<<<B, 256, 0, d->s>>>(m->o, m->cbuf, cd, l.mlp_base, 1, E, m->taps, m->group,
                                                            m->h, nw, m->eps, m->x, last ? 1 : 0);
            } else {
                df_conv_add_kernel<<<B, 256, 0, d->s>>>(m->o, m->cbuf, cd, l.mlp_base, 1, E, m->taps, m->group, m->h);
            }
        }
        // the mask rows' final norm, the target's head, the selector's gate, the candidates and the walk
        if (!fuse_rms)
            df_rms_kernel<<<n, 256, 0, d->s>>>(m->h + E, m->norm, m->eps, E, m->x);
        k::to_f16(m->x, (size_t) n * E, (uint16_t*) d->x16, d->s);
        if (d->head_raw)
            k::mv_blocks_multi(d->head_type, d->head_raw, n_rows, E, (const uint16_t*) d->x16, n, d->base, n_rows,
                               d->s);
        else if (d->head_q8)
            k::q8_tile(d->head_q8, d->head_q8d, n_rows, E, (const uint16_t*) d->x16, n, d->base, n_rows, d->s);
        else
            throw std::runtime_error("drafter (DFlash2): the target's head is neither its GGUF blocks nor planar Q8_0");
        prod(m->sel_hidden, m->rank, E, m->x, n, m->sg, m->rank);
        const int V = std::min(n_vocab, d->V);
        const int slice = (V + kDfSlices - 1) / kDfSlices;
        df_topk_part_kernel<<<dim3(kDfSlices, (unsigned) n), 256, (size_t) slice * 4, d->s>>>(
            d->base, n_rows, V, m->top_k, slice, m->part_id, m->part_lg);
        df_topk_merge_kernel<<<n, 32, (size_t) kDfSlices * m->top_k * 8, d->s>>>(m->part_id, m->part_lg, m->top_k,
                                                                                m->sel_id, m->sel_lg);
        df_walk_kernel<<<1, m->rank, 0, d->s>>>(m->sel_id, m->sel_lg, m->sg, m->top_k, m->rank, m->sel_prev,
                                                m->sel_next, anchor, n, m->tok, m->conf, p_dev);
        cu(cudaMemcpyAsync(m->tok_h, m->tok, (size_t) n * 4, cudaMemcpyDeviceToHost, d->s), "tokens");
        cu(cudaMemcpyAsync(m->conf_h, m->conf, (size_t) n * 4, cudaMemcpyDeviceToHost, d->s), "conf");
    };

    if (can_graph) {
        m->h_params[0] = P;
        m->h_params[1] = anchor;
        cu(cudaMemcpyAsync(m->d_params, m->h_params, 2 * sizeof(int), cudaMemcpyHostToDevice, d->s), "df params");
        if (!m->graph_exec[gmode] || m->graph_n[gmode] != n || m->graph_nr[gmode] != n_rows ||
            m->graph_nv[gmode] != n_vocab) {
            if (m->graph_exec[gmode]) {
                (void) cudaGraphExecDestroy(m->graph_exec[gmode]);
                m->graph_exec[gmode] = nullptr;
            }
            cudaGraph_t gr = nullptr;
#ifdef IK2_HIP
            cu(cudaStreamBeginCapture(d->s, hipStreamCaptureModeRelaxed), "df graph begin");
#else
            cu(cudaStreamBeginCapture(d->s, cudaStreamCaptureModeRelaxed), "df graph begin");
#endif
            emit_body(m->d_params, gmode == 1, 264 * sizeof(float));
            cu(cudaStreamEndCapture(d->s, &gr), "df graph end");
            cu(cudaGraphInstantiate(&m->graph_exec[gmode], gr, nullptr, nullptr, 0), "df graph inst");
            (void) cudaGraphDestroy(gr);
            m->graph_n[gmode] = n;
            m->graph_nr[gmode] = n_rows;
            m->graph_nv[gmode] = n_vocab;
        }
        cu(cudaGraphLaunch(m->graph_exec[gmode], d->s), "df graph launch");
    } else {
        emit_body(nullptr, gmode == 1, smem);
    }
    cu(cudaStreamSynchronize(d->s), "propose (DFlash2)");
    std::memcpy(out, m->tok_h, (size_t) n * sizeof(int));
}
}  // namespace

int mask_token(const Drafter* d) { return d->df ? d->df->mask_tok : -1; }
void set_mask_row(Drafter* d, const float* mask_h) {
    if (!d->df) return;
    if (!d->df->mask_h) d->df->mask_h = dalloc<float>(d->C);
    cu(cudaMemcpy(d->df->mask_h, mask_h, (size_t) d->C * 4, cudaMemcpyDeviceToDevice), "mask row");
}
const float* last_conf(const Drafter* d) { return d->df ? d->df->conf_h : nullptr; }
