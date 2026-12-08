// Vision tower of Qwen3-VL (Qwen3.5, Qwen3.6, Qwen4): ViT of 27 blocks, width 1152, 16 heads of 72, MLP 4304 with
// GELU-tanh, 2D RoPE, learned positions interpolated, merger 2×2 → 4608 → GELU → out. The linear layers go through
// qmm_t_nax_f32_bf16 (bf16 weights, half inputs, fp32 outputs); these kernels do the rest. The residual stream and
// every reduction are fp32; half only feeds the matmuls. Reference: mlx-vlm 0.8.3 models/qwen3_vl/vision.py.
// Uses nax_* from qmm_nax.metal (concatenated before this file).

constant constexpr uint VT_TG = 256, VT_NSG = VT_TG / 32;

// A half input of a matmul, optionally compensated: o[i] = half(v) and, when `lo` ≠ 0, o[lo + i] = half(v − o[i])
// (the matmul then runs twice, hi and lo, accumulating: ~22 bits of the fp32 value instead of 11).
inline void vt_store(device half* o, size_t i, float v, uint lo) {
    const half hi = half(v);
    o[i] = hi;
    if (lo) o[lo + i] = half(v - float(hi));
}
// Attention head dimension padded to 80 (5 fragments of 16 dimensions; VisionTower.headPad); 72 real, the rest zeros.
constant constexpr uint VT_HDP = 80;
// Simdgroups (of 16 queries each) per vt_attn threadgroup (VisionTower.attnSimdgroups).
constant constexpr uint VT_ASG = 8;

// ---------------------------------------------------------------------------------------------------------------
// LayerNorm with bias over D (eps), fp32 in, half out: o[r, i] = (x − μ)·rsqrt(σ² + eps)·w + b. Grid (rows), VT_TG
// threads. The variance is the mean of (x − μ)², as mlx's LayerNorm.
struct VtNormParams { uint D; float eps; uint ldx; uint ldo; uint rows; uint lo; };

[[kernel]] void vt_layernorm(const device float*   x [[buffer(0)]],
                             const device bfloat*  w [[buffer(1)]],
                             const device bfloat*  b [[buffer(2)]],
                             device half*          o [[buffer(3)]],
                             constant VtNormParams& p [[buffer(4)]],
                             uint r [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]],
                             ushort sg [[simdgroup_index_in_threadgroup]],
                             ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float part[VT_NSG];
    device half* orow = o + size_t(r) * p.ldo;
    if (r >= p.rows) {  // padded rows: zeros (they feed the matmuls)
        for (uint i = tid; i < p.D; i += VT_TG) vt_store(orow, i, 0.0f, p.lo);
        return;
    }
    const device float* xr = x + size_t(r) * p.ldx;
    float s = 0;
    for (uint i = tid; i < p.D; i += VT_TG) s += xr[i];
    s = simd_sum(s);
    if (lane == 0) part[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0;
    for (uint i = 0; i < VT_NSG; i++) tot += part[i];
    const float mu = tot / float(p.D);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float v = 0;
    for (uint i = tid; i < p.D; i += VT_TG) { const float d = xr[i] - mu; v += d * d; }
    v = simd_sum(v);
    if (lane == 0) part[sg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float vt = 0;
    for (uint i = 0; i < VT_NSG; i++) vt += part[i];
    const float rs = rsqrt(vt / float(p.D) + p.eps);
    for (uint i = tid; i < p.D; i += VT_TG) vt_store(orow, i, (xr[i] - mu) * rs * float(w[i]) + float(b[i]), p.lo);
}

// ---------------------------------------------------------------------------------------------------------------
// After a matmul y [rows, N] (fp32, ld N): add the bias and
//   mode 0: o = half(y + b)                         (ld ldo)
//   mode 1: h += y + b                              (residual, fp32, ld ldo)
//   mode 2: o = half(gelu_tanh(y + b))
//   mode 3: o = half(gelu_erf(y + b))
//   mode 4: of = y + b                              (fp32 out, ld ldo)
// Only the first `valid` columns are real (N may be padded); padded columns of o are written as zeros.
// Grid (N, rows) threads.
struct VtBiasParams { uint N; uint valid; uint ldo; uint mode; uint rows; uint lo; };

inline float vt_gelu_tanh(float x) {
    // mlx nn.GELU(approx="tanh"): 0.5·x·(1 + tanh(√(2/π)·(x + 0.044715·x³)))
    return 0.5f * x * (1.0f + precise::tanh(0.7978845608028654f * (x + 0.044715f * x * x * x)));
}
inline float vt_erf(float x) {
    // erf in fp32 to ~1e-7: Taylor series below |x| 0.84375, Numerical Recipes' erfc (fractional error < 1.2e-7)
    // above (Metal has no erf).
    const float a = fabs(x);
    if (a < 0.84375f) {
        const float z = x * x;
        float t = x, s = x;
        for (int k = 1; k < 20; k++) { t *= -z / float(k); s += t / float(2 * k + 1); }
        return 1.1283791670955126f * s;
    }
    const float t = 1.0f / (1.0f + 0.5f * a);
    const float y = t * precise::exp(-a * a - 1.26551223f + t * (1.00002368f + t * (0.37409196f + t * (0.09678418f +
                    t * (-0.18628806f + t * (0.27886807f + t * (-1.13520398f + t * (1.48851587f +
                    t * (-0.82215223f + t * 0.17087277f)))))))));
    return x < 0 ? y - 1.0f : 1.0f - y;
}
inline float vt_gelu_erf(float x) { return 0.5f * x * (1.0f + vt_erf(x * 0.7071067811865476f)); }

[[kernel]] void vt_bias(const device float*  y  [[buffer(0)]],
                        const device bfloat* b  [[buffer(1)]],
                        device half*         o  [[buffer(2)]],
                        device float*        of [[buffer(3)]],
                        constant VtBiasParams& p [[buffer(4)]],
                        uint2 gid [[thread_position_in_grid]]) {
    const uint n = gid.x, r = gid.y;
    if (n >= p.N) return;
    const bool real = n < p.valid && r < p.rows;   // rows: the chunk's real rows
    const float v = real ? y[size_t(r) * p.N + n] + float(b[n]) : 0.0f;
    switch (p.mode) {
        case 0: vt_store(o, size_t(r) * p.ldo + n, v, p.lo); break;
        case 1: if (real) of[size_t(r) * p.ldo + n] += v; break;
        case 2: vt_store(o, size_t(r) * p.ldo + n, real ? vt_gelu_tanh(v) : 0.0f, p.lo); break;
        case 3: vt_store(o, size_t(r) * p.ldo + n, real ? vt_gelu_erf(v) : 0.0f, p.lo); break;
        default: if (n < p.valid) of[size_t(r) * p.ldo + n] = v; break;
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Patch embedding + bias + interpolated learned position: h[r, i] = y[r, i] + b[i] + Σ_k w[r, k]·pos[idx[r, k], i]
// (the 4 bilinear corners, indices and weights from the CPU in merge-block order). Grid (D, rows) threads.
[[kernel]] void vt_pos(const device float*  y   [[buffer(0)]],
                       const device bfloat* b   [[buffer(1)]],
                       const device bfloat* pos [[buffer(2)]],
                       const device int4*   idx [[buffer(3)]],
                       const device float4* wt  [[buffer(4)]],
                       device float*        h   [[buffer(5)]],
                       constant uint2&      dr  [[buffer(6)]],   // (D, rows)
                       uint2 gid [[thread_position_in_grid]]) {
    const uint i = gid.x, r = gid.y, D = dr.x;
    if (i >= D) return;
    if (r >= dr.y) { h[size_t(r) * D + i] = 0; return; }
    const int4 k = idx[r];
    const float4 w = wt[r];
    // Order of the reference: pos·w per corner, summed 0 + 1 + 2 + 3, then added to the patch embedding.
    const float pe = float(pos[size_t(k.x) * D + i]) * w.x + float(pos[size_t(k.y) * D + i]) * w.y +
                     float(pos[size_t(k.z) * D + i]) * w.z + float(pos[size_t(k.w) * D + i]) * w.w;
    h[size_t(r) * D + i] = (y[size_t(r) * D + i] + float(b[i])) + pe;
}

// ---------------------------------------------------------------------------------------------------------------
// qkv [rows, 3·H·hd] fp32 (bias not yet added) → q, k, v half [H, rowsPad, VT_HDP] with the 2D RoPE on q and k
// (dimension d rotates with angle a[r, d mod hd/2], halves (d, d ± hd/2)); dims hd…VT_HDP−1 zero. Grid (VT_HDP, rows, 3·H).
struct VtRopeParams { uint H; uint rows; uint rowsPad; uint lo; uint r0; uint hd; };   // lo: q/k low halves (0: none); r0: first row of the chunk

[[kernel]] void vt_qkv_rope(const device float*  qkv [[buffer(0)]],
                            const device bfloat* b   [[buffer(1)]],
                            const device float*  ang [[buffer(2)]],   // [rows, 36]
                            device half*         q   [[buffer(3)]],
                            device half*         k   [[buffer(4)]],
                            device half*         v   [[buffer(5)]],
                            constant VtRopeParams& p [[buffer(6)]],
                            uint3 gid [[thread_position_in_grid]]) {
    const uint HD = p.hd, HALF = HD / 2;   // 72 in the real tower (padded to VT_HDP)
    const uint d = gid.x, rl = gid.y, r = p.r0 + rl, which = gid.z / p.H, h = gid.z % p.H;
    // q and k [H, rowsPad, VT_HDP]; v transposed [H, VT_HDP, rowsPad] (the B operand of P·V).
    device half* dst = which == 2 ? v + (size_t(h) * VT_HDP + d) * p.rowsPad + r
                                  : (which == 0 ? q : k) + (size_t(h) * p.rowsPad + r) * VT_HDP + d;
    const uint lo = which == 2 ? 0 : p.lo;
    if (d >= HD || r >= p.rows) { *dst = 0; if (lo) dst[lo] = 0; return; }
    const uint ld = 3 * p.H * HD, base = which * p.H * HD + h * HD;
    const device float* row = qkv + size_t(rl) * ld;   // the chunk's qkv rows
    const float x = row[base + d] + float(b[base + d]);
    if (which == 2) { *dst = half(x); return; }
    const uint pd = d < HALF ? d + HALF : d - HALF;
    const float xp = row[base + pd] + float(b[base + pd]);
    const float a = ang[size_t(r) * HALF + (d % HALF)];
    const float rot = d < HALF ? -xp : xp;
    const float o = x * precise::cos(a) + rot * precise::sin(a);
    *dst = half(o);
    if (lo) dst[lo] = half(o - float(half(o)));
}

// ---------------------------------------------------------------------------------------------------------------
// Bidirectional attention inside segments of `seg` rows (an image is one segment; a video, one per frame group):
// out[r, h·hd + d] = Σ_j softmax_j(q·k_j / √hd) v_j over the keys j of r's segment that are < rows. Flash on NAX:
// each simdgroup owns 16 queries of one head with the VT_HDP padded dimensions (no reduction between simdgroups), keys
// in blocks of 32; V comes transposed ([H, VT_HDP, rowsPad]). Threadgroup = VT_ASG simdgroups that share each key
// block: its K (high and low halves) and V are read once into threadgroup memory and every simdgroup takes its
// fragments from there (a simdgroup's arithmetic is the same as reading them itself). The threadgroup's queries are
// in one segment (Swift checks it). Grid (rowsPad / (16·VT_ASG), H). The padding only adds zeros, so its width does
// not change a bit of the result.
struct VtAttnParams { uint H; uint rows; uint rowsPad; uint seg; float scale; uint qklo; uint plo; uint outlo; uint hd; };
constant constexpr uint VT_KLD = VT_HDP + 8, VT_VLD = 32 + 8;   // threadgroup row strides (padded against conflicts)

[[kernel]] void vt_attn(const device half* q   [[buffer(0)]],   // [H, rowsPad, VT_HDP]
                        const device half* k   [[buffer(1)]],   // [H, rowsPad, VT_HDP]
                        const device half* vt  [[buffer(2)]],   // [H, VT_HDP, rowsPad]
                        device half*       out [[buffer(3)]],   // [rowsPad, H·hd]
                        constant VtAttnParams& p [[buffer(4)]],
                        uint2 tg [[threadgroup_position_in_grid]],
                        ushort sg [[simdgroup_index_in_threadgroup]],
                        ushort lane [[thread_index_in_simdgroup]],
                        ushort tid [[thread_index_in_threadgroup]]) {
    constexpr int DC = VT_HDP / 16;   // 5 chunks of 16 dimensions
    constexpr uint T = 32 * VT_ASG;
    threadgroup half ks[32 * VT_KLD], kls[32 * VT_KLD], vs[VT_HDP * VT_VLD];
    const uint h = tg.y, q0 = tg.x * (16 * VT_ASG) + sg * 16;
    const short2 co = nax_coord(lane);
    const uint fm = co.x, fn = co.y;
    const device half* qh = q + (size_t(h) * p.rowsPad + q0) * VT_HDP;
    const device half* kh = k + size_t(h) * p.rowsPad * VT_HDP;
    const device half* vh = vt + size_t(h) * VT_HDP * p.rowsPad;
    const uint s0 = (q0 / p.seg) * p.seg, s1 = min(s0 + p.seg, p.rows);
    nax_hfrag qa[DC], ql[DC];
    NAX_UNROLL for (int c = 0; c < DC; c++) nax_load(qa[c], qh + 16 * c, VT_HDP, co);
    if (p.qklo) NAX_UNROLL for (int c = 0; c < DC; c++) nax_load(ql[c], qh + p.qklo + 16 * c, VT_HDP, co);
    nax_ffrag o[DC];
    NAX_UNROLL for (int c = 0; c < DC; c++) o[c] = 0;
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0, l1 = 0;
    for (uint kb = s0; kb < s1; kb += 32) {
        // The block's K (32 keys × VT_HDP, high and low halves) and V (VT_HDP × 32) into threadgroup memory.
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < 32 * (VT_HDP / 8); i += T) {
            const uint r = i / (VT_HDP / 8), c8 = (i % (VT_HDP / 8)) * 8;
            const device half* src = kh + size_t(kb + r) * VT_HDP + c8;
            *(threadgroup half4*)(ks + r * VT_KLD + c8) = *(const device half4*)src;
            *(threadgroup half4*)(ks + r * VT_KLD + c8 + 4) = *(const device half4*)(src + 4);
            if (p.qklo) {
                *(threadgroup half4*)(kls + r * VT_KLD + c8) = *(const device half4*)(src + p.qklo);
                *(threadgroup half4*)(kls + r * VT_KLD + c8 + 4) = *(const device half4*)(src + p.qklo + 4);
            }
        }
        for (uint i = tid; i < VT_HDP * 4; i += T) {
            const uint d = i / 4, c8 = (i % 4) * 8;
            const device half* src = vh + size_t(d) * p.rowsPad + kb + c8;
            *(threadgroup half4*)(vs + d * VT_VLD + c8) = *(const device half4*)src;
            *(threadgroup half4*)(vs + d * VT_VLD + c8 + 4) = *(const device half4*)(src + 4);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        nax_ffrag sa = 0, sb = 0;
        NAX_UNROLL for (int c = 0; c < DC; c++) {
            nax_hfrag k0f, k1f;
            nax_load(k0f, ks + 16 * c, VT_KLD, co);
            nax_load(k1f, ks + 16 * VT_KLD + 16 * c, VT_KLD, co);
            nax_mma2(sa, sb, qa[c], k0f, k1f);
            if (p.qklo) {
                // q·k with both compensated: qh·kh + ql·kh + qh·kl.
                nax_mma2(sa, sb, ql[c], k0f, k1f);
                nax_load(k0f, kls + 16 * c, VT_KLD, co);
                nax_load(k1f, kls + 16 * VT_KLD + 16 * c, VT_KLD, co);
                nax_mma2(sa, sb, qa[c], k0f, k1f);
            }
        }
        float mx0 = -INFINITY, mx1 = -INFINITY;
        NAX_UNROLL for (int e = 0; e < 8; e++) {
            const uint n = fn + e % 4;
            sa[e] = (kb + n < s1) ? sa[e] * p.scale : -INFINITY;
            sb[e] = (kb + 16 + n < s1) ? sb[e] * p.scale : -INFINITY;
            const float mm = max(sa[e], sb[e]);
            if (e < 4) mx0 = max(mx0, mm); else mx1 = max(mx1, mm);
        }
        mx0 = max(mx0, simd_shuffle_xor(mx0, 1)); mx0 = max(mx0, simd_shuffle_xor(mx0, 8));
        mx1 = max(mx1, simd_shuffle_xor(mx1, 1)); mx1 = max(mx1, simd_shuffle_xor(mx1, 8));
        const float mn0 = max(m0, mx0), mn1 = max(m1, mx1);
        const float a0 = exp(m0 - mn0), a1 = exp(m1 - mn1);
        float rs0 = 0, rs1 = 0;
        nax_hfrag pa[2], pl[2];
        NAX_UNROLL for (int e = 0; e < 8; e++) {
            const float mn = e < 4 ? mn0 : mn1;
            const float pva = exp(sa[e] - mn), pvb = exp(sb[e] - mn);
            if (e < 4) rs0 += pva + pvb; else rs1 += pva + pvb;
            pa[0][e] = half(pva); pa[1][e] = half(pvb);
            if (p.plo) { pl[0][e] = half(pva - float(pa[0][e])); pl[1][e] = half(pvb - float(pa[1][e])); }
        }
        rs0 += simd_shuffle_xor(rs0, 1); rs0 += simd_shuffle_xor(rs0, 8);
        rs1 += simd_shuffle_xor(rs1, 1); rs1 += simd_shuffle_xor(rs1, 8);
        l0 = l0 * a0 + rs0; l1 = l1 * a1 + rs1;
        m0 = mn0; m1 = mn1;
        NAX_UNROLL for (int c = 0; c < DC; c++) NAX_UNROLL for (int e = 0; e < 8; e++) o[c][e] *= (e < 4 ? a0 : a1);
        NAX_UNROLL for (int kc = 0; kc < 2; kc++) {
            NAX_UNROLL for (int j = 0; j < DC / 2; j++) {
                nax_hfrag v0f, v1f;
                nax_load(v0f, vs + (32 * j) * VT_VLD + 16 * kc, VT_VLD, co);
                nax_load(v1f, vs + (32 * j + 16) * VT_VLD + 16 * kc, VT_VLD, co);
                nax_mma2(o[2 * j], o[2 * j + 1], pa[kc], v0f, v1f);
                if (p.plo) nax_mma2(o[2 * j], o[2 * j + 1], pl[kc], v0f, v1f);
            }
            if (DC % 2) {
                // The odd last chunk: one 16×16 product (the operation's second half goes to a scratch fragment).
                nax_hfrag vf;
                nax_ffrag spare = 0;
                nax_load(vf, vs + (16 * (DC - 1)) * VT_VLD + 16 * kc, VT_VLD, co);
                nax_mma2(o[DC - 1], spare, pa[kc], vf, vf);
                if (p.plo) nax_mma2(o[DC - 1], spare, pl[kc], vf, vf);
            }
        }
    }
    // Normalized output, the hd real dimensions of head h.
    NAX_UNROLL for (int c = 0; c < DC; c++) NAX_UNROLL for (int e = 0; e < 8; e++) {
        const uint m = q0 + fm + 8 * (e / 4), d = 16 * c + fn + e % 4;
        if (d < p.hd && m < p.rowsPad) {
            vt_store(out, size_t(m) * (p.H * p.hd) + h * p.hd + d, m < p.rows ? o[c][e] / (e < 4 ? l0 : l1) : 0.0f,
                     p.outlo);
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Image rows into the embeddings of a prefill chunk: row r (prompt position pos0 + r) whose map entry is ≥ 0 takes
// that row of the tower's output, in each of `copies` streams (Flash-Next's hyper-connections: 4; else 1).
// Grid (D, rows).
struct VisInjectParams { uint pos0; uint D; uint ld; uint copies; uint mlen; };

[[kernel]] void vis_inject(device float*         dst  [[buffer(0)]],
                           const device float*   rows [[buffer(1)]],   // [image tokens, D]
                           const device int*     map  [[buffer(2)]],   // [mlen]: row of each position, −1 for text
                           constant VisInjectParams& p [[buffer(3)]],
                           uint2 gid [[thread_position_in_grid]]) {
    const uint i = gid.x, r = gid.y, pos = p.pos0 + r;
    if (i >= p.D || pos >= p.mlen) return;
    const int k = map[pos];
    if (k < 0) return;
    const float v = rows[size_t(k) * p.D + i];
    for (uint c = 0; c < p.copies; c++) dst[size_t(r) * p.ld + c * p.D + i] = v;
}
