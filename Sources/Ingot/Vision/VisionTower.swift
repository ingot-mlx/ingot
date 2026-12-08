import Foundation
import Metal

/// `vision_config` of a Qwen3-VL-style tower (Qwen3.5, Qwen3.6, Qwen4).
public struct VisionConfig: Sendable, Equatable {
    public var depth = 27, hidden = 1152, heads = 16, intermediate = 4304, outHidden = 2048
    public var patch = 16, temporalPatch = 2, merge = 2, inChannels = 3, numPositions = 2304
    public var imageToken = 248_056, videoToken = 248_057, visionStart = 248_053, visionEnd = 248_054

    /// From config.json: nil when the model has no vision_config or its weights are not in the checkpoint.
    public static func from(configJSON url: URL) throws -> VisionConfig? {
        guard let o = try JSONSerialization.jsonObject(with: Data(contentsOf: url)) as? [String: Any],
            let v = o["vision_config"] as? [String: Any]
        else { return nil }
        var c = VisionConfig()
        func i(_ d: [String: Any], _ k: String, _ def: Int) -> Int { (d[k] as? NSNumber)?.intValue ?? def }
        c.depth = i(v, "depth", c.depth); c.hidden = i(v, "hidden_size", c.hidden)
        c.heads = i(v, "num_heads", c.heads); c.intermediate = i(v, "intermediate_size", c.intermediate)
        c.outHidden = i(v, "out_hidden_size", c.outHidden); c.patch = i(v, "patch_size", c.patch)
        c.temporalPatch = i(v, "temporal_patch_size", c.temporalPatch); c.merge = i(v, "spatial_merge_size", c.merge)
        c.inChannels = i(v, "in_channels", c.inChannels)
        c.numPositions = i(v, "num_position_embeddings", c.numPositions)
        c.imageToken = i(o, "image_token_id", c.imageToken); c.videoToken = i(o, "video_token_id", c.videoToken)
        c.visionStart = i(o, "vision_start_token_id", c.visionStart)
        c.visionEnd = i(o, "vision_end_token_id", c.visionEnd)
        if let dsi = v["deepstack_visual_indexes"] as? [Any], !dsi.isEmpty {
            throw SafetensorsError.format("vision tower with deepstack layers (Qwen3-VL) is not supported")
        }
        return c
    }

    public var headDim: Int { hidden / heads }
    public var patchRow: Int { inChannels * temporalPatch * patch * patch }
    public var mergedHidden: Int { hidden * merge * merge }
    /// The MLP width padded to a multiple of 64 (the matmul tiles); the extra rows and columns are zeros.
    public var intermediatePad: Int { (intermediate + 63) / 64 * 64 }
}

/// The vision tower on the GPU: bf16 weights as they ship, fp32 residual stream, half inputs to the matmuls
/// (qmm_t_nax_f32_bf16) and the rest in zv_vision.metal. One image (or one video) per call.
public final class VisionTower {
    public let cfg: VisionConfig
    let ctx: MetalContext

    struct Block {
        let n1w, n1b, qkvW, qkvB, projW, projB, n2w, n2b, fc1W, fc1B, fc2W, fc2B: MTLBuffer
    }
    let peW, peB, pos: MTLBuffer
    let blocks: [Block]
    let mNw, mNb, mFc1W, mFc1B, mFc2W, mFc2B: MTLBuffer
    /// Bytes of the weights on the GPU (the memory plan counts them).
    public let weightBytes: Int
    /// Which half inputs are compensated (high + low halves): measured in the 2026-12 vision log. Images of up to
    /// `compensatedMaxPatches` patches (1 MP) compensate the matmuls and q·k; larger ones neither: there attention, whose
    /// compensated q·k costs three times its products, is most of the tower's time (1.6K patches: 13 %, 3K: 25 %,
    /// 5K: 52 %, 16K: 82 %), and the uncompensated tower keeps the next-token KL against the fp32 reference below
    /// mlx-vlm bf16's on every large image of the 16-image set (small images lose more: one compensated regime there).
    public struct Precision: Sendable {
        public var matmuls = true, qk = true, pv = false
        public var compensatedMaxPatches = 4096
        public init() {}
    }
    public var precision = Precision()

    /// Tensors of the tower in a checkpoint (`model.visual.` as HF ships it, or `vision_tower.` as mlx-vlm).
    public static func prefix(in store: SafetensorsStore) -> String? {
        for p in ["model.visual.", "visual.", "vision_tower.", "model.vision_tower."]
        where (try? store.info(p + "patch_embed.proj.weight")) != nil { return p }
        return nil
    }

    public init(ctx: MetalContext, store: SafetensorsStore, config c: VisionConfig) throws {
        guard let pre = Self.prefix(in: store) else { throw SafetensorsError.missing("vision tower weights") }
        self.ctx = ctx
        self.cfg = c
        var bytes = 0
        func t(_ name: String, _ shape: [Int]) throws -> MTLBuffer {
            let info = try store.info(pre + name)
            guard info.dtype == .bf16 else { throw SafetensorsError.format("\(pre + name): \(info.dtype), not bf16") }
            guard info.shape == shape else {
                throw SafetensorsError.format("\(pre + name): shape \(info.shape), expected \(shape)")
            }
            let d = try store.deviceTensor(pre + name, device: ctx.device)
            bytes += info.byteCount
            return d.buffer
        }
        /// A bf16 matrix [rows, cols] copied into [rowsPad, colsPad] with zeros around.
        func padded(_ name: String, rows: Int, cols: Int, rowsPad: Int, colsPad: Int) throws -> MTLBuffer {
            let src = try t(name, cols == 1 ? [rows] : [rows, cols])
            if rows == rowsPad && cols == colsPad { return src }
            let dst = ctx.buffer(length: rowsPad * colsPad * 2)
            memset(dst.contents(), 0, rowsPad * colsPad * 2)
            for r in 0..<rows {
                memcpy(dst.contents() + r * colsPad * 2, src.contents() + r * cols * 2, cols * 2)
            }
            bytes += rowsPad * colsPad * 2 - rows * cols * 2
            return dst
        }
        let D = c.hidden, I = c.intermediate, Ip = c.intermediatePad, M = c.mergedHidden
        // The Conv3d [D, C, T, p, p] is the matrix [D, C·T·p·p] in the order of the patch rows.
        peW = try t("patch_embed.proj.weight", [D, c.inChannels, c.temporalPatch, c.patch, c.patch])
        peB = try t("patch_embed.proj.bias", [D])
        pos = try t("pos_embed.weight", [c.numPositions, D])
        blocks = try (0..<c.depth).map { i in
            let b = "blocks.\(i)."
            return Block(
                n1w: try t(b + "norm1.weight", [D]), n1b: try t(b + "norm1.bias", [D]),
                qkvW: try t(b + "attn.qkv.weight", [3 * D, D]), qkvB: try t(b + "attn.qkv.bias", [3 * D]),
                projW: try t(b + "attn.proj.weight", [D, D]), projB: try t(b + "attn.proj.bias", [D]),
                n2w: try t(b + "norm2.weight", [D]), n2b: try t(b + "norm2.bias", [D]),
                fc1W: try padded(b + "mlp.linear_fc1.weight", rows: I, cols: D, rowsPad: Ip, colsPad: D),
                fc1B: try padded(b + "mlp.linear_fc1.bias", rows: I, cols: 1, rowsPad: Ip, colsPad: 1),
                fc2W: try padded(b + "mlp.linear_fc2.weight", rows: D, cols: I, rowsPad: D, colsPad: Ip),
                fc2B: try t(b + "mlp.linear_fc2.bias", [D]))
        }
        mNw = try t("merger.norm.weight", [D]); mNb = try t("merger.norm.bias", [D])
        mFc1W = try t("merger.linear_fc1.weight", [M, M]); mFc1B = try t("merger.linear_fc1.bias", [M])
        mFc2W = try t("merger.linear_fc2.weight", [c.outHidden, M])
        mFc2B = try t("merger.linear_fc2.bias", [c.outHidden])
        weightBytes = bytes
        precondition(D % 64 == 0 && M % 64 == 0 && c.outHidden % 64 == 0 && c.patchRow % 64 == 0)
        precondition(c.headDim <= Self.headPad && c.headDim % 2 == 0, "vision heads up to \(Self.headPad) dimensions")
    }

    /// Bytes of the output rows (fp32) of an image of `pixels` pixels: what the engine keeps per image (`towerRows`).
    public static func rowBytes(_ c: VisionConfig, pixels: Int) -> Int {
        pixels / (c.patch * c.patch * c.merge * c.merge) * c.outHidden * 4
    }

    /// The engine's kept rows (`towerRows`): one image at the image cap or one video at the video cap (a video's
    /// pixels are those of all its frames, two per temporal group), whichever is larger.
    public static func keptRowBytes(_ c: VisionConfig, imagePixels: Int, videoPixels: Int) -> Int {
        max(rowBytes(c, pixels: imagePixels), rowBytes(c, pixels: videoPixels / c.temporalPatch))
    }

    /// Scratch bytes for an image of `patches` patches (what the memory plan reserves for the pixel cap).
    public static func scratchBytes(_ c: VisionConfig, patches n: Int) -> Int {
        let np = (n + 255) / 256 * 256, CH = chunkRows, D = c.hidden, H = c.heads
        let big = max(c.intermediatePad, c.mergedHidden)
        // Inputs (half, high and low), h, y (the widest matmul output of a chunk), xn, q|k (high and low) and v, ao, hi,
        // the output and the tables.
        return np * c.patchRow * 4 + np * D * 4 + CH * max(3 * D, big, c.outHidden) * 4 + np * D * 4 + H * np * headPad
            * 10
            + np * D * 4 + CH * big * 4 + np / 4 * c.outHidden * 4 + np * (32 + 36 * 4)
    }

    // MARK: CPU tables

    /// Bilinear corners and weights of the learned 48×48 positions for each patch, in merge-block order
    /// (mlx-vlm fast_pos_embed_interpolate: linspace in fp32 with align_corners).
    func positionTable(h: Int, w: Int) -> (idx: [Int32], wt: [Float]) {
        let side = Int(Double(cfg.numPositions).squareRoot())
        func lin(_ n: Int) -> [Float] {
            if n == 1 { return [0] }
            let step = Float(side - 1) / Float(n - 1)
            return (0..<n).map { Float($0) * step }
        }
        let hs = lin(h), ws = lin(w), ms = cfg.merge
        var idx = [Int32](), wt = [Float]()
        idx.reserveCapacity(h * w * 4); wt.reserveCapacity(h * w * 4)
        for bh in 0..<(h / ms) {
            for bw in 0..<(w / ms) {
                for mh in 0..<ms {
                    for mw in 0..<ms {
                        let r = bh * ms + mh, cc = bw * ms + mw
                        let hf = Int(hs[r]), wf = Int(ws[cc])
                        let hc = min(hf + 1, side - 1), wc = min(wf + 1, side - 1)
                        let dh = hs[r] - Float(hf), dw = ws[cc] - Float(wf)
                        idx += [
                            Int32(hf * side + wf), Int32(hf * side + wc), Int32(hc * side + wf), Int32(hc * side + wc),
                        ]
                        wt += [(1 - dh) * (1 - dw), (1 - dh) * dw, dh * (1 - dw), dh * dw]
                    }
                }
            }
        }
        return (idx, wt)
    }

    /// 2D RoPE angles [patches, headDim/2]: the row's 18 frequencies then the column's (θ 10000), in merge order.
    func ropeTable(h: Int, w: Int) -> [Float] {
        let half = cfg.headDim / 2, q = half / 2
        let inv = (0..<q).map { 1.0 / pow(Float(10000), Float(2 * $0) / Float(half)) }
        let ms = cfg.merge
        var out = [Float]()
        out.reserveCapacity(h * w * half)
        for bh in 0..<(h / ms) {
            for bw in 0..<(w / ms) {
                for mh in 0..<ms {
                    for mw in 0..<ms {
                        let r = Float(bh * ms + mh), cc = Float(bw * ms + mw)
                        for j in 0..<q { out.append(r * inv[j]) }
                        for j in 0..<q { out.append(cc * inv[j]) }
                    }
                }
            }
        }
        return out
    }

    // MARK: forward

    /// Rows per matmul chunk: the matmuls, the MLP and the merger go through the rows in chunks (their work is
    /// that of one chunk); LayerNorm, positions and attention take every row at once.
    public static let chunkRows = 4096
    /// Attention head dimension as the kernels lay it out (VT_HDP in zv_vision.metal): the real one (72) padded with
    /// zeros to a multiple of 16, the matrix fragments' width.
    public static let headPad = 80
    /// Simdgroups of 16 queries per attention threadgroup (VT_ASG in zv_vision.metal); np is a multiple of 256.
    static let attnSimdgroups = 8

    /// Output rows of the language model for one image: [tokens, outHidden] fp32, and the GPU time in ms.
    public func encode(_ img: PreparedImage) throws -> (rows: [Float], gpuMs: Double) {
        // Compensated inputs (each half input as high + low, the matmul twice) in the matmuls and in q·k: 10-15 times
        // less error against the fp32 tower for twice the matmul time (P·V adds little).
        let small = img.grid.h * img.grid.w <= precision.compensatedMaxPatches  // an image: one attention segment
        let cg = precision.matmuls && small, cqk = precision.qk && small, cpv = precision.pv
        let c = cfg
        let g = img.grid
        precondition(g.t == 1, "one frame per call")
        let n = g.h * g.w
        let np = (n + 255) / 256 * 256
        let CH = Self.chunkRows
        let D = c.hidden, H = c.heads, Ip = c.intermediatePad, M = c.mergedHidden, O = c.outHidden
        let gx = cg ? 2 : 1
        // Inputs: the patches (half, high and low) and the position and RoPE tables.
        let xinN = np * c.patchRow
        var xin = [Float16](repeating: 0, count: gx * xinN)
        for i in 0..<(n * c.patchRow) {
            let v = img.patches[i], hv = Float16(v)
            xin[i] = hv
            if cg { xin[xinN + i] = Float16(v - Float(hv)) }
        }
        let (pidx, pwt) = positionTable(h: g.h, w: g.w)
        let bx = ctx.buffer(xin), bidx = ctx.buffer(pidx), bwt = ctx.buffer(pwt)
        let bang = ctx.buffer(ropeTable(h: g.h, w: g.w))
        // Scratch (`scratchBytes`).
        let h = ctx.buffer(length: np * D * 4)
        // The widest matmul output of a chunk: qkv (3·D), the MLP (Ip), the merger (M, then O; a toy's O can be the widest).
        let y = ctx.buffer(length: CH * max(3 * D, Ip, M, O) * 4)
        let xn = ctx.buffer(length: gx * np * D * 2)
        let qkN = H * np * Self.headPad, qb = ctx.buffer(length: (cqk ? 2 : 1) * qkN * 2)
        let kb = ctx.buffer(length: (cqk ? 2 : 1) * qkN * 2), vb = ctx.buffer(length: qkN * 2)
        let ao = ctx.buffer(length: gx * np * D * 2)
        let hiN = CH * max(Ip, M), hi = ctx.buffer(length: gx * hiN * 2)
        let out = ctx.buffer(length: n / 4 * O * 4)
        let chunks = stride(from: 0, to: np, by: CH).map { ($0, min(CH, np - $0)) }
        let mchunks = stride(from: 0, to: np / 4, by: CH).map { ($0, min(CH, np / 4 - $0)) }

        /// y[0..<rows] = x[r0..<r0 + rows] · Wᵀ (x half [·, K], its low halves `lo` elements further).
        func gemm(
            _ e: MTLComputeCommandEncoder, x: MTLBuffer, lo: Int, r0: Int, w: MTLBuffer, rows: Int, N: Int,
            K: Int
        ) throws {
            var qp = QmmParams(M: rows, N: N, K: K)
            for pass in 0..<gx {
                // Pass 1: the low halves, accumulated onto y.
                e.setComputePipelineState(try ctx.pipeline(pass == 0 ? "qmm_t_nax_f32_bf16" : "qmm_t_nax_f32_bf16_acc"))
                for (i, bf) in [x, w, w, w, y].enumerated() { e.setBuffer(bf, offset: 0, index: i) }
                e.setBuffer(x, offset: (pass * lo + r0 * K) * 2, index: 0)
                e.setBytes(&qp, length: MemoryLayout<QmmParams>.size, index: 5)
                e.dispatchThreadgroups(
                    MTLSize(width: N / 64, height: rows / 64, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
                e.memoryBarrier(scope: .buffers)
            }
        }
        func layernorm(_ e: MTLComputeCommandEncoder, w: MTLBuffer, b: MTLBuffer) throws {
            var p = (UInt32(D), Float(1e-6), UInt32(D), UInt32(D), UInt32(n), UInt32(cg ? np * D : 0))
            e.setComputePipelineState(try ctx.pipeline("vt_layernorm"))
            for (i, bf) in [h, w, b, xn].enumerated() { e.setBuffer(bf, offset: 0, index: i) }
            e.setBytes(&p, length: MemoryLayout.size(ofValue: p), index: 4)
            e.dispatchThreadgroups(
                MTLSize(width: np, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1)
            )
            e.memoryBarrier(scope: .buffers)
        }
        // After a chunk's matmul (y [rows, N]): bias and mode (vt_bias), `of` at row `ofRow`, `o` = hi.
        // swiftlint:disable:next function_parameter_count
        func bias(
            _ e: MTLComputeCommandEncoder, _ b: MTLBuffer, N: Int, valid: Int, real: Int, rows: Int, mode: Int,
            of: MTLBuffer, ofRow: Int, ldo: Int
        ) throws {
            var p = (
                UInt32(N), UInt32(valid), UInt32(ldo), UInt32(mode), UInt32(max(0, real)),
                UInt32(cg && (mode == 2 || mode == 3) ? hiN : 0)
            )
            e.setComputePipelineState(try ctx.pipeline("vt_bias"))
            for (i, bf) in [y, b, hi].enumerated() { e.setBuffer(bf, offset: 0, index: i) }
            e.setBuffer(of, offset: ofRow * ldo * 4, index: 3)
            e.setBytes(&p, length: MemoryLayout.size(ofValue: p), index: 4)
            e.dispatchThreads(
                MTLSize(width: N, height: rows, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 64, height: 4, depth: 1))
            e.memoryBarrier(scope: .buffers)
        }
        let r = try ctx.run { e in
            // Patch embedding + bias + interpolated positions.
            for (r0, rows) in chunks {
                try gemm(e, x: bx, lo: xinN, r0: r0, w: peW, rows: rows, N: D, K: c.patchRow)
                var dr = (UInt32(D), UInt32(max(0, min(rows, n - r0))))
                e.setComputePipelineState(try ctx.pipeline("vt_pos"))
                for (i, bf) in [y, peB, pos].enumerated() { e.setBuffer(bf, offset: 0, index: i) }
                e.setBuffer(bidx, offset: min(r0, n) * 16, index: 3)
                e.setBuffer(bwt, offset: min(r0, n) * 16, index: 4)
                e.setBuffer(h, offset: r0 * D * 4, index: 5)
                e.setBytes(&dr, length: 8, index: 6)
                e.dispatchThreads(
                    MTLSize(width: D, height: rows, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 64, height: 4, depth: 1))
                e.memoryBarrier(scope: .buffers)
            }
            for blk in blocks {
                try layernorm(e, w: blk.n1w, b: blk.n1b)
                for (r0, rows) in chunks {
                    try gemm(e, x: xn, lo: np * D, r0: r0, w: blk.qkvW, rows: rows, N: 3 * D, K: D)
                    var rp = (UInt32(H), UInt32(n), UInt32(np), UInt32(cqk ? qkN : 0), UInt32(r0), UInt32(c.headDim))
                    e.setComputePipelineState(try ctx.pipeline("vt_qkv_rope"))
                    for (i, bf) in [y, blk.qkvB, bang, qb, kb, vb].enumerated() { e.setBuffer(bf, offset: 0, index: i) }
                    e.setBytes(&rp, length: MemoryLayout.size(ofValue: rp), index: 6)
                    e.dispatchThreads(
                        MTLSize(width: Self.headPad, height: rows, depth: 3 * H),
                        threadsPerThreadgroup: MTLSize(width: Self.headPad, height: 2, depth: 1))
                    e.memoryBarrier(scope: .buffers)
                }
                var ap = (
                    UInt32(H), UInt32(n), UInt32(np), UInt32(np), Float(1 / Double(c.headDim).squareRoot()),
                    UInt32(cqk ? qkN : 0), UInt32(cpv ? 1 : 0), UInt32(cg ? np * D : 0), UInt32(c.headDim)
                )
                e.setComputePipelineState(try ctx.pipeline("vt_attn"))
                for (i, bf) in [qb, kb, vb, ao].enumerated() { e.setBuffer(bf, offset: 0, index: i) }
                e.setBytes(&ap, length: MemoryLayout.size(ofValue: ap), index: 4)
                e.dispatchThreadgroups(
                    MTLSize(width: np / (16 * Self.attnSimdgroups), height: H, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 32 * Self.attnSimdgroups, height: 1, depth: 1))
                e.memoryBarrier(scope: .buffers)
                for (r0, rows) in chunks {
                    try gemm(e, x: ao, lo: np * D, r0: r0, w: blk.projW, rows: rows, N: D, K: D)
                    try bias(e, blk.projB, N: D, valid: D, real: n - r0, rows: rows, mode: 1, of: h, ofRow: r0, ldo: D)
                }
                try layernorm(e, w: blk.n2w, b: blk.n2b)
                for (r0, rows) in chunks {
                    try gemm(e, x: xn, lo: np * D, r0: r0, w: blk.fc1W, rows: rows, N: Ip, K: D)
                    try bias(
                        e, blk.fc1B, N: Ip, valid: c.intermediate, real: n - r0, rows: rows, mode: 2, of: h,
                        ofRow: 0, ldo: Ip)
                    try gemm(e, x: hi, lo: hiN, r0: 0, w: blk.fc2W, rows: rows, N: D, K: Ip)
                    try bias(e, blk.fc2B, N: D, valid: D, real: n - r0, rows: rows, mode: 1, of: h, ofRow: r0, ldo: D)
                }
            }
            // Merger: LayerNorm per patch, 4 consecutive patches (one 2×2 block) as one row of 4·D.
            try layernorm(e, w: mNw, b: mNb)
            for (r0, rows) in mchunks {
                try gemm(e, x: xn, lo: np * D, r0: r0, w: mFc1W, rows: rows, N: M, K: M)
                try bias(e, mFc1B, N: M, valid: M, real: n / 4 - r0, rows: rows, mode: 3, of: h, ofRow: 0, ldo: M)
                try gemm(e, x: hi, lo: hiN, r0: 0, w: mFc2W, rows: rows, N: O, K: M)
                let real = min(rows, n / 4 - r0)
                if real > 0 {
                    try bias(e, mFc2B, N: O, valid: O, real: real, rows: real, mode: 4, of: out, ofRow: r0, ldo: O)
                }
            }
        }
        let rows = Array(
            UnsafeBufferPointer(
                start: out.contents().bindMemory(to: Float.self, capacity: n / 4 * O),
                count: n / 4 * O))
        return (rows, r.gpu)
    }
}
