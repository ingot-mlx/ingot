import Foundation
import Metal

// Qwen4 MoE's pieces of FlashParts (MLX form, FlashNextFormat.Kind.mlx): the router with its separate shared expert
// gate, and the 4-bit experts of the packed ExpertStream records (fn_moe_*_q4 in zf_flashnext.metal).

extension FlashParts {
    /// A 4-bit hyper-connection of the MLX form (mlx-lm merges block_inject into the mix down: its last `streams` rows),
    /// widened to 8 bits for the fused HC kernels (the same weights) with `up`'s rows interleaved like ours. In
    /// the blocks' HCs (`codes4`) the 4-bit codes stay in memory and the kernels widen them; the final mixer, which
    /// the head also runs on one row at an offset (unfused path), keeps the 8-bit codes.
    static func mlxHyperConn(
        store: SafetensorsStore, config cfg: ModelConfig, prefix pre: String, inject: Bool, norm: MTLBuffer,
        lowRank R: Int, streams S: Int, device d: MTLDevice
    ) throws -> FlashHyperConn {
        let dq = try DenseQ(store: store, config: cfg, paths: [pre + "input_mix_weight_down"], device: d, padTo: 64)
        let uq = try DenseQ(store: store, config: cfg, paths: [pre + "input_mix_weight_up"], device: d)
        guard dq.N >= R + (inject ? S : 0), uq.N == S * cfg.hiddenSize, uq.K == R else {
            throw SafetensorsError.format("Qwen4 MoE: hyper-connection \(pre) of \(dq.N)×\(dq.K), \(uq.N)×\(uq.K)")
        }
        // The blocks' HCs (they inject) keep the 4-bit codes; the final mixer, the 8-bit ones.
        guard inject else {
            return FlashHyperConn(
                norm: norm, down: nil, up: nil, downQ: try dq.widened8(device: d),
                upQ: interleaveRows(try uq.widened8(device: d), groups: 4, device: d), inject: inject)
        }
        // The checkpoint's 4-bit codes with the widened scales: the fused kernels widen them on the fly (codes4).
        let ui = interleaveRows(uq, groups: 4, device: d)
        var h = FlashHyperConn(
            norm: norm, down: nil, up: nil,
            downQ: DenseQ(w: dq.w, s: dq.widenedScales(device: d), b: dq.b, N: dq.N, K: dq.K, bits: 8),
            upQ: DenseQ(w: ui.w, s: ui.widenedScales(device: d), b: ui.b, N: ui.N, K: ui.K, bits: 8), inject: inject)
        h.codes4 = true
        return h
    }

    /// Router logits of T rows into `logitsR` ([rows, routerN], the shared expert gate's in column E).
    func encodeRouter(_ e: MTLComputeCommandEncoder, _ l: LayerParts, rows T: Int, padded M: Int, prefill: Bool) throws
    {
        try mm(e, l.router, x: xh, y: logitsR, rows: prefill ? M : T, prefill: prefill)
        guard let sg = l.sGate else { return }
        try mm(e, sg, x: xh, y: sgl, rows: prefill ? M : T, prefill: prefill)
        try threads(
            e, "fn_put_col", T, [(sgl, 0), (logitsR, 0)], [UInt32(T), UInt32(sg.N), UInt32(routerN), UInt32(E)])
    }

    /// Qwen4 MoE's 4-bit experts (fn_moe_*_q4): the same tiles, grids and outputs as the Q2 ones.
    func encodeExpertsQ4(
        _ e: MTLComputeCommandEncoder, arena: MTLBuffer, smap: MTLBuffer, smapOff: Int, tiles tl: MTLBuffer,
        args ar: MTLBuffer, rows T: Int, nax: Int
    ) throws {
        var qp = FnQ4ParamsSwift(fmt: fmt, rows: T)
        let n = MemoryLayout<FnQ4ParamsSwift>.size
        let gu = nax > 0 ? "fn_moe_gateup_nax_q4_bm\(nax)_bk64" : "fn_moe_gateup_vnax_q4_sg\(vnaxSG.0)"
        let dn = nax > 0 ? "fn_moe_down_nax_q4_bm\(nax)_bk64" : "fn_moe_down_vnax_q4_sg\(vnaxSG.1)"
        let tpg = { (sg: Int) in MTLSize(width: nax > 0 ? 128 : 32 * sg, height: 1, depth: 1) }
        e.setComputePipelineState(try ctx.pipeline(gu))
        for (k, (bf, o)) in [(xh, 0), (arena, 0), (smap, smapOff), (tl, 0), (sorted, 0), (hE, 0)].enumerated() {
            e.setBuffer(bf, offset: o, index: k)
        }
        e.setBytes(&qp, length: n, index: 6)
        e.dispatchThreadgroups(indirectBuffer: ar, indirectBufferOffset: 0, threadsPerThreadgroup: tpg(vnaxSG.0))
        e.setComputePipelineState(try ctx.pipeline(dn))
        for (k, (bf, o)) in [(hE, 0), (arena, 0), (smap, smapOff), (tl, 0), (yE, 0)].enumerated() {
            e.setBuffer(bf, offset: o, index: k)
        }
        e.setBytes(&qp, length: n, index: 5)
        e.dispatchThreadgroups(indirectBuffer: ar, indirectBufferOffset: 16, threadsPerThreadgroup: tpg(vnaxSG.1))
    }
}

/// FnQ4Params of zf_flashnext.metal.
struct FnQ4ParamsSwift {
    var rec, gc, gs, gb, uc, us, ub, dc, ds, db, T: UInt32
    init(fmt f: FlashNextFormat, rows: Int) {
        rec = UInt32(f.recordBytes)
        gc = UInt32(f.gateCodes); gs = UInt32(f.gateScales); gb = UInt32(f.gateBiases)
        uc = UInt32(f.upCodes); us = UInt32(f.upScales); ub = UInt32(f.upBiases)
        dc = UInt32(f.downCodes); ds = UInt32(f.downScales); db = UInt32(f.downBiases)
        T = UInt32(rows)
    }
}
