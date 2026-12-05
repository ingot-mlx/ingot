import Foundation
import Metal

// The hyper-connections' prefill GEMM pieces of FlashParts (the down projection and the injection + norm), split out of
// FlashParts.swift.

extension FlashParts {
    /// Prefill HC down: dp fp32 [M, dq.N] = nrmH · downᵀ (8 bits).
    /// With the v3 body (X in threadgroup memory, WM × WN grid, `hcDownV3`); fn_qmm8_f32_nax
    /// is the path for shapes that do not fit the grid. Same order of sums per element: bit-exact.
    func hcDown(_ e: MTLComputeCommandEncoder, _ dq: DenseQ, M: Int, codes4: Bool = false) throws {
        var qp = QmmParams(M: M, N: dq.N, K: dq.K)
        do {
            var (wm, wn, bk) = hcDownV3
            if (M % (32 * wm)) != 0 || (codes4 && dq.N % (32 * wn) != 0) { (wm, wn, bk) = (2, 2, 64) }
            precondition(!codes4 || (dq.N % (32 * wn) == 0 && bk == 64), "4-bit HC down outside the v3 grid")
            if dq.N % (32 * wn) == 0 {
                let name = codes4 ? "qmm_t_nax3_8w4_w\(wm)x\(wn)_bk\(bk)_f32" : "qmm_t_nax3_8_w\(wm)x\(wn)_bk\(bk)_f32"
                e.setComputePipelineState(try ctx.pipeline(name))
                for (i, bf) in [nrmH, dq.w, dq.s, dq.b, dp].enumerated() { e.setBuffer(bf, offset: 0, index: i) }
                e.setBytes(&qp, length: MemoryLayout<QmmParams>.size, index: 5)
                e.dispatchThreadgroups(
                    MTLSize(width: dq.N / (32 * wn), height: M / (32 * wm), depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 32 * wm * wn, height: 1, depth: 1))
                return
            }
        }
        e.setComputePipelineState(try ctx.pipeline("fn_qmm8_f32_nax"))
        for (i, bf) in [nrmH, dq.w, dq.s, dq.b, dp].enumerated() { e.setBuffer(bf, offset: 0, index: i) }
        e.setBytes(&qp, length: MemoryLayout<QmmParams>.size, index: 5)
        e.dispatchThreadgroups(
            MTLSize(width: dq.N / 64, height: M / 64, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
    }

    /// fn_hc_inj_gnorm: x += br·inj and the HC norm (prefill rr or round nrm) with the half copy.
    func injNorm(_ e: MTLComputeCommandEncoder, _ h: FlashHyperConn, out: MTLBuffer, rows: Int, rrMode: Bool) throws {
        var np = (UInt32(hidden), eps, UInt32(W), UInt32(W), UInt32(1 | (rrMode ? 2 : 0)))
        e.setComputePipelineState(try ctx.pipeline("fn_hc_inj_gnorm"))
        for (i, bf) in [S, h.norm, out].enumerated() { e.setBuffer(bf, offset: 0, index: i) }
        e.setBytes(&np, length: 20, index: 3)
        for (i, bf) in [nrmH, br, inj].enumerated() { e.setBuffer(bf, offset: 0, index: 4 + i) }
        e.dispatchThreadgroups(
            MTLSize(width: 4, height: rows, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    }
}
