import Foundation
import Metal

/// The RoPE positions of the prompt for the kernels that rotate (vattn_prework_i8, qsa_m_prep, qsa_m_blocks;
/// ac_rope_pos.metal): [1 + mlen] int4, mp[0] = (mlen, delta, 0, 0), then (t, h, w, 0) of each prompt position.
/// Text-only prompts leave (0, 0): each position is itself, the same angle as without the table. With images
/// (mRoPE, Qwen3.5/3.6/4), the prompt's positions come from `MRope.positions` and every later position is
/// `slot + delta` (delta = max + 1 − length ≤ 0).
public final class RopePositions {
    let ctx: MetalContext
    public private(set) var buffer: MTLBuffer
    public private(set) var mlen = 0, delta = 0

    public init(ctx: MetalContext) {
        self.ctx = ctx
        buffer = ctx.device.makeBuffer(length: 16, options: .storageModeShared)!
        memset(buffer.contents(), 0, 16)
    }

    /// Text only: every position is itself.
    public func setText() {
        mlen = 0; delta = 0
        let p = buffer.contents().bindMemory(to: Int32.self, capacity: 4)
        p[0] = 0; p[1] = 0
    }

    /// The prompt's 3-axis positions (t, h, w per position).
    public func set(_ pos: [(Int32, Int32, Int32)], delta d: Int) {
        let need = (1 + pos.count) * 16
        if buffer.length < need {
            buffer = ctx.device.makeBuffer(length: max(need, buffer.length * 2), options: .storageModeShared)!
        }
        let p = buffer.contents().bindMemory(to: Int32.self, capacity: need / 4)
        p[0] = Int32(pos.count); p[1] = Int32(d); p[2] = 0; p[3] = 0
        for (i, v) in pos.enumerated() {
            p[4 + 4 * i] = v.0; p[5 + 4 * i] = v.1; p[6 + 4 * i] = v.2; p[7 + 4 * i] = 0
        }
        mlen = pos.count; delta = d
    }
}

/// One image (or video frame group) in a prompt: its first token and its grid in the language model (patch grid /
/// merge), and the rows the tower gave for it.
public struct PromptImage: Sendable {
    /// First token of the image's pads in the prompt.
    public var start: Int
    /// Grid in language-model tokens: t, h, w (patch grid / merge in h and w).
    public var grid: (t: Int, h: Int, w: Int)
    /// SHA-256 of the preprocessed input and its grid: the prefix cache's key for the image's rows.
    public var key: [UInt8]
    public var tokens: Int { grid.t * grid.h * grid.w }
    public init(start: Int, grid: (t: Int, h: Int, w: Int), key: [UInt8]) {
        self.start = start; self.grid = grid; self.key = key
    }
}

public enum MRope {
    /// transformers' get_rope_index for one sequence of `n` tokens with these images (sorted by start): text advances by
    /// one; an image of grid (t, h, w) starting at s gets (s + t'·…, s + row, s + col) — t is s for an image — and the
    /// text after it continues at s + max(h, w). Returns the positions and the delta of the positions after the
    /// prompt (max + 1 − n).
    public static func positions(count n: Int, images: [PromptImage]) -> (pos: [(Int32, Int32, Int32)], delta: Int) {
        var out = [(Int32, Int32, Int32)]()
        out.reserveCapacity(n)
        var cur: Int32 = 0, i = 0
        var maxp: Int32 = -1
        for im in images.sorted(by: { $0.start < $1.start }) {
            precondition(im.start >= i, "images overlap")
            while i < im.start { out.append((cur, cur, cur)); maxp = cur; cur += 1; i += 1 }
            let (t, h, w) = (im.grid.t, im.grid.h, im.grid.w)
            for tt in 0..<t {
                for r in 0..<h {
                    for c in 0..<w {
                        let v = (cur + Int32(tt), cur + Int32(r), cur + Int32(c))
                        out.append(v)
                        maxp = max(maxp, v.0, v.1, v.2)
                    }
                }
            }
            i += im.tokens
            cur += Int32(max(h, w))
        }
        while i < n { out.append((cur, cur, cur)); maxp = cur; cur += 1; i += 1 }
        return (out, Int(maxp) + 1 - n)
    }
}
