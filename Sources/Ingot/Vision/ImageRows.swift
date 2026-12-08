import Foundation
import Metal

/// The image rows of the prompt being read (set by InferenceEngine before preparing it): the tower's output of each
/// image token, written over the token embeddings in prefill (`vis_inject`), and the RoPE positions of the prompt.
/// The prefix cache works on key ids: each image token is a key word (high bit set) derived from the image's hash,
/// so a different image never matches; the model reads them as the image (or video) pad token.
public final class ImageRows {
    /// Row of the tower's output of each prompt position, −1 for text ([n] int32).
    let map: MTLBuffer
    /// Tower output rows [image tokens, hidden] fp32.
    let rows: MTLBuffer
    public let count: Int
    let spans: [Range<Int>]

    init(map: MTLBuffer, rows: MTLBuffer, count: Int, spans: [Range<Int>]) {
        self.map = map; self.rows = rows; self.count = count; self.spans = spans
    }

    func overlaps(_ r: Range<Int>) -> Bool { spans.contains { $0.overlaps(r) } }
}

/// Key words of image tokens in the ids the engine (prefix cache, live state, snapshots) compares.
public enum ImageKey {
    public static let flag: UInt32 = 0x8000_0000, videoFlag: UInt32 = 0x4000_0000
    public static func isKey(_ t: UInt32) -> Bool { t & flag != 0 }

    /// The key words of an image's `count` tokens: SHA-256 of (hash, index) truncated to 30 bits, flagged.
    public static func words(hash: [UInt8], count: Int, video: Bool) -> [UInt32] {
        var out = [UInt32](repeating: 0, count: count)
        var h = Hasher64(hash)
        for i in 0..<count {
            out[i] = flag | (video ? videoFlag : 0) | UInt32(truncatingIfNeeded: h.next()) & 0x3FFF_FFFF
        }
        return out
    }

    /// splitmix64 seeded from the hash: a stream of words per image (deterministic, no allocation per token).
    struct Hasher64 {
        var s: UInt64
        init(_ h: [UInt8]) {
            var x: UInt64 = 0x9E37_79B9_7F4A_7C15
            for (i, b) in h.enumerated() {
                x ^= UInt64(b) << UInt64((i % 8) * 8); if i % 8 == 7 { x = x &* 0x100_0000_01B3 }
            }
            s = x
        }
        mutating func next() -> UInt64 {
            s &+= 0x9E37_79B9_7F4A_7C15
            var z = s
            z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
            z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
            return z ^ (z >> 31)
        }
    }
}

extension HybridModel {
    /// The id the model reads for a key word (image or video pad) or a token.
    @inline(__always) func realToken(_ t: UInt32) -> UInt32 {
        guard ImageKey.isKey(t) else { return t }
        return t & ImageKey.videoFlag != 0 ? UInt32(visionTokens.video) : UInt32(visionTokens.image)
    }
    func realTokens(_ ids: [UInt32]) -> [UInt32] {
        ids.contains(where: ImageKey.isKey) ? ids.map(realToken) : ids
    }

    /// RoPE positions of the prompt about to be read (images: mRoPE; none: each position itself). The image rows
    /// are dropped; `attachImageRows` gives those the prefill needs.
    public func setImagePositions(prompt n: Int, images: [PromptImage]) {
        imageRows = nil
        if images.isEmpty { ropePos.setText(); return }
        let (pos, delta) = MRope.positions(count: n, images: images)
        ropePos.set(pos, delta: delta)
    }

    /// The tower's rows of these images (each [tokens · hidden] fp32), written over their tokens' embeddings in the
    /// prefill. Images not given (already in the cache) are text-free positions the prefill does not read.
    public func attachImageRows(prompt n: Int, _ items: [(image: PromptImage, rows: [Float])]) {
        guard !items.isEmpty else { imageRows = nil; return }
        var map = [Int32](repeating: -1, count: n)
        var all = [Float]()
        var k: Int32 = 0
        var spans: [Range<Int>] = []
        for (im, r) in items {
            precondition(r.count == im.tokens * hidden, "image rows: \(r.count) for \(im.tokens) tokens")
            for j in 0..<im.tokens { map[im.start + j] = k; k += 1 }
            all += r
            spans.append(im.start..<(im.start + im.tokens))
        }
        imageRows = ImageRows(map: ctx.buffer(map), rows: ctx.buffer(all), count: Int(k), spans: spans)
    }

    /// After the embeddings of prefill rows [pos0, pos0 + rows): the image rows among them.
    func encodeImageRows(_ e: MTLComputeCommandEncoder, dst: MTLBuffer, pos0: Int, rows: Int) throws {
        guard let ir = imageRows, ir.overlaps(pos0..<(pos0 + rows)) else { return }
        let copies = fn.map { $0.W / hidden } ?? 1
        var p = (UInt32(pos0), UInt32(hidden), UInt32(hidden * copies), UInt32(copies), UInt32(ir.map.length / 4))
        e.setComputePipelineState(try ctx.pipeline("vis_inject"))
        e.setBuffer(dst, offset: 0, index: 0); e.setBuffer(ir.rows, offset: 0, index: 1)
        e.setBuffer(ir.map, offset: 0, index: 2)
        e.setBytes(&p, length: MemoryLayout.size(ofValue: p), index: 3)
        e.dispatchThreads(
            MTLSize(width: hidden, height: rows, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    }
}
