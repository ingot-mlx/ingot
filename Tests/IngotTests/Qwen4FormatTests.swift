import Foundation
import Metal
import Testing

@testable import Ingot

/// Qwen4 MoE's MLX form (FlashNextFormat.Kind.mlx): the n-gram hash constants the engine computes from the config,
/// as mlx-lm does, against the ones Qwen/Qwen4-35B-A3B stores in its checkpoint (which the MLX conversion drops), and
/// the lossless widening of its 4-bit hyper-connections to 8 bits.
struct Qwen4FormatTests {
    /// `model.language_model.layers.1.ple.ple_embedding.{layer_multipliers, ngram_heads_vocab_sizes,
    /// ngram_heads_offsets}` of Qwen/Qwen4-35B-A3B (int64).
    static let multipliers: [UInt64] = [23_703_573_157_769, 20_109_073_645_365, 8_052_911_324_071]
    static let sizes = [
        10_000_019, 10_000_079, 10_000_103, 10_000_121, 10_000_139, 10_000_141, 10_000_169, 10_000_189, 10_000_223,
        10_000_229, 10_000_247, 10_000_253, 10_000_261, 10_000_271, 10_000_303, 10_000_339,
    ]
    static let offsets: [UInt64] = [
        0, 10_000_019, 20_000_098, 30_000_201, 40_000_322, 50_000_461, 60_000_602, 70_000_771, 80_000_960, 90_001_183,
        100_001_412, 110_001_659, 120_001_912, 130_002_173, 140_002_444, 150_002_747,
    ]

    @Test func ngramConstantsMatchTheCheckpoint() {
        #expect(FlashNextFormat.ngramMultipliers(vocab: 248_320, n: 3, seed: 1234) == Self.multipliers)
        let s = FlashNextFormat.ngramHeadSizes(base: 10_000_000, heads: 16, pleIndex: 0)
        #expect(s == Self.sizes)
        var o: [UInt64] = []
        var acc: UInt64 = 0
        for v in s { o.append(acc); acc += UInt64(v) }
        #expect(o == Self.offsets)
    }

    /// widened8 keeps every weight: s·q + b of the 4-bit matrix equals s'·q' + b of the 8-bit one, in fp32.
    @Test func widened8KeepsTheWeights() throws {
        guard let dev = MTLCreateSystemDefaultDevice() else { return }
        let N = 3, K = 128, G = K / 64
        var words = [UInt32](repeating: 0, count: N * K / 8)
        for i in words.indices { words[i] = UInt32(truncatingIfNeeded: i &* 2_654_435_761 &+ 12345) }
        let sc = (0..<(N * G)).map { floatToBF16(0.01 * Float($0 + 1) - 0.017) }
        let bi = (0..<(N * G)).map { floatToBF16(-0.05 * Float($0) + 0.003) }
        func buf<T>(_ a: [T]) -> MTLBuffer {
            a.withUnsafeBytes { dev.makeBuffer(bytes: $0.baseAddress!, length: $0.count)! }
        }
        let q4 = DenseQ(w: buf(words), s: buf(sc), b: buf(bi), N: N, K: K, bits: 4)
        let q8 = try q4.widened8(device: dev)
        #expect(q8.bits == 8 && q8.N == N && q8.K == K)
        let w8 = q8.w.contents().bindMemory(to: UInt8.self, capacity: N * K)
        let s8 = q8.s.contents().bindMemory(to: UInt16.self, capacity: N * G)
        for r in 0..<N {
            for k in 0..<K {
                let i = r * K + k, g = r * G + k / 64
                let c4 = Float((words[i / 8] >> UInt32(4 * (i % 8))) & 15)
                let v4 = bf16ToFloat(sc[g]) * c4 + bf16ToFloat(bi[g])
                let v8 = bf16ToFloat(s8[g]) * Float(w8[i]) + bf16ToFloat(bi[g])
                #expect(v4 == v8, "row \(r) column \(k)")
            }
        }
    }
}
