import Foundation

/// One MoE layer at one position: ingot's chosen experts by rank (as its router kernel wrote them) and the router
/// logits [E] of ingot, the fp32 reference and mlx-lm bf16.
public struct RouterLayer: Sendable {
    public let experts: [Int]
    public let ingot, f32, bf16: [Float]

    public init(experts: [Int], ingot: [Float], f32: [Float], bf16: [Float]) {
        self.experts = experts; self.ingot = ingot; self.f32 = f32; self.bf16 = bf16
    }
}

/// Where ingot's expert choice first leaves the fp32 reference's, and where its router logits first stray further
/// from fp32 than mlx-lm bf16's do (ingot-dev kl / vision --kl with --router-at).
public struct RouterVerdict {
    public struct Diff: Equatable {
        public let layer: Int
        /// The reference's k-th − (k+1)-th largest logit at that layer.
        public let margin: Float
        /// The largest reference logit gap between an expert ingot dropped and one it took (the margin when it swapped
        /// the k-th for the (k+1)-th).
        public let gap: Float
        /// max over E of |bf16 − f32| and of |ingot − f32| there.
        public let bf16Error, ingotError: Float
        /// Ingot's exchange is within mlx-lm bf16's own error: a near-tie, not an ingot divergence.
        public var nearTie: Bool { gap <= bf16Error }
    }
    /// The first layer whose expert set differs from the reference's top-k, or nil.
    public let diff: Diff?
    /// The first differing layer whose flip is not a near-tie (beyond mlx-lm bf16's error), or nil.
    public let beyond: Diff?
    /// The first layer where ingot's relative router-logit error (L2) exceeds mlx-lm bf16's, or nil.
    public let aboveBF16: Int?
    /// Relative L2 error of the router logits against fp32, per layer.
    public let relIngot, relBF16: [Float]
}

public enum RouterCompare {
    /// The k largest logits' indices by descending logit, ties to the lower index: the reference's choice.
    public static func topK(_ logits: [Float], _ k: Int) -> [Int] {
        Array(logits.indices.sorted { logits[$0] > logits[$1] || (logits[$0] == logits[$1] && $0 < $1) }.prefix(k))
    }

    /// A `--force-router` file ({row: {layer: experts}}) of ingot's experts: prompt row p of P is row p − (P − 1) (the
    /// last, 0: logits row 0), step j (0-based) row j + 1. `prefill` and `steps` are [row][layer] → experts.
    public static func forceSpec(prefill: [[[Int]]], steps: [[[Int]]]) -> [String: [String: [Int]]] {
        func layers(_ ls: [[Int]]) -> [String: [Int]] {
            Dictionary(uniqueKeysWithValues: ls.enumerated().map { (String($0), $1) })
        }
        var spec: [String: [String: [Int]]] = [:]
        for (p, ls) in prefill.enumerated() { spec[String(p - (prefill.count - 1))] = layers(ls) }
        for (j, ls) in steps.enumerated() { spec[String(j + 1)] = layers(ls) }
        return spec
    }

    public static func verdict(_ layers: [RouterLayer], k: Int) -> RouterVerdict {
        func rel(_ x: [Float], _ ref: [Float]) -> Float {
            var d = 0.0, n = 0.0
            for (a, b) in zip(x, ref) { d += Double(a - b) * Double(a - b); n += Double(b) * Double(b) }
            return Float((d / max(n, 1e-300)).squareRoot())
        }
        func maxErr(_ x: [Float], _ ref: [Float]) -> Float { zip(x, ref).map { abs($0 - $1) }.max() ?? 0 }
        let diffs = layers.enumerated().compactMap { i, l -> RouterVerdict.Diff? in
            let ref = Set(topK(l.f32, k)), ing = Set(l.experts)
            guard ref != ing else { return nil }
            let s = l.f32.sorted(by: >)
            let gap = ref.subtracting(ing).map { l.f32[$0] }.max()! - ing.subtracting(ref).map { l.f32[$0] }.min()!
            return RouterVerdict.Diff(
                layer: i, margin: s[k - 1] - s[k], gap: gap, bf16Error: maxErr(l.bf16, l.f32),
                ingotError: maxErr(l.ingot, l.f32))
        }
        let ri = layers.map { rel($0.ingot, $0.f32) }, rb = layers.map { rel($0.bf16, $0.f32) }
        return RouterVerdict(
            diff: diffs.first, beyond: diffs.first { !$0.nearTie }, aboveBF16: ri.indices.first { ri[$0] > rb[$0] },
            relIngot: ri, relBF16: rb)
    }
}
