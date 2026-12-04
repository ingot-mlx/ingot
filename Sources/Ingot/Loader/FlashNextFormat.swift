import Foundation

// Where FlashParts, ExpertStream and FlashPLERows find the experts and the PLE table rows:
// - `pack`: ingot's Qwen3.8-Flash-Next format (scripts/flashnext/fnformat.py): Q2 expert records from experts.bin and
//   the PLE table from ple.bin, described in config.json → "ingot".
// - `mlx`: Qwen4 MoE's MLX form (mlx-lm's qwen4_exp layout): 4-bit affine experts in `switch_mlp`, which ExpertStream
//   packs into one record per expert (gate, up and down: weights, scales and biases), and one 4-bit table per n-gram
//   head (`ple_embedding.ngram_embedding.{h}`), whose rows FlashPLERows reads and puts together; the n-gram hash
//   constants are computed from the config as mlx-lm does (the checkpoint does not store them).

/// Flash-Next weight layout (FlashParts).
public struct FlashNextFormat: Sendable {
    public enum Kind: Sendable { case pack, mlx }
    public let kind: Kind
    public let recordBytes: Int
    public let gateCodes: Int, gateScales: Int, upCodes: Int, upScales: Int, downCodes: Int, downScales: Int
    /// `mlx`: offsets of the biases in the record, and the 9 pieces (gate, up, down × weight, scales, biases) in
    /// record order with their bytes (ExpertStream's packed layout). Empty in `pack`.
    public let gateBiases: Int, upBiases: Int, downBiases: Int
    public let pieces: [(name: String, bytes: Int)]
    public let experts: Int, layers: Int
    public let pleRows: Int, pleRowBytes: Int, pleRowsPerPage: Int, plePage: Int, pleLayer: Int
    public let pleMult: [UInt64], pleOff: [UInt64], pleSize: [UInt64], pleEos: UInt32
    /// PLE heads (all of them, at most 16, and the 2-gram ones: the first ones).
    public let pleHeads: Int, pleHeadsPerNgram: Int
    /// Width per head of the PLE rows and group of their 4-bit quantization (32 in `pack`, 64 in Qwen4-35B-A3B).
    public let pleHeadDim: Int, pleGroup: Int

    public init(_ cfg: ModelConfig) throws {
        guard let blk = cfg.raw["ingot"] as? [String: Any], let ex = blk["experts"] as? [String: Any],
            let ple = blk["ple"] as? [String: Any], let off = ex["offsets"] as? [String: [String: NSNumber]]
        else { throw SafetensorsError.format("config.json without an \"ingot\" block (not our Flash-Next format)") }
        func i(_ d: [String: Any], _ k: String) throws -> Int {
            guard let v = d[k] as? NSNumber else {
                throw SafetensorsError.format("config.json ingot block: missing \(k)")
            }
            return v.intValue
        }
        kind = .pack
        recordBytes = try i(ex, "record_bytes")
        func o(_ m: String, _ k: String) throws -> Int {
            guard let v = off[m]?[k] else {
                throw SafetensorsError.format("config.json ingot block: missing \(m).\(k)")
            }
            return v.intValue
        }
        gateCodes = try o("gate", "codes"); gateScales = try o("gate", "scales")
        upCodes = try o("up", "codes"); upScales = try o("up", "scales")
        downCodes = try o("down", "codes"); downScales = try o("down", "scales")
        gateBiases = 0; upBiases = 0; downBiases = 0; pieces = []
        experts = try i(ex, "experts"); layers = try i(ex, "layers")
        pleRows = try i(ple, "rows"); pleRowBytes = try i(ple, "row_bytes")
        pleRowsPerPage = try i(ple, "rows_per_page"); plePage = try i(ple, "page_bytes"); pleLayer = try i(ple, "layer")
        func u64(_ k: String) -> [UInt64] { (ple[k] as? [NSNumber] ?? []).map { $0.uint64Value } }
        pleMult = u64("multipliers"); pleOff = u64("head_offsets"); pleSize = u64("head_vocab_sizes")
        pleEos = UInt32(try i(ple, "eos_token_id"))
        pleHeads = pleSize.count
        pleHeadsPerNgram = (cfg.text["heads_per_ngram"] as? NSNumber)?.intValue ?? 8
        // MLX 4-bit g32 rows: codes | bf16 scales | bf16 biases, of the per-head width (dim).
        let dim = (ple["dim"] as? NSNumber)?.intValue ?? 160
        pleHeadDim = dim
        pleGroup = 32
        guard recordBytes % 16384 == 0, pleMult.count == 3, pleOff.count == pleHeads, (1...16).contains(pleHeads),
            pleHeadsPerNgram <= pleHeads, dim % 32 == 0, pleRowBytes == dim / 2 + dim / 32 * 4
        else { throw SafetensorsError.format("config.json ingot block: unsupported Flash-Next format") }
    }

    /// Qwen4 MoE in its MLX form, from the config and the tensor headers of `store`.
    public init(mlx cfg: ModelConfig, store: SafetensorsStore) throws {
        kind = .mlx
        let t = cfg.text
        func int(_ k: String) -> Int? { (t[k] as? NSNumber)?.intValue }
        guard let E = cfg.numExperts, let n = int("ngram_size"), let hpn = int("heads_per_ngram"),
            let pleDim = int("ple_embed_dim"), let base = int("ngram_vocab_size_base"),
            let ids = t["ple_layer_ids"] as? [NSNumber], ids.count == 1
        else { throw SafetensorsError.format("Qwen4 MoE: config without the MoE or n-gram PLE keys") }
        experts = E
        layers = cfg.numLayers
        // Expert record: gate, up and down, each weights | scales | biases, with the per-expert bytes of the tensors
        // (every layer the same; ExpertStream checks it).
        let pre = try store.layerPrefix(0) + "mlp.switch_mlp."
        var ps: [(String, Int)] = []
        var offs: [String: Int] = [:]
        var acc = 0
        for proj in ["gate_proj", "up_proj", "down_proj"] {
            let w = try store.info(pre + proj + ".weight")
            guard w.dtype == .u32, w.shape.count == 3, w.shape[0] == E, let q = cfg.quant(for: pre + proj),
                q.bits == 4, q.groupSize == 64, q.mode == "affine"
            else { throw SafetensorsError.format("Qwen4 MoE: \(pre + proj) must be 4-bit affine g64 [E, ·, ·]") }
            for part in ["weight", "scales", "biases"] {
                let ti = try store.info(pre + proj + "." + part)
                guard ti.byteCount % E == 0 else { throw SafetensorsError.format("Qwen4 MoE: \(ti.name)") }
                offs[proj + "." + part] = acc
                ps.append((proj + "." + part, ti.byteCount / E))
                acc += ti.byteCount / E
            }
        }
        pieces = ps
        recordBytes = acc
        gateCodes = offs["gate_proj.weight"]!; gateScales = offs["gate_proj.scales"]!
        gateBiases = offs["gate_proj.biases"]!
        upCodes = offs["up_proj.weight"]!; upScales = offs["up_proj.scales"]!; upBiases = offs["up_proj.biases"]!
        downCodes = offs["down_proj.weight"]!; downScales = offs["down_proj.scales"]!
        downBiases = offs["down_proj.biases"]!
        // n-gram PLE: `ple_layer_ids` counts from 1; one table per head with its own prime size, mlx-lm's constants.
        let ple = ids[0].intValue - 1
        pleLayer = ple
        let H = (n - 1) * hpn
        pleHeads = H
        pleHeadsPerNgram = hpn
        let eosAny = t["eos_token_id"] ?? cfg.raw["eos_token_id"]
        let eos = (eosAny as? NSNumber)?.intValue ?? (eosAny as? [NSNumber])?.first?.intValue
        guard let eos, n == 3, (1...16).contains(H), pleDim % H == 0 else {
            throw SafetensorsError.format(
                "Qwen4 MoE: unsupported n-gram PLE (n \(n), \(H) heads, eos \(String(describing: eos)))")
        }
        pleEos = UInt32(eos)
        let sizes = Self.ngramHeadSizes(base: base, heads: H, pleIndex: 0)
        pleSize = sizes.map(UInt64.init)
        var o: [UInt64] = []
        var tot: UInt64 = 0
        for s in pleSize { o.append(tot); tot += s }
        pleOff = o
        pleRows = Int(tot)
        pleMult = Self.ngramMultipliers(vocab: cfg.vocabSize, n: n, seed: ((t["seed"] as? NSNumber)?.intValue ?? 1234))
        let dim = pleDim / H
        pleHeadDim = dim
        let tp = try store.layerPrefix(ple) + "ple.ple_embedding.ngram_embedding."
        let sc = try store.info(tp + "0.scales")
        guard sc.shape.count == 2, sc.shape[1] > 0, dim % sc.shape[1] == 0 else {
            throw SafetensorsError.format("Qwen4 MoE: n-gram table scales \(sc.shape)")
        }
        pleGroup = dim / sc.shape[1]
        pleRowBytes = dim / 2 + dim / pleGroup * 4
        for h in 0..<H {
            let w = try store.info(tp + "\(h).weight")
            guard w.dtype == .u32, w.shape == [sizes[h], dim / 8] else {
                throw SafetensorsError.format(
                    "Qwen4 MoE: n-gram table \(h) \(w.shape), expected [\(sizes[h]), \(dim / 8)]")
            }
        }
        pleRowsPerPage = 0; plePage = 0
    }

    /// Rows of each n-gram head's table (mlx-lm qwen4_exp `NGramEmbedding`): the primes after `base` − 1, the g-th
    /// one for global head g = pleIndex · heads + h.
    public static func ngramHeadSizes(base: Int, heads: Int, pleIndex: Int) -> [Int] {
        func isPrime(_ v: Int) -> Bool {
            if v < 2 { return false }
            if v % 2 == 0 { return v == 2 }
            var d = 3
            while d * d <= v {
                if v % d == 0 { return false }
                d += 2
            }
            return true
        }
        var out: [Int] = []
        var p = base - 1
        for g in 0..<(pleIndex * heads + heads) {
            p += 1
            while !isPrime(p) { p += 1 }
            if g >= pleIndex * heads { out.append(p) }
        }
        return out
    }

    /// Odd multipliers of the n-gram hash (mlx-lm qwen4_exp `_ngram_multipliers`, splitmix64 of the seed).
    public static func ngramMultipliers(vocab: Int, n: Int, seed: Int) -> [UInt64] {
        let gamma: UInt64 = 0x9E37_79B9_7F4A_7C15
        func splitmix(_ v0: UInt64) -> UInt64 {
            var v = v0 &+ gamma
            v = (v ^ (v >> 30)) &* 0xBF58_476D_1CE4_E5B9
            v = (v ^ (v >> 27)) &* 0x94D0_49BB_1331_11EB
            return v ^ (v >> 31)
        }
        let half = max(1, UInt64(Int64.max) / UInt64(max(vocab, 1)) / 2)
        return (0..<n).map { i in 2 * (splitmix(UInt64(seed) &+ gamma &* UInt64(i + 1)) % half) + 1 }
    }

    /// Indices into the PLE table (`pleHeads` per position) of `tokens` with 2 context tokens in front (`ctx`), like mlx-vlm:
    /// a previous token that crosses an EOS (within the context + tokens window) is EOS.
    public func pleIndices(context ctx: [UInt32], tokens: [UInt32]) -> [UInt32] {
        precondition(ctx.count == 2)
        let h = ctx + tokens
        let H = pleHeads, HN = pleHeadsPerNgram
        var out = [UInt32](repeating: 0, count: tokens.count * H)
        var lastEos = -1  // last EOS strictly before the position
        for p in 0..<h.count {
            if p >= 2 {
                let inSeg = p - (lastEos + 1)
                let t0 = UInt64(h[p]), t1 = UInt64(inSeg >= 1 ? h[p - 1] : pleEos)
                let t2 = UInt64(inSeg >= 2 ? h[p - 2] : pleEos)
                let m2 = (t0 &* pleMult[0]) ^ (t1 &* pleMult[1]), m3 = m2 ^ (t2 &* pleMult[2])
                for k in 0..<H {
                    out[(p - 2) * H + k] = UInt32((k < HN ? m2 : m3) % pleSize[k] + pleOff[k])
                }
            }
            if h[p] == pleEos { lastEos = p }
        }
        return out
    }
}
