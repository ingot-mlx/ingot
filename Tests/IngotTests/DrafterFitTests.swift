import Foundation
import Ingot
import IngotBench
import Testing

/// Which drafter each model runs with (DrafterFit.swift), with the real configs of ref/toy/real/ and the
/// drafters' config.json written to a temporary directory: no weights, no GPU. The family's default drafter (Qwen3.6's)
/// fits the Heretic and not Qwen3.5 0.8B (hidden) or 2B (target layers past its 24); `--drafter none` gives none.
@Suite struct DrafterFitTests {
    /// The drafters' config.json, trimmed to what the check reads (copied from the HF cache and the 27B pack).
    static func drafter(hidden: Int, targets: [Int], layers: Int) -> [String: Any] {
        [
            "hidden_size": hidden, "num_target_layers": layers, "head_dim": 128, "num_attention_heads": 32,
            "num_key_value_heads": 8, "sliding_window": 2048,
            "dflash_config": [
                "block_size": 8, "conv_group_size": 16, "conv_kernel_size": 2, "selector_rank": 256,
                "selector_top_k": 16, "target_layer_ids": targets,
            ] as [String: Any],
        ]
    }
    static var q36: [String: Any] { drafter(hidden: 2048, targets: [1, 6, 11, 16, 22, 27, 32, 37], layers: 40) }
    static var q27: [String: Any] { drafter(hidden: 5120, targets: [5, 19, 33, 47, 61], layers: 64) }
    static var flash: [String: Any] { drafter(hidden: 2560, targets: [5, 15, 25, 35, 45], layers: 48) }
    /// RadixArk/Qwen4-35B-A3B-Dflash2: 16/2 heads of 128, causal block, no `num_target_layers` (null in its config).
    static var qwen4: [String: Any] {
        var d = drafter(hidden: 2048, targets: [19, 23, 27, 31, 35], layers: 40)
        d["num_attention_heads"] = 16
        d["num_key_value_heads"] = 2
        d["is_causal"] = true
        d.removeValue(forKey: "num_target_layers")
        return d
    }

    static func real(_ name: String) throws -> [String: Any] { try ToyReal.load(name, root: ModelSpecTests.repo).json }
    static func dims(_ name: String) throws -> (hidden: Int, layers: Int) {
        let c = try ModelConfig(json: try real(name))
        return (c.hiddenSize, c.numLayers)
    }

    @Test func mismatchByConfig() throws {
        func check(_ d: [String: Any], _ model: String) throws -> String? {
            let m = try Self.dims(model)
            return DFlash2Drafter.mismatch(config: d, hidden: m.hidden, layers: m.layers, v1: false)
        }
        #expect(try check(Self.q36, "qwen3.6-35b-a3b") == nil)
        #expect(try check(Self.q27, "qwen3.8-27b") == nil)
        #expect(try check(Self.flash, "qwen3.8-flash-next") == nil)
        #expect(try check(Self.qwen4, "qwen4-35b-a3b") == nil)
        // 16 q heads fit only over 2 KV heads (the `_kv2` kernels), 2 KV heads only under 16 q heads.
        var q4heads = Self.qwen4
        q4heads["num_key_value_heads"] = 4
        #expect(try check(q4heads, "qwen4-35b-a3b")?.hasPrefix("heads 16/4") == true)
        q4heads["num_key_value_heads"] = 2
        q4heads["num_attention_heads"] = 32
        #expect(try check(q4heads, "qwen4-35b-a3b")?.hasPrefix("heads 32/2") == true)
        #expect(try check(Self.q36, "qwen3.8-27b") == "hidden 2048 vs 5120")
        #expect(try check(Self.q36, "qwen3.5-0.8b") == "hidden 2048 vs 1024")
        // Same hidden as the 2B: it would pass the old guard and capture layers that do not exist.
        #expect(try check(Self.q36, "qwen3.5-2b") == "target layer 27 ≥ 24 layers")
        var n = Self.q36
        n["num_target_layers"] = 48
        #expect(try check(n, "qwen3.6-35b-a3b") == "num_target_layers 48 vs 40")
        var heads = Self.q36
        heads["num_attention_heads"] = 16
        #expect(try check(heads, "qwen3.6-35b-a3b")?.hasPrefix("heads 16/8") == true)
        // DFlash2 blocks of 8 and 16 (Muse Glimmer's); any other is a named error.
        var block = Self.q36
        var bdc = try #require(block["dflash_config"] as? [String: Any])
        bdc["block_size"] = 16
        block["dflash_config"] = bdc
        #expect(try check(block, "qwen3.6-35b-a3b") == nil)
        bdc["block_size"] = 12
        block["dflash_config"] = bdc
        #expect(try check(block, "qwen3.6-35b-a3b") == "DFlash2 block, window, conv or selector not supported")
        // DFlash v1 does not need the DFlash2 block; unknown v1/v2 (no headers) skips that check.
        #expect(DFlash2Drafter.mismatch(config: block, hidden: 2048, layers: 40, v1: true) == nil)
        #expect(DFlash2Drafter.mismatch(config: block, hidden: 2048, layers: 40, v1: nil) == nil)
        // gpt-oss 20b's DFlash v1 (z-lab/gpt-oss-20b-DFlash): 64/8 heads of 64 with biases and YaRN fit; biases or a
        // scaled RoPE with heads of 128 do not, nor other head shapes or MLP biases.
        let rope: [String: Any] = [
            "rope_type": "yarn", "factor": 32.0, "original_max_position_embeddings": 4096, "beta_fast": 32.0,
            "beta_slow": 1.0, "truncate": false,
        ]
        var oss: [String: Any] = [
            "hidden_size": 2880, "num_target_layers": 24, "head_dim": 64, "num_attention_heads": 64,
            "num_key_value_heads": 8, "attention_bias": true, "rope_theta": 150000, "rope_scaling": rope,
            "dflash_config": ["mask_token_id": 200000, "target_layer_ids": [1, 6, 11, 16, 21]] as [String: Any],
        ]
        let g = try Self.dims("gpt-oss-20b")
        func v1(_ d: [String: Any]) -> String? {
            DFlash2Drafter.mismatch(config: d, hidden: g.hidden, layers: g.layers, v1: true)
        }
        #expect(v1(oss) == nil)
        oss["num_attention_heads"] = 32
        #expect(v1(oss)?.hasPrefix("heads 32/8 of 64") == true)
        oss["num_attention_heads"] = 64
        oss["mlp_bias"] = true
        #expect(v1(oss) == "MLP biases")
        var biased = Self.q36
        biased["attention_bias"] = true
        #expect(try check(biased, "qwen3.6-35b-a3b")?.hasPrefix("attention biases or a scaled RoPE") == true)
        var yarn = Self.q36
        yarn["rope_scaling"] = rope
        #expect(try check(yarn, "qwen3.6-35b-a3b")?.hasPrefix("attention biases or a scaled RoPE") == true)
    }

    /// A temporary tree with model and drafter directories (config.json only).
    final class Tree {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("drafterfit-\(UUID().uuidString)")
        func dir(_ name: String, _ json: [String: Any]) throws -> URL {
            let d = root.appendingPathComponent(name)
            try FileManager.default.createDirectory(at: d, withIntermediateDirectories: true)
            try JSONSerialization.data(withJSONObject: json).write(to: d.appendingPathComponent("config.json"))
            return d
        }
        deinit { try? FileManager.default.removeItem(at: root) }
    }

    @Test func resolution() throws {
        let t = Tree()
        // The HF cache: the family drafters, by name.
        let cache = [
            "incoai/Qwen3.6-35B-A3B-DFlash2": try t.dir("hf-q36", Self.q36),
            "incoai/Qwen3.8-Flash-Next-DFlash2": try t.dir("hf-flash", Self.flash),
        ]
        func locate(_ s: String) throws -> URL {
            guard let u = cache[s] else { throw SafetensorsError.io("cannot find \(s)") }
            return u
        }
        var logged: [String] = []
        func resolve(_ dir: URL, option: String? = nil, toyPack: Bool = true) throws -> URL? {
            try DFlash2Drafter.resolve(
                modelDir: dir, config: try ModelConfig(directory: dir), option: option, toyPack: toyPack,
                locate: locate
            ) { logged.append($0) }
        }
        let heretic = try t.dir("heretic", try Self.real("qwen3.6-35b-a3b"))
        let q27 = try t.dir("q27", try Self.real("qwen3.8-27b"))
        _ = try t.dir("q27/drafter", Self.q27)
        let flash = try t.dir("flash", try Self.real("qwen3.8-flash-next"))
        let q08 = try t.dir("q08", try Self.real("qwen3.5-0.8b"))
        let q2 = try t.dir("q2", try Self.real("qwen3.5-2b"))
        let granite = try t.dir("granite", try Self.real("granite-4.1-3b"))
        var toyJSON = try Self.real("granite-4.1-3b")
        toyJSON["ingot_toy"] = ["arch": "granite", "seed": 1] as [String: Any]
        let toyGranite = try t.dir("toy-granite", toyJSON)
        _ = try t.dir("toy-granite/drafter", Self.drafter(hidden: 2560, targets: [0, 1, 2, 3], layers: 40))

        // The same as before for the models whose drafter fits.
        #expect(try resolve(heretic) == cache["incoai/Qwen3.6-35B-A3B-DFlash2"])
        #expect(try resolve(q27) == q27.appendingPathComponent("drafter"))
        #expect(try resolve(flash) == cache["incoai/Qwen3.8-Flash-Next-DFlash2"])
        #expect(logged.isEmpty)
        // Qwen3.5 0.8B and 2B: the family's does not fit, so no drafter and one line saying why.
        #expect(try resolve(q08) == nil)
        #expect(try resolve(q2) == nil)
        #expect(logged.count == 2)
        #expect(logged.first?.contains("hidden 2048 vs 1024") == true)
        #expect(logged.last?.contains("target layer 27 ≥ 24 layers") == true)
        // --drafter none: none, also in a family that has one (ingot-dev gen, reuse, prefixcache, splitcheck).
        for d in [heretic, q27, flash, q08] { #expect(try resolve(d, option: "none") == nil) }
        // --drafter with a name: that one, and an error if it does not fit.
        let q36Name = "incoai/Qwen3.6-35B-A3B-DFlash2"
        #expect(try resolve(heretic, option: q36Name) == cache[q36Name])
        #expect(throws: SafetensorsError.self) { try resolve(q08, option: q36Name) }
        #expect(throws: SafetensorsError.self) { try resolve(q2, option: q36Name) }
        // A family without drafter: none; the toy's `drafter/` only with toyPack (every ingot-dev check passes it).
        #expect(try resolve(granite) == nil)
        #expect(try resolve(toyGranite, toyPack: false) == nil)
        #expect(try resolve(toyGranite) == toyGranite.appendingPathComponent("drafter"))
        // Gemma 4: z-lab's DFlash v1 by default only on the 26B-A4B (hidden 2816), an error if it is missing from the
        // cache; E2B and 31B run without one and do not look it up (locate would throw).
        let g26 = try t.dir("g26", try Self.real("gemma4-26b-a4b"))
        let gemmaV1: [String: Any] = [
            "hidden_size": 2816, "num_target_layers": 30, "head_dim": 128, "num_attention_heads": 32,
            "num_key_value_heads": 8, "sliding_window": 2048, "block_size": 16,
            "dflash_config": ["mask_token_id": 4, "target_layer_ids": [1, 6, 11, 17, 22, 27]] as [String: Any],
        ]
        let gName = "z-lab/gemma-4-26B-A4B-it-DFlash"
        let gDir = try t.dir("hf-gemma", gemmaV1)
        #expect(throws: SafetensorsError.self) { try resolve(g26) }
        #expect(
            try DFlash2Drafter.resolve(
                modelDir: g26, config: try ModelConfig(directory: g26), option: nil, toyPack: true,
                locate: { $0 == gName ? gDir : try locate($0) }, log: { _ in }) == gDir)
        #expect(try resolve(g26, option: "none") == nil)
        for name in ["gemma4-e2b", "gemma4-e4b", "gemma4-31b"] {
            #expect(try resolve(try t.dir(name, try Self.real(name))) == nil, "\(name)")
        }
        // gpt-oss: z-lab's DFlash v1 by default only on the 20b (hidden 2880, 24 layers), an error that says how to
        // download it if it is missing; a 120b-like config (36 layers) runs without one and does not look it up.
        let oss20 = try t.dir("oss20", try Self.real("gpt-oss-20b"))
        var oss120JSON = try Self.real("gpt-oss-20b")
        oss120JSON["num_hidden_layers"] = 36
        oss120JSON["layer_types"] = (0..<36).map { $0 % 2 == 0 ? "sliding_attention" : "full_attention" }
        let oss120 = try t.dir("oss120", oss120JSON)
        let ossV1: [String: Any] = [
            "hidden_size": 2880, "num_target_layers": 24, "head_dim": 64, "num_attention_heads": 64,
            "num_key_value_heads": 8, "attention_bias": true, "rope_theta": 150000, "block_size": 8,
            "dflash_config": ["mask_token_id": 200000, "target_layer_ids": [1, 6, 11, 16, 21]] as [String: Any],
        ]
        let ossName = "z-lab/gpt-oss-20b-DFlash"
        let ossDir = try t.dir("hf-oss", ossV1)
        #expect(try ModelConfig(directory: oss20).spec?.defaultDrafter == ossName)
        #expect(try ModelConfig(directory: oss120).spec?.defaultDrafter == nil)
        do {
            _ = try resolve(oss20)
            Issue.record("a missing default drafter must be a load error")
        } catch {
            #expect("\(error)".contains("hf download \(ossName)") && "\(error)".contains("--drafter none"))
        }
        #expect(
            try DFlash2Drafter.resolve(
                modelDir: oss20, config: try ModelConfig(directory: oss20), option: nil, toyPack: true,
                locate: { $0 == ossName ? ossDir : try locate($0) }, log: { _ in }) == ossDir)
        #expect(try resolve(oss20, option: "none") == nil)
        #expect(try resolve(oss120) == nil)
        // Qwen4 MoE: RadixArk's DFlash2 by default on Qwen4-35B-A3B (hidden 2048, 40 layers), an error that says how
        // to download it if it is missing from the cache.
        let q4 = try t.dir("q4", try Self.real("qwen4-35b-a3b"))
        let q4Name = "RadixArk/Qwen4-35B-A3B-Dflash2"
        let q4Dir = try t.dir("hf-qwen4", Self.qwen4)
        #expect(try ModelConfig(directory: q4).spec?.defaultDrafter == q4Name)
        do {
            _ = try resolve(q4)
            Issue.record("a missing default drafter must be a load error")
        } catch {
            #expect("\(error)".contains("hf download \(q4Name)"))
        }
        #expect(
            try DFlash2Drafter.resolve(
                modelDir: q4, config: try ModelConfig(directory: q4), option: nil, toyPack: true,
                locate: { $0 == q4Name ? q4Dir : try locate($0) }, log: { _ in }) == q4Dir)
        #expect(try resolve(q4, option: "none") == nil)
        // A drafter missing from the cache is still an error (ingot plan and ingot info go without it: plannedDrafterDir).
        let lost = try t.dir("lost", try Self.real("qwen3.6-35b-a3b"))
        #expect(throws: SafetensorsError.self) {
            try DFlash2Drafter.resolve(
                modelDir: lost, config: try ModelConfig(directory: lost), option: nil, toyPack: true,
                locate: { throw SafetensorsError.io("cannot find \($0)") }, log: { _ in })
        }
    }
}
