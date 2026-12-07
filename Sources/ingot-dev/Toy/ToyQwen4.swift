import Foundation
import Ingot
import IngotBench

// Toy Qwen4 MoE (qwen4_moe) in its MLX form, as mlx-lm's qwen4_exp saves it (mlx-community/Qwen4-35B-A3B-4bit-text):
// `model.` names and `lm_head`, norms already folded to 1 + w in bf16, block_inject merged into the HC mix down, the
// bf16 router, everything else 4-bit affine g64, and one 4-bit table per n-gram head in layer 1. FlashParts runs it
// with the experts packed by ExpertStream and the table rows read by FlashPLERows. No drafter (the family has none).
// Cuts (ToyCut, ToyDims.qwen4Moe): 4 layers, vocabulary, expert and shared intermediate 128, and n-gram tables of ~4K
// rows (ToyConfig.qwen4NgramBase); hidden, HC, QSA and PLE widths are the real ones.
func writeToyQwen4(_ dir: URL, seed: UInt64, _ d: ToyDims) throws {
    let t = d.real.text
    let H = d.hidden, E = d.experts
    guard let hcS = t["hc_count"] as? Int, let R = t["hc_lowrank"] as? Int, let ixH = t["indexer_n_heads"] as? Int,
        let ixD = t["indexer_head_dim"] as? Int, let ixKV = t["indexer_kv_heads"] as? Int,
        let hpn = t["heads_per_ngram"] as? Int, let n = t["ngram_size"] as? Int
    else { throw CocoaError(.fileReadCorruptFile) }
    let W = hcS * H, heads = (n - 1) * hpn, headDim = H / heads
    let st = ToySafetensors(seed: seed ^ 0x9E4)
    let root = "model."
    /// A folded norm (1 + w) in bf16.
    func norm(_ name: String, _ len: Int, _ mean: Float, _ sd: Float) {
        st.float(name, .bf16, [len]) { mean + sd * $0.normal() }
    }
    /// Hyper-connection: norm, mix down (with the 4 inject rows when it injects) and up, 4-bit.
    func hc(_ p: String, inject: Bool, normMean: Float = 1) {
        norm(p + "hc_norm.weight", W, normMean, 0.5)
        st.quant(p + "input_mix_weight_down", rows: R + (inject ? hcS : 0), cols: W)
        st.quant(p + "input_mix_weight_up", rows: W, cols: R)
    }
    for i in 0..<ToySpec.layers {
        let p = root + "layers.\(i)."
        hc(p + "attn_hyper_connection.", inject: true)
        hc(p + "mlp_hyper_connection.", inject: true)
        if d.layerTypes[i] == "full_attention" {
            let a = p + "self_attn."
            st.quant(a + "q_proj", rows: d.qh * d.hd * 2, cols: H)
            st.quant(a + "k_proj", rows: d.kvh * d.hd, cols: H)
            st.quant(a + "v_proj", rows: d.kvh * d.hd, cols: H)
            st.quant(a + "o_proj", rows: H, cols: d.qh * d.hd)
            norm(a + "q_norm.weight", d.hd, 1.28, 0.1)
            norm(a + "k_norm.weight", d.hd, 1.28, 0.1)
            st.quant(a + "indexer.index_qk_proj", rows: (ixH + ixKV) * ixD, cols: H)
            norm(a + "indexer.q_layernorm.weight", ixD, 0.96, 0.07)
            norm(a + "indexer.k_layernorm.weight", ixD, 0.96, 0.07)
        } else {
            let g = p + "linear_attn."
            st.float(g + "A_log", .bf16, [d.gdnHV]) { 1 + 2 * $0.normal() }
            st.float(g + "dt_bias", .bf16, [d.gdnHV]) { -3.5 + 2.5 * $0.normal() }
            st.float(g + "conv1d.weight", .bf16, [d.gdnConv, 4, 1]) { 0.2 * $0.normal() }
            norm(g + "norm.weight", d.gdnDV, 0.97, 0.03)
            st.quant(g + "in_proj_qkv", rows: d.gdnConv, cols: H)
            st.quant(g + "in_proj_z", rows: d.gdnHV * d.gdnDV, cols: H)
            st.quant(g + "in_proj_a", rows: d.gdnHV, cols: H)
            st.quant(g + "in_proj_b", rows: d.gdnHV, cols: H)
            st.quant(g + "out_proj", rows: H, cols: d.gdnHV * d.gdnDV)
        }
        let m = p + "mlp."
        let sd = ToySpec.routerGain / Float(H).squareRoot()
        st.float(m + "gate.weight", .bf16, [E, H]) { sd * $0.normal() }
        st.quant(m + "shared_expert_gate", rows: 1, cols: H)
        st.quant(m + "shared_expert.gate_proj", rows: d.sharedI, cols: H)
        st.quant(m + "shared_expert.up_proj", rows: d.sharedI, cols: H)
        st.quant(m + "shared_expert.down_proj", rows: H, cols: d.sharedI)
        st.quant(m + "switch_mlp.gate_proj", rows: d.moeI, cols: H, experts: E)
        st.quant(m + "switch_mlp.up_proj", rows: d.moeI, cols: H, experts: E)
        st.quant(m + "switch_mlp.down_proj", rows: H, cols: d.moeI, experts: E)
        if i == ToySpec.pleLayer {
            let e = p + "ple."
            st.float(e + "conv1d.weight", .bf16, [W, 4, 1]) { 0.2 * $0.normal() }
            st.quant(e + "key_proj", rows: W, cols: H)
            st.quant(e + "value_proj", rows: H, cols: H)
            for k in ["norm_conv", "norm_key", "norm_query"] { norm(e + k + ".weight", W, 0.9, 0.1) }
            let sizes = FlashNextFormat.ngramHeadSizes(base: ToyConfig.qwen4NgramBase, heads: heads, pleIndex: 0)
            for (h, rows) in sizes.enumerated() {
                st.quant(e + "ple_embedding.ngram_embedding.\(h)", rows: rows, cols: headDim, gain: 0.35)
            }
        }
    }
    hc(root + "hyper_connection_mixer.", inject: false, normMean: 2)
    // Vision tower (the VL variant's `model.visual.*`, bf16) with the ToyCut cuts of the real vision_config.
    if let v = d.real.json["vision_config"] as? [String: Any], let ps = v["patch_size"] as? Int,
        let tp = v["temporal_patch_size"] as? Int, let ms = v["spatial_merge_size"] as? Int
    {
        let V = ToyCut.visionHidden, I = ToyCut.visionI, K = 3 * tp * ps * ps, M = V * ms * ms
        let vp = root + "visual."
        func w(_ name: String, _ shape: [Int], _ sd: Float, _ mean: Float = 0) {
            st.float(vp + name, .bf16, shape) { mean + sd * $0.normal() }
        }
        w("patch_embed.proj.weight", [V, 3, tp, ps, ps], 1 / Float(K).squareRoot())
        w("patch_embed.proj.bias", [V], 0.02)
        w("pos_embed.weight", [ToyCut.visionPositions, V], 0.5)
        for b in 0..<ToyCut.visionDepth {
            let p = "blocks.\(b)."
            w(p + "norm1.weight", [V], 0.1, 1); w(p + "norm1.bias", [V], 0.05)
            w(p + "norm2.weight", [V], 0.1, 1); w(p + "norm2.bias", [V], 0.05)
            w(p + "attn.qkv.weight", [3 * V, V], 1.5 / Float(V).squareRoot()); w(p + "attn.qkv.bias", [3 * V], 0.05)
            w(p + "attn.proj.weight", [V, V], 1 / Float(V).squareRoot()); w(p + "attn.proj.bias", [V], 0.02)
            w(p + "mlp.linear_fc1.weight", [I, V], 1 / Float(V).squareRoot()); w(p + "mlp.linear_fc1.bias", [I], 0.05)
            w(p + "mlp.linear_fc2.weight", [V, I], 1 / Float(I).squareRoot()); w(p + "mlp.linear_fc2.bias", [V], 0.02)
        }
        w("merger.norm.weight", [V], 0.1, 1); w("merger.norm.bias", [V], 0.05)
        w("merger.linear_fc1.weight", [M, M], 1 / Float(M).squareRoot()); w("merger.linear_fc1.bias", [M], 0.05)
        w("merger.linear_fc2.weight", [H, M], 1 / Float(M).squareRoot()); w("merger.linear_fc2.bias", [H], 0.02)
    }
    st.quant(root + "embed_tokens", rows: ToySpec.vocab, cols: H)
    st.quant("lm_head", rows: ToySpec.vocab, cols: H, gain: 2, boost: ToySpec.lmBoost)
    try st.write(to: dir.appendingPathComponent("model.safetensors"))
    let quant: [String: Any] = ["group_size": 64, "bits": 4, "mode": "affine"]
    let cfg = ToyConfig.qwen4(d, pleLayer: ToySpec.pleLayer, quant: quant, seed: Int(seed))
    try JSONSerialization.data(withJSONObject: cfg, options: [.sortedKeys, .prettyPrinted])
        .write(to: dir.appendingPathComponent("config.json"))
    if cfg["vision_config"] != nil {
        // The real preprocessor_config.json of Qwen/Qwen4-35B-A3B (the image sizes and normalization).
        let pre: [String: Any] = [
            "size": ["longest_edge": 16_777_216, "shortest_edge": 65_536], "patch_size": 16, "temporal_patch_size": 2,
            "merge_size": 2, "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5],
        ]
        try JSONSerialization.data(withJSONObject: pre, options: [.sortedKeys, .prettyPrinted])
            .write(to: dir.appendingPathComponent("preprocessor_config.json"))
    }
}
