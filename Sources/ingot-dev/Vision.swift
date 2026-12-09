import CryptoKit
import Foundation
import Ingot
import IngotBench
import IngotCLI
import IngotServe

/// ingot-dev vision --case ref/out/vision-qwen4/<case>.json [--root ref] [--model DIR [--dump]]
/// Compares ingot's image preprocessing with the reference's (ref/qwen4_vision_ref.py prompt): the resized uint8
/// image and the fp32 patches of every image, byte for byte (their SHA-256 in the case file). With --model, also the
/// tower's output against the reference's (`<case>_img<i>_tower_f32.npy`, qwen4_vision_ref.py tower --f32): relative
/// error and cosine per image.
@MainActor func cmdVision() throws {
    let casePath = try args.required("case", "--case ref/out/vision-<x>/<case>.json (qwen4_vision_ref.py prompt)")
    let root = URL(fileURLWithPath: args.str("root", "ref"))
    let data = try Data(contentsOf: URL(fileURLWithPath: casePath))
    guard let obj = try JSONSerialization.jsonObject(with: data) as? [String: Any],
        let images = obj["images"] as? [[String: Any]]
    else { throw UsageError("\(casePath): not a qwen4_vision_ref.py prompt file") }
    var cfg = VisionPrepConfig()
    if let v = obj["min_pixels"] as? Int { cfg.minPixels = v }
    if let v = obj["max_pixels"] as? Int { cfg.maxPixels = v }
    var tower: VisionTower?
    if let model = args.opts["model"] {
        let (dir, _, ctx) = try loadModelFiles(model)
        guard let vc = try VisionConfig.from(configJSON: dir.appendingPathComponent("config.json")) else {
            throw UsageError("\(model): no vision_config")
        }
        tower = try VisionTower(ctx: ctx, store: try SafetensorsStore(directory: dir), config: vc)
        print(String(format: "tower: %.2f GB of weights", Double(tower!.weightBytes) / 1e9))
    }
    let stem = URL(fileURLWithPath: casePath).deletingPathExtension().path
    var bad = 0
    for (i, im) in images.enumerated() {
        guard let path = im["path"] as? String, let grid = im["grid_thw"] as? [Int] else { continue }
        let url = path.hasPrefix("/") ? URL(fileURLWithPath: path) : root.appendingPathComponent(path)
        let t0 = Date()
        let rgb = try ImagePrep.decode(try Data(contentsOf: url))
        let p = try ImagePrep.prepare(rgb, cfg)
        let ms = Date().timeIntervalSince(t0) * 1000
        let rs = SHA256.hash(data: Data(p.resized.pixels)).map { String(format: "%02x", $0) }.joined()
        let ps = p.patches.withUnsafeBytes { SHA256.hash(data: Data($0)) }.map { String(format: "%02x", $0) }.joined()
        let okGrid = [p.grid.t, p.grid.h, p.grid.w] == grid
        let okR = rs == im["resized_sha256"] as? String, okP = ps == im["patches_sha256"] as? String
        if !(okGrid && okR && okP) { bad += 1 }
        print(
            String(
                format: "image %d %@: %dx%d -> grid %d,%d,%d (%@), resized %@, patches %@ (%.0f ms)", i, path,
                rgb.width, rgb.height, p.grid.t, p.grid.h, p.grid.w, okGrid ? "ok" : "DIFFERS from \(grid)",
                okR ? "identical" : "DIFFERS", okP ? "identical" : "DIFFER", ms))
        if let tw = tower {
            _ = try tw.encode(p)  // warm-up (pipelines)
            let (rows, gpu) = try tw.encode(p)
            if args.flags.contains("dump") {
                let n = rows.count / tw.cfg.outHidden
                try NPYArray(kind: .f4, shape: [n, tw.cfg.outHidden], data: rows.withUnsafeBytes { Data($0) })
                    .write(to: URL(fileURLWithPath: stem + "_img\(i)_tower_ingot.npy"))
            }
            let refURL = URL(fileURLWithPath: stem + "_img\(i)_tower_f32.npy")
            if let ref = try? NPYArray(contentsOf: refURL).floats(), ref.count == rows.count {
                var dd = 0.0, rr = 0.0, xy = 0.0, xx = 0.0, maxa = 0.0
                for (a, b) in zip(rows, ref) {
                    let d = Double(a) - Double(b)
                    dd += d * d; rr += Double(b) * Double(b); xy += Double(a) * Double(b); xx += Double(a) * Double(a)
                    maxa = max(maxa, abs(d))
                }
                print(
                    String(
                        format: "  tower: %.1f ms GPU, rel. error %.2e, cosine %.7f, max |diff| %.3g", gpu,
                        (dd / rr).squareRoot(), xy / (xx * rr).squareRoot(), maxa))
            } else {
                print(String(format: "  tower: %.1f ms GPU (no reference %@)", gpu, refURL.lastPathComponent))
            }
        }
        if !okR, let npy = try? Data(contentsOf: URL(fileURLWithPath: stem + "_img\(i)_resized.npy")) {
            let ref = [UInt8](npy.suffix(p.resized.pixels.count))
            var maxd = 0, n = 0, sum = 0
            for (a, b) in zip(ref, p.resized.pixels) where a != b {
                let d = abs(Int(a) - Int(b))
                n += 1; sum += d; maxd = max(maxd, d)
            }
            print(
                String(
                    format: "  resized: %d of %d bytes differ (%.2f %%), mean |diff| %.3f, max %d", n, ref.count,
                    100 * Double(n) / Double(ref.count), Double(sum) / Double(ref.count), maxd))
        }
    }
    bad += try checkCaseVideos((obj["videos"] as? [[String: Any]]) ?? [], stem: stem, root: root, tower: tower)
    if bad > 0 { throw UsageError("vision: \(bad) image(s) or video(s) differ from the reference") }
    print(
        "vision: \(images.count) image(s) and \((obj["videos"] as? [Any])?.count ?? 0) video(s) identical to the reference"
    )
    if args.opts["gen"] != nil { try visionGen(casePath: casePath, root: root, cfg: cfg) }
}

/// ingot-dev vision --messages ref/cases-vision/<case>.json --model DIR --gen N [--golden FILE [--write-golden]]: a
/// case in messages form through the engine (no reference files needed).
@MainActor func cmdVisionMessages() throws {
    let path = try args.required("messages", "--messages ref/cases-vision/<case>.json")
    try visionGen(casePath: path, root: URL(fileURLWithPath: args.str("root", "ref")), cfg: VisionPrepConfig())
}

/// ingot-dev vision --case … --model DIR --gen N [--no-drafter] [--golden FILE [--write-golden]]: the case's prompt
/// through InferenceEngine (images as
/// ingot serve sends them) and its greedy tokens, against the reference's (`<case>_gen_f32.json`).
@MainActor func visionGen(casePath: String, root: URL, cfg prep: VisionPrepConfig) throws {
    let model = try args.required("model", modelHelp)
    let nGen = args.int("gen", 64)
    let obj = try jsonFile(casePath)
    let (dir, cfg, ctx) = try loadModelFiles(model)
    guard let vc = try VisionConfig.from(configJSON: dir.appendingPathComponent("config.json")) else {
        throw UsageError("\(model): no vision_config")
    }
    let store = try SafetensorsStore(directory: dir)
    var prep = prep
    if let v = obj["min_pixels"] as? Int { prep.minPixels = v }
    if let v = obj["max_pixels"] as? Int { prep.maxPixels = v }
    // The prompt: a reference prompt file (ids with each image's pads, qwen4_vision_ref.py prompt) or a case in
    // messages form (ref/cases-vision/*.json: image parts {"type": "image", "image": path}), rendered with the model's
    // template here. Either way each image becomes one pad, expanded as the server does.
    var single: [UInt32] = []
    var prepared: [PreparedImage] = []
    var ref: [UInt32]?
    func load(_ path: String) throws -> PreparedImage {
        let url = path.hasPrefix("/") ? URL(fileURLWithPath: path) : root.appendingPathComponent(path)
        return try ImagePrep.prepare(try ImagePrep.decode(try Data(contentsOf: url)), prep)
    }
    var ids: [UInt32]
    var engineImages: [InferenceEngine.EngineImage]
    if let msgs = obj["messages"] as? [[String: Any]] {
        // A case in messages form through ingot serve's request handling (ChatServer.preparedPrompt): image parts
        // as file URLs, videos as frame lists (a folder of PNGs or a list, at the part's fps) or files.
        func abs(_ p: String) -> String { p.hasPrefix("/") ? p : root.appendingPathComponent(p).path }
        var outMsgs: [[String: Any]] = []
        for m in msgs {
            var o = m
            if let parts = m["content"] as? [[String: Any]] {
                o["content"] = try parts.map { p -> [String: Any] in
                    if let path = p["image"] as? String {
                        return ["type": "image_url", "image_url": ["url": abs(path)]]
                    }
                    if p["type"] as? String == "video" {
                        var q: [String: Any] = [:]
                        if let fps = p["fps"] as? Double { q["fps"] = fps }
                        if let list = p["video"] as? [String] {
                            q["type"] = "video"; q["video"] = list.map(abs)
                        } else if let path = p["video"] as? String {
                            let u = abs(path)
                            var isDir: ObjCBool = false
                            if FileManager.default.fileExists(atPath: u, isDirectory: &isDir), isDir.boolValue {
                                let names = try FileManager.default.contentsOfDirectory(atPath: u)
                                q["type"] = "video"
                                q["video"] = names.filter { $0.hasSuffix(".png") }.sorted().map { u + "/" + $0 }
                            } else {
                                q["type"] = "video_url"; q["video_url"] = ["url": u]
                            }
                        }
                        return q
                    }
                    return ["type": "text", "text": p["text"] as? String ?? ""]
                }
            }
            outMsgs.append(o)
        }
        var body: [String: Any] = ["messages": outMsgs]
        if let kw = obj["kwargs"] { body["chat_template_kwargs"] = kw }
        var vo = VisionServeOptions(directory: dir, config: vc, maxPixels: prep.maxPixels)
        vo.prep.minPixels = prep.minPixels
        var video = VideoServeOptions(directory: dir, config: vc, image: vo.prep)
        if let v = obj["video_min_pixels"] as? Int { video.prep.minPixels = v }
        if let v = obj["video_max_pixels"] as? Int { video.prep.maxPixels = v }
        let r = try ChatServer.preparedPrompt(
            body: try JSONSerialization.data(withJSONObject: body), info: try ChatModelInfo(directory: dir),
            vision: vo, video: video
        ) { print("  note: \($0)") }
        (ids, engineImages) = (r.ids, r.images)
    } else {
        let r = (try field(obj, "ids", as: [Int].self)).map { UInt32($0) }
        ref = r
        var i = 0
        for im in try field(obj, "images", as: [[String: Any]].self) {
            let start = try field(im, "start", as: Int.self), n = try field(im, "tokens", as: Int.self)
            single += r[i..<start]
            single.append(UInt32(vc.imageToken))
            i = start + n
            prepared.append(try load(try field(im, "path", as: String.self)))
        }
        single += r[i...]
        let (x, places) = try VisionPrompt.expand(
            ids: single, images: prepared, pad: UInt32(vc.imageToken), merge: vc.merge)
        if let ref { precondition(x.count == ref.count && zip(x, ref).allSatisfy { ImageKey.isKey($0) || $0 == $1 }) }
        (ids, engineImages) = (x, zip(places, prepared).map { InferenceEngine.EngineImage(prompt: $0, image: $1) })
    }
    let maxCtx = ids.count + nGen + 64
    let plan = try memoryPlan(
        dir: dir, cfg: cfg, device: ctx.device,
        options: genMemOptions(maxCtx: maxCtx, drafter: !args.flags.contains("no-drafter")))
    let m = try HybridModel(
        ctx: ctx, store: store, config: cfg, maxCtx: maxCtx, chunkRows: plan.chunkRows,
        options: try {
            var o = try engineOptions(cfg); applyPlan(&o, plan); return o
        }())
    let dr = args.flags.contains("no-drafter") ? nil : try openModelDrafter(ctx, dir, cfg, m)
    let eng = InferenceEngine(model: m, drafter: dr, maxSnapshots: 0, prefixCacheBytes: 0)
    eng.vision = try VisionTower(ctx: ctx, store: store, config: vc)
    eng.pendingImages = engineImages
    var fp = ""
    eng.onPromptLogits = { row in fp = rowFingerprint(m, row: row) }
    let r = try eng.generate(
        prompt: ids, maxTokens: nGen, sampling: SamplingParams(temperature: 0), stopTokens: m.eosSet)
    let toks = r.stats.tokens
    print(
        String(
            format: "gen: prompt %d tokens (%d images, tower %.0f ms), prefill %.2f s, %d tokens, decode %.1f tok/s",
            ids.count, r.visionImages, r.visionSeconds * 1000, r.prefillSeconds, toks.count,
            r.stats.decodeSeconds > 0 ? Double(toks.count - 1) / r.stats.decodeSeconds : 0))
    print("ids: \(toks.map(String.init).joined(separator: ","))")
    let stem = URL(fileURLWithPath: casePath).deletingPathExtension().path
    if let d = try? Data(contentsOf: URL(fileURLWithPath: stem + "_gen_f32.json")),
        let g = (try? JSONSerialization.jsonObject(with: d)) as? [String: Any], let want = g["ids"] as? [Int]
    {
        let k = zip(toks, want).prefix { Int($0) == $1 }.count
        print("reference (fp32 greedy): \(k) of \(min(toks.count, want.count)) tokens equal")
    }
    // --golden FILE: this case's tokens and last prompt logits (FNV of the row), bit for bit; --write-golden
    // (re)writes its entry.
    if let gpath = args.opts["golden"] {
        let name = URL(fileURLWithPath: stem).lastPathComponent
        let gurl = URL(fileURLWithPath: gpath)
        var all = ((try? JSONSerialization.jsonObject(with: Data(contentsOf: gurl))) as? [String: Any]) ?? [:]
        let mine: [String: Any] = ["tokens": toks.map { Int($0) }, "prompt_logits": fp, "n": nGen]
        if args.flags.contains("write-golden") {
            all[name] = mine
            try JSONSerialization.data(withJSONObject: all, options: [.sortedKeys, .prettyPrinted]).write(to: gurl)
            print("golden: \(name) written")
        } else {
            guard let g = all[name] as? [String: Any] else { throw UsageError("golden: no entry \(name) in \(gpath)") }
            let okT = (g["tokens"] as? [Int]) == toks.map { Int($0) }, okL = (g["prompt_logits"] as? String) == fp
            print("golden: \(name) tokens \(okT ? "equal" : "DIFFER"), prompt logits \(okL ? "equal" : "DIFFER")")
            if !(okT && okL) { throw UsageError("vision: \(name) differs from its golden") }
        }
    }
}

/// ingot-dev vision --kl --model DIR --cases a.json,b.json[,…] [--n 64] [--ref-tower]: KL(reference ‖ ingot) of the
/// next token with images, as `kl --ref mlx-f32` does for text: the prompt read by the prefill with the tower's rows,
/// then the reference's greedy tokens forced one by one. Reference: qwen4_vision_ref.py logits --f32 (tower fp32 on the
/// CPU, language model fp32) over its own greedy (`<case>_gen_f32.json`) into `<case>_logits_f32.npy`. Prints each
/// case and the whole set: mean, median, p99, max, top-1 agreement, every position over 0.1 with the reference's
/// top-1 − top-2 margin there, and every top-1 disagreement (a tie when that margin is under 0.5). --ref-tower feeds
/// the reference's own fp32 tower rows (`<case>_img<i>_tower_f32.npy`) instead of ingot's tower: what is left is the
/// language model's share.
@MainActor func cmdVisionKL() throws {
    let model = try args.required("model", modelHelp)
    let cases = try args.required("cases", "--cases ref/out/vision-<x>/<case>.json,…").split(separator: ",").map(
        String.init)
    let n = args.int("n", 64)
    let root = URL(fileURLWithPath: args.str("root", "ref"))
    let routerAt = try routerPositions()
    let (dir, cfg, ctx) = try loadModelFiles(model)
    guard let vc = try VisionConfig.from(configJSON: dir.appendingPathComponent("config.json")) else {
        throw UsageError("\(model): no vision_config")
    }
    let store = try SafetensorsStore(directory: dir)
    var lens: [Int] = []
    for c in cases {
        let o = try jsonFile(c)
        lens.append((try field(o, "ids", as: [Int].self)).count)
    }
    let m = try HybridModel(
        ctx: ctx, store: store, config: cfg, maxCtx: (lens.max() ?? 0) + n + 64, options: try engineOptions(cfg))
    let tower = try VisionTower(ctx: ctx, store: store, config: vc)
    let V = m.vocab
    let specDir = args.opts["router-spec"]
    let fn = try routerCapture(m, routerAt, spec: specDir != nil)
    // With --router-at, every case's positions and router files before any run.
    let rrefs = try cases.map { c in
        let stem = URL(fileURLWithPath: c).deletingPathExtension().path
        let rows = try NPYArray(contentsOf: URL(fileURLWithPath: stem + "_logits_f32.npy")).shape[0]
        let force = try jsonUInt32s(at: URL(fileURLWithPath: stem + "_gen_f32.json"), key: "ids")
        return try routerRefs(fn, at: routerAt, base: stem, steps: min(n, force.count, rows - 1))
    }
    func logp(_ p: UnsafePointer<Float>) -> [Double] {
        var mx = -Double.infinity
        for i in 0..<V { mx = max(mx, Double(p[i])) }
        var s = 0.0
        for i in 0..<V { s += exp(Double(p[i]) - mx) }
        let l = log(s) + mx
        return (0..<V).map { Double(p[$0]) - l }
    }
    var all: [Double] = [], agreeAll = 0, big: [String] = [], flips: [String] = [], ties = 0
    for (c, rref) in zip(cases, rrefs) {
        let o = try jsonFile(c)
        let ids = (try field(o, "ids", as: [Int].self)).map { UInt32($0) }
        let stem = URL(fileURLWithPath: c).deletingPathExtension().path
        let name = URL(fileURLWithPath: stem).lastPathComponent
        var prep = VisionPrepConfig()
        if let v = o["min_pixels"] as? Int { prep.minPixels = v }
        if let v = o["max_pixels"] as? Int { prep.maxPixels = v }
        var places: [PromptImage] = [], items: [(image: PromptImage, rows: [Float])] = []
        for (i, im) in (try field(o, "images", as: [[String: Any]].self)).enumerated() {
            let path = try field(im, "path", as: String.self)
            let url = path.hasPrefix("/") ? URL(fileURLWithPath: path) : root.appendingPathComponent(path)
            let p = try ImagePrep.prepare(try ImagePrep.decode(try Data(contentsOf: url)), prep)
            let pi = PromptImage(
                start: try field(im, "start", as: Int.self), grid: (p.grid.t, p.grid.h / vc.merge, p.grid.w / vc.merge),
                key: [])
            let want = try field(im, "tokens", as: Int.self)
            precondition(pi.tokens == want)
            places.append(pi)
            if args.flags.contains("ref-tower") {
                let rows = try NPYArray(contentsOf: URL(fileURLWithPath: stem + "_img\(i)_tower_f32.npy")).floats()
                precondition(rows.count == want * vc.outHidden)
                items.append((pi, rows))
            } else {
                items.append((pi, try tower.encode(p).rows))
            }
        }
        let vids = try klVideos(
            o, stem: stem, root: root, merge: vc.merge, outHidden: vc.outHidden, tower: tower,
            refTower: args.flags.contains("ref-tower"))
        places += vids.map(\.image)
        items += vids
        let ref = try NPYArray(contentsOf: URL(fileURLWithPath: stem + "_logits_f32.npy"))
        let force = try jsonUInt32s(at: URL(fileURLWithPath: stem + "_gen_f32.json"), key: "ids")
        let steps = min(n, force.count, ref.shape[0] - 1)
        // The mRoPE positions of this very prompt against the reference's own (`positions`, [3][n]).
        if let want = o["positions"] as? [[Int]] {
            let pos = MRope.positions(count: ids.count, images: places).pos
            guard
                pos.map({ Int($0.0) }) == want[0] && pos.map({ Int($0.1) }) == want[1]
                    && pos.map({ Int($0.2) }) == want[2]
            else { throw UsageError("\(name): mRoPE positions differ from the reference's") }
        }
        m.reset()
        m.setImagePositions(prompt: ids.count, images: places)
        m.attachImageRows(prompt: ids.count, items)
        _ = try m.prefill(ids, drafter: nil)
        m.attachImageRows(prompt: ids.count, [])
        var lab = [logp(m.logits.contents().bindMemory(to: Float.self, capacity: V))]
        var captures: [Int: [(experts: [Int], logits: [Float])]] = [:], specSteps: [[[Int]]] = []
        for i in 0..<steps {
            _ = try m.stepLogits(force[i])
            lab.append(logp(m.logits.contents().bindMemory(to: Float.self, capacity: V)))
            if let fn, routerAt.contains(i + 1) { captures[i + 1] = fn.capturedRouter() }
            if let fn, specDir != nil { specSteps.append(fn.capturedRouter().map(\.experts)) }
        }
        if let fn, let specDir {
            try writeRouterSpec(fn, prompt: ids.count, steps: specSteps, dir: specDir, name: name)
        }
        var kls: [Double] = [], agree = 0
        ref.data.withUnsafeBytes { raw in
            let rp = raw.bindMemory(to: Float.self)
            for (j, b) in lab.enumerated() {
                let a = logp(rp.baseAddress! + j * V)
                var kl = 0.0
                for i in 0..<V where a[i] > -30 { kl += exp(a[i]) * (a[i] - b[i]) }
                kls.append(kl)
                let ta = argmaxIndex(a)
                let margin = a[ta] - (a.indices.filter { $0 != ta }.map { a[$0] }.max() ?? a[ta])
                if ta == argmaxIndex(b) {
                    agree += 1
                } else {
                    flips.append(String(format: "%@:%d margin %.3f", name, j, margin))
                    if margin < VisionKL.tieMargin { ties += 1 }
                }
                if kl > 0.1 { big.append(String(format: "%@:%d KL %.3f margin %.3f", name, j, kl, margin)) }
            }
        }
        all += kls; agreeAll += agree
        print(
            String(
                format: "%@ (%d tok, %d images, positions = reference): KL mean %.5f, max %.4f, top-1 %d/%d", name,
                ids.count, places.count, kls.reduce(0, +) / Double(kls.count), kls.max()!, agree, kls.count))
        if let fn, let rref {
            routerReport(name: name, at: routerAt, kls: kls, captures: captures, refs: rref, k: fn.K)
        }
    }
    let s = all.sorted()
    print(
        String(
            format: "all: %d positions, KL mean %.5f, median %.5f, p99 %.4f, max %.4f, top-1 %.1f %%", all.count,
            all.reduce(0, +) / Double(all.count), s[s.count / 2], s[min(s.count - 1, s.count * 99 / 100)],
            s.last!, 100 * Double(agreeAll) / Double(all.count)))
    if !big.isEmpty { print("KL > 0.1 (reference top1 − top2 margin): " + big.joined(separator: ", ")) }
    print(
        "top-1 differs at \(flips.count) positions, \(ties) of them ties (reference margin < \(VisionKL.tieMargin)): "
            + flips.joined(separator: ", "))
}

enum VisionKL {
    /// A top-1 disagreement where the reference's own top-1 − top-2 log-probability margin is below this is a tie.
    static let tieMargin = 0.5
}

/// A JSON file's top-level object.
func jsonFile(_ path: String) throws -> [String: Any] {
    guard let o = try JSONSerialization.jsonObject(with: Data(contentsOf: URL(fileURLWithPath: path))) as? [String: Any]
    else { throw UsageError("\(path): not a JSON object") }
    return o
}

/// `o[key]` as a `T`, or a usage error naming the key.
func field<T>(_ o: [String: Any], _ key: String, as _: T.Type) throws -> T {
    guard let v = o[key] as? T else { throw UsageError("JSON: no \(key) (\(T.self))") }
    return v
}
