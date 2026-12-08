import Foundation
import ImageIO
import Ingot
import IngotCLI
import IngotServe
import UniformTypeIdentifiers

/// ingot-dev visioncheck --model DIR [--image ref/vision/chart.png] [--n 32]: images through ingot's paths, bit for
/// bit (ADR 2 and 9). Every request goes through ingot serve's request handling (ChatServer, the image as a data URL)
/// and InferenceEngine:
///   1. split prefill: the prompt read in two calls cut at a 64-aligned point inside the image = whole, logits bit by bit;
///   2. a second question about the same image: the third request (after the prefix cache's "common" cut) resumes
///      past the image and gives the tokens and last prompt logits of the same request on a fresh engine;
///   3. another image of the same size: no prefix cache hit past its first token;
///   4. an agent's turn 2 (the reply and a new message with an image appended): resumes past turn 1's image and
///      equals a fresh engine split at the same point;
///   5. with and without the drafter (if the model has one): the same tokens.
@MainActor func cmdVisionCheck() throws {
    let model = try args.required("model", modelHelp)
    let n = args.int("n", 32)
    let imagePath = args.str("image", repoRoot.path + "/ref/vision/chart.png")
    let (dir, cfg, ctx) = try openModel(model)
    let info = try ChatModelInfo(directory: dir)
    let m = try HybridModel(
        ctx: ctx, store: try SafetensorsStore(directory: dir), config: cfg, maxCtx: 8192,
        options: try prefixCheckOptions(cfg))
    describeLossy(m)
    guard let tower = try openVision(ctx, dir, m) else { throw UsageError("\(model): no vision tower") }
    let dr = try openModelDrafter(ctx, dir, cfg, m)
    func engine(drafter: Bool) -> (InferenceEngine, ChatServer) {
        let eng = InferenceEngine(model: m, drafter: drafter ? dr : nil)
        eng.vision = tower
        eng.generationMarker = info.dialect.generationMarker.map { info.tokenizer.encode($0).map { UInt32($0) } } ?? []
        eng.userMarker = info.dialect.userMarker.map { info.tokenizer.encode($0).map { UInt32($0) } } ?? []
        eng.minEntryTokens = 64
        let server = ChatServer(engine: eng, info: info, modelId: "x")
        let v = VisionServeOptions(directory: dir, config: tower.cfg, maxPixels: nil)
        server.vision = v
        eng.towerRowBytes = VisionTower.rowBytes(tower.cfg, pixels: v.prep.maxPixels)  // as ingot serve
        return (eng, server)
    }
    // Images: the given one and the same one with its colors inverted (same size, other content).
    let png = try Data(contentsOf: URL(fileURLWithPath: imagePath))
    var inv = try ImagePrep.decode(png)
    inv.pixels = inv.pixels.map { 255 - $0 }
    let png2 = try encodePNG(inv)
    func url(_ d: Data) -> String { "data:image/png;base64," + d.base64EncodedString() }
    func user(_ img: Data?, _ text: String) -> [String: Any] {
        var parts: [[String: Any]] = []
        if let img { parts.append(["type": "image_url", "image_url": ["url": url(img)]]) }
        parts.append(["type": "text", "text": text])
        return ["role": "user", "content": parts]
    }
    func body(_ msgs: [[String: Any]]) throws -> Data {
        try JSONSerialization.data(withJSONObject: [
            "messages": msgs, "chat_template_kwargs": ["enable_thinking": false], "temperature": 0,
        ])
    }
    struct Out {
        var tokens: [UInt32]; var fp: String; var cached: Int; var source: String; var n: Int; var reused = 0
    }
    func run(_ eng: InferenceEngine, _ ids: [UInt32], _ images: [InferenceEngine.EngineImage], max: Int) throws -> Out {
        var fp = ""
        eng.onPromptLogits = { row in fp = rowFingerprint(m, row: row) }
        eng.pendingImages = images
        let r = try eng.generate(
            prompt: ids, maxTokens: max, sampling: SamplingParams(temperature: 0),
            stopTokens: Set(info.eosIds.map { UInt32($0) }))
        eng.onPromptLogits = nil
        return Out(
            tokens: r.stats.tokens, fp: fp, cached: r.cachedTokens, source: r.cacheSource, n: ids.count,
            reused: r.visionReused)
    }
    func run(_ eng: InferenceEngine, _ server: ChatServer, _ msgs: [[String: Any]]) throws -> Out {
        let p = try server.prepared(body: try body(msgs))
        return try run(eng, p.ids, p.images, max: n)
    }
    var failures: [String] = []
    func check(_ ok: Bool, _ what: String) {
        print("  \(ok ? "ok" : "FAILED"): \(what)")
        if !ok { failures.append(what) }
    }
    let (eng, server) = engine(drafter: true)
    let a = [user(png, "Describe this image in one sentence.")]
    let p = try server.prepared(body: try body(a))
    let img = try require0(p.images.first)
    let span = img.prompt.start..<(img.prompt.start + img.prompt.tokens)
    print("prompt \(p.ids.count) tokens, image at \(span) (\(img.prompt.grid))")

    // 1. Split prefill inside the image.
    let rows = try tower.encode(img.image).rows
    func prefill(cut: Int?) throws -> String {
        m.reset()
        m.setImagePositions(prompt: p.ids.count, images: [img.prompt])
        m.attachImageRows(prompt: p.ids.count, [(img.prompt, rows)])
        defer { m.attachImageRows(prompt: p.ids.count, []) }
        let ids = p.ids.map { ImageKey.isKey($0) ? UInt32(tower.cfg.imageToken) : $0 }
        if let c = cut {
            _ = try m.prefill(Array(ids[..<c]), drafter: nil)
            _ = try m.prefill(Array(ids[c...]), drafter: nil, continuing: true)
        } else {
            _ = try m.prefill(ids, drafter: nil)
        }
        return logitsFingerprint(m)
    }
    let whole = try prefill(cut: nil)
    let cut = (span.lowerBound + span.count / 2) / 64 * 64
    print("1. split prefill at \(cut) (inside the image)")
    let split = try prefill(cut: cut)
    check(cut > span.lowerBound && split == whole, "split at \(cut) = whole, logits bit by bit")

    // 2. Same image, other questions: the third resumes past the image and equals a fresh engine.
    print("2. same image, other questions (prefix cache)")
    eng.clear(); eng.clearPrefixCache()
    _ = try run(eng, server, a)
    _ = try run(eng, server, [user(png, "What colors are in this image?")])
    let c3 = [user(png, "Is there any text in this image? Answer briefly.")]
    let hit = try run(eng, server, c3)
    let (fresh, fserver) = engine(drafter: true)
    fresh.clear(); fresh.clearPrefixCache()
    let cold = try run(fresh, fserver, c3)
    check(
        hit.cached >= span.upperBound - 64,
        "resumed at \(hit.cached) (\(hit.source)), past the image's start \(span.lowerBound)")
    if hit.cached < span.upperBound {
        check(hit.reused == 1, "resumed inside the image: its kept rows, without the tower")
    }
    check(hit.tokens == cold.tokens && hit.fp == cold.fp, "tokens and prompt logits = fresh engine")

    // 3. Another image of the same size: no hit past its first token.
    print("3. another image, same size")
    let other = try run(eng, server, [user(png2, "Is there any text in this image? Answer briefly.")])
    check(other.cached <= span.lowerBound, "resumed at \(other.cached) (\(other.source)), not past \(span.lowerBound)")
    let otherCold = try run(fresh, fserver, [user(png2, "Is there any text in this image? Answer briefly.")])
    check(other.tokens == otherCold.tokens && other.fp == otherCold.fp, "tokens and prompt logits = fresh engine")

    // 4. Agent turn 2: reply and a new image appended; resumes past turn 1's image.
    print("4. turn 2 with a new image")
    eng.clear(); eng.clearPrefixCache()
    let t1 = try run(eng, server, a)
    let reply = info.tokenizer.decode(t1.tokens.filter { !info.eosIds.contains(Int($0)) }.map { Int($0) })
    let t2msgs = a + [["role": "assistant", "content": reply], user(png2, "And this one?")]
    let t2 = try run(eng, server, t2msgs)
    // Turn 2 resumes either from the live state turn 1 left (its reply decoded token by token, when the template
    // keeps the reply as generated) or from the snapshot at turn 1's generation start (when it rewrites it), a cut not
    // aligned to 64. Neither is bit-identical to reading the whole prompt (decode and the chunked GDN round
    // differently from prefill; prefixcache's step 5), so the reference builds the same state in a fresh engine: turn 1
    // replayed, or a split at the same point.
    let p2 = try server.prepared(body: try body(t2msgs))
    let k = t2.cached
    fresh.clear(); fresh.clearPrefixCache()
    if t2.source == "live" {
        _ = try run(fresh, fserver, a)
    } else {
        _ = try run(
            fresh, Array(p2.ids[..<(k + 1)]), p2.images.filter { $0.prompt.start + $0.prompt.tokens <= k + 1 }, max: 1)
        fresh.forgetLiveOnly()
    }
    let t2cold = try run(fresh, p2.ids, p2.images, max: n)
    check(
        k >= img.prompt.start + img.prompt.tokens && t2.source != "none",
        "resumed at \(k) (\(t2.source)) of \(t2.n), past turn 1's image (turn 1: \(t1.n) tokens)")
    check(t2cold.cached == k, "the reference resumed at the same point (\(t2cold.cached), \(t2cold.source))")
    check(
        t2.tokens == t2cold.tokens && t2.fp == t2cold.fp, "tokens and prompt logits = fresh engine with the same state")

    // 5. With and without the drafter.
    if dr != nil {
        print("5. with and without the drafter")
        let (nd, nserver) = engine(drafter: false)
        nd.clear(); nd.clearPrefixCache()
        fresh.clear(); fresh.clearPrefixCache()
        let x = try run(nd, nserver, a), y = try run(fresh, fserver, a)
        check(x.tokens == y.tokens && x.fp == y.fp, "same tokens and prompt logits")
    }
    if !failures.isEmpty {
        throw UsageError("visioncheck: \(failures.count) failed: \(failures.joined(separator: "; "))")
    }
    print("visioncheck: OK")
}

private func require0<T>(_ v: T?) throws -> T {
    guard let v else { throw UsageError("visioncheck: the prompt has no image") }
    return v
}

/// FNV-1a of the logits row `row`.
@MainActor func rowFingerprint(_ m: HybridModel, row: Int) -> String {
    let n = m.vocab * 4
    let p = m.logits.contents().bindMemory(to: UInt8.self, capacity: (row + 1) * n) + row * n
    var h: UInt64 = 0xCBF2_9CE4_8422_2325
    for i in 0..<n { h = (h ^ UInt64(p[i])) &* 0x100_0000_01B3 }
    return String(format: "%016llx", h)
}

/// PNG of an RGB image (ImageIO).
func encodePNG(_ im: RGBImage) throws -> Data {
    let out = NSMutableData()
    guard let provider = CGDataProvider(data: Data(im.pixels) as CFData),
        let cg = CGImage(
            width: im.width, height: im.height, bitsPerComponent: 8, bitsPerPixel: 24, bytesPerRow: im.width * 3,
            space: CGColorSpaceCreateDeviceRGB(), bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.none.rawValue),
            provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent),
        let dest = CGImageDestinationCreateWithData(out, UTType.png.identifier as CFString, 1, nil)
    else { throw UsageError("cannot encode PNG") }
    CGImageDestinationAddImage(dest, cg, nil)
    guard CGImageDestinationFinalize(dest) else { throw UsageError("cannot encode PNG") }
    return out as Data
}
