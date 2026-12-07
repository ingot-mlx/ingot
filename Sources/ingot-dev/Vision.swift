import CryptoKit
import Foundation
import Ingot
import IngotBench
import IngotCLI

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
    if bad > 0 { throw UsageError("vision: \(bad) image(s) differ from the reference") }
    print("vision: \(images.count) image(s) identical to the reference")
}
