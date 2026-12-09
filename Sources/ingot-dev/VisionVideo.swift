import CryptoKit
import Foundation
import Ingot
import IngotBench
import IngotCLI

// Videos of the reference's prompt files (qwen4_vision_ref.py: "videos" entries): their preprocessing against the
// reference's, byte for byte, and the tower against its fp32 output, for `ingot-dev vision --case` and `--kl`.

/// One "videos" entry of a prompt file prepared as ingot does it: a frame list (PNG paths, at the entry's fps) or a
/// file (AVFoundation, sampled as mlx-vlm's load_video).
func caseVideo(_ v: [String: Any], root: URL) throws -> PreparedVideo {
    var cfg = VideoPrepConfig()
    if let x = v["video_min_pixels"] as? Int { cfg.minPixels = x }
    if let x = v["video_max_pixels"] as? Int { cfg.maxPixels = x }
    cfg.maxFramePixels = Int.max  // the reference has no per-frame cap
    func url(_ p: String) -> URL { p.hasPrefix("/") ? URL(fileURLWithPath: p) : root.appendingPathComponent(p) }
    if let list = v["video"] as? [String] {
        let fps = (v["fps"] as? Double) ?? 2
        let frames = try list.map { try ImagePrep.decode(try Data(contentsOf: url($0))) }
        return try VideoPrep.prepare(
            frames, times: VideoPrep.frameListTimes(count: frames.count, fps: fps, temporalPatch: 2), cfg)
    }
    let path = try field(v, "video", as: String.self)
    if let fps = v["fps"] as? Double { cfg.fps = fps }
    let d = try VideoDecode.decode(url(path), cfg)
    return try VideoPrep.prepare(d.frames, times: d.times, cfg)
}

func sha256(_ chunks: [[UInt8]]) -> String {
    var h = SHA256()
    for c in chunks { c.withUnsafeBytes { h.update(bufferPointer: $0) } }
    return h.finalize().map { String(format: "%02x", $0) }.joined()
}

/// `ingot-dev vision --case`: each video's preprocessing (resized frames, patches, timestamps) against the
/// reference's, and with a tower its output (all groups) against `<case>_vid<i>_tower_f32.npy`. The number of videos
/// that differ.
@MainActor func checkCaseVideos(_ videos: [[String: Any]], stem: String, root: URL, tower: VisionTower?) throws -> Int {
    var bad = 0
    for (i, v) in videos.enumerated() {
        let t0 = Date()
        let p = try caseVideo(v, root: root)
        let ms = Date().timeIntervalSince(t0) * 1000
        let grid = (v["grid_thw"] as? [Int]) ?? []
        let okGrid = [p.grid.t, p.grid.h, p.grid.w] == grid
        let frames = Array(p.frames.prefix(p.original.frames))
        let okR = sha256(frames.map(\.pixels)) == v["resized_sha256"] as? String
        let okP =
            sha256(p.groups.map { g in g.patches.withUnsafeBytes { Array($0) } }) == v["patches_sha256"] as? String
        let okT = (v["timestamps"] as? [Double]).map { $0 == p.timestamps } ?? false
        if !(okGrid && okR && okP && okT) { bad += 1 }
        let src = (v["video"] as? String) ?? "\((v["video"] as? [String])?.count ?? 0) frames"
        print(
            String(
                format:
                    "video %d %@: %d frames %dx%d -> grid %d,%d,%d (%@), resized %@, patches %@, timestamps %@ (%.0f ms)",
                i, src, p.original.frames, p.original.width, p.original.height, p.grid.t, p.grid.h, p.grid.w,
                okGrid ? "ok" : "DIFFERS from \(grid)", okR ? "identical" : "DIFFER", okP ? "identical" : "DIFFER",
                okT ? "equal" : "DIFFER \(p.timestamps)", ms))
        if !okR, let npy = try? Data(contentsOf: URL(fileURLWithPath: stem + "_vid\(i)_resized.npy")) {
            let mine = frames.flatMap(\.pixels), ref = [UInt8](npy.suffix(mine.count))
            if ref.count == mine.count {
                var n = 0, sum = 0, maxd = 0
                for (a, b) in zip(ref, mine) where a != b {
                    let d = abs(Int(a) - Int(b)); n += 1; sum += d; maxd = max(maxd, d)
                }
                print(
                    String(
                        format: "  resized: %d of %d bytes differ (%.2f %%), mean |diff| %.3f, max %d", n, ref.count,
                        100 * Double(n) / Double(ref.count), Double(sum) / Double(ref.count), maxd))
            }
        }
        if let tw = tower {
            var rows: [Float] = [], gpu = 0.0
            for g in p.groups {
                _ = try tw.encode(g)  // warm-up
                let r = try tw.encode(g); rows += r.rows; gpu += r.gpuMs
            }
            let refURL = URL(fileURLWithPath: stem + "_vid\(i)_tower_f32.npy")
            if let ref = try? NPYArray(contentsOf: refURL).floats(), ref.count == rows.count {
                var dd = 0.0, rr = 0.0, xy = 0.0, xx = 0.0
                for (a, b) in zip(rows, ref) {
                    let d = Double(a) - Double(b)
                    dd += d * d; rr += Double(b) * Double(b); xy += Double(a) * Double(b); xx += Double(a) * Double(a)
                }
                print(
                    String(
                        format: "  tower: %.1f ms GPU (%d groups), rel. error %.2e, cosine %.7f", gpu, p.groups.count,
                        (dd / rr).squareRoot(), xy / (xx * rr).squareRoot()))
            } else {
                print(String(format: "  tower: %.1f ms GPU (no reference %@)", gpu, refURL.lastPathComponent))
            }
        }
    }
    return bad
}

/// `ingot-dev vision --kl`: the places and tower rows of a prompt file's videos, one block per temporal group (the
/// reference's rows of `<case>_vid<i>_tower_f32.npy` with --ref-tower).
@MainActor func klVideos(
    _ o: [String: Any], stem: String, root: URL, merge: Int, outHidden: Int, tower: VisionTower, refTower: Bool
) throws -> [(image: PromptImage, rows: [Float])] {
    var items: [(image: PromptImage, rows: [Float])] = []
    for (i, v) in ((o["videos"] as? [[String: Any]]) ?? []).enumerated() {
        let p = try caseVideo(v, root: root)
        let starts = try field(v, "starts", as: [Int].self)
        precondition(starts.count == p.groups.count, "video \(i): \(starts.count) blocks, \(p.groups.count) groups")
        var refRows: [Float] = []
        if refTower {
            refRows = try NPYArray(contentsOf: URL(fileURLWithPath: stem + "_vid\(i)_tower_f32.npy")).floats()
        }
        var off = 0
        for (g, s) in zip(p.groups, starts) {
            let pi = PromptImage(start: s, grid: (1, g.grid.h / merge, g.grid.w / merge), key: [])
            let n = pi.tokens * outHidden
            items.append((pi, refTower ? Array(refRows[off..<(off + n)]) : try tower.encode(g).rows))
            off += n
        }
    }
    return items
}
