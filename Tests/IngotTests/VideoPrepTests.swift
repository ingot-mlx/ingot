import CryptoKit
import Foundation
import Testing

@testable import Ingot

/// Video preprocessing against the reference's own code (ref/vision_vectors.py → ref/vision_vectors.json: mlx-vlm
/// 0.8.3's _smart_resize_video, load_video's frame indices, the groups' timestamps and Qwen3VLVideoProcessor's patches
/// of seeded random clips). No GPU.
@Suite struct VideoPrepTests {
    static func rows(_ k: String) throws -> [[String: Any]] {
        try #require(try VisionPrepTests.vectors()[k] as? [[String: Any]], "\(k)")
    }

    @Test func smartResizeMatchesReference() throws {
        let rows = try Self.rows("video_resize")
        #expect(rows.count >= 6)
        for r in rows {
            let t = try VisionPrepTests.int(r, "t"), h = try VisionPrepTests.int(r, "h"),
                w = try VisionPrepTests.int(r, "w")
            let (gh, gw) = try VideoPrep.smartResize(
                frames: t, height: h, width: w, temporalFactor: 2, factor: 32,
                minPixels: try VisionPrepTests.int(r, "min"), maxPixels: try VisionPrepTests.int(r, "max"))
            #expect([gh, gw] == (try VisionPrepTests.ints(r, "out")), "\(t) frames \(w)x\(h)")
        }
    }

    @Test func frameIndicesMatchLoadVideo() throws {
        for r in try Self.rows("video_sample") {
            var cfg = VideoPrepConfig()
            cfg.fps = try #require(r["fps"] as? Double)
            cfg.minFrames = try VisionPrepTests.int(r, "min_frames")
            cfg.maxFrames = try VisionPrepTests.int(r, "max_frames")
            let total = try VisionPrepTests.int(r, "total"), src = try #require(r["source_fps"] as? Double)
            let got = try VideoPrep.sampleIndices(total: total, sourceFPS: src, cfg)
            #expect(got == (try VisionPrepTests.ints(r, "indices")), "\(total) frames at \(src)")
        }
    }

    @Test func groupTimestampsMatchReference() throws {
        for r in try Self.rows("video_times") {
            let want = try #require(r["times"] as? [Double])
            let times: [Double]
            if let count = r["count"] as? Int {
                let fps = try #require(r["fps"] as? Double)
                times = VideoPrep.frameListTimes(count: count, fps: fps, temporalPatch: 2)
            } else {
                var idx = try VisionPrepTests.ints(r, "indices")
                let src = try #require(r["source_fps"] as? Double)
                while idx.count % 2 != 0 { idx.append(idx[idx.count - 1]) }
                times = idx.map { Double($0) / src }
            }
            #expect(VideoPrep.groupTimestamps(frameTimes: times, temporalPatch: 2) == want)
        }
        // The marker text: Python's f"{s:.1f}" (0.25 → "0.2", 1.25 → "1.2", 2.75 → "2.8").
        let v = PreparedVideo(
            grid: (3, 2, 2), groups: [], timestamps: [0.25, 1.25, 2.75], frames: [], original: (1, 1, 6))
        #expect(v.timestampTexts == ["<0.2 seconds>", "<1.2 seconds>", "<2.8 seconds>"])
    }

    @Test func patchesMatchVideoProcessor() throws {
        for r in try Self.rows("video_patches") {
            let t = try VisionPrepTests.int(r, "t"), w = try VisionPrepTests.int(r, "w"),
                h = try VisionPrepTests.int(r, "h")
            let px = (try VisionPrepTests.ints(r, "frames")).map { UInt8($0) }
            let frames = (0..<t).map { k in
                RGBImage(width: w, height: h, pixels: Array(px[(k * w * h * 3)..<((k + 1) * w * h * 3)]))
            }
            var cfg = VideoPrepConfig()
            cfg.maxFramePixels = Int.max
            let v = try VideoPrep.prepare(
                frames, times: VideoPrep.frameListTimes(count: t, fps: 2, temporalPatch: 2), cfg)
            #expect([v.grid.t, v.grid.h, v.grid.w] == (try VisionPrepTests.ints(r, "grid")))
            var hash = SHA256()
            for g in v.groups { g.patches.withUnsafeBytes { hash.update(bufferPointer: $0) } }
            let sha = hash.finalize().map { String(format: "%02x", $0) }.joined()
            #expect(sha == (try VisionPrepTests.str(r, "sha256")), "clip \(t)x\(w)x\(h)")
        }
    }
}
