import Foundation

// Video preprocessing for the Qwen3-VL tower (Qwen3.5/3.6/4), bit for bit as mlx-vlm 0.8.3 (Qwen3VLVideoProcessor and
// load_video, ref/qwen4_vision_ref.py):
//   1. frames: a file sampled at `fps` per second (between minFrames and maxFrames, an even count, indices
//      linspace(0, total − 1, n) rounded half to even), or a list of frames taken at `fps`;
//   2. smart_resize over the clip: height and width to multiples of 32 so that T·h·w (T rounded up to even) stays
//      between minPixels and maxPixels; every frame resized as an image (PIL's bicubic, ImagePrep);
//   3. the frames in temporal groups of two (an odd count repeats the last), each group one tower input of grid
//      (1, h/16, w/16): the same rows an image gives, with its two frames instead of one doubled;
//   4. the prompt: before each group, its time as text, "<s.s seconds>" (the mean of its two frames' times).
// Each group is a PreparedImage, so the tower, the mRoPE positions (transformers splits a video into one block per
// group), the prefix cache's keys and the kept rows treat it as an image.

public struct VideoPrepConfig: Sendable {
    public var image = VisionPrepConfig()
    /// The whole clip's pixels: T·h·w (video_preprocessor_config.json's size: 4096 – 25,165,824).
    public var minPixels = 4096, maxPixels = 25_165_824
    /// Sampling of a file: frames per second, and the count's bounds (mlx-vlm's defaults).
    public var fps = 2.0, minFrames = 4, maxFrames = 768
    /// The pixels of one frame at most (the server's image cap): a short clip at a high resolution would make a
    /// group larger than the tower's work is sized for (the model's own processor has no such cap).
    public var maxFramePixels = 4_194_304
    public init() {}
}

/// A preprocessed video: its temporal groups (one tower input each) and the seconds of each.
public struct PreparedVideo: Sendable {
    public var grid: (t: Int, h: Int, w: Int)
    public var groups: [PreparedImage]
    public var timestamps: [Double]
    /// The resized frames (what is compared against PIL), the last repeated when the count is odd.
    public var frames: [RGBImage]
    public var original: (width: Int, height: Int, frames: Int)
    public init(
        grid: (t: Int, h: Int, w: Int), groups: [PreparedImage], timestamps: [Double], frames: [RGBImage],
        original: (width: Int, height: Int, frames: Int)
    ) {
        self.grid = grid; self.groups = groups; self.timestamps = timestamps; self.frames = frames
        self.original = original
    }
    /// "<s.s seconds>" before each group: Python's `f"{s:.1f}"`, which rounds the binary value as printf does.
    public var timestampTexts: [String] { timestamps.map { String(format: "<%.1f seconds>", $0) } }
}

public enum VideoPrep {
    /// mlx-vlm's _smart_resize_video (HF's smart_resize): (height, width).
    public static func smartResize(
        frames t: Int, height h: Int, width w: Int, temporalFactor: Int, factor: Int, minPixels: Int, maxPixels: Int
    ) throws -> (Int, Int) {
        guard h >= factor && w >= factor else {
            throw ImagePrepError.decode("video frames of \(w)x\(h): both sides must be at least \(factor)")
        }
        let r = Double(max(h, w)) / Double(min(h, w))
        if r > 200 { throw ImagePrepError.aspect(r) }
        let f = Double(factor)
        var hb = ImagePrep.pyRound(Double(h) / f) * factor
        var wb = ImagePrep.pyRound(Double(w) / f) * factor
        let tb = (t + temporalFactor - 1) / temporalFactor * temporalFactor
        if tb * hb * wb > maxPixels {
            let beta = (Double(t * h * w) / Double(maxPixels)).squareRoot()
            hb = max(factor, Int((Double(h) / beta / f).rounded(.down)) * factor)
            wb = max(factor, Int((Double(w) / beta / f).rounded(.down)) * factor)
        } else if tb * hb * wb < minPixels {
            let beta = (Double(minPixels) / Double(t * h * w)).squareRoot()
            hb = Int((Double(h) * beta / f).rounded(.up)) * factor
            wb = Int((Double(w) * beta / f).rounded(.up)) * factor
        }
        return (hb, wb)
    }

    /// mlx-vlm's load_video: the indices of the frames to take from a file of `total` frames at `sourceFPS`.
    public static func sampleIndices(total: Int, sourceFPS: Double, _ cfg: VideoPrepConfig) throws -> [Int] {
        let ff = 2
        func floor2(_ x: Double) -> Int { Int((x / Double(ff)).rounded(.down)) * ff }
        let lo = (cfg.minFrames + ff - 1) / ff * ff
        let hi = floor2(Double(min(cfg.maxFrames, total)))
        var n = Double(total) / (sourceFPS > 0 ? sourceFPS : 1) * cfg.fps
        n = min(max(n, Double(lo)), Double(hi), Double(total))
        let k = floor2(n)
        guard k >= ff && k <= total else {
            throw ImagePrepError.decode("a video of \(total) frames: \(k) frames to take (at least \(ff))")
        }
        // numpy.linspace(0, total - 1, k): i·step, the last exactly total − 1; then round half to even.
        let step = Double(total - 1) / Double(k - 1)
        return (0..<k).map { i in i == k - 1 ? total - 1 : ImagePrep.pyRound(Double(i) * step) }
    }

    /// The seconds of each temporal group: the mean of its first and last frame's times (mlx-vlm's
    /// _video_group_timestamps). `frameTimes` covers the padded frames: a file repeats its last index
    /// (VideoDecode), a frame list continues at i / fps (`frameListTimes`).
    public static func groupTimestamps(frameTimes t: [Double], temporalPatch: Int) -> [Double] {
        precondition(t.count % temporalPatch == 0)
        return stride(from: 0, to: t.count, by: temporalPatch).map { (t[$0] + t[$0 + temporalPatch - 1]) / 2 }
    }

    /// The times of a frame list taken at `fps`, padded up to whole temporal groups: i / fps for every padded i.
    public static func frameListTimes(count: Int, fps: Double, temporalPatch: Int) -> [Double] {
        let n = (count + temporalPatch - 1) / temporalPatch * temporalPatch
        return (0..<n).map { Double($0) / fps }
    }

    /// Frames (all the same size) and their times in seconds, padded up to whole temporal groups (VideoDecode or
    /// `frameListTimes`) → the tower inputs, one per temporal group.
    public static func prepare(_ frames: [RGBImage], times: [Double], _ cfg: VideoPrepConfig) throws -> PreparedVideo {
        guard let first = frames.first else { throw ImagePrepError.decode("a video without frames") }
        guard frames.allSatisfy({ $0.width == first.width && $0.height == first.height }) else {
            throw ImagePrepError.decode("video frames of different sizes")
        }
        let ic = cfg.image, tps = ic.temporalPatch
        var (h, w) = try smartResize(
            frames: frames.count, height: first.height, width: first.width, temporalFactor: tps, factor: ic.factor,
            minPixels: cfg.minPixels, maxPixels: cfg.maxPixels)
        if h * w > cfg.maxFramePixels {
            // Each frame within the server's cap, as an image would be (an image's smart_resize at that cap).
            (h, w) = try ImagePrep.smartResize(
                height: first.height, width: first.width, factor: ic.factor, minPixels: 0,
                maxPixels: cfg.maxFramePixels)
        }
        var resized = frames.map { ImagePrep.resizeBicubic($0, width: w, height: h) }
        while resized.count % tps != 0 { resized.append(resized[resized.count - 1]) }
        let groups = stride(from: 0, to: resized.count, by: tps).map { g in
            ImagePrep.patches(frames: Array(resized[g..<(g + tps)]), ic, original: (first.width, first.height))
        }
        return PreparedVideo(
            grid: (resized.count / tps, h / ic.patch, w / ic.patch), groups: groups,
            timestamps: groupTimestamps(frameTimes: times, temporalPatch: tps), frames: resized,
            original: (first.width, first.height, frames.count))
    }
}
