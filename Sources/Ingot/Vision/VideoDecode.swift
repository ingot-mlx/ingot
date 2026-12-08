import AVFoundation
import CoreGraphics
import Foundation

/// Video files through AVFoundation: the frames mlx-vlm's load_video would take (VideoPrep.sampleIndices over the
/// file's frame count and frame rate), decoded to RGB, with their times. AVFoundation and the reference's decoder
/// (cv2's FFmpeg) convert YUV to RGB differently, as JPEG decoders do: the difference is measured, not zero.
public enum VideoDecode {
    public struct Decoded: Sendable {
        public var frames: [RGBImage]
        /// Seconds of each frame, the last index repeated up to an even count (mlx-vlm's metadata path).
        public var times: [Double]
        public var indices: [Int]
        public var sourceFPS: Double
        public var totalFrames: Int
    }

    /// Decodes the sampled frames of the video file at `url` (waits for AVFoundation's async loading).
    public static func decode(_ url: URL, _ cfg: VideoPrepConfig) throws -> Decoded {
        final class Box: @unchecked Sendable { var r: Result<Decoded, Error>? }
        let box = Box(), sem = DispatchSemaphore(value: 0)
        Task.detached {
            do { box.r = .success(try await decodeAsync(url, cfg)) } catch { box.r = .failure(error) }
            sem.signal()
        }
        sem.wait()
        return try box.r!.get()
    }

    /// Frame i is the one at i / fps (a constant frame rate, as cv2's frame index assumes), taken exactly (zero
    /// tolerance, at the middle of its interval); the frame count is the track's duration times its rate, rounded.
    public static func decodeAsync(_ url: URL, _ cfg: VideoPrepConfig) async throws -> Decoded {
        let asset = AVURLAsset(url: url)
        guard let track = try await asset.loadTracks(withMediaType: .video).first else {
            throw ImagePrepError.decode("no video track in \(url.lastPathComponent)")
        }
        let fps = Double(try await track.load(.nominalFrameRate))
        let range = try await track.load(.timeRange)
        guard fps > 0 else { throw ImagePrepError.decode("\(url.lastPathComponent): no frame rate") }
        let total = Int((range.duration.seconds * fps).rounded())
        guard total > 0 else { throw ImagePrepError.decode("a video without frames") }
        let indices = try VideoPrep.sampleIndices(total: total, sourceFPS: fps, cfg)
        let gen = AVAssetImageGenerator(asset: asset)
        gen.appliesPreferredTrackTransform = true
        gen.requestedTimeToleranceBefore = .zero
        gen.requestedTimeToleranceAfter = .zero
        var frames: [RGBImage] = []
        for i in indices {
            let t = CMTimeAdd(range.start, CMTime(seconds: (Double(i) + 0.5) / fps, preferredTimescale: 600_000))
            let (cg, _) = try await gen.image(at: t)
            frames.append(try ImagePrep.raw(cg))
        }
        var padded = indices
        while padded.count % cfg.image.temporalPatch != 0 { padded.append(padded[padded.count - 1]) }
        return Decoded(
            frames: frames, times: padded.map { Double($0) / fps }, indices: indices, sourceFPS: fps,
            totalFrames: total)
    }
}
