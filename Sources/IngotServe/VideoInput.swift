import Foundation
import Ingot

/// Videos in chat requests (the same models as images). Content parts:
///   `{"type": "video_url", "video_url": {"url": URL}}` (also `"video_url": URL`): a video file (MP4, MOV, …,
///     whatever AVFoundation decodes), sampled as the model's processor does (VideoPrepConfig: 2 frames per second by
///     default, between 4 and 768 frames);
///   `{"type": "video", "video": [URL, …], "fps": F}`: the frames themselves, taken at F per second (default the
///     server's fps): no decoder in between.
/// URLs as images take them (data:, and http(s)://, file:// or paths when allowed). Each video becomes one block per
/// two frames, each with its time in the prompt ("<1.2 seconds>"), as the model was trained.
struct VideoPart {
    var url: String?
    var frames: [String]?
    var fps: Double?
}

/// The server's video settings: the model's video_preprocessor_config.json and the flags (`--video-fps`,
/// `--video-max-frames`, `--video-max-pixels`), and the per-frame cap (the image cap).
public struct VideoServeOptions: Sendable {
    public var prep = VideoPrepConfig()
    /// The model's own clip maximum (video_preprocessor_config.json): a video the server's caps reduce further is
    /// logged.
    public var modelMaxPixels = 25_165_824
    public var videoToken: UInt32 = 248_057
    public static let maxDownloadBytes = 256 << 20

    public init() {}

    public init(directory: URL, config: VisionConfig, image: VisionPrepConfig) {
        self.init()
        videoToken = UInt32(config.videoToken)
        prep.image = image
        if let o =
            (try? JSONSerialization.jsonObject(
                with: Data(contentsOf: directory.appendingPathComponent("video_preprocessor_config.json"))))
            as? [String: Any]
        {
            let size = o["size"] as? [String: Any]
            if let v = (size?["shortest_edge"] ?? o["min_pixels"]) as? Int { prep.minPixels = v }
            if let v = (size?["longest_edge"] ?? o["max_pixels"]) as? Int { prep.maxPixels = v; modelMaxPixels = v }
            if let v = o["fps"] as? Double { prep.fps = v }
            if let v = o["min_frames"] as? Int { prep.minFrames = v }
            if let v = o["max_frames"] as? Int { prep.maxFrames = v }
        }
        prep.maxFramePixels = image.maxPixels
    }
}

extension ChatServer {
    /// The prompt of a request body with its images and videos: ids (each image's and video group's tokens as key
    /// words) and the blocks the engine reads, images and video groups in prompt order. `note` gets a line for each
    /// image or video the server's caps reduce. ingot serve's requests and ingot-dev's cases go through it.
    public static func preparedPrompt(
        body: Data, info: ChatModelInfo, vision: VisionServeOptions?, video: VideoServeOptions?,
        note: (String) -> Void = { _ in }
    ) throws -> (text: String, ids: [UInt32], images: [InferenceEngine.EngineImage]) {
        let b = try JSONValue.parse(body)
        let r = try media(body: b, info: info, vision: vision, video: video, note: note)
        return (r.text, r.ids, r.images)
    }

    static func media(
        body b: JSONValue, info: ChatModelInfo, vision: VisionServeOptions?, video: VideoServeOptions?,
        note: (String) -> Void
    ) throws -> (
        text: String, ids: [UInt32], images: [InferenceEngine.EngineImage], messages: [JSONValue],
        tools: [JSONValue]?
    ) {
        var parts: [ImagePart]? = vision == nil ? nil : []
        var notes: [String] = []
        var videos: [PreparedVideo] = []
        var loadVideos: (([VideoPart]) throws -> [PreparedVideo])?
        if let vo = video, let v = vision {
            loadVideos = { p in
                videos = try Self.loadVideos(p, vo, allowURLs: v.allowURLs) { notes.append($0) }
                return videos
            }
        }
        let (text, promptIds, msgs, tools) = try Self.prompt(body: b, info: info, images: &parts, videos: loadVideos)
        var ids = promptIds.map { UInt32($0) }
        var images: [InferenceEngine.EngineImage] = []
        if let parts, !parts.isEmpty, let v = vision {
            let prepared = try Self.loadImages(parts.filter { $0.video == nil }, v) { notes.append($0) }
            let (keyIds, blocks) = try VisionPrompt.expand(
                ids: ids, images: prepared, videos: videos, imagePad: v.imageToken,
                videoPad: video?.videoToken ?? UInt32.max, merge: v.merge)
            ids = keyIds
            images = blocks.map { InferenceEngine.EngineImage(prompt: $0.place, image: $0.image) }
        }
        for n in notes { note(n) }
        return (text, ids, images, msgs, tools)
    }

    /// The videos of a request, in order, preprocessed; `note` gets a line for each video the server's caps reduce
    /// further than the model would.
    static func loadVideos(_ parts: [VideoPart], _ v: VideoServeOptions, allowURLs: Bool, note: (String) -> Void)
        throws -> [PreparedVideo]
    {
        try parts.enumerated().map { i, part in
            let tag = "video \(i + 1)"
            var cfg = v.prep
            let frames: [RGBImage], times: [Double]
            if let list = part.frames {
                guard !list.isEmpty else { throw APIError(400, "\(tag): no frames") }
                guard list.count <= cfg.maxFrames else {
                    throw APIError(400, "\(tag): \(list.count) frames, more than \(cfg.maxFrames) (--video-max-frames)")
                }
                frames = try list.enumerated().map { j, u in
                    let d = try fetch(u, allowURLs: allowURLs, index: i, kind: "video \(i + 1) frame \(j + 1)")
                    do { return try ImagePrep.decode(d) } catch {
                        throw APIError(400, "\(tag) frame \(j + 1): \(error)")
                    }
                }
                let fps = part.fps ?? cfg.fps
                guard fps > 0 else { throw APIError(400, "\(tag): fps must be positive") }
                times = VideoPrep.frameListTimes(count: frames.count, fps: fps, temporalPatch: cfg.image.temporalPatch)
            } else {
                if let f = part.fps { cfg.fps = f }
                let data = try fetch(
                    part.url ?? "", allowURLs: allowURLs, index: i, kind: tag, limit: VideoServeOptions.maxDownloadBytes
                )
                // AVFoundation reads files: the bytes go to a temporary one.
                let file = FileManager.default.temporaryDirectory.appendingPathComponent(
                    "ingot-\(UUID().uuidString).mp4")
                try data.write(to: file)
                defer { try? FileManager.default.removeItem(at: file) }
                let d: VideoDecode.Decoded
                do { d = try VideoDecode.decode(file, cfg) } catch {
                    throw APIError(400, "\(tag): \(Self.decodeMessage(error))")
                }
                (frames, times) = (d.frames, d.times)
            }
            let p: PreparedVideo
            do { p = try VideoPrep.prepare(frames, times: times, cfg) } catch {
                throw APIError(400, "\(tag): \(error)")
            }
            var full = cfg
            full.maxPixels = v.modelMaxPixels
            full.maxFramePixels = Int.max
            if let (h, w) = try? VideoPrep.smartResize(
                frames: frames.count, height: p.original.height, width: p.original.width,
                temporalFactor: cfg.image.temporalPatch, factor: cfg.image.factor, minPixels: full.minPixels,
                maxPixels: full.maxPixels), h * w > p.grid.h * p.grid.w * cfg.image.patch * cfg.image.patch
            {
                note(
                    "\(tag): \(frames.count) frames of \(p.original.width)x\(p.original.height) reduced to "
                        + "\(p.grid.w * cfg.image.patch)x\(p.grid.h * cfg.image.patch) by the server's caps; the "
                        + "model's maximum would give \(w)x\(h)")
            }
            return p
        }
    }

    /// A decoder error as a client reads it: AVFoundation's description and reason (not the NSError dump, which names
    /// the server's temporary file).
    static func decodeMessage(_ error: Error) -> String {
        if error is ImagePrepError { return "\(error)" }
        let e = error as NSError
        let reason = e.localizedFailureReason.map { " (\($0))" } ?? ""
        return "cannot decode the video: \(e.localizedDescription)\(reason)"
    }

    /// The rendered prompt with each video's placeholder (vision_start, one video pad, vision_end, as the template
    /// writes it) replaced by one marker and block per temporal group, as the model's processor does before
    /// tokenizing.
    static func timestampVideos(_ text: String, _ videos: [PreparedVideo]) throws -> String {
        let wrapped = "<|vision_start|><|video_pad|><|vision_end|>"
        var out = "", rest = Substring(text)
        for (i, v) in videos.enumerated() {
            guard let r = rest.range(of: wrapped) else {
                throw APIError(400, "video \(i + 1): the chat template has no place for it")
            }
            out += rest[..<r.lowerBound] + v.timestampTexts.map { $0 + wrapped }.joined()
            rest = rest[r.upperBound...]
        }
        return out + rest
    }
}
