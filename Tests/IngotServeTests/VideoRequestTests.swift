import Foundation
import Ingot
import Testing

@testable import IngotServe

/// Video parts of chat requests (VideoInput.swift): parts kept for the template in order with the images, the time
/// markers written into the rendered prompt per temporal group, and the pads expanded in prompt order.
struct VideoRequestTests {
    static let mixed = """
        [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
          {"type": "video_url", "video_url": {"url": "/tmp/clip.mp4"}, "fps": 1},
          {"type": "video", "video": ["/tmp/0.png", "/tmp/1.png", "/tmp/2.png"], "fps": 4},
          {"type": "text", "text": "What happens?"}]}]
        """

    @Test func partsKeptInOrder() throws {
        var media: [ImagePart]? = []
        let msgs = try ChatServer.normalize(
            try ImageRequestTests.body(Self.mixed)["messages"]!.array!, dialect: ToolCallFormatTests.dialect(.qwenXML),
            images: &media)
        let parts = try #require(msgs[0]["content"]?.array)
        #expect(parts.map { $0["type"]?.string } == ["image", "video", "video", "text"])
        #expect(media?.count == 3)
        #expect(media?[0].video == nil)
        #expect(media?[1].video?.url == "/tmp/clip.mp4" && media?[1].video?.fps == 1)
        #expect(media?[2].video?.frames == ["/tmp/0.png", "/tmp/1.png", "/tmp/2.png"] && media?[2].video?.fps == 4)
        // Without a vision tower a video part is a 400, as an image is.
        #expect(throws: APIError.self) {
            _ = try ChatServer.normalize(
                try ImageRequestTests.body(Self.mixed)["messages"]!.array!,
                dialect: ToolCallFormatTests.dialect(.qwenXML))
        }
    }

    /// Each video's placeholder becomes one marker and block per group; a second video's placeholder is found after
    /// the first one's blocks (which hold the same placeholder text).
    @Test func timeMarkersPerGroup() throws {
        func video(_ times: [Double]) -> PreparedVideo {
            PreparedVideo(grid: (times.count, 2, 2), groups: [], timestamps: times, frames: [], original: (1, 1, 2))
        }
        let w = "<|vision_start|><|video_pad|><|vision_end|>"
        let text = "a" + w + "b" + w + "c"
        let out = try ChatServer.timestampVideos(text, [video([0.25, 1.25]), video([0.5])])
        #expect(out == "a<0.2 seconds>" + w + "<1.2 seconds>" + w + "b<0.5 seconds>" + w + "c")
        #expect(throws: APIError.self) { _ = try ChatServer.timestampVideos("no placeholder", [video([0])]) }
    }

    /// Image pads and video pads expanded in prompt order; video groups get video key words.
    @Test func padsExpandedInOrder() throws {
        let px = RGBImage(width: 64, height: 64, pixels: [UInt8](repeating: 7, count: 64 * 64 * 3))
        let im = ImagePrep.patches(frames: [px, px], VisionPrepConfig(), original: (64, 64))
        let v = PreparedVideo(
            grid: (2, 4, 4), groups: [im, im], timestamps: [0, 1], frames: [], original: (64, 64, 4))
        let ids: [UInt32] = [1, 248_057, 2, 248_056, 3, 248_057, 4]
        let (out, blocks) = try VisionPrompt.expand(
            ids: ids, images: [im], videos: [v], imagePad: 248_056, videoPad: 248_057, merge: 2)
        #expect(blocks.map { $0.place.start } == [1, 6, 11])
        #expect(out.count == 4 + 3 * 4)
        #expect(ImageKey.isKey(out[1]) && out[1] & ImageKey.videoFlag != 0)
        #expect(ImageKey.isKey(out[6]) && out[6] & ImageKey.videoFlag == 0)
        #expect(throws: (any Error).self) {
            _ = try VisionPrompt.expand(
                ids: ids, images: [im], videos: [], imagePad: 248_056, videoPad: 248_057, merge: 2)
        }
    }

    /// A file AVFoundation cannot open is a 400 that names the video, not the server's temporary file.
    @Test func undecodableVideoIs400() throws {
        let part = VideoPart(url: "data:video/mp4;base64,AAAA", frames: nil, fps: nil)
        do {
            _ = try ChatServer.loadVideos([part], VideoServeOptions(), allowURLs: false) { _ in }
            Issue.record("no error")
        } catch let e as APIError {
            #expect(e.code == 400)
            #expect(e.message.hasPrefix("video 1: cannot decode the video"))
            #expect(!e.message.contains("file:") && !e.message.contains("ingot-"))
        }
    }
}
