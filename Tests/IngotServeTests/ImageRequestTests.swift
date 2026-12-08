import Foundation
import Ingot
import Testing

@testable import IngotServe

/// Image parts of chat requests (ImageInput.swift): parts kept for the template and their URLs collected in order,
/// what a text-only server and assistant messages reject, the URL kinds, and the expansion into key words.
struct ImageRequestTests {
    static let qwen4 = "mlx-community/Qwen4-35B-A3B-4bit-text"

    static func body(_ messages: String) throws -> JSONValue { try JSONValue.parse(#"{"messages": \#(messages)}"#) }

    static let twoImages = """
        [{"role": "user", "content": [{"type": "text", "text": "Compare "},
          {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA", "detail": "low"}},
          {"type": "text", "text": " and "},
          {"type": "input_image", "image_url": "https://example.com/b.png"}]},
         {"role": "assistant", "content": "Done."},
         {"role": "tool", "content": [{"type": "image_url", "image_url": {"url": "/tmp/c.png"}}], "tool_call_id": "1"}]
        """

    @Test func partsKeptAndCollectedInOrder() throws {
        var images: [ImagePart]? = []
        let msgs = try ChatServer.normalize(
            try Self.body(Self.twoImages)["messages"]!.array!, dialect: ToolCallFormatTests.dialect(.qwenXML),
            images: &images)
        #expect(images?.map(\.url) == ["data:image/png;base64,AAAA", "https://example.com/b.png", "/tmp/c.png"])
        #expect(images?.map(\.detail) == ["low", nil, nil])
        let parts = try #require(msgs[0]["content"]?.array)
        #expect(parts.map { $0["type"]?.string } == ["text", "image", "text", "image"])
        #expect(msgs[1]["content"]?.string == "Done.")
        #expect(msgs[2]["content"]?.array?.count == 1)
    }

    @Test func textOnlyServerAndAssistantImagesAre400() throws {
        // Without a vision tower (images nil) an image part is a 400, as before.
        #expect(throws: APIError.self) {
            _ = try ChatServer.normalize(
                try Self.body(Self.twoImages)["messages"]!.array!, dialect: ToolCallFormatTests.dialect(.qwenXML))
        }
        var images: [ImagePart]? = []
        let assistant = #"[{"role": "assistant", "content": [{"type": "image_url", "image_url": {"url": "data:,"}}]}]"#
        #expect(throws: APIError.self) {
            _ = try ChatServer.normalize(
                try Self.body(assistant)["messages"]!.array!, dialect: ToolCallFormatTests.dialect(.qwenXML),
                images: &images)
        }
        let noURL = #"[{"role": "user", "content": [{"type": "image_url", "image_url": {}}]}]"#
        #expect(throws: APIError.self) {
            _ = try ChatServer.normalize(
                try Self.body(noURL)["messages"]!.array!, dialect: ToolCallFormatTests.dialect(.qwenXML),
                images: &images)
        }
    }

    /// Qwen4's template writes one vision_start, image_pad, vision_end per image; a text-only message renders as before.
    @Test func templateWritesOnePadPerImage() throws {
        guard let dir = TokenizerTemplateTests.repoDirectory(Self.qwen4) else { return }
        let info = try ChatModelInfo(directory: dir)
        var images: [ImagePart]? = []
        let p = try ChatServer.prompt(body: try Self.body(Self.twoImages), info: info, images: &images)
        #expect(p.text.components(separatedBy: "<|vision_start|><|image_pad|><|vision_end|>").count == 4)
        #expect(p.ids.filter { $0 == 248_056 }.count == 3)
        var none: [ImagePart]? = []
        let text = #"[{"role": "user", "content": "Hola"}]"#
        #expect(
            try ChatServer.prompt(body: try Self.body(text), info: info, images: &none).ids
                == ChatServer.prompt(body: try Self.body(text), info: info).ids)
    }

    @Test func urlKinds() throws {
        let png = Data([0x89, 0x50, 0x4E, 0x47])
        #expect(
            try ChatServer.fetch("data:image/png;base64," + png.base64EncodedString(), allowURLs: false, index: 0)
                == png)
        #expect(throws: APIError.self) { _ = try ChatServer.fetch("data:image/png,raw", allowURLs: true, index: 0) }
        #expect(throws: APIError.self) {
            _ = try ChatServer.fetch("data:image/png;base64,@@", allowURLs: true, index: 0)
        }
        #expect(throws: APIError.self) {
            _ = try ChatServer.fetch("https://example.com/a.png", allowURLs: false, index: 0)
        }
        #expect(throws: APIError.self) { _ = try ChatServer.fetch("/nonexistent/a.png", allowURLs: true, index: 0) }
        #expect(throws: APIError.self) { _ = try ChatServer.fetch("ftp://x/a.png", allowURLs: true, index: 0) }
        var v = VisionServeOptions()
        v.allowURLs = false
        #expect(throws: APIError.self) {
            _ = try ChatServer.loadImages([ImagePart(url: "data:image/png;base64,AAAA", detail: "huge")], v) { _ in }
        }
    }

    /// Each pad becomes the image's tokens as key words; the same image gives the same words, another one others.
    @Test func expandIntoKeyWords() throws {
        func img(_ v: Float) -> PreparedImage {
            PreparedImage(
                grid: (1, 4, 6), patches: [Float](repeating: v, count: 24 * 1536),
                resized: RGBImage(width: 96, height: 64, pixels: [UInt8](repeating: 0, count: 96 * 64 * 3)),
                original: (96, 64))
        }
        let ids: [UInt32] = [1, 2, 248_056, 3, 248_056, 4]
        let (out, places) = try VisionPrompt.expand(ids: ids, images: [img(0), img(1)], pad: 248_056, merge: 2)
        #expect(out.count == ids.count - 2 + 12)
        #expect(places.map(\.start) == [2, 9] && places.allSatisfy { $0.tokens == 6 })
        #expect(out[2..<8].allSatisfy(ImageKey.isKey) && out[9..<15].allSatisfy(ImageKey.isKey))
        #expect(Array(out[2..<8]) != Array(out[9..<15]))
        let again = try VisionPrompt.expand(ids: ids, images: [img(0), img(1)], pad: 248_056, merge: 2).ids
        #expect(again == out)
        #expect(throws: ImagePrepError.self) {
            _ = try VisionPrompt.expand(ids: ids, images: [img(0)], pad: 248_056, merge: 2)
        }
    }
}
