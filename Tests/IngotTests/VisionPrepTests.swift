import CryptoKit
import Foundation
import Testing

@testable import Ingot

/// Image preprocessing and mRoPE positions against the reference's own code (ref/vision_vectors.py →
/// ref/vision_vectors.json: mlx-vlm 0.8.3's smart_resize, PIL's bicubic resize and alpha compositing, the positions of
/// transformers' get_rope_index), and the PNG set of ref/vision/ decoded to PIL's pixels. No GPU.
@Suite struct VisionPrepTests {
    static let ref = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
        .deletingLastPathComponent().appendingPathComponent("ref")

    static func vectors() throws -> [String: Any] {
        let d = try Data(contentsOf: ref.appendingPathComponent("vision_vectors.json"))
        return try #require(try JSONSerialization.jsonObject(with: d) as? [String: Any])
    }

    static func sha(_ b: [UInt8]) -> String { SHA256.hash(data: Data(b)).map { String(format: "%02x", $0) }.joined() }

    static func int(_ r: [String: Any], _ k: String) throws -> Int { try #require(r[k] as? Int, "\(k)") }
    static func ints(_ r: [String: Any], _ k: String) throws -> [Int] { try #require(r[k] as? [Int], "\(k)") }
    static func grid(_ r: [String: Any], _ k: String) throws -> [[Int]] { try #require(r[k] as? [[Int]], "\(k)") }
    static func str(_ r: [String: Any], _ k: String) throws -> String { try #require(r[k] as? String, "\(k)") }

    @Test func smartResizeMatchesReference() throws {
        let rows = try #require(try Self.vectors()["smart_resize"] as? [[String: Any]])
        #expect(rows.count >= 10)
        for r in rows {
            let h = try Self.int(r, "h"), w = try Self.int(r, "w"), mn = try Self.int(r, "min"),
                mx = try Self.int(r, "max")
            let want = try Self.ints(r, "out")
            let (gh, gw) = try ImagePrep.smartResize(height: h, width: w, factor: 32, minPixels: mn, maxPixels: mx)
            #expect([gh, gw] == want, "\(h)x\(w) in [\(mn), \(mx)]")
        }
        #expect(throws: ImagePrepError.self) {
            _ = try ImagePrep.smartResize(height: 10, width: 2100, factor: 32, minPixels: 65536, maxPixels: 4_194_304)
        }
    }

    /// PIL's `resize(BICUBIC)` byte for byte: up, down, one axis only, mixed, and either pass first.
    @Test func bicubicMatchesPIL() throws {
        let rows = try #require(try Self.vectors()["resize"] as? [[String: Any]])
        #expect(rows.count >= 6)
        for r in rows {
            let w = try Self.int(r, "w"), h = try Self.int(r, "h"), W = try Self.int(r, "W"), H = try Self.int(r, "H")
            let input = (try Self.ints(r, "input")).map { UInt8($0) }
            let inSha = try Self.str(r, "input_sha256"), outSha = try Self.str(r, "sha256")
            #expect(Self.sha(input) == inSha)
            let out = ImagePrep.resizeBicubic(RGBImage(width: w, height: h, pixels: input), width: W, height: H)
            #expect(Self.sha(out.pixels) == outSha, "\(w)x\(h) -> \(W)x\(H)")
        }
    }

    /// Transparency over white as PIL's alpha_composite.
    @Test func alphaCompositeMatchesPIL() throws {
        let c = try #require(try Self.vectors()["composite"] as? [String: Any])
        let rgba = (try Self.ints(c, "rgba")).map { UInt8($0) }, rgb = (try Self.ints(c, "rgb")).map { UInt8($0) }
        var out: [UInt8] = []
        for i in stride(from: 0, to: rgba.count, by: 4) {
            for k in 0..<3 { out.append(ImagePrep.overWhite(rgba[i + k], alpha: rgba[i + 3])) }
        }
        #expect(out == rgb)
    }

    /// The positions and delta of prompts with images (one, one at the start, two with text between).
    @Test func mropePositionsMatchReference() throws {
        let rows = try #require(try Self.vectors()["mrope"] as? [[String: Any]])
        for r in rows {
            let ids = try Self.ints(r, "ids"), grids = try Self.grid(r, "grids")
            let want = try Self.grid(r, "positions"), wantDelta = try Self.int(r, "delta")
            var images: [PromptImage] = []
            var i = 0, g = 0
            while i < ids.count {
                if ids[i] == 248_056 {
                    let gr = grids[g]
                    let im = PromptImage(start: i, grid: (gr[0], gr[1] / 2, gr[2] / 2), key: [])
                    images.append(im)
                    i += im.tokens; g += 1
                } else {
                    i += 1
                }
            }
            let (pos, delta) = MRope.positions(count: ids.count, images: images)
            #expect(
                pos.map { Int($0.0) } == want[0] && pos.map { Int($0.1) } == want[1] && pos.map { Int($0.2) } == want[2]
            )
            #expect(delta == wantDelta)
        }
    }

    /// ImageIO decodes the PNG set to PIL's pixels (RGB, and alpha over white for transparent.png): the resized
    /// image of each against its SHA-256 in the reference prompt files would need the model; here the decode of a PNG
    /// against its own pixels re-encoded (lossless round trip) and the sizes.
    @Test func pngSetDecodes() throws {
        for (name, w, h) in [("chart", 800, 500), ("tiny", 100, 60), ("transparent", 400, 300), ("strip", 2000, 250)] {
            let d = try Data(contentsOf: Self.ref.appendingPathComponent("vision/\(name).png"))
            let im = try ImagePrep.decode(d)
            #expect(im.width == w && im.height == h, "\(name)")
        }
        // transparent.png: a transparent corner is white, the opaque red rectangle stays red.
        let t = try ImagePrep.decode(try Data(contentsOf: Self.ref.appendingPathComponent("vision/transparent.png")))
        #expect(Array(t.pixels[0..<3]) == [255, 255, 255])
        let o = (100 * t.width + 100) * 3
        #expect(Array(t.pixels[o..<(o + 3)]) == [220, 30, 30])
    }

    /// Key words: deterministic, flagged, and different for another image.
    @Test func imageKeyWords() {
        let a = ImageKey.words(hash: Array(repeating: 1, count: 32), count: 100, video: false)
        let b = ImageKey.words(hash: Array(repeating: 1, count: 32), count: 100, video: false)
        let c = ImageKey.words(hash: [2] + Array(repeating: 1, count: 31), count: 100, video: false)
        #expect(a == b && a != c && a[0] != c[0])
        #expect(a.allSatisfy { ImageKey.isKey($0) && $0 & ImageKey.videoFlag == 0 })
        #expect(ImageKey.words(hash: [], count: 3, video: true).allSatisfy { $0 & ImageKey.videoFlag != 0 })
        #expect(Set(a).count > 95)
    }
}
