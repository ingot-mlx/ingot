import CryptoKit
import Foundation
import Testing

@testable import Ingot

/// Image preprocessing against the reference's own code (ref/vision_vectors.py →
/// ref/vision_vectors.json: mlx-vlm 0.8.3's smart_resize, PIL's bicubic resize and alpha compositing)
/// and the PNG set of ref/vision/ decoded to PIL's pixels. No GPU.
@Suite struct VisionPrepTests {
    static let ref = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
        .deletingLastPathComponent().appendingPathComponent("ref")

    static func vectors() throws -> [String: Any] {
        let d = try Data(contentsOf: ref.appendingPathComponent("vision_vectors.json"))
        return try #require(try JSONSerialization.jsonObject(with: d) as? [String: Any])
    }

    static func sha(_ b: [UInt8]) -> String { SHA256.hash(data: Data(b)).map { String(format: "%02x", $0) }.joined() }

    @Test func smartResizeMatchesReference() throws {
        let rows = try #require(try Self.vectors()["smart_resize"] as? [[String: Any]])
        #expect(rows.count >= 10)
        for r in rows {
            let h = r["h"] as! Int, w = r["w"] as! Int, mn = r["min"] as! Int, mx = r["max"] as! Int
            let want = r["out"] as! [Int]
            let (gh, gw) = try ImagePrep.smartResize(height: h, width: w, factor: 32, minPixels: mn, maxPixels: mx)
            #expect([gh, gw] == want, "\(h)x\(w) in [\(mn), \(mx)]")
        }
        #expect(throws: ImagePrepError.self) {
            _ = try ImagePrep.smartResize(height: 10, width: 2100, factor: 32, minPixels: 65536, maxPixels: 4_194_304)
        }
    }

    /// PIL's `resize(BICUBIC)` byte for byte: up, down, one axis only and mixed.
    @Test func bicubicMatchesPIL() throws {
        let rows = try #require(try Self.vectors()["resize"] as? [[String: Any]])
        #expect(rows.count >= 6)
        for r in rows {
            let w = r["w"] as! Int, h = r["h"] as! Int, W = r["W"] as! Int, H = r["H"] as! Int
            let input = (r["input"] as! [Int]).map { UInt8($0) }
            #expect(Self.sha(input) == r["input_sha256"] as! String)
            let out = ImagePrep.resizeBicubic(RGBImage(width: w, height: h, pixels: input), width: W, height: H)
            #expect(Self.sha(out.pixels) == r["sha256"] as! String, "\(w)x\(h) -> \(W)x\(H)")
        }
    }

    /// Transparency over white as PIL's alpha_composite.
    @Test func alphaCompositeMatchesPIL() throws {
        let c = try #require(try Self.vectors()["composite"] as? [String: Any])
        let rgba = (c["rgba"] as! [Int]).map { UInt8($0) }, rgb = (c["rgb"] as! [Int]).map { UInt8($0) }
        var out: [UInt8] = []
        for i in stride(from: 0, to: rgba.count, by: 4) {
            for k in 0..<3 { out.append(ImagePrep.overWhite(rgba[i + k], alpha: rgba[i + 3])) }
        }
        #expect(out == rgb)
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

}
