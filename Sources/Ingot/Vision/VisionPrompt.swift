import CryptoKit
import Foundation

extension PreparedImage {
    /// SHA-256 of the tower's input and grid: the same image at the same size gives the same key.
    public var hashKey: [UInt8] {
        var h = SHA256()
        withUnsafeBytes(of: (Int64(grid.t), Int64(grid.h), Int64(grid.w))) { h.update(bufferPointer: $0) }
        patches.withUnsafeBytes { h.update(bufferPointer: $0) }
        return Array(h.finalize())
    }
}

/// Prompts with images: the chat template writes one pad token per image (between vision_start and vision_end); here
/// each pad becomes the image's tokens as key words (ImageKey) for the engine, with the image's place and grid.
public enum VisionPrompt {
    /// `ids` with one `pad` per image, in order: the engine's ids and the images' places.
    public static func expand(
        ids: [UInt32], images: [PreparedImage], pad: UInt32, merge: Int, video: Bool = false
    ) throws -> (ids: [UInt32], images: [PromptImage]) {
        var out: [UInt32] = []
        out.reserveCapacity(ids.count + images.reduce(0) { $0 + $1.tokens(merge: merge) })
        var placed: [PromptImage] = []
        var k = 0
        for t in ids {
            guard t == pad else { out.append(t); continue }
            guard k < images.count else { throw ImagePrepError.decode("more image pads in the prompt than images") }
            let im = images[k]
            let key = im.hashKey
            let n = im.tokens(merge: merge)
            placed.append(
                PromptImage(start: out.count, grid: (im.grid.t, im.grid.h / merge, im.grid.w / merge), key: key))
            out += ImageKey.words(hash: key, count: n, video: video)
            k += 1
        }
        guard k == images.count else {
            throw ImagePrepError.decode("\(images.count) images but \(k) pads in the prompt")
        }
        return (out, placed)
    }
}
