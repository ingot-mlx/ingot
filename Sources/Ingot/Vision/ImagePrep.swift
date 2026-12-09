import Foundation
import ImageIO

// Image preprocessing of the Qwen3-VL vision tower (Qwen3.5, Qwen3.6, Qwen4), byte for byte as the reference
// (ref/qwen4_vision_ref.py: PIL for loading, mlx-vlm 0.8.3's Qwen3VLImageProcessor for the rest):
//   1. decode; EXIF orientation applied; transparency composited over white (PIL's alpha_composite); RGB uint8;
//   2. smart_resize: height and width to multiples of 32 (patch 16 × merge 2), Python's round (half to even), then
//      floor/ceil rescaling into [minPixels, maxPixels];
//   3. PIL's bicubic resample on uint8 (separable convolution, a = −0.5, support widened when shrinking, 22-bit
//      fixed-point coefficients, rounding and clipping to 0…255, Pillow 13's pass order): the same bytes as PIL;
//   4. (x/255 − 0.5)/0.5 in fp32, the frame doubled along T and the patches in 2×2 merge-block order: rows of
//      3 · 2 · 16 · 16 = 1536.
// PNG decodes to the same pixels as PIL; JPEG does not (ImageIO and libjpeg differ by a few levels), which is
// measured, not fixed.

public struct VisionPrepConfig: Sendable, Equatable {
    public var patch = 16, temporalPatch = 2, merge = 2
    public var minPixels = 65_536, maxPixels = 16_777_216
    public var mean: [Float] = [0.5, 0.5, 0.5], std: [Float] = [0.5, 0.5, 0.5]
    public init() {}
    public var factor: Int { patch * merge }
}

public enum ImagePrepError: Error, CustomStringConvertible {
    case decode(String), aspect(Double)
    public var description: String {
        switch self {
        case .decode(let s): return "image: \(s)"
        case .aspect(let r): return String(format: "image: aspect ratio %.1f is above 200", r)
        }
    }
}

/// A decoded image: RGB uint8, rows of width·3.
public struct RGBImage: Sendable, Equatable {
    public var width: Int, height: Int
    public var pixels: [UInt8]
    public init(width: Int, height: Int, pixels: [UInt8]) {
        precondition(pixels.count == width * height * 3)
        self.width = width; self.height = height; self.pixels = pixels
    }
}

/// One preprocessed image: the tower's input and its grid.
public struct PreparedImage: Sendable {
    /// Grid in patches (t, h, w); tokens for the language model = t·h·w / merge².
    public var grid: (t: Int, h: Int, w: Int)
    /// [t·h·w, 1536] fp32 rows in merge-block order.
    public var patches: [Float]
    /// The resized uint8 image (what is compared against PIL).
    public var resized: RGBImage
    /// The original size, before resizing.
    public var original: (width: Int, height: Int)
    public func tokens(merge: Int) -> Int { grid.t * grid.h * grid.w / (merge * merge) }
    public init(
        grid: (t: Int, h: Int, w: Int), patches: [Float], resized: RGBImage, original: (width: Int, height: Int)
    ) {
        self.grid = grid; self.patches = patches; self.resized = resized; self.original = original
    }
}

public enum ImagePrep {
    // MARK: decoding

    /// Decodes with ImageIO: EXIF orientation applied, alpha composited over white, gray expanded, 16-bit
    /// channels reduced to their high byte (PIL's 16-bit PNG modes do the same).
    public static func decode(_ data: Data) throws -> RGBImage {
        guard let src = CGImageSourceCreateWithData(data as CFData, nil), CGImageSourceGetCount(src) > 0 else {
            throw ImagePrepError.decode("not an image ImageIO can read")
        }
        let props = CGImageSourceCopyPropertiesAtIndex(src, 0, nil) as? [CFString: Any]
        let orientation = (props?[kCGImagePropertyOrientation] as? NSNumber)?.intValue ?? 1
        guard let img = CGImageSourceCreateImageAtIndex(src, 0, [kCGImageSourceShouldCache: false] as CFDictionary)
        else { throw ImagePrepError.decode("cannot decode") }
        let rgb = try raw(img)
        return orient(rgb, orientation)
    }

    /// The decoder's own pixels (no color management): the bytes of the CGImage's data provider.
    static func raw(_ img: CGImage) throws -> RGBImage {
        let w = img.width, h = img.height, bpc = img.bitsPerComponent, bpp = img.bitsPerPixel
        guard bpc == 8 || bpc == 16, let data = img.dataProvider?.data, w > 0, h > 0 else {
            throw ImagePrepError.decode("unsupported pixel format (\(bpc) bits per component)")
        }
        let n = bpp / bpc
        let alpha = img.alphaInfo
        let info = img.bitmapInfo
        let little16 = bpc == 16 && info.contains(.byteOrder16Little)
        let little32 = bpc == 8 && info.contains(.byteOrder32Little)
        let hasAlpha: Bool, alphaFirst: Bool, premul: Bool
        switch alpha {
        case .none, .noneSkipLast: (hasAlpha, alphaFirst, premul) = (false, false, false)
        case .noneSkipFirst: (hasAlpha, alphaFirst, premul) = (false, true, false)
        case .last: (hasAlpha, alphaFirst, premul) = (true, false, false)
        case .first: (hasAlpha, alphaFirst, premul) = (true, true, false)
        case .premultipliedLast: (hasAlpha, alphaFirst, premul) = (true, false, true)
        case .premultipliedFirst: (hasAlpha, alphaFirst, premul) = (true, true, true)
        case .alphaOnly: throw ImagePrepError.decode("alpha-only image")
        @unknown default: throw ImagePrepError.decode("unknown alpha layout")
        }
        let colors = n - ((hasAlpha || alpha == .noneSkipLast || alpha == .noneSkipFirst) ? 1 : 0)
        guard colors == 1 || colors == 3 else { throw ImagePrepError.decode("\(colors) color channels") }
        let stride = img.bytesPerRow
        let bytes = CFDataGetBytePtr(data)!
        var out = [UInt8](repeating: 0, count: w * h * 3)
        var ch = [Int](repeating: 0, count: n)
        for y in 0..<h {
            for x in 0..<w {
                let p = bytes + y * stride + x * (bpp / 8)
                for c in 0..<n {
                    if bpc == 8 {
                        // 32-bit little-endian words store the channels reversed.
                        ch[c] = Int(little32 && n == 4 ? p[3 - c] : p[c])
                    } else {
                        let hi = little16 ? p[2 * c + 1] : p[2 * c]
                        ch[c] = Int(hi)
                    }
                }
                var a = 255
                var cs: [Int]
                if hasAlpha || alpha == .noneSkipLast || alpha == .noneSkipFirst {
                    let ai = alphaFirst ? 0 : n - 1
                    if hasAlpha { a = ch[ai] }
                    cs = alphaFirst ? Array(ch[1...]) : Array(ch[..<(n - 1)])
                } else {
                    cs = ch
                }
                if colors == 1 { cs = [cs[0], cs[0], cs[0]] }
                if premul && a > 0 && a < 255 {
                    // Back to straight alpha (ImageIO hands PNGs straight; this covers other sources).
                    cs = cs.map { min(255, ($0 * 255 + a / 2) / a) }
                }
                let o = (y * w + x) * 3
                if hasAlpha && a < 255 {
                    for c in 0..<3 { out[o + c] = overWhite(UInt8(cs[c]), alpha: UInt8(a)) }
                } else {
                    for c in 0..<3 { out[o + c] = UInt8(cs[c]) }
                }
            }
        }
        return RGBImage(width: w, height: h, pixels: out)
    }

    /// PIL's `Image.alpha_composite(white, rgba)` for one channel (libImaging/AlphaComposite.c, 7-bit precision).
    static func overWhite(_ c: UInt8, alpha a: UInt8) -> UInt8 {
        let sa = UInt32(a), da: UInt32 = 255
        let blend = da * (255 - sa)
        let outa255 = sa * 255 + blend
        let coef1 = sa * 255 * 255 * (1 << 7) / outa255
        let coef2 = 255 * (1 << 7) - coef1
        let tmp = UInt32(c) * coef1 + 255 * coef2 + (0x80 << 7)
        return UInt8(truncatingIfNeeded: ((((tmp >> 8) + tmp) >> 8) >> 7))
    }

    /// EXIF orientation 1…8 applied (PIL's ImageOps.exif_transpose).
    static func orient(_ im: RGBImage, _ o: Int) -> RGBImage {
        guard (2...8).contains(o) else { return im }
        let w = im.width, h = im.height
        let swap = o >= 5
        let W = swap ? h : w, H = swap ? w : h
        var out = [UInt8](repeating: 0, count: W * H * 3)
        for Y in 0..<H {
            for X in 0..<W {
                // Source pixel of destination (X, Y).
                let (sx, sy): (Int, Int)
                switch o {
                case 2: (sx, sy) = (w - 1 - X, Y)  // mirror horizontal
                case 3: (sx, sy) = (w - 1 - X, h - 1 - Y)  // rotate 180
                case 4: (sx, sy) = (X, h - 1 - Y)  // mirror vertical
                case 5: (sx, sy) = (Y, X)  // transpose
                case 6: (sx, sy) = (Y, h - 1 - X)  // rotate 90 clockwise to display
                case 7: (sx, sy) = (w - 1 - Y, h - 1 - X)  // transverse
                default: (sx, sy) = (w - 1 - Y, X)  // 8: rotate 270 clockwise to display
                }
                let s = (sy * w + sx) * 3, d = (Y * W + X) * 3
                out[d] = im.pixels[s]; out[d + 1] = im.pixels[s + 1]; out[d + 2] = im.pixels[s + 2]
            }
        }
        return RGBImage(width: W, height: H, pixels: out)
    }

    // MARK: size

    /// Python's round(): half to even.
    static func pyRound(_ x: Double) -> Int { Int(x.rounded(.toNearestOrEven)) }

    /// Qwen2-VL's smart_resize (mlx-vlm `_smart_resize_image`): (height, width).
    public static func smartResize(height: Int, width: Int, factor: Int, minPixels: Int, maxPixels: Int) throws
        -> (Int, Int)
    {
        let ratio = Double(max(height, width)) / Double(min(height, width))
        if ratio > 200 { throw ImagePrepError.aspect(ratio) }
        let h = Double(height), w = Double(width), f = Double(factor)
        var hb = pyRound(h / f) * factor, wb = pyRound(w / f) * factor
        if hb * wb > maxPixels {
            let beta = ((h * w) / Double(maxPixels)).squareRoot()
            hb = max(factor, Int((h / beta / f).rounded(.down)) * factor)
            wb = max(factor, Int((w / beta / f).rounded(.down)) * factor)
        } else if hb * wb < minPixels {
            let beta = (Double(minPixels) / (h * w)).squareRoot()
            hb = Int((h * beta / f).rounded(.up)) * factor
            wb = Int((w * beta / f).rounded(.up)) * factor
        }
        return (hb, wb)
    }

    // MARK: PIL's bicubic resample (libImaging/Resample.c, 8 bits per channel)

    static let precisionBits = 32 - 8 - 2

    static func bicubic(_ x: Double) -> Double {
        let a = -0.5, x = abs(x)
        if x < 1 { return ((a + 2) * x - (a + 3)) * x * x + 1 }
        if x < 2 { return (((x - 5) * x + 8) * x - 4) * a }
        return 0
    }

    /// (bounds [xmin, count] per output, ksize, int coefficients [out, ksize]) as precompute_coeffs +
    /// normalize_coeffs_8bpc.
    static func coeffs(inSize: Int, outSize: Int) -> (bounds: [(Int, Int)], ksize: Int, k: [Int32]) {
        let support0 = 2.0
        let scale = Double(inSize) / Double(outSize)
        let filterscale = max(scale, 1.0)
        let support = support0 * filterscale
        let ksize = Int(support.rounded(.up)) * 2 + 1
        var bounds = [(Int, Int)](repeating: (0, 0), count: outSize)
        var k = [Int32](repeating: 0, count: outSize * ksize)
        var kk = [Double](repeating: 0, count: ksize)
        let ss = 1.0 / filterscale
        for xx in 0..<outSize {
            let center = (Double(xx) + 0.5) * scale
            var ww = 0.0
            var xmin = Int(center - support + 0.5)  // C cast: truncation toward zero
            if xmin < 0 { xmin = 0 }
            var xmax = Int(center + support + 0.5)
            if xmax > inSize { xmax = inSize }
            xmax -= xmin
            for x in 0..<ksize { kk[x] = 0 }
            for x in 0..<xmax {
                let w = bicubic((Double(x + xmin) - center + 0.5) * ss)
                kk[x] = w
                ww += w
            }
            for x in 0..<xmax where ww != 0 { kk[x] /= ww }
            bounds[xx] = (xmin, xmax)
            for x in 0..<ksize {
                let v = kk[x] * Double(1 << precisionBits)
                k[xx * ksize + x] = Int32(v < 0 ? (-0.5 + v).rounded(.towardZero) : (0.5 + v).rounded(.towardZero))
            }
        }
        return (bounds, ksize, k)
    }

    @inline(__always) static func clip8(_ v: Int32) -> UInt8 {
        let s = v >> Int32(precisionBits)
        return s < 0 ? 0 : s > 255 ? 255 : UInt8(s)
    }

    /// `Image.resize((w, h), BICUBIC)` of an RGB image.
    public static func resizeBicubic(_ im: RGBImage, width W: Int, height H: Int) -> RGBImage {
        if W == im.width && H == im.height { return im }
        // ImagingResampleInner (Pillow 13): the horizontal pass first, unless the height shrinks by more than twice
        // what the width does; the passes round to uint8 in between, so the order changes bytes. (The horizontal pass
        // only goes over the rows the vertical one reads; computing all of them gives the same bytes.)
        let dh = im.height - H, dw = im.width - W
        if dh > 0 && dh > 2 * dw {
            return horizontalPass(verticalPass(im, height: H), width: W)
        }
        return verticalPass(horizontalPass(im, width: W), height: H)
    }

    static func horizontalPass(_ im: RGBImage, width W: Int) -> RGBImage {
        if W == im.width { return im }
        let half = Int32(1) << Int32(precisionBits - 1)
        let (b, ks, k) = coeffs(inSize: im.width, outSize: W)
        var out = [UInt8](repeating: 0, count: W * im.height * 3)
        im.pixels.withUnsafeBufferPointer { src in
            for y in 0..<im.height {
                let row = y * im.width * 3
                for xx in 0..<W {
                    let (xmin, xn) = b[xx]
                    var s0 = half, s1 = half, s2 = half
                    for x in 0..<xn {
                        let c = k[xx * ks + x], p = row + (xmin + x) * 3
                        s0 &+= Int32(src[p]) &* c; s1 &+= Int32(src[p + 1]) &* c; s2 &+= Int32(src[p + 2]) &* c
                    }
                    let o = (y * W + xx) * 3
                    out[o] = clip8(s0); out[o + 1] = clip8(s1); out[o + 2] = clip8(s2)
                }
            }
        }
        return RGBImage(width: W, height: im.height, pixels: out)
    }

    static func verticalPass(_ im: RGBImage, height H: Int) -> RGBImage {
        if H == im.height { return im }
        let half = Int32(1) << Int32(precisionBits - 1)
        let W = im.width
        let (b, ks, k) = coeffs(inSize: im.height, outSize: H)
        var out = [UInt8](repeating: 0, count: W * H * 3)
        im.pixels.withUnsafeBufferPointer { src in
            for yy in 0..<H {
                let (ymin, yn) = b[yy]
                for x in 0..<(W * 3) {
                    var s = half
                    for y in 0..<yn { s &+= Int32(src[(ymin + y) * W * 3 + x]) &* k[yy * ks + y] }
                    out[yy * W * 3 + x] = clip8(s)
                }
            }
        }
        return RGBImage(width: W, height: H, pixels: out)
    }

    // MARK: patches

    /// The tower's input of one image: resized, normalized, doubled along T, in merge-block order.
    public static func prepare(_ im: RGBImage, _ cfg: VisionPrepConfig) throws -> PreparedImage {
        let (h, w) = try smartResize(
            height: im.height, width: im.width, factor: cfg.factor, minPixels: cfg.minPixels,
            maxPixels: cfg.maxPixels)
        let r = resizeBicubic(im, width: w, height: h)
        return patches(
            frames: [RGBImage](repeating: r, count: cfg.temporalPatch), cfg,
            original: (im.width, im.height))
    }

    /// The tower input of `temporalPatch` frames of one size (an image: its frame repeated; a video: one temporal
    /// group), grid (1, h/ps, w/ps).
    public static func patches(frames: [RGBImage], _ cfg: VisionPrepConfig, original: (width: Int, height: Int))
        -> PreparedImage
    {
        let r = frames[0], h = r.height, w = r.width
        let ps = cfg.patch, tps = cfg.temporalPatch, ms = cfg.merge
        precondition(frames.count == tps && frames.allSatisfy { $0.width == w && $0.height == h })
        let gh = h / ps, gw = w / ps
        let row = 3 * tps * ps * ps
        var out = [Float](repeating: 0, count: gh * gw * row)
        // Normalization exactly as numpy: (x · (1/255) − mean) / std in fp32.
        let rescale = Float(1.0 / 255.0)
        var lut = [[Float]](repeating: [Float](repeating: 0, count: 256), count: 3)
        for c in 0..<3 {
            for v in 0..<256 { lut[c][v] = (Float(v) * rescale - cfg.mean[c]) / cfg.std[c] }
        }
        // Patch order (grid_t, h/ms, w/ms, ms, ms) and, inside, (C, T, ps, ps).
        var i = 0
        for bh in 0..<(gh / ms) {
            for bw in 0..<(gw / ms) {
                for mh in 0..<ms {
                    for mw in 0..<ms {
                        let py = (bh * ms + mh) * ps, px = (bw * ms + mw) * ps
                        let base = i * row
                        for c in 0..<3 {
                            for t in 0..<tps {
                                let f = frames[t].pixels
                                for y in 0..<ps {
                                    for x in 0..<ps {
                                        let v = f[((py + y) * w + px + x) * 3 + c]
                                        out[base + ((c * tps + t) * ps + y) * ps + x] = lut[c][Int(v)]
                                    }
                                }
                            }
                        }
                        i += 1
                    }
                }
            }
        }
        return PreparedImage(grid: (1, gh, gw), patches: out, resized: r, original: original)
    }
}
