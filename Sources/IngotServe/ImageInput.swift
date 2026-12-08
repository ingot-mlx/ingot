import Foundation
import Ingot

/// Images in chat requests (models with a vision tower: Qwen3.5/3.6/4 with `vision_config` and its weights).
/// Content parts `{"type": "image_url", "image_url": {"url": URL, "detail": D}}` (also `"image_url": URL` and
/// `{"type": "input_image", "image_url": URL}`) in user and tool messages. URL: `data:image/…;base64,…` always;
/// `http(s)://…`, `file://…` or an absolute path only when the server allows them (`allowURLs`: on when it listens on
/// loopback, `--allow-image-urls` otherwise). `detail`: `auto` and `high` use the server's pixel cap, `low` 512 × 512.
public struct VisionServeOptions: Sendable {
    /// Preprocessing with the server's cap (`--image-max-pixels`, default 4 MP: below the 16.7 MP of the model's
    /// preprocessor_config.json, which costs ~1 GB of tower scratch and ~16K tokens per image).
    public var prep = VisionPrepConfig()
    /// The model's own maximum (preprocessor_config.json): an image the server's cap reduces further is logged.
    public var modelMaxPixels = 16_777_216
    public var allowURLs = true
    public var imageToken: UInt32 = 248_056
    public var merge = 2
    public static let defaultMaxPixels = 4_194_304, lowDetailMaxPixels = 262_144
    public static let maxDownloadBytes = 20 << 20
    public init() {}

    /// From the model folder: tokens and merge from config.json, the model's min/max pixels from
    /// preprocessor_config.json, the server's cap from `maxPixels` (nil: 4 MP).
    public init(directory: URL, config: VisionConfig, maxPixels: Int?) {
        self.init()
        imageToken = UInt32(config.imageToken)
        merge = config.merge
        prep.patch = config.patch; prep.temporalPatch = config.temporalPatch; prep.merge = config.merge
        if let o =
            (try? JSONSerialization.jsonObject(
                with: Data(contentsOf: directory.appendingPathComponent("preprocessor_config.json")))) as? [String: Any]
        {
            let size = o["size"] as? [String: Any]
            if let v = (size?["shortest_edge"] ?? o["min_pixels"]) as? Int { prep.minPixels = v }
            if let v = (size?["longest_edge"] ?? o["max_pixels"]) as? Int { modelMaxPixels = v }
            if let m = o["image_mean"] as? [Double], m.count == 3 { prep.mean = m.map(Float.init) }
            if let s = o["image_std"] as? [Double], s.count == 3 { prep.std = s.map(Float.init) }
        }
        prep.maxPixels = min(maxPixels ?? Self.defaultMaxPixels, modelMaxPixels)
    }
}

/// An image part of a request, in prompt order.
struct ImagePart {
    var url: String
    var detail: String?
    /// A video part instead (VideoInput.swift): the media of a request keep their order in one list.
    var video: VideoPart?
}

extension ChatServer {
    /// Loads and preprocesses the images of a request. `note` receives a line for each image the server's cap
    /// reduced below what the model's own maximum would give.
    static func loadImages(_ parts: [ImagePart], _ v: VisionServeOptions, note: (String) -> Void) throws
        -> [PreparedImage]
    {
        try parts.enumerated().map { i, part in
            var cfg = v.prep
            switch part.detail ?? "auto" {
            case "auto", "high": break
            case "low": cfg.maxPixels = min(cfg.maxPixels, VisionServeOptions.lowDetailMaxPixels)
            case let d: throw APIError(400, "image \(i + 1): detail must be auto, high or low (not \(d))")
            }
            let data = try fetch(part.url, allowURLs: v.allowURLs, index: i)
            let rgb: RGBImage
            do { rgb = try ImagePrep.decode(data) } catch { throw APIError(400, "image \(i + 1): \(error)") }
            let p: PreparedImage
            do { p = try ImagePrep.prepare(rgb, cfg) } catch { throw APIError(400, "image \(i + 1): \(error)") }
            var full = cfg
            full.maxPixels = v.modelMaxPixels
            if let (h, w) = try? ImagePrep.smartResize(
                height: rgb.height, width: rgb.width, factor: full.factor, minPixels: full.minPixels,
                maxPixels: full.maxPixels), h * w > p.grid.h * p.grid.w * cfg.patch * cfg.patch
            {
                note(
                    "image \(i + 1): \(rgb.width)x\(rgb.height) reduced to \(p.grid.w * cfg.patch)x"
                        + "\(p.grid.h * cfg.patch) by the pixel cap (\(cfg.maxPixels)); the model's maximum would give "
                        + "\(w)x\(h)")
            }
            return p
        }
    }

    /// The bytes of an image URL.
    static func fetch(
        _ url: String, allowURLs: Bool, index i: Int, kind: String? = nil,
        limit: Int = VisionServeOptions.maxDownloadBytes
    ) throws -> Data {
        let tag = kind ?? "image \(i + 1)"
        if url.hasPrefix("data:") {
            guard let comma = url.firstIndex(of: ","), url[..<comma].hasSuffix(";base64") else {
                throw APIError(400, "\(tag): data URLs must be base64 (data:image/png;base64,…)")
            }
            guard
                let d = Data(base64Encoded: String(url[url.index(after: comma)...]), options: .ignoreUnknownCharacters)
            else { throw APIError(400, "\(tag): invalid base64") }
            return d
        }
        guard allowURLs else {
            throw APIError(400, "\(tag): only data: URLs are accepted (start ingot serve with --allow-image-urls)")
        }
        if url.hasPrefix("http://") || url.hasPrefix("https://") {
            guard let u = URL(string: url) else { throw APIError(400, "\(tag): invalid URL") }
            var req = URLRequest(url: u, timeoutInterval: 30)
            req.setValue("ingot", forHTTPHeaderField: "User-Agent")
            let sem = DispatchSemaphore(value: 0)
            nonisolated(unsafe) var out: Result<Data, Error> = .failure(APIError(400, "\(tag): no answer"))
            URLSession.shared.dataTask(with: req) { d, r, e in
                if let e {
                    out = .failure(APIError(400, "\(tag): \(e.localizedDescription)"))
                } else if let h = r as? HTTPURLResponse, !(200..<300).contains(h.statusCode) {
                    out = .failure(APIError(400, "\(tag): HTTP \(h.statusCode) from \(u.host ?? "")"))
                } else if let d, d.count <= limit {
                    out = .success(d)
                } else {
                    out = .failure(APIError(400, "\(tag): larger than \(limit >> 20) MB"))
                }
                sem.signal()
            }.resume()
            sem.wait()
            return try out.get()
        }
        let path = url.hasPrefix("file://") ? (URL(string: url)?.path ?? "") : url
        guard path.hasPrefix("/") else {
            throw APIError(400, "\(tag): URL must be data:, http(s)://, file:// or a path")
        }
        guard let d = FileManager.default.contents(atPath: path) else {
            throw APIError(400, "\(tag): cannot read \(path)")
        }
        return d
    }
}
