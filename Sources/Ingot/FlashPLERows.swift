import Foundation
import Metal

/// Cache of Flash-Next PLE table rows (ple.bin, 320 M rows of 100 B, 163 per 16 KiB page) in CPU memory:
/// set-associative (16 ways, the least recently used in the set is evicted), and misses are read from the SSD
/// with F_NOCACHE in 4 KiB-aligned blocks (a row never crosses a 16 KiB page; if it crosses a 4 KiB block, 8 KiB are
/// read). Splash 1.4.0 does the same with 511 MiB (`SparseRowStore`); it touched ~47 rows per round.
///
/// `fetch` copies the requested rows, in order, into a staging buffer read by `fn_ple_gather`; the GPU never reads the
/// cache, so evicting a row has no races with the GPU. It is called from a single thread (ExpertStream's: its jobs
/// from `FlashParts.fetchRows` and the drafter rounds'); only the reads run in parallel.
/// In Qwen4 MoE's MLX form (`FlashNextFormat.Kind.mlx`) the rows come from the 16 tables of the safetensors: each row
/// is three reads (codes, scales and biases of its head's table) put together in the same row layout (codes | scales |
/// biases), so the cache and `fn_ple_gather` do not change.
public final class FlashPLERows: @unchecked Sendable {
    public let fmt: FlashNextFormat
    let fd: Int32
    /// `mlx`: per head, (descriptor, file offset) of its weight, scales and biases tensors; the shard descriptors.
    let tables: [[(fd: Int32, off: Int)]]
    let tableFds: [Int32]
    static let ways = 16
    let sets: Int
    let setMask: Int
    var tags: [UInt32]
    var stamps: [UInt32]
    let data: UnsafeMutableRawPointer
    var clock: UInt32 = 0
    public let bytes: Int

    public struct Stats: Sendable {
        public var calls = 0, lookups = 0, hits = 0, reads = 0, readNs: UInt64 = 0, totalNs: UInt64 = 0
        public var hitRate: Double { lookups > 0 ? Double(hits) / Double(lookups) : 0 }
        public init() {}
    }
    public var stats = Stats()

    /// `bytes`: cache size (rounded to a power-of-two number of sets; 0 = no cache, everything from the SSD).
    public convenience init(directory: URL, fmt: FlashNextFormat, bytes: Int) throws {
        let fd = open(directory.appendingPathComponent("ple.bin").path, O_RDONLY)
        guard fd >= 0 else { throw SafetensorsError.io("cannot open ple.bin") }
        _ = fcntl(fd, F_NOCACHE, 1)
        self.init(fmt: fmt, fd: fd, tables: [], tableFds: [], bytes: bytes)
    }

    /// Qwen4 MoE's MLX form: the n-gram tables `ple.ple_embedding.ngram_embedding.{h}` of layer `fmt.pleLayer`.
    public convenience init(store: SafetensorsStore, fmt: FlashNextFormat, bytes: Int) throws {
        var fds: [Int32] = []
        for f in store.files {
            let d = open(f.path, O_RDONLY)
            guard d >= 0 else { throw SafetensorsError.io("cannot open \(f.path)") }
            _ = fcntl(d, F_NOCACHE, 1)
            fds.append(d)
        }
        let p = try store.layerPrefix(fmt.pleLayer) + "ple.ple_embedding.ngram_embedding."
        let tables = try (0..<fmt.pleHeads).map { h in
            try ["weight", "scales", "biases"].map { part -> (fd: Int32, off: Int) in
                let t = try store.info(p + "\(h).\(part)")
                return (fds[t.shard], t.fileOffset)
            }
        }
        self.init(fmt: fmt, fd: -1, tables: tables, tableFds: fds, bytes: bytes)
    }

    init(fmt: FlashNextFormat, fd: Int32, tables: [[(fd: Int32, off: Int)]], tableFds: [Int32], bytes: Int) {
        self.fmt = fmt
        self.fd = fd
        self.tables = tables
        self.tableFds = tableFds
        var s = 1
        while s * 2 * Self.ways * fmt.pleRowBytes <= bytes { s *= 2 }
        sets = bytes > 0 ? s : 0
        setMask = max(s - 1, 0)
        tags = [UInt32](repeating: .max, count: max(sets, 1) * Self.ways)
        stamps = [UInt32](repeating: 0, count: max(sets, 1) * Self.ways)
        self.bytes = sets * Self.ways * fmt.pleRowBytes
        data = UnsafeMutableRawPointer.allocate(byteCount: max(self.bytes, 16), alignment: 16384)
    }
    deinit {
        if fd >= 0 { close(fd) }
        for d in tableFds { close(d) }
        data.deallocate()
    }

    /// The reads of row r: (descriptor, file offset, bytes, offset in the row). One in ple.bin; three in the MLX
    /// tables (codes, scales and biases of its head).
    func reads(_ r: UInt32) -> [(fd: Int32, off: Int, len: Int, at: Int)] {
        if tables.isEmpty { return [(fd, offset(r), fmt.pleRowBytes, 0)] }
        var h = fmt.pleHeads - 1
        while UInt64(r) < fmt.pleOff[h] { h -= 1 }
        let row = Int(UInt64(r) - fmt.pleOff[h])
        let codes = fmt.pleHeadDim / 2, sc = fmt.pleHeadDim / fmt.pleGroup * 2
        let t = tables[h]
        return [
            (t[0].fd, t[0].off + row * codes, codes, 0), (t[1].fd, t[1].off + row * sc, sc, codes),
            (t[2].fd, t[2].off + row * sc, sc, codes + sc),
        ]
    }

    @inline(__always) func setOf(_ r: UInt32) -> Int { Int((UInt64(r) &* 0x9E37_79B9_7F4A_7C15) >> 32) & setMask }

    /// Offset of row r in ple.bin.
    @inline(__always) func offset(_ r: UInt32) -> Int {
        (Int(r) / fmt.pleRowsPerPage) * fmt.plePage + (Int(r) % fmt.pleRowsPerPage) * fmt.pleRowBytes
    }

    /// Copies rows `idx[0..<n]` to `dst` (100 B each, in order), from the cache or the SSD.
    public func fetch(_ idx: UnsafePointer<UInt32>, count n: Int, into dst: UnsafeMutableRawPointer) throws {
        let t0 = DispatchTime.now().uptimeNanoseconds
        clock &+= 1
        let RB = fmt.pleRowBytes, W = Self.ways
        var missRows: [UInt32: Int] = [:]  // row → index in `miss`
        var miss: [(row: UInt32, slot: Int, dsts: [Int])] = []
        for j in 0..<n {
            let r = idx[j]
            // First those already missing in this call (their slot has the tag, but the data is not there yet).
            if let m = missRows[r] {
                miss[m].dsts.append(j)
                continue
            }
            if sets > 0 {
                let b = setOf(r) * W
                var hit = -1
                for w in 0..<W where tags[b + w] == r {
                    hit = b + w
                    break
                }
                if hit >= 0 {
                    stamps[hit] = clock
                    (dst + j * RB).copyMemory(from: data + hit * RB, byteCount: RB)
                    stats.hits += 1
                    continue
                }
            }
            // Slot: the least recently used way in the set not assigned in this call (if all are, the
            // row does not enter the cache).
            var slot = -1
            if sets > 0 {
                let b = setOf(r) * W
                var best = UInt32.max
                for w in 0..<W where stamps[b + w] != clock && (tags[b + w] == .max ? 0 : stamps[b + w] &+ 1) < best {
                    best = tags[b + w] == .max ? 0 : stamps[b + w] &+ 1
                    slot = b + w
                }
                if slot >= 0 {
                    tags[slot] = r
                    stamps[slot] = clock
                }
            }
            missRows[r] = miss.count
            miss.append((r, slot, [j]))
        }
        stats.calls += 1
        stats.lookups += n
        if !miss.isEmpty {
            let tr = DispatchTime.now().uptimeNanoseconds
            let list = miss
            let dataAddr = UInt(bitPattern: data), dstAddr = UInt(bitPattern: dst)
            let rd = list.map { reads($0.row) }
            let bad = UnsafeMutablePointer<Int32>.allocate(capacity: list.count)
            defer { bad.deallocate() }
            let badAddr = UInt(bitPattern: bad)
            DispatchQueue.concurrentPerform(iterations: list.count) { i in
                let buf = UnsafeMutableRawPointer.allocate(byteCount: 8192, alignment: 16384)
                let row = UnsafeMutableRawPointer.allocate(byteCount: RB, alignment: 16)
                defer {
                    buf.deallocate()
                    row.deallocate()
                }
                var ok: Int32 = 0
                for p in rd[i] {
                    let a0 = p.off & ~4095, a1 = (p.off + p.len + 4095) & ~4095
                    let got = pread(p.fd, buf, a1 - a0, off_t(a0))
                    if got < p.off + p.len - a0 { ok = 1 }
                    (row + p.at).copyMemory(from: buf + (p.off - a0), byteCount: p.len)
                }
                UnsafeMutablePointer<Int32>(bitPattern: badAddr)![i] = ok
                let src = UnsafeRawPointer(row)
                if list[i].slot >= 0 {
                    UnsafeMutableRawPointer(bitPattern: dataAddr)!.advanced(by: list[i].slot * RB)
                        .copyMemory(from: src, byteCount: RB)
                }
                for j in list[i].dsts {
                    UnsafeMutableRawPointer(bitPattern: dstAddr)!.advanced(by: j * RB).copyMemory(
                        from: src, byteCount: RB)
                }
            }
            let failed = (0..<list.count).reduce(0) { $0 + Int(bad[$1]) }
            if failed > 0 {
                for m in list where m.slot >= 0 { tags[m.slot] = .max }
                throw SafetensorsError.io("pread of the PLE table failed (\(failed) rows)")
            }
            stats.reads += list.count
            stats.readNs += DispatchTime.now().uptimeNanoseconds - tr
        }
        stats.totalNs += DispatchTime.now().uptimeNanoseconds - t0
    }

    /// Diagnostic (reads that bypass the page cache): of the 16 KiB pages of these rows, how many
    /// are in the macOS file cache according to `mincore` (with F_NOCACHE and aligned reads they should be 0).
    public func residentPages(rows: [UInt32]) -> (resident: Int, checked: Int) {
        guard fd >= 0 else { return (0, 0) }
        var st = stat()
        guard fstat(fd, &st) == 0 else { return (0, 0) }
        let size = Int(st.st_size)
        guard let base = mmap(nil, size, PROT_READ, MAP_SHARED, fd, 0), base != MAP_FAILED else { return (0, 0) }
        defer { munmap(base, size) }
        let pg = Int(getpagesize())
        var resident = 0
        var vec = [CChar](repeating: 0, count: 1)
        for r in rows {
            let o = offset(r) & ~(pg - 1)
            if mincore(base + o, pg, &vec) == 0, vec[0] & 1 != 0 { resident += 1 }
        }
        return (resident, rows.count)
    }
}

/// The fetch of PLE rows on the expert thread (`FlashParts.fetchRows`), running while the caller encodes.
final class PLEFetch: @unchecked Sendable {
    let done = DispatchGroup()
    var error: Error?
    /// Waits for the rows (before the commit).
    func finish() throws {
        done.wait()
        if let error { throw error }
    }
}

extension FlashParts {
    /// The PLE rows of `lists` (`pleH` table indices per row) into `prows` (one buffer per list), for a prefill group or
    /// a round whose tokens the CPU knows. Read on the expert thread ahead of the jobs queued after it (the SSD serves
    /// them before the experts), while the caller encodes; the caller calls `finish` before committing its command
    /// buffer, so the GPU never waits for them. Their reads grow with the rows and the SSD's latency (48 random 4 KiB
    /// reads per token in Qwen4's MLX form): a GPU wait for them, or for the experts queued behind them, passed macOS's
    /// ~5 s limit for a wait for the CPU under SSD load. The rows go into buffers that the previous prefill group's
    /// chunks read at the PLE layer: first wait until the GPU is past it (`plePfDone`). Without it, when no expert
    /// has to be read from the SSD (all of them cached, e.g. after `ingot serve`'s preload) the CPU gets ahead of the
    /// GPU and rewrites rows the previous group has not used yet: a wrong prefill from the third group on (32K
    /// prompts).
    func fetchRows(_ es: ExpertStream, _ lists: [[UInt32]], into prows: [MTLBuffer]) -> PLEFetch {
        precondition(lists.count <= prows.count)
        let rowsCache = pleRows, after = plePfDone, fetch = PLEFetch()
        fetch.done.enter()
        es.enqueue(
            ExpertStream.Job(
                value: 0, layer: 0,
                kind: .sync(work: {
                    es.waitDone(after)
                    do {
                        for (c, l) in lists.enumerated() {
                            try l.withUnsafeBufferPointer {
                                try rowsCache.fetch($0.baseAddress!, count: l.count, into: prows[c].contents())
                            }
                        }
                    } catch { fetch.error = error }
                    fetch.done.leave()
                })))
        return fetch
    }
}
