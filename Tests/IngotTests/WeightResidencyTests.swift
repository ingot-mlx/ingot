import Foundation
import Metal
import Testing

@testable import Ingot

/// The buffers `deviceTensor` writes while a residency set is attached to the store end up in that set; attaching
/// to and detaching from a command queue works. Needs a Metal device (no kernels).
struct WeightResidencyTests {
    @Test func deviceTensorBuffersJoinTheSet() throws {
        let fmt = FormatTests()
        let dir = try fmt.tmpDir()
        defer { try? FileManager.default.removeItem(at: dir) }
        try fmt.writeSafetensors(
            dir,
            tensors: [
                ("a", "U8", [5], Data([1, 2, 3, 4, 5])),
                ("b", "BF16", [3], Data(count: 6)),
                ("c", "F32", [7], Data(count: 28)),
            ])
        let dev = try #require(MTLCreateSystemDefaultDevice())
        let queue = try #require(dev.makeCommandQueue())
        let store = try SafetensorsStore(directory: dir)
        let residency = try WeightResidency(device: dev, loading: store)
        for name in ["a", "b", "c"] { _ = try store.deviceTensor(name, device: dev) }
        store.residency = nil
        _ = try store.deviceTensor("a", device: dev)  // after the load: not added
        residency.finishLoad(queue: queue)
        #expect(residency.set.allocationCount == 3)
        residency.attach(to: queue)  // idempotent
        residency.detach()
        residency.detach()  // idempotent
    }

    /// The heartbeat runs while used, ends the residency after `idleRelease` without use, and the next use requests
    /// it again (and says how long that took). The idle span is timed with a clock the test moves by hand, so a loaded
    /// machine (slow sleeps, as when this ran beside the toy lanes) cannot release the residency early; real time is only
    /// waited for the heartbeat to run, until a condition holds.
    @Test func heartbeatHoldsThenReleases() async throws {
        let dev = try #require(MTLCreateSystemDefaultDevice())
        let clock = ManualClock()
        let r = try WeightResidency(device: dev, heartbeat: 0.02, idleRelease: 1.5, clock: { clock.read() })
        #expect(!r.isHeld)
        #expect(try r.use() != nil)  // first use: requested now
        #expect(r.isHeld)
        #expect(await eventually { r.beats >= 2 })  // the heartbeat requests it again
        clock.advance(1.4)  // under idleRelease: it keeps beating
        let b = r.beats
        #expect(await eventually { r.beats >= b + 2 })
        #expect(try r.use() == nil)  // still held (and the idle span starts again)
        clock.advance(1.6)  // past idleRelease since that use
        #expect(await eventually { !r.isHeld })
        let beats = r.beats
        try await Task.sleep(nanoseconds: 100_000_000)
        #expect(r.beats == beats)  // stopped
        #expect(try r.use() != nil)  // requested again
        #expect(r.isHeld)
        r.detach()
        #expect(!r.isHeld)
    }

    /// The state set follows the buffers it is given, and a buffer that leaves it is freed.
    @Test func stateSetFollowsTheEngine() throws {
        let dev = try #require(MTLCreateSystemDefaultDevice())
        let r = try WeightResidency(device: dev)
        let a = try #require(dev.makeBuffer(length: 1024, options: .storageModeShared))
        weak var gone: MTLBuffer?
        do {
            let b = try #require(dev.makeBuffer(length: 1024, options: .storageModeShared))
            gone = b
            r.setStateBuffers([a, b, a])
            #expect(r.stateSet.allocationCount == 2)
        }
        #expect(gone != nil)  // the set holds it
        r.setStateBuffers([a])
        #expect(r.stateSet.allocationCount == 1)
        #expect(gone == nil)
        r.detach()
    }

    /// Buffers made while loading stay in the state set, except those the engine passes the first time (the KV),
    /// which then follow the engine.
    @Test func loadBuffersStay() throws {
        let dev = try #require(MTLCreateSystemDefaultDevice())
        let r = try WeightResidency(device: dev)
        func buf() throws -> MTLBuffer { try #require(dev.makeBuffer(length: 1024, options: .storageModeShared)) }
        let work = try buf(), kv = try buf(), kv2 = try buf()
        r.keep(work)
        r.keep(kv)
        r.setStateBuffers([kv])
        #expect(r.stateSet.allocationCount == 2)
        r.setStateBuffers([kv2])  // the KV reallocated
        #expect(r.stateSet.allocationCount == 2)
        #expect(r.stateSet.containsAllocation(work) && r.stateSet.containsAllocation(kv2))
        #expect(!r.stateSet.containsAllocation(kv))
        r.detach()
    }

    /// While released, the weights `deviceTensor` read and the groups `addPurgeable` adds are volatile. At the next use
    /// they are non-volatile again, and what the system dropped (forced here with `.empty`) is restored: a weight read
    /// again from its checkpoint, a group's restore once for the group. What it kept is left as it was.
    @Test func droppedBuffersAreRestored() async throws {
        let fmt = FormatTests()
        let dir = try fmt.tmpDir()
        defer { try? FileManager.default.removeItem(at: dir) }
        let bytes = Data((0..<20_000).map { UInt8($0 % 251) })
        try fmt.writeSafetensors(dir, tensors: [("a", "U8", [bytes.count], bytes)])
        let dev = try #require(MTLCreateSystemDefaultDevice())
        let queue = try #require(dev.makeCommandQueue())
        let clock = ManualClock()
        let store = try SafetensorsStore(directory: dir)
        let r = try WeightResidency(
            device: dev, loading: store, heartbeat: 0.02, idleRelease: 1.5, clock: { clock.read() })
        let a = try store.deviceTensor("a", device: dev).buffer
        r.endLoad()
        func buf() throws -> MTLBuffer { try #require(dev.makeBuffer(length: 16384, options: .storageModeShared)) }
        let g1 = try buf(), g2 = try buf()
        let restores = Counter()
        r.addPurgeable([g1, g2]) { restores.add() }
        r.finishLoad(queue: queue)
        func release() async {
            clock.advance(1.6)
            #expect(await eventually { !r.isHeld })
        }
        // Volatile, or already dropped when the system is short of memory (beside the toy lanes of the CI).
        func released(_ b: MTLBuffer) -> Bool { [.volatile, .empty].contains(b.setPurgeableState(.keepCurrent)) }
        await release()
        for b in [a, g1, g2] { #expect(released(b)) }
        _ = a.setPurgeableState(.empty)
        _ = g2.setPurgeableState(.empty)
        #expect(try r.use() != nil)
        for b in [a, g1, g2] { #expect(b.setPurgeableState(.keepCurrent) == .nonVolatile) }
        #expect(Data(bytes: a.contents(), count: bytes.count) == bytes)
        #expect(restores.value == 1 && r.restores == 2)
        await release()  // what the system kept is not restored; only what it dropped on its own, if anything
        for b in [a, g1, g2] { #expect(released(b)) }
        let dropA = a.setPurgeableState(.keepCurrent) == .empty
        let dropG = [g1, g2].contains { $0.setPurgeableState(.keepCurrent) == .empty }
        #expect(try r.use() != nil)
        #expect(restores.value == 1 + (dropG ? 1 : 0) && r.restores == 2 + (dropA ? 1 : 0) + (dropG ? 1 : 0))
        r.detach()
    }
}

/// A thread-safe counter for restores.
private final class Counter: @unchecked Sendable {
    private let lock = NSLock()
    private var n = 0
    var value: Int { lock.withLock { n } }
    func add() { lock.withLock { n += 1 } }
}

/// A clock moved by hand (uptime nanoseconds) for WeightResidency's idle span.
private final class ManualClock: @unchecked Sendable {
    private let lock = NSLock()
    private var t: UInt64 = 1_000_000_000
    func read() -> UInt64 { lock.withLock { t } }
    func advance(_ seconds: Double) { lock.withLock { t += UInt64(seconds * 1e9) } }
}

/// Whether `condition` holds within `limit` seconds of real time (checked every 10 ms).
private func eventually(_ limit: Double = 30, _ condition: () -> Bool) async -> Bool {
    let end = Date().addingTimeInterval(limit)
    while !condition() {
        if Date() > end { return false }
        try? await Task.sleep(nanoseconds: 10_000_000)
    }
    return true
}
