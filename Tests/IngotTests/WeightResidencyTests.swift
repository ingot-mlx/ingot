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
        #expect(r.use() != nil)  // first use: requested now
        #expect(r.isHeld)
        #expect(await eventually { r.beats >= 2 })  // the heartbeat requests it again
        clock.advance(1.4)  // under idleRelease: it keeps beating
        let b = r.beats
        #expect(await eventually { r.beats >= b + 2 })
        #expect(r.use() == nil)  // still held (and the idle span starts again)
        clock.advance(1.6)  // past idleRelease since that use
        #expect(await eventually { !r.isHeld })
        let beats = r.beats
        try await Task.sleep(nanoseconds: 100_000_000)
        #expect(r.beats == beats)  // stopped
        #expect(r.use() != nil)  // requested again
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
