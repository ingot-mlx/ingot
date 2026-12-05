import Foundation
import Metal

/// Residency of the weight buffers and of the conversation state, kept while the model is in use.
///
/// Weights: each buffer is added to one `MTLResidencySet` and its residency is requested as soon as it is written, on
/// a serial queue of its own so the loading thread does not wait. At the end of the load the set is attached to the
/// command queue, and detached when the model goes away. Without it the first command buffer waits for the system to
/// wire every weight buffer, which by then it has often compressed or swapped out (~13 s with the Qwen3.6 MoE).
///
/// State: everything else the model and its drafter use goes in a second set (`stateSet`), never attached to the queue:
/// its members change between requests (a commit on a set the queue holds would touch every command buffer after it),
/// and every command buffer already makes resident what it binds. It is there only so the heartbeat keeps it wired
/// while idle. Its members are the buffers made while the model and the drafter load (work buffers, the drafter's
/// weights; `keep`), and the attention KV, the recurrent state, the snapshots and the prefix cache entries, which
/// follow the engine (`setStateBuffers`).
///
/// Heartbeat: a standing request does not last. Once the GPU goes idle the system drops the residency within seconds
/// and, after minutes, compresses the weights: the first command buffer of the next request then waits for the whole
/// set to be wired again (TTFT of a 512-token turn on the Qwen3.6 MoE: 363 ms right after a request, 502 ms after 3 s,
/// 1.6 s after 5 min idle). So, while there was a request (or the load) in the last `idleRelease` seconds, both
/// sets' residency is requested again every `heartbeat` seconds; after that the residency is ended, which gives the
/// memory back to the system, and the next request requests it again before it starts (paying the rewiring once).
///
/// Purgeable while released: the tensors `deviceTensor` copies as the checkpoint stores them and the expert cache's
/// arenas (`addPurgeable`; 17 GB of Qwen4-35B-A3B's 23 GB on a 32 GB Mac) are also marked volatile when the residency
/// ends, so under memory pressure the system drops them instead of compressing or swapping them out; if nothing needed
/// the memory they come back as they were. The next request makes them non-volatile again before its first command
/// buffer, and only what the system did drop is restored: a tensor is read again from its checkpoint, the expert cache
/// starts over empty (the passes read what they route; `ExpertStream.dropCache` preloads the rest in the background).
/// Measured with that model (time to the first token after the release): with 12 GB that another process used while
/// the model was idle and gave back before the request, 1.4-1.6 s instead of 15.5-19 s; with nothing else running,
/// 0.27 s against 0.35 s.
package final class WeightResidency: @unchecked Sendable {
    let set: MTLResidencySet
    /// Conversation state (KV, recurrent state, snapshots, prefix cache entries); not attached to the queue.
    let stateSet: MTLResidencySet
    /// Seconds between residency requests while in use, and seconds without a request before the residency ends.
    let heartbeat: Double, idleRelease: Double
    /// The clock that times the idle span (uptime nanoseconds; a test passes its own so the release does not depend
    /// on how long the machine takes to run it).
    let now: @Sendable () -> UInt64
    /// Residency events (released, requested again); `InferenceEngine.log`.
    var log: (@Sendable (String) -> Void)? {
        get { lock.withLock { logSink } }
        set { lock.withLock { logSink = newValue } }
    }

    private let queue = DispatchQueue(label: "ingot.weight-residency")
    private var attached: MTLCommandQueue?
    /// Guards the heartbeat state below.
    private let lock = NSLock()
    private var timer: DispatchSourceTimer?
    private var lastUse: UInt64 = 0
    private var logSink: (@Sendable (String) -> Void)?
    private var beatCount = 0
    /// Guards `stateSet` (its members change on the engine's thread, the heartbeat requests it on `queue`).
    private let stateLock = NSLock()
    private var stateMembers: [ObjectIdentifier: MTLBuffer] = [:]
    /// Buffers made while loading (`keep`), less those the engine passes to `setStateBuffers` the first time (they
    /// follow the engine: the KV can be reallocated).
    private var loadMembers: [ObjectIdentifier: MTLBuffer] = [:]
    private var loadSettled = false
    private var loading: (store: SafetensorsStore?, context: MetalContext?) = (nil, nil)
    /// Buffers marked volatile while released, each with what restores it if the system dropped it (`lock`).
    private var purgeable: [(buffers: [MTLBuffer], restore: () throws -> Void)] = []
    /// Whether they are volatile now.
    private var purged = false
    /// Restores done by `use` so far (tests).
    private(set) var restores = 0

    /// `loading`: the store whose `deviceTensor` buffers join the set, and `context`: the context whose buffers join
    /// `stateSet` (`keep`), until `endLoad`.
    init(
        device: MTLDevice, loading store: SafetensorsStore? = nil, context: MetalContext? = nil,
        heartbeat: Double = 0.5, idleRelease: Double = 600,
        clock: @escaping @Sendable () -> UInt64 = { DispatchTime.now().uptimeNanoseconds }
    ) throws {
        set = try device.makeResidencySet(descriptor: MTLResidencySetDescriptor())
        stateSet = try device.makeResidencySet(descriptor: MTLResidencySetDescriptor())
        self.heartbeat = heartbeat
        self.idleRelease = idleRelease
        now = clock
        store?.residency = self
        context?.onBuffer = { [unowned self] in keep($0) }
        loading = (store, context)
    }

    /// The load ended (or failed): the store and the context stop handing their buffers over.
    func endLoad() {
        loading.store?.residency = nil
        loading.context?.onBuffer = nil
        loading = (nil, nil)
    }

    /// Whether the heartbeat is running (the residency is held).
    var isHeld: Bool { lock.withLock { timer != nil } }
    /// Heartbeats so far (tests).
    var beats: Int { lock.withLock { beatCount } }

    /// Adds a buffer that is already written and asks for its residency (asynchronous). With `restore`, it is also
    /// purgeable while released, and `restore` writes it again if the system dropped it.
    func add(_ buffer: MTLBuffer, restore: (() throws -> Void)? = nil) {
        if let restore { addPurgeable([buffer], restore: restore) }
        nonisolated(unsafe) let buffer = buffer
        queue.async { [self] in
            set.addAllocation(buffer)
            set.commit()
            set.requestResidency()
        }
    }

    /// Buffers that are volatile while the residency is released; `restore` (once) writes them again, or forgets
    /// what they held, when the system dropped any of them.
    package func addPurgeable(_ buffers: [MTLBuffer], restore: @escaping () throws -> Void) {
        lock.withLock { purgeable.append((buffers, restore)) }
    }

    /// Waits for every pending `add`.
    func drain() { queue.sync {} }

    /// End of the load: waits for the pending requests, attaches the set to the queue and starts the heartbeat (the
    /// load counts as a use: the first request usually follows).
    func finishLoad(queue commandQueue: MTLCommandQueue) {
        drain()
        attach(to: commandQueue)
        _ = try? use()  // nothing is purgeable yet: it cannot fail
    }

    /// Attaches the set to the command queue (once).
    func attach(to commandQueue: MTLCommandQueue) {
        guard attached == nil else { return }
        commandQueue.addResidencySet(set)
        attached = commandQueue
    }

    /// Detaches the set from the queue it was attached to, stops the heartbeat and ends the residency of both sets.
    func detach() {
        lock.withLock {
            timer?.cancel()
            timer = nil
        }
        drain()
        attached?.removeResidencySet(set)
        attached = nil
        set.endResidency()
        stateLock.withLock { stateSet.endResidency() }
    }

    /// Start of a request: keeps the heartbeat going for `idleRelease` seconds more. If the residency had been
    /// released, it is requested again here, before the request's first command buffer, and the milliseconds that
    /// took are returned (nil otherwise). Once per request: a lock and a clock read while held.
    func use() throws -> Double? {
        let wasHeld: Bool = lock.withLock {
            lastUse = now()
            if timer != nil { return true }
            let t = DispatchSource.makeTimerSource(queue: queue)
            let ns = Int(heartbeat * 1e9)
            t.schedule(deadline: .now() + .nanoseconds(ns), repeating: .nanoseconds(ns), leeway: .milliseconds(50))
            t.setEventHandler { [weak self] in self?.beat() }
            t.resume()
            timer = t
            return false
        }
        if wasHeld { return nil }
        let t0 = DispatchTime.now().uptimeNanoseconds
        try reclaim()
        requestBoth()
        return Double(DispatchTime.now().uptimeNanoseconds - t0) / 1e6
    }

    /// The purgeable buffers become non-volatile again; those the system dropped are restored.
    private func reclaim() throws {
        let list: [(buffers: [MTLBuffer], restore: () throws -> Void)] = lock.withLock {
            defer { purged = false }
            return purged ? purgeable : []
        }
        var dropped = 0, bytes = 0
        for p in list {
            // Every buffer of the group back to non-volatile (no short-circuit), then one restore if any was dropped.
            let states = p.buffers.map { $0.setPurgeableState(.nonVolatile) }
            guard states.contains(.empty) else { continue }
            try p.restore()
            dropped += 1
            bytes += p.buffers.reduce(0) { $0 + $1.length }
        }
        if dropped > 0 {
            lock.withLock { restores += dropped }
            log?(
                String(
                    format: "residency: %d groups of buffers (%.2f GB) were dropped while idle, restored", dropped,
                    Double(bytes) / 1e9))
        }
    }

    private func requestBoth() {
        set.requestResidency()
        stateLock.withLock { stateSet.requestResidency() }
    }

    /// One heartbeat (on `queue`): requests the residency again, or ends it after `idleRelease` seconds without use.
    private func beat() {
        let released: Bool = lock.withLock {
            guard timer != nil else { return false }
            let idle = Double(now() &- lastUse) / 1e9
            guard idle >= idleRelease else { return false }
            timer?.cancel()
            timer = nil
            // Inside the lock: a request arriving now waits, and requests the residency again after this.
            set.endResidency()
            stateLock.withLock { stateSet.endResidency() }
            for p in purgeable { for b in p.buffers { _ = b.setPurgeableState(.volatile) } }
            purged = true
            return true
        }
        if released {
            log?(String(format: "residency: released after %.0f s without requests", idleRelease))
            return
        }
        requestBoth()
        lock.withLock { beatCount += 1 }
    }

    /// A buffer made while loading: it joins `stateSet` at the next `setStateBuffers`, for the model's lifetime.
    func keep(_ buffer: MTLBuffer) {
        stateLock.withLock { loadMembers[ObjectIdentifier(buffer)] = buffer }
    }

    /// Runs `body` (a drafter loading) with the buffers `ctx` makes going to `keep`.
    package func capturing<T>(_ ctx: MetalContext, _ body: () throws -> T) rethrows -> T {
        ctx.onBuffer = { [self] in keep($0) }
        defer { ctx.onBuffer = nil }
        return try body()
    }

    /// Makes the buffers made while loading and `buffers` the members of `stateSet` (by identity; one commit, only when
    /// something changed). The set holds its members alive, so a buffer the engine dropped is freed once it leaves
    /// here: called on the engine's thread after the state changes (once or twice per request, never per token).
    func setStateBuffers(_ buffers: [MTLBuffer]) {
        var next: [ObjectIdentifier: MTLBuffer] = [:]
        next.reserveCapacity(buffers.count)
        for b in buffers { next[ObjectIdentifier(b)] = b }
        stateLock.withLock {
            if !loadSettled {
                for k in next.keys { loadMembers[k] = nil }
                loadSettled = true
            }
            next.merge(loadMembers) { a, _ in a }
            var changed = false
            for (k, b) in stateMembers where next[k] == nil {
                stateSet.removeAllocation(b)
                changed = true
            }
            for (k, b) in next where stateMembers[k] == nil {
                stateSet.addAllocation(b)
                changed = true
            }
            guard changed else { return }
            stateMembers = next
            stateSet.commit()
        }
    }
}

extension StateSnapshot {
    /// Every buffer of the snapshot.
    var buffers: [MTLBuffer] { gdn.flatMap { [$0.state, $0.hist] } + draft.flatMap { [$0.kc, $0.vt] } + conv }
}

extension HybridModel {
    /// End of the load: the expert cache becomes purgeable while the residency is released (if the system drops it,
    /// it starts over empty), and the residency set goes to the queue.
    static func finishResidency(_ r: WeightResidency, experts: ExpertStream?, queue: MTLCommandQueue) {
        if let es = experts { r.addPurgeable(es.arenas) { es.dropCache() } }
        r.finishLoad(queue: queue)
    }
}

extension InferenceEngine {
    /// Puts the live attention KV and recurrent state, the snapshots (also those of parked slots) and the prefix cache
    /// entries in the state residency set (`WeightResidency.stateSet`), and only them.
    func syncStateResidency() {
        var b: [MTLBuffer] = []
        for a in attnLayers { b += [a.kc, a.vt, a.ks, a.vs] }
        for l in model.layers {
            if case .gdn(let x) = l.mixer { b += x.state + x.hist }
        }
        for s in snaps + spare + parkedCache.flatMap(\.snaps) { b += s.buffers }
        for e in entries { b += e.snap.buffers + [e.kv] }
        for q in model.fn?.qsaList ?? [] { b.append(q.bk) }
        model.weightResidency.setStateBuffers(b)
    }
}
