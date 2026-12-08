import Foundation
import Metal

// Helper piece of ExpertStream (SSD expert streaming): tracking of prefill jobs ahead of the GPU.

/// In-flight prefill jobs ahead of the GPU, in value order. Signals `ready` with the value of the last
/// finished job that has no earlier job pending (the GPU waits on each layer by its value).
final class PfTracker: @unchecked Sendable {
    private let cond = NSCondition()
    private var pending: [(v: UInt64, done: Bool)] = []
    private let event: MTLSharedEvent
    /// When the GPU reached its wait for each value not yet signaled (`arrived`), and the longest of those waits since
    /// `takeLongestWaitNs`: from that arrival to `complete` signaling the value.
    private var arrivedAt: [UInt64: UInt64] = [:]
    private var longestWaitNs: UInt64 = 0
    init(event: MTLSharedEvent) { self.event = event }

    func register(_ v: UInt64) {
        cond.lock()
        precondition(pending.last.map { $0.v < v } ?? true)
        pending.append((v, false))
        cond.unlock()
    }

    func complete(_ v: UInt64) {
        cond.lock()
        if let i = pending.firstIndex(where: { $0.v == v }) { pending[i].done = true }
        var top: UInt64?
        while let f = pending.first, f.done {
            top = f.v
            pending.removeFirst()
        }
        if let top {
            event.signaledValue = top
            let now = DispatchTime.now().uptimeNanoseconds
            for (w, t) in arrivedAt where w <= top {
                longestWaitNs = max(longestWaitNs, now - t)
                arrivedAt[w] = nil
            }
        }
        cond.broadcast()
        cond.unlock()
    }

    /// The GPU is at its wait for `v` (the `arrive` signal before it, ExpertStream.encodeReadyWait).
    func arrived(_ v: UInt64) {
        cond.lock()
        if event.signaledValue < v { arrivedAt[v] = DispatchTime.now().uptimeNanoseconds }
        cond.unlock()
    }

    func takeLongestWaitNs() -> UInt64 {
        cond.lock()
        defer {
            longestWaitNs = 0
            cond.unlock()
        }
        return longestWaitNs
    }

    /// No jobs in flight.
    var idle: Bool {
        cond.lock()
        defer { cond.unlock() }
        return pending.isEmpty
    }

    /// Waits until at most `n` jobs remain in flight.
    func waitPending(atMost n: Int) {
        cond.lock()
        while pending.count > n { cond.wait() }
        cond.unlock()
    }
}
