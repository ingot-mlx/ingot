import Foundation
import Metal

// SSD expert streaming: encoding side of ExpertStream (ExpertStream.swift): encoder cuts at every MoE layer and
// jobs queued for the CPU thread.

extension ExpertStream {

    /// Prefill, before the MoE of layer `layer` in the first chunk of the group. With `bulk`, the CPU fetches now (ahead
    /// of the GPU) all the layer's experts that are not in the cache and the GPU only waits for it to finish; otherwise
    /// the GPU stops after the router (which must already be encoded in `e`) and the CPU fetches those `pmoe` asks for.
    public func prefillBegin(
        _ cb: MTLCommandBuffer, _ e: MTLComputeCommandEncoder, layer: Int, bulk: Bool, pmoe: PrefillMoE, rows: Int
    ) -> MTLComputeCommandEncoder {
        pfSeq += 1
        if !bulk {
            e.endEncoding()
            nextValue += 2
            let v = nextValue - 1
            cb.encodeSignalEvent(event, value: v)
            cb.encodeWaitForEvent(event, value: v + 1)
            enqueue(Job(value: v, layer: layer, kind: .prefill(pmoe: pmoe, rows: rows), pf: pfSeq))
            return cb.makeComputeCommandEncoder()!
        }
        e.endEncoding()
        enqueue(Job(value: pfSeq, layer: layer, kind: .bulk, pf: pfSeq))
        encodeReadyWait(cb, value: pfSeq)
        return cb.makeComputeCommandEncoder()!
    }

    /// Flash-Next: like `prefillBegin` with `bulk` (the CPU fetches ahead everything the layer is missing).
    public func prefillBeginBulk(_ cb: MTLCommandBuffer, _ e: MTLComputeCommandEncoder, layer: Int)
        -> MTLComputeCommandEncoder
    {
        pfSeq += 1
        e.endEncoding()
        enqueue(Job(value: pfSeq, layer: layer, kind: .bulk, pf: pfSeq))
        encodeReadyWait(cb, value: pfSeq)
        return cb.makeComputeCommandEncoder()!
    }

    /// Flash-Next: like `prefillBegin` without `bulk`: the GPU stops after the routing (already encoded in `e`) and the
    /// CPU fetches the top-k of the first `rows` rows of `inds`.
    public func prefillBeginInds(
        _ cb: MTLCommandBuffer, _ e: MTLComputeCommandEncoder, layer: Int, inds: MTLBuffer, rows: Int
    ) -> MTLComputeCommandEncoder {
        pfSeq += 1
        e.endEncoding()
        nextValue += 2
        let v = nextValue - 1
        cb.encodeSignalEvent(event, value: v)
        cb.encodeWaitForEvent(event, value: v + 1)
        enqueue(Job(value: v, layer: layer, kind: .prefillInds(inds: inds, rows: rows), pf: pfSeq))
        return cb.makeComputeCommandEncoder()!
    }

    /// Prefill, after the MoE of the layer in the last chunk of the group: its ring slots become free.
    public func prefillEnd(_ cb: MTLCommandBuffer, _ e: MTLComputeCommandEncoder) -> MTLComputeCommandEncoder {
        e.endEncoding()
        cb.encodeSignalEvent(doneEvent, value: pfSeq)
        return cb.makeComputeCommandEncoder()!
    }

    /// The GPU waits for the read ahead `v` (`readyEvent`, signaled by `pf`). It first signals `arriveEvent`: the wait
    /// for the CPU starts there (`pf` measures it, from the listener's notice, a few µs late).
    func encodeReadyWait(_ cb: MTLCommandBuffer, value v: UInt64) {
        cb.encodeSignalEvent(arriveEvent, value: v)
        arriveEvent.notify(arriveListener, atValue: v) { [pf] _, _ in pf.arrived(v) }
        cb.encodeWaitForEvent(readyEvent, value: v)
    }

    func enqueue(_ j0: Job) {
        var j = j0
        j.queuedNs = DispatchTime.now().uptimeNanoseconds
        jobLock.lock()
        jobs.append(j)
        jobLock.unlock()
        jobSem.signal()
    }

    /// Like `breakpoint`, but the GPU only signals (it carries on with the residents); `waitAnswer` sets the wait.
    public func signalOnly(_ cb: MTLCommandBuffer, _ e: MTLComputeCommandEncoder, layer: Int, kind: JobKind)
        -> (MTLComputeCommandEncoder, UInt64)
    {
        e.endEncoding()
        nextValue += 2
        let v = nextValue - 1
        cb.encodeSignalEvent(event, value: v)
        enqueue(Job(value: v, layer: layer, kind: kind))
        if traceOn, let t = roundTrace {
            let l: String
            if case .custom = kind { l = "after.ple.signal" } else { l = "moe.res" }
            if let ne = t.make(cb, l, layer: layer, edge: .signal, value: v) { return (ne, v) }
        }
        return (cb.makeComputeCommandEncoder()!, v)
    }

    /// `label` and `layer` only name the new encoder in the `--round-trace` timeline.
    public func waitAnswer(
        _ cb: MTLCommandBuffer, _ e: MTLComputeCommandEncoder, value v: UInt64, label: String = "moe.miss",
        layer: Int = -1
    ) -> MTLComputeCommandEncoder {
        e.endEncoding()
        cb.encodeWaitForEvent(event, value: v + 1)
        if traceOn, let t = roundTrace, let ne = t.make(cb, label, layer: layer, edge: .wait, value: v) { return ne }
        return cb.makeComputeCommandEncoder()!
    }
}
