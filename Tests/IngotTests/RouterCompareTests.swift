import IngotBench
import Testing

/// The router report's verdict (ingot-dev kl/vision --kl --router-at): first layer with other experts, and whether
/// the reference's margin there is within mlx-lm bf16's own logit error.
@Suite struct RouterCompareTests {
    static let l0 = RouterLayer(experts: [0, 1], ingot: [4, 3, 1, 0], f32: [4, 3, 1, 0], bf16: [4, 3, 1, 0])

    @Test func nearTieAtFirstDifferingLayer() throws {
        let l1 = RouterLayer(
            experts: [0, 2], ingot: [2, 0.97, 0.99, 0], f32: [2, 1, 0.98, 0], bf16: [2, 0.95, 1.0, 0])
        let v = RouterCompare.verdict([Self.l0, l1], k: 2)
        let d = try #require(v.diff)
        #expect(d.layer == 1)
        #expect(abs(d.margin - 0.02) < 1e-5)
        #expect(abs(d.gap - 0.02) < 1e-5)
        #expect(abs(d.bf16Error - 0.05) < 1e-5)
        #expect(abs(d.ingotError - 0.03) < 1e-5)
        #expect(d.nearTie)
        #expect(v.beyond == nil)
        #expect(v.aboveBF16 == nil)
    }

    @Test func flipBeyondBF16ErrorIsNotATie() throws {
        let l1 = RouterLayer(
            experts: [0, 2], ingot: [2, 0.97, 0.99, 0], f32: [2, 1, 0.98, 0], bf16: [2, 1, 0.98, 0])
        let v = RouterCompare.verdict([Self.l0, l1], k: 2)
        let d = try #require(v.diff)
        #expect(d.layer == 1)
        #expect(!d.nearTie)
        #expect(v.beyond == d)
        #expect(v.aboveBF16 == 1)
    }

    @Test func laterFlipBeyondBF16IsReported() throws {
        let l1 = RouterLayer(
            experts: [0, 2], ingot: [2, 0.97, 0.99, 0], f32: [2, 1, 0.98, 0], bf16: [2, 0.95, 1.0, 0])
        let l2 = RouterLayer(experts: [0, 2], ingot: [2, 0.97, 0.99, 0], f32: [2, 1, 0.9, 0], bf16: [2, 1, 0.9, 0])
        let v = RouterCompare.verdict([Self.l0, l1, l2], k: 2)
        #expect(try #require(v.diff).nearTie)
        let b = try #require(v.beyond)
        #expect(b.layer == 2)
        #expect(abs(b.margin - 0.1) < 1e-5)
        #expect(!b.nearTie)
    }

    /// A deeper swap (chat:35 L22): the Kth − K+1th margin is within bf16's error, the exchanged pair's gap is not.
    @Test func deeperSwapIsJudgedOnTheExchangedGap() throws {
        let l1 = RouterLayer(
            experts: [0, 3], ingot: [3, 1.94, 1.9, 1.96], f32: [3, 2, 1.99, 1.95], bf16: [3, 1.97, 1.99, 1.95])
        let d = try #require(RouterCompare.verdict([Self.l0, l1], k: 2).diff)
        #expect(abs(d.margin - 0.01) < 1e-5)
        #expect(abs(d.gap - 0.05) < 1e-5)
        #expect(abs(d.bf16Error - 0.03) < 1e-5)
        #expect(!d.nearTie)
    }

    /// --router-spec: prompt rows end at row 0 (the last prompt row, logits row 0), steps start at row 1.
    @Test func forceSpecRowsEndAtZero() {
        let spec = RouterCompare.forceSpec(prefill: [[[1, 2]], [[3, 4]]], steps: [[[5, 6]]])
        #expect(spec == ["-1": ["0": [1, 2]], "0": ["0": [3, 4]], "1": ["0": [5, 6]]])
    }

    @Test func topKBreaksTiesToLowerIndex() {
        #expect(RouterCompare.topK([1, 2, 2, 0], 2) == [1, 2])
        #expect(RouterCompare.topK([0.5, 3, 1, 3], 3) == [1, 3, 2])
    }
}
