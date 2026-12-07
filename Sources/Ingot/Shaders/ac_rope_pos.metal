// RoPE positions with images (mRoPE of Qwen3.5, Qwen3.6 and Qwen4): RopePositions.swift. The table mp is
// [1 + mlen] int4: mp[0] = (mlen, delta, 0, 0), then (t, h, w, 0) of each prompt position < mlen. A position at or past
// mlen (generated tokens, tree rows) is text: pos + delta on the three axes. Without images the table is
// (0, 0, 0, 0): every position is itself, and the angle is the same float as before.
inline int3 rp_pos(const device int4* mp, uint pos) {
    const int4 h = mp[0];
    if (pos < uint(h.x)) return mp[1 + pos].xyz;
    return int3(int(pos) + h.y);
}

// Interleaved mRoPE with sections [11, 11, 10] over 32 frequencies (transformers' apply_interleaved_mrope): frequency
// i takes the h position when i % 3 == 1 (i < 33), w when i % 3 == 2 (i < 30), and t otherwise. With t = h = w (text)
// every axis gives the same position.
inline float rp_axis(int3 p, uint i) {
    const uint ax = (i % 3 == 1 && i < 33) ? 1u : (i % 3 == 2 && i < 30) ? 2u : 0u;
    return float(p[ax]);
}

// Position (as a float, for the angle) of frequency i at position pos.
inline float rp_at(const device int4* mp, uint pos, uint i) { return rp_axis(rp_pos(mp, pos), i); }
