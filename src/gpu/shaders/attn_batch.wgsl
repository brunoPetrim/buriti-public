// Causal attention for a batch of tokens (task G9): token `tok` of the batch sits at position pos0 + tok and attends to positions
// 0 ..= pos0 + tok of the f16 KV cache (which already holds the batch's own K and V: the host appends them first). The same math
// as attn_decode.wgsl (GQA, scale, a stable softmax), one workgroup per (query head, token): x = head, y = token. Scores live in a
// global scratch, one row of `stride` floats per (token, head). q and out hold [token][n_head][head_dim].
// Sliding window (Gemma 3 local layers, task G11): with p[8] = window > 0 a token at position `pos` sees only the last `window` positions,
// `pos + 1 - window ..= pos`, exactly as the CPU engine does; 0 = every earlier position.
// Memory access as in attn_decode.wgsl (D74): K and V are read by whole words (a head row starts on a word boundary because hd is even).
// The scores use 8 lanes per position (16 positions per round) that read consecutive words of the K row; the weighted sum of V splits
// the positions over `ng` groups of lanes, one lane per pair of output dimensions, and adds the group partial sums at the end.
// p = [n_head, n_kv, hd, kv_dim, pos0, T, stride, scale (f32 bits), window].
@group(0) @binding(0) var<storage, read> q: array<f32>;
@group(0) @binding(1) var<storage, read> kc: array<u32>;
@group(0) @binding(2) var<storage, read> vc: array<u32>;
@group(0) @binding(3) var<storage, read_write> sc: array<f32>;
@group(0) @binding(4) var<storage, read_write> out: array<f32>;
@group(0) @binding(5) var<storage, read> p: array<u32>;

const WG: u32 = 128u;
var<workgroup> red: array<f32, 128>;
var<workgroup> red2: array<f32, 256>;

@compute @workgroup_size(128)
fn main(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>) {
    let h = wid.x;
    let tok = wid.y;
    let n_head = p[0];
    if (h >= n_head || tok >= p[5]) { return; }
    let n_kv = p[1];
    let hd = p[2];
    let kv_dim = p[3];
    let pos = p[4] + tok;
    var t0 = 0u;
    if (p[8] > 0u && pos + 1u > p[8]) { t0 = pos + 1u - p[8]; }
    let np = pos + 1u - t0;
    let stride = p[6];
    let scale = bitcast<f32>(p[7]);
    let group = n_head / n_kv;
    let g = h / group;
    let row = tok * n_head + h;
    let qb = row * hd;
    let sb = row * stride;
    let kbw = (g * hd) >> 1u;
    let kvw = kv_dim >> 1u;
    let hp = hd >> 1u;

    // (1) scores
    let lane = lid.x & 7u;
    let slot = lid.x >> 3u;
    var tb = 0u;
    loop {
        if (tb >= np) { break; }
        let ts = tb + slot;
        var s = 0.0;
        if (ts < np) {
            let wb = (t0 + ts) * kvw + kbw;
            for (var w = lane; w < hp; w = w + 8u) {
                let kv = unpack2x16float(kc[wb + w]);
                s = s + q[qb + 2u * w] * kv.x + q[qb + 2u * w + 1u] * kv.y;
            }
        }
        red[lid.x] = s;
        workgroupBarrier();
        if (lane == 0u && ts < np) {
            var tot = 0.0;
            for (var l = 0u; l < 8u; l = l + 1u) {
                tot = tot + red[lid.x + l];
            }
            sc[sb + ts] = tot * scale;
        }
        workgroupBarrier();
        tb = tb + 16u;
    }
    storageBarrier();
    workgroupBarrier();

    // (2) softmax: max, exponentials in place, their sum
    var m = -3.4028234e38;
    var t = lid.x;
    loop {
        if (t >= np) { break; }
        m = max(m, sc[sb + t]);
        t = t + WG;
    }
    red[lid.x] = m;
    workgroupBarrier();
    var st = WG / 2u;
    loop {
        if (st == 0u) { break; }
        if (lid.x < st) { red[lid.x] = max(red[lid.x], red[lid.x + st]); }
        workgroupBarrier();
        st = st >> 1u;
    }
    let mx = red[0];
    workgroupBarrier();

    var acc = 0.0;
    t = lid.x;
    loop {
        if (t >= np) { break; }
        let e = exp(sc[sb + t] - mx);
        sc[sb + t] = e;
        acc = acc + e;
        t = t + WG;
    }
    red[lid.x] = acc;
    workgroupBarrier();
    st = WG / 2u;
    loop {
        if (st == 0u) { break; }
        if (lid.x < st) { red[lid.x] = red[lid.x] + red[lid.x + st]; }
        workgroupBarrier();
        st = st >> 1u;
    }
    let inv = 1.0 / red[0];
    storageBarrier();
    workgroupBarrier();

    // (3) weighted sum of V: lane `ln` of position group `jg` owns the output pair pb + ln
    let lanes = min(hp, WG);
    let ng = WG / lanes;
    let jg = lid.x / lanes;
    let ln = lid.x % lanes;
    var pb = 0u;
    loop {
        if (pb >= hp) { break; }
        let pr = pb + ln;
        var o0 = 0.0;
        var o1 = 0.0;
        if (jg < ng && pr < hp) {
            for (var j = jg; j < np; j = j + ng) {
                let e = sc[sb + j];
                let v = unpack2x16float(vc[(t0 + j) * kvw + kbw + pr]);
                o0 = o0 + e * v.x;
                o1 = o1 + e * v.y;
            }
        }
        red2[lid.x * 2u] = o0;
        red2[lid.x * 2u + 1u] = o1;
        workgroupBarrier();
        if (jg == 0u && pr < hp) {
            for (var k = 1u; k < ng; k = k + 1u) {
                o0 = o0 + red2[(k * lanes + ln) * 2u];
                o1 = o1 + red2[(k * lanes + ln) * 2u + 1u];
            }
            out[qb + 2u * pr] = o0 * inv;
            out[qb + 2u * pr + 1u] = o1 * inv;
        }
        workgroupBarrier();
        pb = pb + lanes;
    }
}
