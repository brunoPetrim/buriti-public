// Attention for ONE token over the GPU-resident f16 KV cache, shared across a grouped-query group (round a77). The same math, the same
// bindings and the same parameter words as attn_decode.wgsl, but one workgroup per KV head g instead of one per query head: the GROUP query
// heads h = g * GROUP + i (i in 0..GROUP) use the same K and V rows, so every K word and every V word is read and unpacked ONCE and used for all
// of them. GROUP = n_head / n_kv is a constant written by the host (the const line below is rewritten, as ROWS is in the matvec kernels); the
// host dispatches n_kv workgroups.
// The host also writes every loop over the heads of the group out, one copy of the body per head (attention.rs, gqa_unroll): such a loop must
// keep its first line exactly as written below (the variable is i, or iv in the V sum), use that variable for nothing but the head, and end
// with a closing brace alone on a line at the same indentation.
// Per query head the arithmetic is the one of attn_decode.wgsl, in the same order: (1) scores s[t] = scale * dot(q_h, K[t0 + t][g]) with 8 lanes
// per position (16 positions per round), lane 0 adding the 8 partial sums in lane order; (2) the stable softmax (max tree, e = exp(s - max) in
// place in the global scratch `sc`, sum tree, both over the same 128 threads and strides); (3) out[h][d] = (sum_t e[t] * V[t0 + t][g][d]) / sum
// with the positions split over `ng` groups of lanes and the group partial sums added in group order.
// What differs from attn_decode.wgsl is only how the threads wait: the score rounds alternate between two halves of the shared array, so ONE
// barrier per round is enough (a round writes the half that lane 0 of the round before is not reading), and the reductions of the GROUP heads
// share their barriers.
// Shared memory: 256 * GROUP floats (the two halves of the score rounds, the softmax trees in the first half, the V partial pairs in all of it).
// p = [n_head, n_kv, hd, kv_dim, t0, np, stride, scale (f32 bits)]. np >= 1. hd is even. n_head == n_kv * GROUP.
@group(0) @binding(0) var<storage, read> q: array<f32>;
@group(0) @binding(1) var<storage, read> kc: array<u32>;
@group(0) @binding(2) var<storage, read> vc: array<u32>;
@group(0) @binding(3) var<storage, read_write> sc: array<f32>;
@group(0) @binding(4) var<storage, read_write> out: array<f32>;
@group(0) @binding(5) var<storage, read> p: array<u32>;

const WG: u32 = 128u;
const GROUP: u32 = 1u;
var<workgroup> red: array<f32, 2u * WG * GROUP>;

@compute @workgroup_size(128)
fn main(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let g = wid.y * nwg.x + wid.x;
    let n_kv = p[1];
    if (g >= n_kv) { return; }
    let hd = p[2];
    let kv_dim = p[3];
    let t0 = p[4];
    let np = p[5];
    let stride = p[6];
    let scale = bitcast<f32>(p[7]);
    let h0 = g * GROUP;
    let qb = h0 * hd;
    let sb = h0 * stride;
    let kbw = (g * hd) >> 1u;
    let kvw = kv_dim >> 1u;
    let hp = hd >> 1u;
    // one value per query head of the group; declared once and cleared explicitly where a loop needs zeros
    var s: array<f32, GROUP>;
    var m: array<f32, GROUP>;
    var mx: array<f32, GROUP>;
    var acc: array<f32, GROUP>;
    var inv: array<f32, GROUP>;
    var o0: array<f32, GROUP>;
    var o1: array<f32, GROUP>;

    // (1) scores: head i of the group keeps its partial sum in s[i]
    let lane = lid.x & 7u;
    let slot = lid.x >> 3u;
    var tb = 0u;
    var side = 0u;
    loop {
        if (tb >= np) { break; }
        let t = tb + slot;
        for (var i = 0u; i < GROUP; i = i + 1u) {
            s[i] = 0.0;
        }
        if (t < np) {
            let wb = (t0 + t) * kvw + kbw;
            for (var w = lane; w < hp; w = w + 8u) {
                let kv = unpack2x16float(kc[wb + w]);
                for (var i = 0u; i < GROUP; i = i + 1u) {
                    let qi = qb + i * hd + 2u * w;
                    s[i] = s[i] + q[qi] * kv.x + q[qi + 1u] * kv.y;
                }
            }
        }
        let rb = side * (WG * GROUP) + lid.x;
        for (var i = 0u; i < GROUP; i = i + 1u) {
            red[rb + i * WG] = s[i];
        }
        workgroupBarrier();
        if (lane == 0u && t < np) {
            for (var i = 0u; i < GROUP; i = i + 1u) {
                var tot = 0.0;
                for (var l = 0u; l < 8u; l = l + 1u) {
                    tot = tot + red[rb + i * WG + l];
                }
                sc[sb + i * stride + t] = tot * scale;
            }
        }
        // no second barrier: the next round writes the other half of `red`
        side = 1u - side;
        tb = tb + 16u;
    }
    storageBarrier();
    workgroupBarrier();

    // (2) softmax: max
    for (var i = 0u; i < GROUP; i = i + 1u) {
        m[i] = -3.4028234e38;
    }
    var t = lid.x;
    loop {
        if (t >= np) { break; }
        for (var i = 0u; i < GROUP; i = i + 1u) {
            m[i] = max(m[i], sc[sb + i * stride + t]);
        }
        t = t + WG;
    }
    for (var i = 0u; i < GROUP; i = i + 1u) {
        red[i * WG + lid.x] = m[i];
    }
    workgroupBarrier();
    var st = WG / 2u;
    loop {
        if (st == 0u) { break; }
        if (lid.x < st) {
            for (var i = 0u; i < GROUP; i = i + 1u) {
                red[i * WG + lid.x] = max(red[i * WG + lid.x], red[i * WG + lid.x + st]);
            }
        }
        workgroupBarrier();
        st = st >> 1u;
    }
    for (var i = 0u; i < GROUP; i = i + 1u) {
        mx[i] = red[i * WG];
    }
    workgroupBarrier();

    // softmax: exponentials (in place) and their sum
    for (var i = 0u; i < GROUP; i = i + 1u) {
        acc[i] = 0.0;
    }
    t = lid.x;
    loop {
        if (t >= np) { break; }
        for (var i = 0u; i < GROUP; i = i + 1u) {
            let e = exp(sc[sb + i * stride + t] - mx[i]);
            sc[sb + i * stride + t] = e;
            acc[i] = acc[i] + e;
        }
        t = t + WG;
    }
    for (var i = 0u; i < GROUP; i = i + 1u) {
        red[i * WG + lid.x] = acc[i];
    }
    workgroupBarrier();
    st = WG / 2u;
    loop {
        if (st == 0u) { break; }
        if (lid.x < st) {
            for (var i = 0u; i < GROUP; i = i + 1u) {
                red[i * WG + lid.x] = red[i * WG + lid.x] + red[i * WG + lid.x + st];
            }
        }
        workgroupBarrier();
        st = st >> 1u;
    }
    for (var i = 0u; i < GROUP; i = i + 1u) {
        inv[i] = 1.0 / red[i * WG];
    }
    storageBarrier();
    workgroupBarrier();

    // (3) weighted sum of V: lane `ln` of position group `jg` owns the output pair pb + ln of every head of the group
    let lanes = min(hp, WG);
    let ng = WG / lanes;
    let jg = lid.x / lanes;
    let ln = lid.x % lanes;
    var pb = 0u;
    loop {
        if (pb >= hp) { break; }
        let pr = pb + ln;
        for (var i = 0u; i < GROUP; i = i + 1u) {
            o0[i] = 0.0;
            o1[i] = 0.0;
        }
        if (jg < ng && pr < hp) {
            for (var j = jg; j < np; j = j + ng) {
                let v = unpack2x16float(vc[(t0 + j) * kvw + kbw + pr]);
                for (var iv = 0u; iv < GROUP; iv = iv + 1u) {
                    let e = sc[sb + iv * stride + j];
                    o0[iv] = o0[iv] + e * v.x;
                    o1[iv] = o1[iv] + e * v.y;
                }
            }
        }
        for (var i = 0u; i < GROUP; i = i + 1u) {
            red[(i * WG + lid.x) * 2u] = o0[i];
            red[(i * WG + lid.x) * 2u + 1u] = o1[i];
        }
        workgroupBarrier();
        if (jg == 0u && pr < hp) {
            for (var i = 0u; i < GROUP; i = i + 1u) {
                var a0 = o0[i];
                var a1 = o1[i];
                for (var k = 1u; k < ng; k = k + 1u) {
                    a0 = a0 + red[(i * WG + k * lanes + ln) * 2u];
                    a1 = a1 + red[(i * WG + k * lanes + ln) * 2u + 1u];
                }
                let ob = qb + i * hd + 2u * pr;
                out[ob] = a0 * inv[i];
                out[ob + 1u] = a1 * inv[i];
            }
        }
        workgroupBarrier();
        pb = pb + lanes;
    }
}
