// MoE router selection (mB): for each token, softmax over ALL experts, the top-k by (probability descending, index ascending), the
// weights renormalised when NORM is set, the result ordered by expert INDEX. The same recipe as `moe_select` of src/native/model.rs
// (the CPU engine), one thread per token because n_expert * k is a few hundred operations.
// io: logits (T * n_expert, read), sel (T * k u32, write), wt (T * k f32, write), cnt (read; cnt[0] = tokens), p = [n_expert, k, norm, 0].
const MAXE: u32 = 512u;
const MAXK: u32 = 16u;

@group(0) @binding(0) var<storage, read> logits: array<f32>;
@group(0) @binding(1) var<storage, read_write> sel: array<u32>;
@group(0) @binding(2) var<storage, read_write> wt: array<f32>;
@group(0) @binding(3) var<storage, read> cnt: array<u32>;
@group(0) @binding(4) var<storage, read> p: array<u32>;

var<private> pr: array<f32, MAXE>;
var<private> ci: array<u32, MAXK>;
var<private> cw: array<f32, MAXK>;

@compute @workgroup_size(1)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let t = wid.y * nwg.x + wid.x;
    if (t >= cnt[0]) { return; }
    let ne = p[0];
    let k = p[1];
    let base = t * ne;
    var mx = logits[base];
    for (var e = 1u; e < ne; e = e + 1u) {
        mx = max(mx, logits[base + e]);
    }
    var sum = 0.0;
    for (var e = 0u; e < ne; e = e + 1u) {
        let v = exp(logits[base + e] - mx);
        pr[e] = v;
        sum += v;
    }
    for (var e = 0u; e < ne; e = e + 1u) {
        pr[e] = pr[e] / sum;
    }
    var ssel = 0.0;
    for (var j = 0u; j < k; j = j + 1u) {
        var be = 0u;
        var bv = -1.0;
        for (var e = 0u; e < ne; e = e + 1u) {
            if (pr[e] > bv) {
                bv = pr[e];
                be = e;
            }
        }
        ci[j] = be;
        cw[j] = bv;
        pr[be] = -2.0;
        ssel += bv;
    }
    // renormalise (the sum runs in descending-probability order, like the CPU), then order by expert index
    if (p[2] != 0u) {
        for (var j = 0u; j < k; j = j + 1u) {
            cw[j] = cw[j] / ssel;
        }
    }
    for (var a = 1u; a < k; a = a + 1u) {
        let ki = ci[a];
        let kw = cw[a];
        var b = a;
        loop {
            if (b == 0u) { break; }
            if (ci[b - 1u] <= ki) { break; }
            ci[b] = ci[b - 1u];
            cw[b] = cw[b - 1u];
            b = b - 1u;
        }
        ci[b] = ki;
        cw[b] = kw;
    }
    for (var j = 0u; j < k; j = j + 1u) {
        sel[t * k + j] = ci[j];
        wt[t * k + j] = cw[j];
    }
}
