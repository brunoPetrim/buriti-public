// dq of the causal attention: one invocation per (query position, head). p_j = exp(s_j - max) / sum from the kept (max, sum); dp_j = dctx . v_j;
// ds_j = p_j * (dp_j - D) * scale; dq += ds_j * k_j. p = [t, nh, nkv, hd, scale as f32 bits].
@group(0) @binding(0) var<storage, read> q: array<f32>;
@group(0) @binding(1) var<storage, read> k: array<f32>;
@group(0) @binding(2) var<storage, read> v: array<f32>;
@group(0) @binding(3) var<storage, read> dctx: array<f32>;
@group(0) @binding(4) var<storage, read> mld: array<f32>;
@group(0) @binding(5) var<storage, read_write> dq: array<f32>;
@group(0) @binding(6) var<storage, read> p: array<u32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let t = p[0];
    let nh = p[1];
    let nkv = p[2];
    let hd = p[3];
    let scale = bitcast<f32>(p[4]);
    let i = gid.y * (nwg.x * 64u) + gid.x;
    if (i >= t * nh) { return; }
    let ti = i / nh;
    let h = i % nh;
    let g = h / (nh / nkv);
    let qd = nh * hd;
    let kvd = nkv * hd;
    let qb = ti * qd + h * hd;
    let mx = mld[i * 3u];
    let inv = 1.0 / mld[i * 3u + 1u];
    let dd = mld[i * 3u + 2u];
    for (var d = 0u; d < hd; d = d + 1u) { dq[qb + d] = 0.0; }
    for (var j = 0u; j <= ti; j = j + 1u) {
        let kb = j * kvd + g * hd;
        var sc0 = 0.0;
        var dp = 0.0;
        for (var d = 0u; d < hd; d = d + 1u) {
            sc0 = sc0 + q[qb + d] * k[kb + d];
            dp = dp + dctx[qb + d] * v[kb + d];
        }
        let pj = exp(sc0 * scale - mx) * inv;
        let ds = pj * (dp - dd) * scale;
        for (var d = 0u; d < hd; d = d + 1u) { dq[qb + d] = dq[qb + d] + ds * k[kb + d]; }
    }
}
