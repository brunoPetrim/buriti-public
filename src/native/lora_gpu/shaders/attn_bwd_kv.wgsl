// dk and dv of the causal attention: one invocation per (key position j, key/value group g); the heads of the group and the queries ti >= j are
// summed by that one invocation (heads outer, queries inner, ascending), so nothing needs atomics. Same p_j and ds as attn_bwd_q.
// dk += ds * q, dv += p_j * dctx. dk, dv: [t, nkv*hd]. p = [t, nh, nkv, hd, scale as f32 bits].
@group(0) @binding(0) var<storage, read> q: array<f32>;
@group(0) @binding(1) var<storage, read> k: array<f32>;
@group(0) @binding(2) var<storage, read> v: array<f32>;
@group(0) @binding(3) var<storage, read> dctx: array<f32>;
@group(0) @binding(4) var<storage, read> mld: array<f32>;
@group(0) @binding(5) var<storage, read_write> dk: array<f32>;
@group(0) @binding(6) var<storage, read_write> dv: array<f32>;
@group(0) @binding(7) var<storage, read> p: array<u32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let t = p[0];
    let nh = p[1];
    let nkv = p[2];
    let hd = p[3];
    let scale = bitcast<f32>(p[4]);
    let i = gid.y * (nwg.x * 64u) + gid.x;
    if (i >= t * nkv) { return; }
    let j = i / nkv;
    let g = i % nkv;
    let gs = nh / nkv;
    let qd = nh * hd;
    let kvd = nkv * hd;
    let ob = j * kvd + g * hd;
    for (var d = 0u; d < hd; d = d + 1u) {
        dk[ob + d] = 0.0;
        dv[ob + d] = 0.0;
    }
    for (var hi = 0u; hi < gs; hi = hi + 1u) {
        let h = g * gs + hi;
        for (var ti = j; ti < t; ti = ti + 1u) {
            let qb = ti * qd + h * hd;
            let idx = ti * nh + h;
            var sc0 = 0.0;
            var dp = 0.0;
            for (var d = 0u; d < hd; d = d + 1u) {
                sc0 = sc0 + q[qb + d] * k[ob + d];
                dp = dp + dctx[qb + d] * v[ob + d];
            }
            let pj = exp(sc0 * scale - mld[idx * 3u]) * (1.0 / mld[idx * 3u + 1u]);
            let ds = pj * (dp - mld[idx * 3u + 2u]) * scale;
            for (var d = 0u; d < hd; d = d + 1u) {
                dk[ob + d] = dk[ob + d] + ds * q[qb + d];
                dv[ob + d] = dv[ob + d] + pj * dctx[qb + d];
            }
        }
    }
}
