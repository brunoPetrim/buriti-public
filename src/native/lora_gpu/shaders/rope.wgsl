// RoPE in place on x [t, nheads, hd]; cs holds (sin, cos) pairs, index (ti * hd/2 + i) * 2. One invocation per rotated pair.
// p = [t, nheads, hd, norm, inverse]: norm = 1 pairs (2i, 2i+1), 0 pairs (i, i + hd/2); inverse = 1 rotates the other way (the gradient).
@group(0) @binding(0) var<storage, read_write> x: array<f32>;
@group(0) @binding(1) var<storage, read> cs: array<f32>;
@group(0) @binding(2) var<storage, read> p: array<u32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let hd = p[2];
    let hh = hd / 2u;
    let total = p[0] * p[1] * hh;
    let i = gid.y * (nwg.x * 64u) + gid.x;
    if (i >= total) { return; }
    let ii = i % hh;
    let rest = i / hh;
    let ti = rest / p[1];
    let base = rest * hd;
    var s = cs[(ti * hh + ii) * 2u];
    let co = cs[(ti * hh + ii) * 2u + 1u];
    if (p[4] != 0u) { s = -s; }
    var ia = ii;
    var ib = ii + hh;
    if (p[3] != 0u) { ia = 2u * ii; ib = 2u * ii + 1u; }
    let va = x[base + ia];
    let vb = x[base + ib];
    x[base + ia] = va * co - vb * s;
    x[base + ib] = va * s + vb * co;
}
