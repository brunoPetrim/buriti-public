// MoE grouped prefill (mB), step 6, one dispatch per expert e: the rows the expert computed go back to the slot of their (token, j) pair,
// so the existing combine kernel sees the same layout as in the indirect path. io: dn (cap * n_embd, read), lists, counts, d (slots * n_embd,
// write), p = [e, n_embd, cap, 0].
@group(0) @binding(0) var<storage, read> dn: array<f32>;
@group(0) @binding(1) var<storage, read> lists: array<u32>;
@group(0) @binding(2) var<storage, read> counts: array<u32>;
@group(0) @binding(3) var<storage, read_write> d: array<f32>;
@group(0) @binding(4) var<storage, read> p: array<u32>;

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = (wid.y * nwg.x + wid.x) * 256u + lid.x;
    let e = p[0];
    let n = p[1];
    let r = i / n;
    if (r >= counts[e] || r >= p[2]) { return; }
    let slot = lists[e * p[2] + r];
    d[slot * n + (i - r * n)] = dn[i];
}
