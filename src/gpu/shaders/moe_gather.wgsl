// MoE grouped prefill (mB), step 2, one dispatch per expert e: the normalised rows of the tokens that chose e, packed in token order into
// `xg` (cap rows of n_embd; rows beyond the count are left alone), and the count of the expert into `tp` (the token count the GEMM of this
// expert reads). io: xn (T * n_embd, read), lists, counts, xg (write), tp (write), p = [e, n_embd, cap, k].
@group(0) @binding(0) var<storage, read> xn: array<f32>;
@group(0) @binding(1) var<storage, read> lists: array<u32>;
@group(0) @binding(2) var<storage, read> counts: array<u32>;
@group(0) @binding(3) var<storage, read_write> xg: array<f32>;
@group(0) @binding(4) var<storage, read_write> tp: array<u32>;
@group(0) @binding(5) var<storage, read> p: array<u32>;

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = (wid.y * nwg.x + wid.x) * 256u + lid.x;
    let e = p[0];
    if (i == 0u) { tp[0] = counts[e]; }
    let n = p[1];
    let r = i / n;
    if (r >= counts[e] || r >= p[2]) { return; }
    let tok = lists[e * p[2] + r] / p[3];
    xg[i] = xn[tok * n + (i - r * n)];
}
