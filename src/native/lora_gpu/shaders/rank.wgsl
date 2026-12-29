// LoRA trainer on the GPU (A70-GPUTRAIN): a product whose output has only `rank` columns, H[t, r] = alpha * sum_k X[t, k] * A[r, k].
// One workgroup of 64 lanes per block of 4 tokens by 4 ranks: lane l adds the vectors l, l + 64, ... of the rows in order, then a halving tree (the
// order of `mirror::rank`). No padding of the rank and no shared tile. K and the rank are multiples of 4.
// p = [t, rank, k, alpha as f32 bits]. Dispatch: x = rank / 4, y = ceil(t / 4).
@group(0) @binding(0) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> a: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> h: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> p: array<u32>;

// sc[token of the block * 64 + lane]
var<workgroup> sc: array<vec4<f32>, 256>;

@compute @workgroup_size(64)
fn main(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>) {
    let t = p[0];
    let rq = p[1] / 4u;
    let kq = p[2] / 4u;
    let r0 = wid.x * 4u;
    let t0 = wid.y * 4u;
    // a token past the batch repeats the last one and is not written
    let t1 = min(t0 + 1u, t - 1u);
    let t2 = min(t0 + 2u, t - 1u);
    let t3 = min(t0 + 3u, t - 1u);
    var s0 = vec4<f32>(0.0);
    var s1 = vec4<f32>(0.0);
    var s2 = vec4<f32>(0.0);
    var s3 = vec4<f32>(0.0);
    for (var i = lid.x; i < kq; i = i + 64u) {
        let a0 = a[r0 * kq + i];
        let a1 = a[(r0 + 1u) * kq + i];
        let a2 = a[(r0 + 2u) * kq + i];
        let a3 = a[(r0 + 3u) * kq + i];
        let x0 = x[t0 * kq + i];
        let x1 = x[t1 * kq + i];
        let x2 = x[t2 * kq + i];
        let x3 = x[t3 * kq + i];
        s0 = s0 + vec4<f32>(dot(a0, x0), dot(a1, x0), dot(a2, x0), dot(a3, x0));
        s1 = s1 + vec4<f32>(dot(a0, x1), dot(a1, x1), dot(a2, x1), dot(a3, x1));
        s2 = s2 + vec4<f32>(dot(a0, x2), dot(a1, x2), dot(a2, x2), dot(a3, x2));
        s3 = s3 + vec4<f32>(dot(a0, x3), dot(a1, x3), dot(a2, x3), dot(a3, x3));
    }
    sc[lid.x] = s0;
    sc[64u + lid.x] = s1;
    sc[128u + lid.x] = s2;
    sc[192u + lid.x] = s3;
    workgroupBarrier();
    for (var s = 32u; s > 0u; s = s >> 1u) {
        if (lid.x < s) {
            sc[lid.x] = sc[lid.x] + sc[lid.x + s];
            sc[64u + lid.x] = sc[64u + lid.x] + sc[64u + lid.x + s];
            sc[128u + lid.x] = sc[128u + lid.x] + sc[128u + lid.x + s];
            sc[192u + lid.x] = sc[192u + lid.x] + sc[192u + lid.x + s];
        }
        workgroupBarrier();
    }
    if (lid.x < 4u && t0 + lid.x < t) {
        h[(t0 + lid.x) * rq + wid.x] = bitcast<f32>(p[3]) * sc[lid.x * 64u];
    }
}
