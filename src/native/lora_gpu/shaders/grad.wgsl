// LoRA trainer on the GPU (A70-GPUTRAIN): the gradient of one LoRA factor, G[r, i] += alpha * sum_t H[t, r] * D[t, i] (t in ascending order, like
// `mirror::mm` mode 2). One invocation per block of 4 ranks by 4 columns; it reads two vectors per token, straight from the storage buffers.
// p = [t, rank, n, alpha as f32 bits]; rank and n are multiples of 4.
@group(0) @binding(0) var<storage, read> h: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> d: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> g: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> p: array<u32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let rq = p[1] / 4u;
    let nq = p[2] / 4u;
    let i = gid.y * (nwg.x * 64u) + gid.x;
    if (i >= rq * nq) { return; }
    let cb = i % nq;
    let rb = i / nq;
    var s0 = vec4<f32>(0.0);
    var s1 = vec4<f32>(0.0);
    var s2 = vec4<f32>(0.0);
    var s3 = vec4<f32>(0.0);
    for (var t = 0u; t < p[0]; t = t + 1u) {
        let hv = h[t * rq + rb];
        let dv = d[t * nq + cb];
        s0 = s0 + hv.x * dv;
        s1 = s1 + hv.y * dv;
        s2 = s2 + hv.z * dv;
        s3 = s3 + hv.w * dv;
    }
    let alpha = bitcast<f32>(p[3]);
    let o = 4u * rb * nq + cb;
    g[o] = g[o] + alpha * s0;
    g[o + nq] = g[o + nq] + alpha * s1;
    g[o + 2u * nq] = g[o + 2u * nq] + alpha * s2;
    g[o + 3u * nq] = g[o + 3u * nq] + alpha * s3;
}
