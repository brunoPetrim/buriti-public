// AdamW over n values (decoupled weight decay), the formula of `adamw_chunk_t` of the CPU trainer. The gradient is multiplied by gscale first (the
// clipping factor). p = [n, lr, b1, b2, eps, wd, bc1, bc2, gscale] with every number but n as f32 bits; bc1 = 1 - b1^t and bc2 = 1 - b2^t.
@group(0) @binding(0) var<storage, read_write> w: array<f32>;
@group(0) @binding(1) var<storage, read> g: array<f32>;
@group(0) @binding(2) var<storage, read_write> m: array<f32>;
@group(0) @binding(3) var<storage, read_write> v: array<f32>;
@group(0) @binding(4) var<storage, read> p: array<u32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = gid.y * (nwg.x * 64u) + gid.x;
    if (i >= p[0]) { return; }
    let lr = bitcast<f32>(p[1]);
    let b1 = bitcast<f32>(p[2]);
    let b2 = bitcast<f32>(p[3]);
    let eps = bitcast<f32>(p[4]);
    let wd = bitcast<f32>(p[5]);
    let bc1 = bitcast<f32>(p[6]);
    let bc2 = bitcast<f32>(p[7]);
    let gi = g[i] * bitcast<f32>(p[8]);
    let mi = b1 * m[i] + (1.0 - b1) * gi;
    let vi = b2 * v[i] + (1.0 - b2) * gi * gi;
    m[i] = mi;
    v[i] = vi;
    let mh = mi / bc1;
    let vh = vi / bc2;
    w[i] = w[i] - lr * (mh / (sqrt(vh) + eps) + wd * w[i]);
}
