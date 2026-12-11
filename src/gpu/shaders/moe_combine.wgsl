// MoE combine (mB): x[t] += rs * sum over the k slots of the token (in slot = expert-index order) of wt * down. The CPU adds the
// experts one after the other into a zeroed vector and then adds `residual_scale * that` to the residual stream.
// io: down (slots * n_embd, read), wt (slots, read), x (T * n_embd, read_write), cnt (read; cnt[0] = tokens), p = [n_embd, k, rs bits, 0].
@group(0) @binding(0) var<storage, read> down: array<f32>;
@group(0) @binding(1) var<storage, read> wt: array<f32>;
@group(0) @binding(2) var<storage, read_write> x: array<f32>;
@group(0) @binding(3) var<storage, read> cnt: array<u32>;
@group(0) @binding(4) var<storage, read> p: array<u32>;

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = (wid.y * nwg.x + wid.x) * 256u + lid.x;
    let n = p[0];
    if (i >= n * cnt[0]) { return; }
    let k = p[1];
    let t = i / n;
    let c = i - t * n;
    var acc = 0.0;
    for (var j = 0u; j < k; j = j + 1u) {
        acc += wt[t * k + j] * down[(t * k + j) * n + c];
    }
    x[i] = x[i] + bitcast<f32>(p[2]) * acc;
}
