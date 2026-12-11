// v[i] *= f (Granite: the queries are scaled by attention.scale * sqrt(head_dim) so the unchanged attention kernel, which multiplies the
// scores by 1 / sqrt(head_dim), ends with attention.scale). io: v (read_write), p = [n, f bits].
@group(0) @binding(0) var<storage, read_write> v: array<f32>;
@group(0) @binding(1) var<storage, read> p: array<u32>;

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = (wid.y * nwg.x + wid.x) * 256u + lid.x;
    if (i >= p[0]) { return; }
    v[i] = v[i] * bitcast<f32>(p[1]);
}
