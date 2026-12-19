// Elementwise helpers over n values. p = [op, n, alpha as f32 bits]. op 0: c = 0, 1: c = a, 2: c = c + a, 3: c = alpha * a.
@group(0) @binding(0) var<storage, read> a: array<f32>;
@group(0) @binding(1) var<storage, read_write> c: array<f32>;
@group(0) @binding(2) var<storage, read> p: array<u32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = gid.y * (nwg.x * 64u) + gid.x;
    if (i >= p[1]) { return; }
    let op = p[0];
    if (op == 0u) { c[i] = 0.0; }
    else if (op == 1u) { c[i] = a[i]; }
    else if (op == 2u) { c[i] = c[i] + a[i]; }
    else { c[i] = bitcast<f32>(p[2]) * a[i]; }
}
