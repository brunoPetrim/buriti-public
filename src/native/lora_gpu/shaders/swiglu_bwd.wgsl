// Backward of a = silu(g) * u: sg = sigmoid(g), silu = g * sg, dsilu = sg * (1 + g * (1 - sg)); du = da * silu, dg = da * u * dsilu. p = [n].
@group(0) @binding(0) var<storage, read> g: array<f32>;
@group(0) @binding(1) var<storage, read> u: array<f32>;
@group(0) @binding(2) var<storage, read> da: array<f32>;
@group(0) @binding(3) var<storage, read_write> dg: array<f32>;
@group(0) @binding(4) var<storage, read_write> du: array<f32>;
@group(0) @binding(5) var<storage, read> p: array<u32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = gid.y * (nwg.x * 64u) + gid.x;
    if (i >= p[0]) { return; }
    let gv = g[i];
    let sg = 1.0 / (1.0 + exp(-gv));
    let silu = gv * sg;
    let dsilu = sg * (1.0 + gv * (1.0 - sg));
    du[i] = da[i] * silu;
    dg[i] = da[i] * u[i] * dsilu;
}
