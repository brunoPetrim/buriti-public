// y = W x for Q8_0 weights, SHORT-ROW kernel (D222 draft, mA): same repacked layout and arithmetic as mv_q8_0.wgsl (item = half a block), but
// LPR = 8 lanes cooperate on ONE row and a workgroup of WG threads computes WG / LPR rows (8 for WG = 64). Measured on the 940MX for rows of
// 896 columns: lm_head 151936x896 21.1 -> 30.8 GB/s, 4864x896 20.2 -> 29.1 GB/s. The const line below is rewritten by the host (workgroup size).
const WG: u32 = 64u;
const LPR: u32 = 8u;
const RPW: u32 = WG / LPR;
var<workgroup> scratch: array<f32, WG>;

@group(0) @binding(0) var<storage, read> qs: array<vec4<u32>>;
@group(0) @binding(1) var<storage, read> sc: array<u32>;
@group(0) @binding(2) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> y: array<f32>;
@group(0) @binding(4) var<storage, read> p: array<u32>;

fn i8x4(v: u32) -> vec4<f32> {
    return vec4<f32>(vec4<i32>(bitcast<i32>(v << 24u) >> 24u, bitcast<i32>(v << 16u) >> 24u, bitcast<i32>(v << 8u) >> 24u, bitcast<i32>(v) >> 24u));
}

@compute @workgroup_size(WG)
fn main(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let rows = p[0];
    let nb = p[3];
    let items = nb * 2u;
    let sw = (nb + 1u) / 2u;
    let lr = lid.x / LPR;
    let lane = lid.x % LPR;
    let row = (wid.y * nwg.x + wid.x) * RPW + lr;
    var acc = 0.0;
    if (row < rows) {
        var i = lane;
        loop {
            if (i >= items) { break; }
            let b = i >> 1u;
            let xi = i * 4u;
            let q = qs[row * items + i];
            let s2 = unpack2x16float(sc[row * sw + (b >> 1u)]);
            let d = select(s2.x, s2.y, (b & 1u) == 1u);
            acc += d * (dot(i8x4(q.x), x[xi]) + dot(i8x4(q.y), x[xi + 1u]) + dot(i8x4(q.z), x[xi + 2u]) + dot(i8x4(q.w), x[xi + 3u]));
            i += LPR;
        }
    }
    scratch[lid.x] = acc;
    workgroupBarrier();
    var s = LPR / 2u;
    loop {
        if (s == 0u) { break; }
        if (lane < s) {
            scratch[lid.x] += scratch[lid.x + s];
        }
        workgroupBarrier();
        s = s >> 1u;
    }
    if (lane == 0u && row < rows) {
        y[p[2] + row] = scratch[lid.x];
    }
}
