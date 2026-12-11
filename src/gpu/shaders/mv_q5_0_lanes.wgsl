// y = W x for Q5_0 weights, SHORT-ROW kernel (D222 draft, mA): same repacked layout and arithmetic per block as mv_q5_0.wgsl, but LPR = 4 lanes
// cooperate on ONE row and a workgroup of WG threads computes WG / LPR rows (8 for WG = 32). For rows of about 900 columns (28 blocks) this
// keeps every lane busy and needs only 2 reduction steps instead of 5 (measured on the 940MX: gate/up 4864x896 11.5 -> 18.8 GB/s).
// The const line below is rewritten by the host (workgroup size). The tree reduction runs inside groups of LPR lanes.
const WG: u32 = 64u;
const LPR: u32 = 4u;
const RPW: u32 = WG / LPR;
var<workgroup> scratch: array<f32, WG>;

@group(0) @binding(0) var<storage, read> qs: array<vec4<u32>>;
@group(0) @binding(1) var<storage, read> qh: array<u32>;
@group(0) @binding(2) var<storage, read> sc: array<u32>;
@group(0) @binding(3) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;
@group(0) @binding(5) var<storage, read> p: array<u32>;

fn nib(v: u32, sh: u32) -> vec4<f32> {
    return vec4<f32>(vec4<u32>((v >> sh) & 15u, (v >> (sh + 8u)) & 15u, (v >> (sh + 16u)) & 15u, (v >> (sh + 24u)) & 15u));
}
fn bits4(v: u32, sh: u32) -> vec4<f32> {
    return vec4<f32>(vec4<u32>(((v >> sh) & 1u) << 4u, ((v >> (sh + 1u)) & 1u) << 4u, ((v >> (sh + 2u)) & 1u) << 4u, ((v >> (sh + 3u)) & 1u) << 4u));
}
fn w5(n: vec4<f32>, b: vec4<f32>) -> vec4<f32> {
    return n + b - vec4<f32>(16.0);
}

@compute @workgroup_size(WG)
fn main(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let rows = p[0];
    let nb = p[3];
    let sw = (nb + 1u) / 2u;
    let lr = lid.x / LPR;
    let lane = lid.x % LPR;
    let row = (wid.y * nwg.x + wid.x) * RPW + lr;
    var acc = 0.0;
    if (row < rows) {
        var i = lane;
        loop {
            if (i >= nb) { break; }
            let xi = i * 8u;
            let q = qs[row * nb + i];
            let qhw = qh[row * nb + i];
            let s2 = unpack2x16float(sc[row * sw + (i >> 1u)]);
            let d = select(s2.x, s2.y, (i & 1u) == 1u);
            let l0 = x[xi];
            let l1 = x[xi + 1u];
            let l2 = x[xi + 2u];
            let l3 = x[xi + 3u];
            let h0 = x[xi + 4u];
            let h1 = x[xi + 5u];
            let h2 = x[xi + 6u];
            let h3 = x[xi + 7u];
            let lo = dot(w5(nib(q.x, 0u), bits4(qhw, 0u)), l0) + dot(w5(nib(q.y, 0u), bits4(qhw, 4u)), l1) + dot(w5(nib(q.z, 0u), bits4(qhw, 8u)), l2) + dot(w5(nib(q.w, 0u), bits4(qhw, 12u)), l3);
            let hi = dot(w5(nib(q.x, 4u), bits4(qhw, 16u)), h0) + dot(w5(nib(q.y, 4u), bits4(qhw, 20u)), h1) + dot(w5(nib(q.z, 4u), bits4(qhw, 24u)), h2) + dot(w5(nib(q.w, 4u), bits4(qhw, 28u)), h3);
            acc += d * (lo + hi);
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
