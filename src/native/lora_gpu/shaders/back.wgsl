// LoRA trainer on the GPU (A70-GPUTRAIN): the gradient of the input of one adapted matrix in one dispatch,
//   DX[t, i] = sum_o DY[t, o] * W[o, i]  +  sum_r DH[t, r] * A[r, i]     (acc = 1: added to DX).
// Same tile as `proj.wgsl` (64 columns of W by 64 tokens, 16 x 16 threads) but the sum walks the ROWS of W: a shared vector of W holds four
// consecutive COLUMNS of one row, a shared vector of DY holds one output o of four consecutive tokens, and a step is `acc_j += dy_j * w`. Every
// vector is written WHOLE by ONE thread (D517); 16 multiply-adds for 2 shared reads. The sum over o is in ascending order, like `mirror::mm`.
// A thread owns the columns 4 lx .. 4 lx + 3 and the tokens 4 ly .. 4 ly + 3.
// p = [t, n (columns of W), k (rows of W), rank, acc]. Dispatch: x = ceil(n / 64), y = ceil(t / 64). N and the rank are multiples of 4.
@group(0) @binding(0) var<storage, read> dy: array<f32>;
@group(0) @binding(1) var<storage, read> w: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> dh: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> a: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> dx: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> p: array<u32>;

// wt[row of the step * 16 + column group]; dt[row of the step * 16 + token group]
var<workgroup> wt: array<vec4<f32>, 256>;
var<workgroup> dt: array<vec4<f32>, 256>;

@compute @workgroup_size(16, 16)
fn main(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>) {
    let t = p[0];
    let n = p[1];
    let kk = p[2];
    let nq = n / 4u;
    let c0 = wid.x * 64u + lid.x * 4u;
    let cq = c0 / 4u;
    let t0 = wid.y * 64u + lid.y * 4u;
    // a_j: the token t0 + j, one lane per column
    var a0 = vec4<f32>(0.0);
    var a1 = vec4<f32>(0.0);
    var a2 = vec4<f32>(0.0);
    var a3 = vec4<f32>(0.0);
    for (var k0 = 0u; k0 < kk; k0 = k0 + 16u) {
        var wv = vec4<f32>(0.0);
        if (k0 + lid.y < kk && c0 < n) { wv = w[(k0 + lid.y) * nq + cq]; }
        wt[lid.y * 16u + lid.x] = wv;
        var dv = vec4<f32>(0.0);
        let kd = k0 + lid.x;
        if (kd < kk) {
            if (t0 < t) { dv.x = dy[t0 * kk + kd]; }
            if (t0 + 1u < t) { dv.y = dy[(t0 + 1u) * kk + kd]; }
            if (t0 + 2u < t) { dv.z = dy[(t0 + 2u) * kk + kd]; }
            if (t0 + 3u < t) { dv.w = dy[(t0 + 3u) * kk + kd]; }
        }
        dt[lid.x * 16u + lid.y] = dv;
        workgroupBarrier();
@STEP@
        workgroupBarrier();
    }
    if (c0 >= n) { return; }
    let rq = p[3] / 4u;
    var l0 = vec4<f32>(0.0);
    var l1 = vec4<f32>(0.0);
    var l2 = vec4<f32>(0.0);
    var l3 = vec4<f32>(0.0);
    for (var r = 0u; r < rq; r = r + 1u) {
        let b0 = a[4u * r * nq + cq];
        let b1 = a[(4u * r + 1u) * nq + cq];
        let b2 = a[(4u * r + 2u) * nq + cq];
        let b3 = a[(4u * r + 3u) * nq + cq];
        let h0 = dh[t0 * rq + r];
        let h1 = dh[(t0 + 1u) * rq + r];
        let h2 = dh[(t0 + 2u) * rq + r];
        let h3 = dh[(t0 + 3u) * rq + r];
        l0 = l0 + h0.x * b0 + h0.y * b1 + h0.z * b2 + h0.w * b3;
        l1 = l1 + h1.x * b0 + h1.y * b1 + h1.z * b2 + h1.w * b3;
        l2 = l2 + h2.x * b0 + h2.y * b1 + h2.z * b2 + h2.w * b3;
        l3 = l3 + h3.x * b0 + h3.y * b1 + h3.z * b2 + h3.w * b3;
    }
    var acc = array<vec4<f32>, 4>(a0 + l0, a1 + l1, a2 + l2, a3 + l3);
    for (var j = 0u; j < 4u; j = j + 1u) {
        let tj = t0 + j;
        if (tj < t) {
            let i = tj * nq + cq;
            if (p[4] != 0u) { dx[i] = dx[i] + acc[j]; } else { dx[i] = acc[j]; }
        }
    }
}
