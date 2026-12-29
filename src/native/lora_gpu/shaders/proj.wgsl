// LoRA trainer on the GPU (A70-GPUTRAIN): the forward of one adapted matrix in one dispatch,
//   Y[t, o] = sum_k X[t, k] * W[o, k]  (+ bias[o])  (+ scale * sum_r H[t, r] * BT[r, o]).
// The tile of the prefill kernel (`src/gpu/shaders/gemm_main.wgsl`) for f32 weights: 64 rows of W by 64 tokens, K in steps of 16, a workgroup of
// 16 x 16 threads. A thread owns the rows 4 ly .. 4 ly + 3 and the tokens lx + 16 j. A shared vector holds FOUR CONSECUTIVE COLUMNS of one row (or of
// one token) and is written WHOLE by ONE thread (D517): 64 multiply-adds for 8 shared reads, where `mm.wgsl` needs 128 scalar reads.
// The LoRA part reads the storage directly: its rank is small and `mm.wgsl` padded it to 16.
// K, N and the rank are multiples of 4 (`fused::fusable`), so all buffers are read and written as whole vectors.
// p = [t, n, k, rank, scale as f32 bits, has_bias]. Dispatch: x = ceil(n / 64), y = ceil(t / 64). Without a bias `w` is bound in its place.
// The step marker is replaced by the host: a loop over the four column groups, or the four groups written out.
@group(0) @binding(0) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> w: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> h: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> bt: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> bias: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> y: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read> p: array<u32>;

// wt[row * 4 + g] = columns 4 g .. 4 g + 3 of a row of W; xt[g * 64 + token] = the same columns of a token
var<workgroup> wt: array<vec4<f32>, 256>;
var<workgroup> xt: array<vec4<f32>, 256>;

@compute @workgroup_size(16, 16)
fn main(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>) {
    let t = p[0];
    let n = p[1];
    let kk = p[2];
    let row0 = wid.x * 64u;
    let tok0 = wid.y * 64u;
    let tid = lid.y * 16u + lid.x;
    let sr = tid >> 2u;
    let kg = tid & 3u;
    let ws = lid.y * 16u;
    // a_j: the token lx + 16 j, one lane per row of W
    var a0 = vec4<f32>(0.0);
    var a1 = vec4<f32>(0.0);
    var a2 = vec4<f32>(0.0);
    var a3 = vec4<f32>(0.0);
    for (var k0 = 0u; k0 < kk; k0 = k0 + 16u) {
        var wv = vec4<f32>(0.0);
        var xv = vec4<f32>(0.0);
        if (k0 + kg * 4u < kk) {
            if (row0 + sr < n) { wv = w[((row0 + sr) * kk + k0) / 4u + kg]; }
            if (tok0 + sr < t) { xv = x[((tok0 + sr) * kk + k0) / 4u + kg]; }
        }
        wt[tid] = wv;
        xt[kg * 64u + sr] = xv;
        workgroupBarrier();
@STEP@
        workgroupBarrier();
    }
    let o0 = row0 + lid.y * 4u;
    if (o0 >= n) { return; }
    let nq = n / 4u;
    let oq = o0 / 4u;
    let rq = p[3] / 4u;
    let t0 = tok0 + lid.x;
    var l0 = vec4<f32>(0.0);
    var l1 = vec4<f32>(0.0);
    var l2 = vec4<f32>(0.0);
    var l3 = vec4<f32>(0.0);
    for (var r = 0u; r < rq; r = r + 1u) {
        let b0 = bt[4u * r * nq + oq];
        let b1 = bt[(4u * r + 1u) * nq + oq];
        let b2 = bt[(4u * r + 2u) * nq + oq];
        let b3 = bt[(4u * r + 3u) * nq + oq];
        // a token past the batch reads a value nobody uses (it is not written below)
        let h0 = h[t0 * rq + r];
        let h1 = h[(t0 + 16u) * rq + r];
        let h2 = h[(t0 + 32u) * rq + r];
        let h3 = h[(t0 + 48u) * rq + r];
        l0 = l0 + h0.x * b0 + h0.y * b1 + h0.z * b2 + h0.w * b3;
        l1 = l1 + h1.x * b0 + h1.y * b1 + h1.z * b2 + h1.w * b3;
        l2 = l2 + h2.x * b0 + h2.y * b1 + h2.z * b2 + h2.w * b3;
        l3 = l3 + h3.x * b0 + h3.y * b1 + h3.z * b2 + h3.w * b3;
    }
    let scale = bitcast<f32>(p[4]);
    var acc = array<vec4<f32>, 4>(a0, a1, a2, a3);
    var low = array<vec4<f32>, 4>(l0, l1, l2, l3);
    for (var j = 0u; j < 4u; j = j + 1u) {
        let tj = t0 + 16u * j;
        if (tj < t) {
            var v = acc[j];
            if (p[5] != 0u) { v = v + bias[oq]; }
            if (rq != 0u) { v = v + scale * low[j]; }
            y[tj * nq + oq] = v;
        }
    }
}
