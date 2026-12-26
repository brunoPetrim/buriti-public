// Batched matrix product for prefill (task G9): Y[t][r] = sum_c W[r][c] * X[t][c] for the rows of ONE chunk of an uploaded
// matrix and T tokens at once. The weights are decoded by the format's own decoder section of gather_decoders.wgsl
// (`weight(lrow, c)`, the same code the embedding gather uses, so one decoder serves all ten formats); the decoded
// values are staged in shared memory once per tile and reused by every token of the tile, so the cost of decoding is
// divided by the number of tokens (64).
// Tile: 64 weight rows x 64 tokens, K walked in steps of 16 columns (every format's column count is a multiple of 32).
// Workgroup 16 x 16 threads, each thread owns a 4 x 4 block of the tile: rows 4 ty + i and tokens tx + 16 j (the tokens interleaved, so
// the 16 lanes of a row read 16 consecutive vectors of shared memory). A shared vector holds FOUR CONSECUTIVE COLUMNS of one row (or of
// one token) and is written WHOLE by ONE thread. That is a rule, not a detail: writing one component of a shared vector may rewrite the
// whole vector (the WGSL specification allows it), so four threads that each write one component of the same vector lose values. The
// version before 2026-12-26 did that: right on Vulkan (NVIDIA), wrong on Metal (error 0.22 of the sum on the CI Mac, ROADMAP 105).
// 64 multiply-adds per 8 shared vector reads. Rows or tokens beyond the matrix or the batch are staged as zero and not written.
// `tp[0]` = number of tokens T of this call (the grid is sized for the capacity; workgroups whose first token is >= T leave at
// once, before any barrier, uniformly).
// p = [chunk_start, chunk_rows, cols, blocks per row, rows of the whole matrix, 0, 0, 0].
// Output layout: Y[t * m_total + chunk_start + r] (token-major, the layout the elementwise kernels expect).
// The markers @X@, @Y@, @P@, @T@ are the binding numbers after the weight buffers, filled in by the host.
@group(0) @binding(@X@) var<storage, read> xin: array<f32>;
@group(0) @binding(@Y@) var<storage, read_write> yout: array<f32>;
@group(0) @binding(@P@) var<storage, read> p: array<u32>;
@group(0) @binding(@T@) var<storage, read> tp: array<u32>;

fn byte_of(word: u32, k: u32) -> u32 {
    return (word << (24u - 8u * k)) >> 24u;
}
fn sbyte_of(word: u32, k: u32) -> i32 {
    return bitcast<i32>(word << (24u - 8u * k)) >> 24u;
}
// the f16 at the low (hi = false) or high half of a word
fn half_pair(word: u32, hi: bool) -> f32 {
    let v = unpack2x16float(word);
    return select(v.x, v.y, hi);
}

const TM: u32 = 64u;
const TN: u32 = 64u;
const KC: u32 = 16u;
// wt[row * 4 + g] = the weights of columns 4 g .. 4 g + 3 of a row; xt[g * 64 + token] = the activations of the same columns of a token
var<workgroup> wt: array<vec4<f32>, 256>;
var<workgroup> xt: array<vec4<f32>, 256>;

@compute @workgroup_size(16, 16)
fn main(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>) {
    let n_tok = tp[0];
    let tok0 = wid.y * TN;
    if (tok0 >= n_tok) { return; }
    let rows = p[1];
    let cols = p[2];
    let row0 = wid.x * TM;
    if (row0 >= rows) { return; }
    let tid = lid.y * 16u + lid.x;
    var acc: array<f32, 16>;
    for (var i = 0u; i < 16u; i = i + 1u) { acc[i] = 0.0; }
    // staging: thread tid takes row (and token) sr = tid / 4 and the four consecutive columns kq .. kq + 3 (kq = 4 * (tid % 4)) of the 16 of
    // this step, so the decoder works on four weights at once (one word of quants, one scale) and each thread writes whole vectors
    let sr = tid >> 2u;
    let kg = tid & 3u;
    let kq = kg * 4u;
    for (var k0 = 0u; k0 < cols; k0 = k0 + KC) {
        var wv = vec4<f32>(0.0, 0.0, 0.0, 0.0);
        if (row0 + sr < rows) { wv = weight4(row0 + sr, k0 + kq); }
        wt[tid] = wv;
        var xv = vec4<f32>(0.0, 0.0, 0.0, 0.0);
        if (tok0 + sr < n_tok) {
            let xb = (tok0 + sr) * cols + k0 + kq;
            xv = vec4<f32>(xin[xb], xin[xb + 1u], xin[xb + 2u], xin[xb + 3u]);
        }
        xt[kg * 64u + sr] = xv;
        workgroupBarrier();
        for (var g = 0u; g < 4u; g = g + 1u) {
            let ws = lid.y * 16u + g;
            let xs = g * 64u + lid.x;
            let w0 = wt[ws];
            let w1 = wt[ws + 4u];
            let w2 = wt[ws + 8u];
            let w3 = wt[ws + 12u];
            let x0 = xt[xs];
            let x1 = xt[xs + 16u];
            let x2 = xt[xs + 32u];
            let x3 = xt[xs + 48u];
            acc[0] = acc[0] + dot(w0, x0);
            acc[1] = acc[1] + dot(w0, x1);
            acc[2] = acc[2] + dot(w0, x2);
            acc[3] = acc[3] + dot(w0, x3);
            acc[4] = acc[4] + dot(w1, x0);
            acc[5] = acc[5] + dot(w1, x1);
            acc[6] = acc[6] + dot(w1, x2);
            acc[7] = acc[7] + dot(w1, x3);
            acc[8] = acc[8] + dot(w2, x0);
            acc[9] = acc[9] + dot(w2, x1);
            acc[10] = acc[10] + dot(w2, x2);
            acc[11] = acc[11] + dot(w2, x3);
            acc[12] = acc[12] + dot(w3, x0);
            acc[13] = acc[13] + dot(w3, x1);
            acc[14] = acc[14] + dot(w3, x2);
            acc[15] = acc[15] + dot(w3, x3);
        }
        workgroupBarrier();
    }
    let m_total = p[4];
    let base = p[0];
    for (var i = 0u; i < 4u; i = i + 1u) {
        let r = row0 + lid.y * 4u + i;
        for (var j = 0u; j < 4u; j = j + 1u) {
            let t = tok0 + lid.x + 16u * j;
            if (r < rows && t < n_tok) { yout[t * m_total + base + r] = acc[i * 4u + j]; }
        }
    }
}
