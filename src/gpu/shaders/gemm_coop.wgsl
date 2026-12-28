// Batched matrix product for prefill with the MATRIX INSTRUCTIONS of the GPU (round a69): cooperative matrices of 8 x 8 f32, which wgpu 30 offers on
// Apple GPUs of the M1 family and later (`simdgroup_float8x8` of Metal). One subgroup of 32 threads multiplies two 8 x 8 matrices in one instruction.
// Tile: 64 weight rows x 64 tokens, 16 columns per step, workgroup of 256 threads = 8 subgroups of 32. Subgroup s owns the rows 8 s .. 8 s + 7 and
// all 64 tokens (eight result matrices c0..c7). The shared memory holds the DEQUANTIZED weights (f32) and the activations, both row by row:
//   wt[row * 16 + k], xt[token * 16 + k], ot[row * 64 + token].
// @LA@, @LB@ and @ST@ are the load of A = W (rows x k), of B = X transposed (k x tokens) and the store of C (rows x tokens). The function with the T
// reads row-major memory. `coop` uses T for A and C and none for B; `coop_t` the opposite, in case an adapter has the other convention: the
// proof on small data refuses the wrong one.
// Another number of subgroups than 8 writes nothing: the proof then sees the poison value and refuses the kernel. The check is at the end
// because naga refuses matrix instructions after a `return` that depends on a value it does not know to be the same for the whole workgroup.
// Every shared value is an f32 written by one thread before anybody reads it, so the host turns the implicit clear off.
// p, tp, gq(), gs() and dec() are those of gemm_fast.wgsl.
@group(0) @binding(@X@) var<storage, read> xin: array<vec4<f32>>;
@group(0) @binding(@Y@) var<storage, read_write> yout: array<f32>;
@group(0) @binding(@P@) var<storage, read> p: array<u32>;
@group(0) @binding(@T@) var<storage, read> tp: array<u32>;

alias CA = coop_mat8x8<f32, A>;
alias CB = coop_mat8x8<f32, B>;
alias CC = coop_mat8x8<f32, C>;
const TM: u32 = 64u;
const TN: u32 = 64u;
const KC: u32 = 16u;
var<workgroup> wt: array<f32, 1024>;
var<workgroup> xt: array<f32, 1024>;
var<workgroup> ot: array<f32, 4096>;

// one dimension: naga refuses `subgroup_id` in a workgroup of two
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) tid: u32, @builtin(workgroup_id) wid: vec3<u32>, @builtin(subgroup_id) sgid: u32, @builtin(num_subgroups) nsg: u32) {
    let n_tok = tp[0];
    let tok0 = wid.y * TN;
    if (tok0 >= n_tok) { return; }
    let rows = p[1];
    let cols = p[2];
    let row0 = wid.x * TM;
    if (row0 >= rows) { return; }
    let sr = tid >> 2u;
    let kg = tid & 3u;
    let at = tid * 4u;
    // the result matrices start from zeros in the shared memory
    ot[tid] = 0.0;
    workgroupBarrier();
@INIT@
    let sg = min(sgid, 7u);
    let wa = sg * 128u;
    for (var k0 = 0u; k0 < cols; k0 = k0 + KC) {
        var wv = vec4<f32>(0.0);
        if (row0 + sr < rows) {
            let s = gs(row0 + sr, k0);
            wv = dec(gq(row0 + sr, k0 + kg * 4u)) * s.x + vec4<f32>(s.y);
        }
        wt[at] = wv.x;
        wt[at + 1u] = wv.y;
        wt[at + 2u] = wv.z;
        wt[at + 3u] = wv.w;
        var xv = vec4<f32>(0.0);
        if (tok0 + sr < n_tok) { xv = xin[((tok0 + sr) * cols + k0) / 4u + kg]; }
        xt[at] = xv.x;
        xt[at + 1u] = xv.y;
        xt[at + 2u] = xv.z;
        xt[at + 3u] = xv.w;
        workgroupBarrier();
        let a0 = @LA@<CA>(&wt[wa], 16u);
        let a1 = @LA@<CA>(&wt[wa + 8u], 16u);
@STEP@
        workgroupBarrier();
    }
    let oa = sg * 512u;
@STORE@
    workgroupBarrier();
    let m_total = p[4];
    let base = p[0];
    for (var i = 0u; i < 4u; i = i + 1u) {
        let r = (tid >> 4u) * 4u + i;
        for (var j = 0u; j < 4u; j = j + 1u) {
            let t = (tid & 15u) + 16u * j;
            if (nsg == 8u && row0 + r < rows && tok0 + t < n_tok) { yout[(tok0 + t) * m_total + base + row0 + r] = ot[r * 64u + t]; }
        }
    }
}
