// Batched matrix product for prefill, the FAST family (round a68): the same tile idea as gemm_main.wgsl, but
// - the shared tile holds the EXACT integer quants of the format (four signed bytes in one u32, or a vec4 of f32 or f16), never the dequantized
//   weight, and the scale is applied once per 16 columns: fewer bytes in shared memory, one multiplication by the scale instead of 16;
// - formats with a minimum (Q4_1, Q5_1, Q4_K, Q5_K) add `min * sum(x)` once per 16 columns;
// - the activations are read as whole vec4 (every format's column count is a multiple of 4);
// - the tile may be 128 rows high (workgroup 16 x 32) where the adapter allows 512 threads.
// Activations and accumulators stay f32 (D64), except in the bench-only variant `f16x`. Every shared value is written, WHOLE, by one thread
// before anybody reads it (D517), so the host turns the implicit clear of the workgroup memory off.
// Host markers: @X@ @Y@ @P@ @T@ binding numbers, @TM@ rows per tile, @WY@ = TM / 4 threads in y, @WN@ = TM * 4 shared words, @STEP@ the four
// column groups written out, @APPLY@ the scale and minimum. The decoder section before this text defines RQ, RQ0, gq() and gs(); the types
// WS, XS, AT and enc(), dec(), encx(), decx() come from the variant. p and tp are those of gemm_main.wgsl.
@group(0) @binding(@X@) var<storage, read> xin: array<vec4<f32>>;
@group(0) @binding(@Y@) var<storage, read_write> yout: array<f32>;
@group(0) @binding(@P@) var<storage, read> p: array<u32>;
@group(0) @binding(@T@) var<storage, read> tp: array<u32>;

const TM: u32 = @TM@u;
const TN: u32 = 64u;
const KC: u32 = 16u;
// wt[row * 4 + g] = the quants of columns 4 g .. 4 g + 3 of a row; xt[g * 64 + token] = the activations of the same columns of a token;
// sm[row] = the scale and the minimum of the 16 columns of the step
var<workgroup> wt: array<WS, @WN@>;
var<workgroup> xt: array<XS, 256>;
var<workgroup> sm: array<vec2<f32>, @TM@>;

@compute @workgroup_size(16, @WY@)
fn main(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>) {
    let n_tok = tp[0];
    let tok0 = wid.y * TN;
    if (tok0 >= n_tok) { return; }
    let rows = p[1];
    let cols = p[2];
    let row0 = wid.x * TM;
    if (row0 >= rows) { return; }
    let tid = lid.y * 16u + lid.x;
    let sr = tid >> 2u;
    let kg = tid & 3u;
    let ws = lid.y * 16u;
    let rs = lid.y * 4u;
    var a0 = vec4<f32>(0.0);
    var a1 = vec4<f32>(0.0);
    var a2 = vec4<f32>(0.0);
    var a3 = vec4<f32>(0.0);
    for (var k0 = 0u; k0 < cols; k0 = k0 + KC) {
        var q = RQ0;
        var sv = vec2<f32>(0.0, 0.0);
        if (row0 + sr < rows) {
            q = gq(row0 + sr, k0 + kg * 4u);
            if (kg == 0u) { sv = gs(row0 + sr, k0); }
        }
        wt[tid] = enc(q);
        if (kg == 0u) { sm[sr] = sv; }
        if (sr < TN) {
            var xv = vec4<f32>(0.0);
            if (tok0 + sr < n_tok) { xv = xin[((tok0 + sr) * cols + k0) / 4u + kg]; }
            xt[kg * 64u + sr] = encx(xv);
        }
        workgroupBarrier();
        var q0 = vec4<f32>(0.0);
        var q1 = vec4<f32>(0.0);
        var q2 = vec4<f32>(0.0);
        var q3 = vec4<f32>(0.0);
        var sx = vec4<f32>(0.0);
@STEP@
@APPLY@
        workgroupBarrier();
    }
    let m_total = p[4];
    let base = p[0];
    var res = array<vec4<f32>, 4>(a0, a1, a2, a3);
    for (var i = 0u; i < 4u; i = i + 1u) {
        let r = row0 + rs + i;
        let v = res[i];
        for (var j = 0u; j < 4u; j = j + 1u) {
            let t = tok0 + lid.x + 16u * j;
            if (r < rows && t < n_tok) { yout[t * m_total + base + r] = v[j]; }
        }
    }
}
