// Cross-entropy with the answer mask over a block of logits [P, V]: one workgroup per position. For a masked-in position (mask = 1):
// loss = log(sum exp(l - max)) + max - l[target]; dl[i] = (exp(l[i] - max) / sum - (i == target)) / n_counted. A masked-out position gets loss 0
// and dl = 0. The maximum and the sum use 256 lanes (strided, in order) and a halving tree, the order of `mirror::ce_masked`.
// p = [P, V, n_counted]. tg and mask are u32 arrays.
@group(0) @binding(0) var<storage, read> logits: array<f32>;
@group(0) @binding(1) var<storage, read> tg: array<u32>;
@group(0) @binding(2) var<storage, read> mask: array<u32>;
@group(0) @binding(3) var<storage, read_write> loss: array<f32>;
@group(0) @binding(4) var<storage, read_write> dl: array<f32>;
@group(0) @binding(5) var<storage, read> p: array<u32>;

var<workgroup> scratch: array<f32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let row = wid.y * nwg.x + wid.x;
    let vv = p[1];
    if (row >= p[0]) { return; }
    let base = row * vv;
    if (mask[row] == 0u) {
        var z = lid.x;
        loop {
            if (z >= vv) { break; }
            dl[base + z] = 0.0;
            z = z + 256u;
        }
        if (lid.x == 0u) { loss[row] = 0.0; }
        return;
    }
    var mpart = -3.0e38;
    var i = lid.x;
    loop {
        if (i >= vv) { break; }
        let l = logits[base + i];
        if (l > mpart) { mpart = l; }
        i = i + 256u;
    }
    scratch[lid.x] = mpart;
    workgroupBarrier();
    var s = 128u;
    loop {
        if (s == 0u) { break; }
        if (lid.x < s) {
            if (scratch[lid.x + s] > scratch[lid.x]) { scratch[lid.x] = scratch[lid.x + s]; }
        }
        workgroupBarrier();
        s = s >> 1u;
    }
    let mx = scratch[0];
    workgroupBarrier();
    var spart = 0.0;
    i = lid.x;
    loop {
        if (i >= vv) { break; }
        spart = spart + exp(logits[base + i] - mx);
        i = i + 256u;
    }
    scratch[lid.x] = spart;
    workgroupBarrier();
    s = 128u;
    loop {
        if (s == 0u) { break; }
        if (lid.x < s) {
            scratch[lid.x] = scratch[lid.x] + scratch[lid.x + s];
        }
        workgroupBarrier();
        s = s >> 1u;
    }
    let sum = scratch[0];
    let tgt = tg[row];
    let nc = f32(p[2]);
    if (lid.x == 0u) { loss[row] = log(sum) + mx - logits[base + tgt]; }
    i = lid.x;
    loop {
        if (i >= vv) { break; }
        var oh = 0.0;
        if (i == tgt) { oh = 1.0; }
        dl[base + i] = (exp(logits[base + i] - mx) / sum - oh) / nc;
        i = i + 256u;
    }
}
