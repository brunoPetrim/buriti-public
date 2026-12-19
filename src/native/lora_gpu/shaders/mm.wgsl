// LoRA trainer on the GPU (A25-LORAGPU): tiled f32 matrix product, 16 x 16 tiles in shared memory, one output element per invocation.
// p = [mode, m, n, k, alpha as f32 bits, acc]. C is [m, n] row-major. Every output is the sum over k in ASCENDING order (tiles in order, 16 values
// in order inside a tile, zero padding past k adds exact zeros), the same order as `mirror::mm`.
//   mode 0 (NT): C = alpha * A[m,k] . B[n,k]^T      mode 1 (NN): C = alpha * A[m,k] . B[k,n]      mode 2 (TN): C = alpha * A[k,m]^T . B[k,n]
// acc = 1: C = C + alpha * sum, else C = alpha * sum. Dispatch: x = ceil(n / 16), y = ceil(m / 16).
// Shared tiles: ta[row_local * 16 + k_local], tb[k_local * 16 + col_local]. The loads are arranged so that neighbouring invocations read neighbouring
// addresses whatever the mode (the transposed operands are loaded transposed).
@group(0) @binding(0) var<storage, read> a: array<f32>;
@group(0) @binding(1) var<storage, read> b: array<f32>;
@group(0) @binding(2) var<storage, read_write> c: array<f32>;
@group(0) @binding(3) var<storage, read> p: array<u32>;

var<workgroup> ta: array<f32, 256>;
var<workgroup> tb: array<f32, 256>;

@compute @workgroup_size(16, 16)
fn main(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>) {
    let mode = p[0];
    let m = p[1];
    let n = p[2];
    let kk = p[3];
    let alpha = bitcast<f32>(p[4]);
    let acc = p[5];
    let row0 = wid.y * 16u;
    let col0 = wid.x * 16u;
    let row = row0 + lid.y;
    let col = col0 + lid.x;
    var s = 0.0;
    var k0 = 0u;
    loop {
        if (k0 >= kk) { break; }
        // the A tile
        var av = 0.0;
        if (mode == 2u) {
            // A is [k, m]: lid.x walks the rows (m), lid.y the k values
            let r = row0 + lid.x;
            let kq = k0 + lid.y;
            if (r < m && kq < kk) { av = a[kq * m + r]; }
            ta[lid.x * 16u + lid.y] = av;
        } else {
            let kq = k0 + lid.x;
            if (row < m && kq < kk) { av = a[row * kk + kq]; }
            ta[lid.y * 16u + lid.x] = av;
        }
        // the B tile
        var bv = 0.0;
        if (mode == 0u) {
            // B is [n, k]: lid.x walks the k values, lid.y the columns (n)
            let cc = col0 + lid.y;
            let kq = k0 + lid.x;
            if (cc < n && kq < kk) { bv = b[cc * kk + kq]; }
            tb[lid.x * 16u + lid.y] = bv;
        } else {
            let kq = k0 + lid.y;
            if (col < n && kq < kk) { bv = b[kq * n + col]; }
            tb[lid.y * 16u + lid.x] = bv;
        }
        workgroupBarrier();
        for (var i = 0u; i < 16u; i = i + 1u) {
            s = s + ta[lid.y * 16u + i] * tb[i * 16u + lid.x];
        }
        workgroupBarrier();
        k0 = k0 + 16u;
    }
    if (row < m && col < n) {
        let idx = row * n + col;
        if (acc != 0u) { c[idx] = c[idx] + alpha * s; } else { c[idx] = alpha * s; }
    }
}
