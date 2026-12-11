// MoE grouped prefill (mB), step 1: for every expert, the slots (token * k + j) that chose it, in slot order (token ascending), and
// how many there are. One thread per expert scans all live slots (T * k is a few hundred).
// io: sel (read), cnt (read; cnt[1] = live slots), lists (n_expert * cap u32, write), counts (n_expert u32, write), p = [n_expert, cap, 0, 0].
@group(0) @binding(0) var<storage, read> sel: array<u32>;
@group(0) @binding(1) var<storage, read> cnt: array<u32>;
@group(0) @binding(2) var<storage, read_write> lists: array<u32>;
@group(0) @binding(3) var<storage, read_write> counts: array<u32>;
@group(0) @binding(4) var<storage, read> p: array<u32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let e = gid.x;
    if (e >= p[0]) { return; }
    var n = 0u;
    for (var s = 0u; s < cnt[1]; s = s + 1u) {
        if (sel[s] == e) {
            lists[e * p[1] + n] = s;
            n = n + 1u;
        }
    }
    counts[e] = n;
}
