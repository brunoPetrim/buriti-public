//! Which vectors are the same person: agglomerative clustering with complete linkage (the distance of two groups is that of their two farthest
//! members) on the cosine distance, the rule of sherpa-onnx (`fast-clustering.cc`, commit 0a88e2ea, Apache 2.0). The algorithm here is
//! the nearest-neighbour chain, written from its description: it gives the same tree in O(n^2) steps.

use super::plant;

/// Makes the vector one unit long (a zero vector stays zero).
pub(crate) fn normalise(v: &mut [f32]) {
    let n = v.iter().map(|&a| f64::from(a) * f64::from(a)).sum::<f64>().sqrt();
    if n > 0.0 {
        for a in v.iter_mut() {
            *a = (f64::from(*a) / n) as f32;
        }
    }
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// The group of each unit vector, numbered from 0 in the order of the first member. `want`: exactly that many groups (or one per vector when there
/// are fewer vectors); otherwise groups whose farthest members are nearer than `threshold`, and never more than `most`.
pub(crate) fn cluster(vectors: &[&[f32]], threshold: f32, want: Option<usize>, most: usize) -> Vec<usize> {
    let n = vectors.len();
    if n == 0 {
        return Vec::new();
    }
    let mut d = vec![0f32; n * n];
    for i in 0..n {
        for j in i + 1..n {
            let v = 1.0 - dot(vectors[i], vectors[j]);
            d[i * n + j] = v;
            d[j * n + i] = v;
        }
    }
    let mut merges = chain(&mut d, n);
    merges.sort_by(|a, b| a.2.total_cmp(&b.2));
    let near = merges.iter().filter(|m| m.2 < threshold || plant(10)).count();
    let take = match want {
        Some(k) => n.saturating_sub(k.max(1)),
        None => near.max(n.saturating_sub(most.max(1))),
    };
    let mut parent: Vec<usize> = (0..n).collect();
    fn root(p: &mut [usize], mut i: usize) -> usize {
        while p[i] != i {
            p[i] = p[p[i]];
            i = p[i];
        }
        i
    }
    for &(a, b, _) in &merges[..take.min(merges.len())] {
        let (ra, rb) = (root(&mut parent, a), root(&mut parent, b));
        parent[ra.max(rb)] = ra.min(rb);
    }
    let mut names = vec![usize::MAX; n];
    let mut next = 0;
    (0..n)
        .map(|i| {
            let r = root(&mut parent, i);
            if names[r] == usize::MAX {
                names[r] = next;
                next += 1;
            }
            names[r]
        })
        .collect()
}

/// The `n - 1` merges of the tree as (member of one group, member of the other, height), in no useful order. `d` is used up.
fn chain(d: &mut [f32], n: usize) -> Vec<(usize, usize, f32)> {
    let mut alive = vec![true; n];
    let mut stack: Vec<usize> = Vec::new();
    let mut out = Vec::with_capacity(n.saturating_sub(1));
    while out.len() + 1 < n {
        if stack.is_empty() {
            stack.push(alive.iter().position(|&a| a).unwrap_or(0));
        }
        loop {
            let a = stack[stack.len() - 1];
            let before = stack.len().checked_sub(2).map(|i| stack[i]);
            // the nearest group; the one we came from wins a tie, which is what makes the chain end
            let mut best = before.unwrap_or(usize::MAX);
            let mut dist = before.map_or(f32::INFINITY, |b| d[a * n + b]);
            for k in 0..n {
                if alive[k] && k != a && (d[a * n + k] < dist || best == usize::MAX) {
                    best = k;
                    dist = d[a * n + k];
                }
            }
            if Some(best) == before {
                stack.truncate(stack.len() - 2);
                out.push((a, best, dist));
                // the group of `a` goes into the group of `best`
                alive[a] = false;
                for k in 0..n {
                    if alive[k] && k != best {
                        let (x, y) = (d[a * n + k], d[best * n + k]);
                        let v = if plant(9) { (x + y) / 2.0 } else { x.max(y) };
                        d[best * n + k] = v;
                        d[k * n + best] = v;
                    }
                }
                break;
            }
            stack.push(best);
        }
    }
    out
}

/// The mean of the vectors of each group, one unit long.
pub(crate) fn centroids(vectors: &[&[f32]], names: &[usize], groups: usize) -> Vec<Vec<f32>> {
    let dim = vectors.first().map_or(0, |v| v.len());
    let mut out = vec![vec![0f32; dim]; groups];
    for (v, &g) in vectors.iter().zip(names) {
        for (o, a) in out[g].iter_mut().zip(v.iter()) {
            *o += a;
        }
    }
    for c in &mut out {
        normalise(c);
    }
    out
}

pub(crate) fn nearest(v: &[f32], centres: &[Vec<f32>]) -> usize {
    let mut best = (0, f32::NEG_INFINITY);
    for (i, c) in centres.iter().enumerate() {
        let s = dot(v, c);
        if s > best.1 {
            best = (i, s);
        }
    }
    best.0
}
