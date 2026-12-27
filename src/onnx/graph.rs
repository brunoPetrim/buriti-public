//! The graph the executor runs: nodes in a valid order, initializers, inputs, outputs and the plan to free values (fork T1a).
//! a41 (Canora): sub-graphs (the bodies of Loop and If) are checked and ordered here, a node also depends on the outer values its
//! sub-graphs read by name, and an Identity of a weight is folded into the weight (no copy).

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, HashSet};

use super::a40_onnx_plant;
use super::a41_canora_plant;
use super::fp16::F32Cache;
use super::proto::{AttrVal, GraphProto, ModelProto, NodeProto};
use super::tensor::R;
use super::types::{IoSpec, Tensor};

/// One operator call (the node of the file is the node the executor runs, sub-graphs included).
pub(crate) type Node = NodeProto;

impl NodeProto {
    pub(crate) fn attr(&self, name: &str) -> Option<&AttrVal> {
        self.attrs.iter().find(|a| a.name == name).map(|a| &a.val)
    }

    fn bad(&self, name: &str, want: &str) -> String {
        format!("onnx: attribute {name} of {} must be {want}", self.op)
    }

    pub(crate) fn int(&self, name: &str, default: i64) -> R<i64> {
        match self.attr(name) {
            None => Ok(default),
            Some(AttrVal::Int(v)) => Ok(*v),
            Some(_) => Err(self.bad(name, "an integer")),
        }
    }

    pub(crate) fn float(&self, name: &str, default: f32) -> R<f32> {
        match self.attr(name) {
            None => Ok(default),
            Some(AttrVal::Float(v)) => Ok(*v),
            Some(_) => Err(self.bad(name, "a float")),
        }
    }

    pub(crate) fn ints(&self, name: &str) -> R<Option<Vec<i64>>> {
        match self.attr(name) {
            None => Ok(None),
            Some(AttrVal::Ints(v)) => Ok(Some(v.clone())),
            Some(_) => Err(self.bad(name, "a list of integers")),
        }
    }

    pub(crate) fn string(&self, name: &str, default: &str) -> R<String> {
        match self.attr(name) {
            None => Ok(default.to_string()),
            Some(AttrVal::Str(v)) => String::from_utf8(v.clone()).map_err(|_| self.bad(name, "text")),
            Some(_) => Err(self.bad(name, "a string")),
        }
    }

    pub(crate) fn strings(&self, name: &str) -> R<Option<Vec<String>>> {
        match self.attr(name) {
            None => Ok(None),
            Some(AttrVal::Strs(v)) => {
                let mut out = Vec::new();
                for s in v {
                    out.push(String::from_utf8(s.clone()).map_err(|_| self.bad(name, "text"))?);
                }
                Ok(Some(out))
            }
            Some(_) => Err(self.bad(name, "a list of strings")),
        }
    }

    pub(crate) fn tensor_attr(&self, name: &str) -> R<Option<&Tensor>> {
        match self.attr(name) {
            None => Ok(None),
            Some(AttrVal::Tensor(t)) => Ok(Some(t)),
            Some(_) => Err(self.bad(name, "a tensor")),
        }
    }

    /// A graph attribute (the body of a Loop, a branch of an If).
    pub(crate) fn graph_attr(&self, name: &str) -> R<Option<&GraphProto>> {
        match self.attr(name) {
            None => Ok(None),
            Some(AttrVal::Graph(g)) => Ok(Some(g)),
            Some(_) => Err(self.bad(name, "a graph")),
        }
    }
}

/// A loaded graph, ready to run.
pub(crate) struct Graph {
    /// Topologically sorted.
    pub nodes: Vec<Node>,
    /// For each node (in the sorted order): the values that nobody needs after it.
    pub free_after: Vec<Vec<String>>,
    pub inits: HashMap<String, Tensor>,
    /// The inputs that are not initializers.
    pub inputs: Vec<IoSpec>,
    pub outputs: Vec<IoSpec>,
    /// Version of the default operator set.
    pub opset: i64,
    /// The float32 views of the float16 initializers (made on first use).
    pub f32_cache: F32Cache,
    /// Float16 values are computed AND kept in float32 (see `Session::compute_in_f32`).
    pub wide: bool,
}

fn is_default_domain(d: &str) -> bool {
    d.is_empty() || d == "ai.onnx"
}

impl Graph {
    pub(crate) fn from_model(m: ModelProto) -> R<Graph> {
        let mut opset: Option<i64> = None;
        for (d, v) in &m.opsets {
            if is_default_domain(d) {
                opset = Some(*v);
            }
        }
        let opset = opset.ok_or_else(|| "onnx: the model has no ai.onnx opset import".to_string())?;
        let g = m.graph;

        let mut inits: HashMap<String, Tensor> = HashMap::new();
        for (name, t) in g.initializers {
            if name.is_empty() {
                return Err("onnx: an initializer has no name".to_string());
            }
            if inits.insert(name.clone(), t).is_some() {
                return Err(format!("onnx: initializer {name} is defined more than once"));
            }
        }
        let inputs: Vec<IoSpec> = g.inputs.into_iter().filter(|i| !inits.contains_key(&i.name)).collect();
        let outputs = g.outputs;
        let mut gnodes: Vec<Node> = g.nodes;

        // an Identity of an initializer (or of another such Identity) is only another name for the weight: no copy of it is made
        fold_identity_aliases(&mut gnodes, &inits, &outputs);

        // operators this interpreter cannot run (sub-graphs included): ONE error that lists them all
        let mut bad: Vec<String> = Vec::new();
        collect_unsupported(&gnodes, &m.opsets, opset, &mut bad);
        if !bad.is_empty() {
            return Err(if bad.len() == 1 { format!("onnx: unsupported operator {}", bad[0]) } else { format!("onnx: unsupported operators {}", bad.join(", ")) });
        }
        // the structure of every Loop and If, and the order of the nodes of every sub-graph
        for node in gnodes.iter_mut() {
            prepare_node(node)?;
        }

        // a node needs its own inputs and the outer values its sub-graphs read by name
        let deps: Vec<Vec<String>> = gnodes.iter().map(all_inputs).collect();

        let n = gnodes.len();
        let input_names: HashSet<&str> = inputs.iter().map(|i| i.name.as_str()).collect();
        let mut produced_by: HashMap<&str, usize> = HashMap::new();
        for (i, node) in gnodes.iter().enumerate() {
            for o in &node.outputs {
                if o.is_empty() {
                    continue;
                }
                if inits.contains_key(o) || input_names.contains(o.as_str()) || produced_by.insert(o.as_str(), i).is_some() {
                    return Err(format!("onnx: value {o} is defined more than once"));
                }
            }
        }

        // edges
        let mut indeg = vec![0usize; n];
        let mut users: Vec<Vec<usize>> = vec![Vec::new(); n];
        for (i, node) in gnodes.iter().enumerate() {
            let mut seen: HashSet<&str> = HashSet::new();
            for inp in &deps[i] {
                if inp.is_empty() || !seen.insert(inp.as_str()) {
                    continue;
                }
                if inits.contains_key(inp) || input_names.contains(inp.as_str()) {
                    continue;
                }
                match produced_by.get(inp.as_str()) {
                    Some(&p) => {
                        if p == i {
                            return Err(format!("onnx: node {i} ({}) reads its own output {inp}", node.op));
                        }
                        indeg[i] += 1;
                        users[p].push(i);
                    }
                    None => return Err(format!("onnx: input {inp} of node {i} ({}) has no source", node.op)),
                }
            }
        }
        for o in &outputs {
            if !(inits.contains_key(&o.name) || input_names.contains(o.name.as_str()) || produced_by.contains_key(o.name.as_str())) {
                return Err(format!("onnx: graph output {} is not produced by any node", o.name));
            }
        }

        // topological order (a stable Kahn: the smallest original index first)
        let order: Vec<usize> = if a40_onnx_plant(11) {
            (0..n).collect()
        } else {
            let mut heap: BinaryHeap<Reverse<usize>> = BinaryHeap::new();
            for (i, &d) in indeg.iter().enumerate() {
                if d == 0 {
                    heap.push(Reverse(i));
                }
            }
            let mut order = Vec::with_capacity(n);
            while let Some(Reverse(i)) = heap.pop() {
                order.push(i);
                for &u in &users[i] {
                    indeg[u] -= 1;
                    if indeg[u] == 0 {
                        heap.push(Reverse(u));
                    }
                }
            }
            if order.len() != n {
                return Err("onnx: the graph has a cycle".to_string());
            }
            order
        };

        let mut slots: Vec<Option<Node>> = gnodes.into_iter().map(Some).collect();
        let mut nodes: Vec<Node> = Vec::with_capacity(n);
        for &i in &order {
            nodes.push(slots[i].take().ok_or_else(|| "onnx: internal error while ordering the graph".to_string())?);
        }

        // when can each value be dropped
        let out_names: HashSet<&str> = outputs.iter().map(|o| o.name.as_str()).collect();
        let sorted_deps: Vec<&Vec<String>> = order.iter().map(|&i| &deps[i]).collect();
        let mut last_use: HashMap<&str, usize> = HashMap::new();
        for (pos, d) in sorted_deps.iter().enumerate() {
            for inp in d.iter() {
                if !inp.is_empty() {
                    last_use.insert(inp.as_str(), pos);
                }
            }
        }
        let mut free_after: Vec<Vec<String>> = vec![Vec::new(); nodes.len()];
        for (pos, node) in nodes.iter().enumerate() {
            let mut seen: HashSet<&str> = HashSet::new();
            for inp in sorted_deps[pos].iter() {
                if inp.is_empty() || !seen.insert(inp.as_str()) {
                    continue;
                }
                if last_use.get(inp.as_str()) == Some(&pos) && !inits.contains_key(inp) && !out_names.contains(inp.as_str()) {
                    free_after[pos].push(inp.clone());
                }
            }
            for o in &node.outputs {
                if !o.is_empty() && !last_use.contains_key(o.as_str()) && !out_names.contains(o.as_str()) {
                    free_after[pos].push(o.clone());
                }
            }
        }

        Ok(Graph { nodes, free_after, inits, inputs, outputs, opset, f32_cache: F32Cache::new(), wide: false })
    }
}

// ------------------------------------------------------------------------------------------------ sub-graphs and aliases

/// The names a sub-graph reads that it does not define itself (they come from the enclosing graphs), nested sub-graphs included.
fn free_names(g: &GraphProto, out: &mut Vec<String>) {
    let mut defined: HashSet<&str> = HashSet::new();
    for i in &g.inputs {
        defined.insert(i.name.as_str());
    }
    for (n, _) in &g.initializers {
        defined.insert(n.as_str());
    }
    for n in &g.nodes {
        for o in &n.outputs {
            if !o.is_empty() {
                defined.insert(o.as_str());
            }
        }
    }
    for n in &g.nodes {
        for i in &n.inputs {
            if !i.is_empty() && !defined.contains(i.as_str()) {
                out.push(i.clone());
            }
        }
        for a in &n.attrs {
            if let AttrVal::Graph(sg) = &a.val {
                let mut nested: Vec<String> = Vec::new();
                free_names(sg, &mut nested);
                for x in nested {
                    if !defined.contains(x.as_str()) {
                        out.push(x);
                    }
                }
            }
        }
    }
    for o in &g.outputs {
        if !o.name.is_empty() && !defined.contains(o.name.as_str()) {
            out.push(o.name.clone());
        }
    }
}

/// Every value a node needs from its own graph: its inputs and the outer values its sub-graphs read (without repeats).
pub(crate) fn all_inputs(node: &Node) -> Vec<String> {
    let mut v: Vec<String> = node.inputs.iter().filter(|s| !s.is_empty()).cloned().collect();
    for a in &node.attrs {
        if let AttrVal::Graph(sg) = &a.val {
            if !a41_canora_plant(27) {
                free_names(sg, &mut v);
            }
        }
    }
    let mut seen: HashSet<String> = HashSet::new();
    v.retain(|s| seen.insert(s.clone()));
    v
}

/// Lists the operators of the nodes (and of the sub-graphs inside them) that the interpreter does not run.
fn collect_unsupported(nodes: &[Node], opsets: &[(String, i64)], opset: i64, bad: &mut Vec<String>) {
    for n in nodes {
        if !super::exec::supported(&n.domain, &n.op) {
            let label = if is_default_domain(&n.domain) { n.op.clone() } else { format!("{}::{}", n.domain, n.op) };
            let ver = opsets.iter().find(|(d, _)| *d == n.domain || (is_default_domain(d) && is_default_domain(&n.domain))).map(|(_, v)| *v).unwrap_or(opset);
            let entry = format!("{label} (opset {ver})");
            if !bad.contains(&entry) {
                bad.push(entry);
            }
        }
        for a in &n.attrs {
            if let AttrVal::Graph(sg) = &a.val {
                collect_unsupported(&sg.nodes, opsets, opset, bad);
            }
        }
    }
}

/// Checks that a Loop has its body and an If both branches, then puts the nodes of every sub-graph of the node in an order that can run.
fn prepare_node(node: &mut Node) -> R<()> {
    let is_graph = |n: &Node, name: &str| matches!(n.attr(name), Some(AttrVal::Graph(_)));
    match node.op.as_str() {
        "Loop" if !is_graph(node, "body") => return Err("onnx: Loop needs the graph attribute body".to_string()),
        "If" if !is_graph(node, "then_branch") || !is_graph(node, "else_branch") => {
            return Err("onnx: If needs the graph attributes then_branch and else_branch".to_string());
        }
        _ => {}
    }
    for a in node.attrs.iter_mut() {
        if let AttrVal::Graph(sg) = &mut a.val {
            for sn in sg.nodes.iter_mut() {
                prepare_node(sn)?;
            }
            sort_subgraph(sg)?;
        }
    }
    Ok(())
}

/// Orders the nodes of a sub-graph (a stable Kahn: the smallest original index first). A value that no node of the sub-graph makes is
/// taken from the enclosing graphs and is checked when the sub-graph runs.
fn sort_subgraph(g: &mut GraphProto) -> R<()> {
    let n = g.nodes.len();
    let mut produced_by: HashMap<&str, usize> = HashMap::new();
    for (i, node) in g.nodes.iter().enumerate() {
        for o in &node.outputs {
            if !o.is_empty() && produced_by.insert(o.as_str(), i).is_some() {
                return Err(format!("onnx: value {o} is defined more than once in a sub-graph"));
            }
        }
    }
    let deps: Vec<Vec<String>> = g.nodes.iter().map(all_inputs).collect();
    let mut indeg = vec![0usize; n];
    let mut users: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (i, d) in deps.iter().enumerate() {
        for inp in d {
            if let Some(&p) = produced_by.get(inp.as_str()) {
                if p == i {
                    return Err(format!("onnx: node {i} ({}) of a sub-graph reads its own output {inp}", g.nodes[i].op));
                }
                indeg[i] += 1;
                users[p].push(i);
            }
        }
    }
    let mut heap: BinaryHeap<Reverse<usize>> = BinaryHeap::new();
    for (i, &d) in indeg.iter().enumerate() {
        if d == 0 {
            heap.push(Reverse(i));
        }
    }
    let mut order: Vec<usize> = Vec::with_capacity(n);
    while let Some(Reverse(i)) = heap.pop() {
        order.push(i);
        for &u in &users[i] {
            indeg[u] -= 1;
            if indeg[u] == 0 {
                heap.push(Reverse(u));
            }
        }
    }
    if order.len() != n {
        return Err("onnx: a sub-graph has a cycle".to_string());
    }
    if order.iter().enumerate().all(|(k, &i)| k == i) {
        return Ok(());
    }
    drop(produced_by);
    let mut slots: Vec<Option<Node>> = std::mem::take(&mut g.nodes).into_iter().map(Some).collect();
    for &i in &order {
        g.nodes.push(slots[i].take().ok_or_else(|| "onnx: internal error while ordering a sub-graph".to_string())?);
    }
    Ok(())
}

/// Removes the Identity nodes whose input is an initializer (or the output of such an Identity) and renames what read them: the
/// weights are then shared instead of copied once per Identity. An Identity that makes a graph output is kept.
fn fold_identity_aliases(nodes: &mut Vec<Node>, inits: &HashMap<String, Tensor>, outputs: &[IoSpec]) {
    let out_names: HashSet<&str> = outputs.iter().map(|o| o.name.as_str()).collect();
    let mut alias: HashMap<String, String> = HashMap::new();
    let mut removed: HashSet<usize> = HashSet::new();
    for _pass in 0..=nodes.len() {
        let mut changed = false;
        for (i, n) in nodes.iter().enumerate() {
            if n.op != "Identity" || !is_default_domain(&n.domain) || n.inputs.len() != 1 || n.outputs.len() != 1 || removed.contains(&i) {
                continue;
            }
            let (src, dst) = (&n.inputs[0], &n.outputs[0]);
            if dst.is_empty() || src.is_empty() || (out_names.contains(dst.as_str()) && !a41_canora_plant(28)) || alias.contains_key(dst) || inits.contains_key(dst) {
                continue;
            }
            let root = if inits.contains_key(src) { Some(src.clone()) } else { alias.get(src).cloned() };
            if let Some(r) = root {
                alias.insert(dst.clone(), r);
                removed.insert(i);
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    if alias.is_empty() {
        return;
    }
    let mut k = 0usize;
    nodes.retain(|_| {
        let keep = !removed.contains(&k);
        k += 1;
        keep
    });
    for n in nodes.iter_mut() {
        rename_inputs(n, &alias);
    }
}

fn rename_inputs(n: &mut Node, alias: &HashMap<String, String>) {
    for i in n.inputs.iter_mut() {
        if let Some(r) = alias.get(i.as_str()) {
            *i = r.clone();
        }
    }
    for a in n.attrs.iter_mut() {
        if let AttrVal::Graph(sg) = &mut a.val {
            for sn in sg.nodes.iter_mut() {
                rename_inputs(sn, alias);
            }
            for o in sg.outputs.iter_mut() {
                if let Some(r) = alias.get(o.name.as_str()) {
                    o.name = r.clone();
                }
            }
        }
    }
}
