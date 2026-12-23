//! The graph the executor runs: nodes in a valid order, initializers, inputs, outputs and the plan to free values (fork T1a).

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, HashSet};

use super::a40_onnx_plant;
use super::proto::{AttrProto, AttrVal, ModelProto, NodeProto};
use super::tensor::R;
use super::types::{IoSpec, Tensor};

/// One operator call.
#[derive(Clone, Debug)]
pub(crate) struct Node {
    pub op: String,
    pub domain: String,
    pub name: String,
    pub inputs: Vec<String>,
    pub outputs: Vec<String>,
    pub attrs: Vec<AttrProto>,
}

impl Node {
    fn from_proto(p: NodeProto) -> Node {
        Node { op: p.op, domain: p.domain, name: p.name, inputs: p.inputs, outputs: p.outputs, attrs: p.attrs }
    }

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

        // operators this interpreter cannot run: ONE error that lists them all
        let mut bad: Vec<String> = Vec::new();
        for n in &g.nodes {
            if !super::exec::supported(&n.domain, &n.op) {
                let label = if is_default_domain(&n.domain) { n.op.clone() } else { format!("{}::{}", n.domain, n.op) };
                let ver = m.opsets.iter().find(|(d, _)| *d == n.domain || (is_default_domain(d) && is_default_domain(&n.domain))).map(|(_, v)| *v).unwrap_or(opset);
                let entry = format!("{label} (opset {ver})");
                if !bad.contains(&entry) {
                    bad.push(entry);
                }
            }
        }
        if !bad.is_empty() {
            return Err(if bad.len() == 1 { format!("onnx: unsupported operator {}", bad[0]) } else { format!("onnx: unsupported operators {}", bad.join(", ")) });
        }

        let n = g.nodes.len();
        let input_names: HashSet<&str> = inputs.iter().map(|i| i.name.as_str()).collect();
        let mut produced_by: HashMap<&str, usize> = HashMap::new();
        for (i, node) in g.nodes.iter().enumerate() {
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
        for (i, node) in g.nodes.iter().enumerate() {
            let mut seen: HashSet<&str> = HashSet::new();
            for inp in &node.inputs {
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

        let mut slots: Vec<Option<Node>> = g.nodes.into_iter().map(|p| Some(Node::from_proto(p))).collect();
        let mut nodes: Vec<Node> = Vec::with_capacity(n);
        for &i in &order {
            nodes.push(slots[i].take().ok_or_else(|| "onnx: internal error while ordering the graph".to_string())?);
        }

        // when can each value be dropped
        let out_names: HashSet<&str> = outputs.iter().map(|o| o.name.as_str()).collect();
        let mut last_use: HashMap<&str, usize> = HashMap::new();
        for (pos, node) in nodes.iter().enumerate() {
            for inp in &node.inputs {
                if !inp.is_empty() {
                    last_use.insert(inp.as_str(), pos);
                }
            }
        }
        let mut free_after: Vec<Vec<String>> = vec![Vec::new(); nodes.len()];
        for (pos, node) in nodes.iter().enumerate() {
            let mut seen: HashSet<&str> = HashSet::new();
            for inp in &node.inputs {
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

        Ok(Graph { nodes, free_after, inits, inputs, outputs, opset })
    }
}
