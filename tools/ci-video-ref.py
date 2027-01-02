#!/usr/bin/env python3
# The reference side of .github/workflows/compare-video-ref.yml. CI ONLY: it runs in a throw-away machine of GitHub, started by
# tools/ci-video-ref.js with the Python of a virtual environment whose wheels were all checked by size and SHA-256. Nothing here is
# needed to build or use Buriti, and nothing here ever runs on a developer machine.
#
#   ci-video-ref.py text --weights <folder of the .safetensors shards> --jobs <jobs.json> --out <folder>
#       The umT5-XXL encoder of the `transformers` library on token ids the ENGINE produced (so the tokenizer is not part of the
#       comparison). jobs.json: {"dim": 4096, "jobs": [{"name": "two-0", "ids": [..], "one_way": false}, ...]}.
#       Writes <out>/ref-<name>.f32 (rows of `dim` little-endian f32, one row per token) and <out>/ref-text.json.
#   ci-video-ref.py dit --src <folder that holds wan/modules/model.py and attention.py> --weights <folder of the shards>
#                       --latent <f32 file> --dims C,F,H,W --text <f32 file> --text-dim 4096 --timesteps 1000,500 --out <folder>
#       ONE forward per timestep of the official WanModel (the code of Wan-Video/Wan2.2 at the pinned commit) on the latent and the
#       text embedding of the files. Writes <out>/ref-t<i>.f32 (the velocity, [C][F][H][W]) and <out>/ref-dit.json.
#
# Memory: neither model is ever whole in memory. The model object is built with ONE block, the list of blocks is that one block
# repeated, and the weights of block i are read from the shards (memory mapped by safetensors) right before block i runs, in float32.
# The largest resident piece is one block (0.8 GB for umT5-XXL, 0.7 GB for the transformer) plus the page cache.
#
# What is the library's and what is ours (said plainly, because a reference written by the author of the engine repeats his errors):
#   text: the attention with its position buckets, the feed forward, the norms and the final norm are the library's modules
#         (UMT5Block, final_layer_norm). The loop over the 24 blocks is ours, so that all prompts share one pass over 11 GB of weights
#         and so that a one-way mask can be added; a second pass runs the library's OWN encoder forward on the first job and the two
#         must agree (printed as `stack_check`). The embedding is a row lookup in shared.weight.
#   dit:  the whole forward is the official code, with ONE replacement: `flash_attention` of wan/modules/attention.py asserts a CUDA
#         device and half precision, so it is replaced by torch's scaled_dot_product_attention in float32 (the same formula that file's
#         own `attention()` falls back to, without the cast to bfloat16).
import argparse
import json
import os
import sys
import time


def die(msg):
    print("ci-video-ref.py: " + msg, file=sys.stderr, flush=True)
    sys.exit(1)


def say(msg):
    print("[ref] " + msg, flush=True)


def read_f32(path, count=None):
    import numpy as np
    a = np.fromfile(path, dtype="<f4")
    if count is not None and a.size != count:
        die("%s: %d values, %d expected" % (path, a.size, count))
    return a.astype(np.float32)


def write_f32(path, tensor):
    import numpy as np
    a = tensor.detach().to("cpu").float().contiguous().numpy().astype("<f4")
    if not np.isfinite(a).all():
        die(path + ": values that are not finite")
    a.tofile(path)


class Shards:
    """Every tensor of a folder of .safetensors shards, by name, read one at a time (nothing is loaded up front)."""

    def __init__(self, folder):
        from safetensors import safe_open
        self.where = {}
        names = sorted(n for n in os.listdir(folder) if n.endswith(".safetensors"))
        if not names:
            die(folder + ": no .safetensors file")
        for n in names:
            h = safe_open(os.path.join(folder, n), framework="pt", device="cpu")
            for k in h.keys():
                if k in self.where:
                    die("tensor %s is in two shards" % k)
                self.where[k] = h
        say("%d tensors in %d shard(s) of %s" % (len(self.where), len(names), folder))

    def keys(self):
        return self.where.keys()

    def get(self, key):
        if key not in self.where:
            die("the weights have no tensor %s" % key)
        return self.where[key].get_tensor(key).float()

    def under(self, prefix):
        """{name without the prefix: float32 tensor} of every tensor whose name starts with `prefix`."""
        out = {k[len(prefix):]: self.get(k) for k in self.where if k.startswith(prefix)}
        if not out:
            die("the weights have no tensor under %s" % prefix)
        return out


def rms(t):
    return float(t.double().pow(2).mean().sqrt())


# ---------------------------------------------------------------------------------------------------------------- text encoder

# text_encoder/config.json of Wan-AI/Wan2.2-TI2V-5B-Diffusers at the pinned commit (read 2027-01-01). The shapes are re-checked by the
# strict loading of every block; the numbers that are not shapes (buckets, distance, epsilon, activation) are trusted from that file.
UMT5 = dict(d_model=4096, d_kv=64, d_ff=10240, num_heads=64, num_layers=24, relative_attention_num_buckets=32,
            relative_attention_max_distance=128, layer_norm_epsilon=1e-6, feed_forward_proj="gated-gelu", vocab_size=256384)


def text(args):
    import torch
    import transformers
    from transformers import UMT5Config, UMT5EncoderModel
    torch.manual_seed(0)
    jobs = json.load(open(args.jobs, encoding="utf-8"))
    dim = int(jobs["dim"])
    if dim != UMT5["d_model"]:
        die("the engine says %d values per token, the reference model has %d" % (dim, UMT5["d_model"]))
    sh = Shards(args.weights)
    layers = UMT5["num_layers"]
    for i in range(layers):
        if ("encoder.block.%d.layer.0.SelfAttention.q.weight" % i) not in sh.keys():
            die("the weights have no block %d" % i)
    if ("encoder.block.%d.layer.0.SelfAttention.q.weight" % layers) in sh.keys():
        die("the weights have more than %d blocks" % layers)

    # a model object with ONE block and a tiny token table (the rows are looked up by hand below): about 0.8 GB
    cfg = UMT5Config(vocab_size=8, d_model=UMT5["d_model"], d_kv=UMT5["d_kv"], d_ff=UMT5["d_ff"], num_layers=1, num_decoder_layers=1,
                     num_heads=UMT5["num_heads"], relative_attention_num_buckets=UMT5["relative_attention_num_buckets"],
                     relative_attention_max_distance=UMT5["relative_attention_max_distance"], dropout_rate=0.0,
                     layer_norm_epsilon=UMT5["layer_norm_epsilon"], feed_forward_proj=UMT5["feed_forward_proj"])
    model = UMT5EncoderModel(cfg).eval()
    enc = model.encoder
    if not hasattr(enc, "block") or len(enc.block) != 1 or not hasattr(enc, "final_layer_norm"):
        die("this version of transformers (%s) does not lay the umT5 encoder out as block[] + final_layer_norm" % transformers.__version__)
    block = enc.block[0]
    enc.final_layer_norm.load_state_dict(sh.under("encoder.final_layer_norm."), strict=True)

    # the rows of the token table the jobs need (the table is 256384 x 4096 in bfloat16: read once, rows taken, dropped)
    table = sh.where["shared.weight"].get_tensor("shared.weight") if "shared.weight" in sh.keys() else None
    if table is None:
        die("the weights have no shared.weight")
    if tuple(table.shape) != (UMT5["vocab_size"], dim):
        die("shared.weight is %s, expected %d x %d" % (tuple(table.shape), UMT5["vocab_size"], dim))
    hidden, masks = [], []
    for j in jobs["jobs"]:
        ids = [int(x) for x in j["ids"]]
        if not ids or min(ids) < 0 or max(ids) >= table.shape[0]:
            die("job %s: token ids outside the table" % j["name"])
        h = table[torch.tensor(ids)].float().unsqueeze(0)  # [1, L, dim]; umT5 does not scale the embedding
        n = len(ids)
        if j.get("one_way"):
            # additive mask: the query sees the keys up to itself only. The value is the most negative float32, as the library uses.
            m = torch.full((n, n), torch.finfo(torch.float32).min).triu(1).view(1, 1, n, n)
        else:
            m = None
        hidden.append(h)
        masks.append(m)
    del table
    first_in = hidden[0].clone()

    def load_block(i):
        block.load_state_dict(sh.under("encoder.block.%d." % i), strict=True)

    def out0(o):
        return o[0] if isinstance(o, (tuple, list)) else o

    t0 = time.time()
    layer_rms = []
    with torch.no_grad():
        for i in range(layers):
            load_block(i)
            for k in range(len(hidden)):
                hidden[k] = out0(block(hidden[k], attention_mask=masks[k]))
            layer_rms.append(rms(hidden[0]))
            say("text block %d of %d done, %.0f s" % (i + 1, layers, time.time() - t0))
        outs = [enc.final_layer_norm(h)[0] for h in hidden]  # [L, dim]

    # the one-way mask must really be one-way: a job named `<x>-prefix` holds the first tokens of job `<x>`, and a one-way encoder
    # gives those tokens the same rows whatever follows them
    names = [j["name"] for j in jobs["jobs"]]
    one_way_ok, one_way_why = None, "no one-way job"
    for k, j in enumerate(jobs["jobs"]):
        if not (j.get("one_way") and j["name"].endswith("-prefix")):
            continue
        whole = j["name"][: -len("-prefix")]  # "one-0"
        two = whole.replace("one-", "two-", 1)  # "two-0"
        if whole not in names or two not in names:
            one_way_ok, one_way_why = False, "the jobs %s and %s are needed beside %s" % (whole, two, j["name"])
            continue
        full, both = outs[names.index(whole)], outs[names.index(two)]
        n = outs[k].shape[0]
        scale = max(float(full[:n].abs().max()), 1e-9)
        d = float((outs[k] - full[:n]).abs().max())
        moved = float((full[0] - both[0]).abs().max())  # the first token sees only itself one-way, everything two-way
        one_way_ok = d <= 1e-3 * scale and moved > 1e-3 * scale
        one_way_why = "the rows of the prefix differ from the rows of the whole text by at most %.3g (largest value %.3g); the first row differs from the two-way one by %.3g" % (d, scale, moved)

    # second pass: the library's own encoder forward on the first job (two-way), with the weights of each block loaded right before it runs
    stack = {"ran": False, "why": "", "max_abs_diff": None, "largest": None}
    if not jobs["jobs"][0].get("one_way"):
        try:
            import torch.nn as nn
            enc.block = nn.ModuleList([block] * layers)
            for c in (cfg, getattr(model, "config", None), getattr(enc, "config", None)):  # the stack holds its own copy
                if c is not None:
                    c.num_layers = layers
            step = {"i": 0}

            def pre(_mod, _args):
                load_block(step["i"])
                step["i"] += 1

            hook = block.register_forward_pre_hook(pre)
            with torch.no_grad():
                o = model(inputs_embeds=first_in)
            hook.remove()
            last = o.last_hidden_state[0] if hasattr(o, "last_hidden_state") else o[0][0]
            if step["i"] != layers:
                raise RuntimeError("the library ran %d blocks, not %d" % (step["i"], layers))
            stack.update(ran=True, max_abs_diff=float((last - outs[0]).abs().max()), largest=float(outs[0].abs().max()))
            say("stack_check: the library's own forward differs from the loop by at most %.3g (largest value %.3g)" % (stack["max_abs_diff"], stack["largest"]))
        except Exception as e:  # informative: the comparison still stands on the library's blocks
            stack["why"] = "%s: %s" % (type(e).__name__, str(e)[:300])
            say("stack_check could not run: " + stack["why"])

    os.makedirs(args.out, exist_ok=True)
    for j, o in zip(jobs["jobs"], outs):
        write_f32(os.path.join(args.out, "ref-%s.f32" % j["name"]), o)
    info = {"transformers": transformers.__version__, "torch": torch.__version__, "threads": torch.get_num_threads(),
            "seconds": round(time.time() - t0), "layer_rms_of_the_first_job": layer_rms,
            "jobs": [{"name": j["name"], "tokens": int(o.shape[0]), "one_way": bool(j.get("one_way"))} for j, o in zip(jobs["jobs"], outs)],
            "one_way_check": {"ok": one_way_ok, "why": one_way_why}, "stack_check": stack}
    json.dump(info, open(os.path.join(args.out, "ref-text.json"), "w", encoding="utf-8"))
    say("text done: %d jobs, %.0f s" % (len(outs), time.time() - t0))


# ---------------------------------------------------------------------------------------------------------------- transformer

# config.json of Wan-AI/Wan2.2-TI2V-5B (the same numbers as WanConfig::ti2v_5b of the engine); the shapes are re-checked by the strict
# loading of every block and of everything outside the blocks.
WAN = dict(model_type="ti2v", patch_size=(1, 2, 2), text_len=512, in_dim=48, dim=3072, ffn_dim=14336, freq_dim=256, text_dim=4096,
           out_dim=48, num_heads=24, num_layers=30, eps=1e-6)


def cpu_attention(q, k, v, q_lens=None, k_lens=None, dropout_p=0.0, softmax_scale=None, q_scale=None, causal=False,
                  window_size=(-1, -1), deterministic=False, dtype=None, version=None):
    """In the place of flash_attention (CUDA only): q, k, v are [B, L, heads, C]; plain softmax(q k^T / sqrt(C)) v in float32."""
    import torch
    if softmax_scale is not None or q_scale is not None or causal or dropout_p or tuple(window_size) != (-1, -1):
        raise RuntimeError("the official code asked the attention for something this replacement does not do")
    for lens, t in ((q_lens, q), (k_lens, k)):
        if lens is not None and any(int(n) != t.size(1) for n in lens):
            raise RuntimeError("the official code asked for a padded sequence; this comparison runs without padding")
    out = torch.nn.functional.scaled_dot_product_attention(q.transpose(1, 2).float(), k.transpose(1, 2).float(), v.transpose(1, 2).float())
    return out.transpose(1, 2).contiguous().to(q.dtype)


def dit(args):
    import importlib
    import types
    import torch
    torch.manual_seed(0)
    c, f, h, w = [int(x) for x in args.dims.split(",")]
    if c != WAN["in_dim"] or h % 2 or w % 2:
        die("the latent must have %d channels and an even height and width" % WAN["in_dim"])
    latent = torch.from_numpy(read_f32(args.latent, c * f * h * w).reshape(c, f, h, w).copy())
    ctx_flat = read_f32(args.text)
    if ctx_flat.size == 0 or ctx_flat.size % args.text_dim or args.text_dim != WAN["text_dim"]:
        die("the text file is not rows of %d values" % WAN["text_dim"])
    ctx = torch.from_numpy(ctx_flat.reshape(-1, args.text_dim).copy())
    if ctx.shape[0] > WAN["text_len"]:
        die("more text rows than the model takes")
    timesteps = [float(x) for x in args.timesteps.split(",")]

    # the two official files, imported WITHOUT the package's __init__ files (they import the whole pipeline and its dependencies)
    for name, sub in (("wan", "wan"), ("wan.modules", os.path.join("wan", "modules"))):
        m = types.ModuleType(name)
        m.__path__ = [os.path.join(args.src, sub)]
        sys.modules[name] = m
    official = importlib.import_module("wan.modules.model")
    if not hasattr(official, "flash_attention") or not hasattr(official, "WanModel"):
        die("wan/modules/model.py is not the file this script was written for (no flash_attention or no WanModel)")
    official.flash_attention = cpu_attention

    sh = Shards(args.weights)
    layers = WAN["num_layers"]
    kw = dict(WAN)
    kw["num_layers"] = 1
    model = official.WanModel(**kw).eval()
    block = model.blocks[0]
    outside = {k: sh.get(k) for k in sh.keys() if not k.startswith("blocks.")}
    missing, unexpected = model.load_state_dict(outside, strict=False)
    if unexpected or any(not k.startswith("blocks.0.") for k in missing):
        die("the weights outside the blocks do not fit the official model: unexpected %s, missing %s" % (list(unexpected)[:5], [k for k in missing if not k.startswith("blocks.0.")][:5]))
    del outside
    seen = sorted({int(k.split(".")[1]) for k in sh.keys() if k.startswith("blocks.")})
    if seen != list(range(layers)):
        die("the weights have the blocks %s, expected 0 to %d" % (seen[:3] + seen[-3:], layers - 1))
    model.blocks = torch.nn.ModuleList([block] * layers)
    step = {"i": 0, "rms": [], "t0": time.time()}

    def pre(_mod, _args, _kwargs=None):
        block.load_state_dict(sh.under("blocks.%d." % (step["i"] % layers)), strict=True)
        step["i"] += 1

    def post(_mod, _args, out):
        step["rms"].append(rms(out[0] if isinstance(out, (tuple, list)) else out))
        say("transformer block %d done, %.0f s" % (step["i"], time.time() - step["t0"]))

    block.register_forward_pre_hook(pre)
    block.register_forward_hook(post)
    seq_len = f * (h // 2) * (w // 2)
    os.makedirs(args.out, exist_ok=True)
    runs = []
    for i, t in enumerate(timesteps):
        step.update(i=0, rms=[], t0=time.time())
        # one timestep per video token, as the official text-image-to-video pipeline passes it
        tt = torch.full((1, seq_len), t, dtype=torch.float32)
        with torch.no_grad():
            out = model([latent], t=tt, context=[ctx], seq_len=seq_len)[0]
        if step["i"] != layers:
            die("the official forward ran %d blocks, not %d" % (step["i"], layers))
        if tuple(out.shape) != (c, f, h, w):
            die("the official forward returned %s, expected %s" % (tuple(out.shape), (c, f, h, w)))
        write_f32(os.path.join(args.out, "ref-t%d.f32" % i), out)
        runs.append({"timestep": t, "seconds": round(time.time() - step["t0"]), "velocity_rms": rms(out), "block_rms": step["rms"]})
        say("forward %d: timestep %s, velocity rms %.4f" % (i, t, runs[-1]["velocity_rms"]))
    import diffusers
    info = {"torch": torch.__version__, "diffusers": diffusers.__version__, "threads": torch.get_num_threads(), "tokens": seq_len,
            "text_rows": int(ctx.shape[0]), "runs": runs, "attention": "torch scaled_dot_product_attention in float32 in the place of flash_attention"}
    json.dump(info, open(os.path.join(args.out, "ref-dit.json"), "w", encoding="utf-8"))


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="part", required=True)
    a = sub.add_parser("text")
    a.add_argument("--weights", required=True)
    a.add_argument("--jobs", required=True)
    a.add_argument("--out", required=True)
    b = sub.add_parser("dit")
    b.add_argument("--src", required=True)
    b.add_argument("--weights", required=True)
    b.add_argument("--latent", required=True)
    b.add_argument("--dims", required=True)
    b.add_argument("--text", required=True)
    b.add_argument("--text-dim", type=int, default=4096)
    b.add_argument("--timesteps", default="1000")
    b.add_argument("--out", required=True)
    args = p.parse_args()
    if args.part == "text":
        text(args)
    else:
        dit(args)


if __name__ == "__main__":
    main()
