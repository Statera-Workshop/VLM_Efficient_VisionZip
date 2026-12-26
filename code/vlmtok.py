"""vlmtok.py - visual-token reduction on LLaVA-1.5 7B, first-pass check (S-infer), compact re-implementations.

    python p4/vlmtok.py --model fastv      # fastv sparsevlm visionzip prumerge prumerge_plus matryoshka
Base model: llava-hf/llava-1.5-7b-hf (576 visual tokens). Every method is written here from its paper on the module
weights (own layer loop, greedy decoding without a KV cache), not the authors' code; the wall-clock speed-up is
therefore not measured, only the number of visual tokens. Matryoshka uses the authors' trained weights
(mucai/llava-v1.5-7b-m3) in the same architecture.
Test: 100 synthetic scenes with 3 of 6 colours drawn, two yes / no questions each ("Is there a red object?"), one with the
answer yes and one with no: chance 0.5. The shape / closest-object test of vlminfer4.py is not used, because LLaVA-1.5 itself
does not pass it (0.315, chance 0.35), so it cannot show what a token reduction loses. This was fixed before any run.
Pass: repeated replies equal, fewer visual tokens than 576 and accuracy > 0.6. The unreduced base model is measured in the
same code; if it does not exceed 0.6 either, the run is blocked (test not suitable), not failed.
"""
import argparse
from pathlib import Path

import torch
import torch.nn.functional as F

from p4common import finish, gpu_note, guarded, make_run
from vlminfer import COLORS
from vlminfer4 import evaluate

BASE = "llava-hf/llava-1.5-7b-hf"
NOTES = {
    "fastv": "FastV (Chen et al. 2024): after decoder layer 2, the half of the visual tokens with the lowest attention "
             "from the last token is dropped",
    "sparsevlm": "SparseVLM (Zhang et al. 2024): text raters score the visual tokens; 576 -> 300 / 200 / 110 at layers "
                 "2 / 6 / 15, the best 30 % of the dropped tokens recycled into 1/10 cluster averages",
    "visionzip": "VisionZip (Yang et al. 2024): 54 dominant tokens by [CLS] attention of the penultimate CLIP layer + "
                 "10 contextual tokens merged by key similarity",
    "prumerge": "LLaVA-PruMerge (Shang et al. 2024): tokens whose [CLS] attention is an upper IQR outlier are kept and "
                "merged with their 32 nearest neighbours (key similarity, attention-weighted)",
    "prumerge_plus": "PruMerge+ (Shang et al. 2024): outlier tokens + spatially uniform tokens, 144 in total, then the "
                     "same merging",
    "matryoshka": "Matryoshka Multimodal Models (Cai et al. 2024): authors' M3 weights, CLIP grid average-pooled to "
                  "6 x 6 = 36 tokens",
}


LIMIT = 0.6


def presence(n=100, size=336, seed=777):
    """[(image, [(question, options, answer) x 2])]: 3 of the 6 colours are drawn, one present and one absent colour asked"""
    import numpy as np
    from PIL import Image, ImageDraw
    rng, names, out = np.random.default_rng(seed), list(COLORS), []
    for _ in range(n):
        im = Image.new("RGB", (size, size), (255, 255, 255))
        dr, pos, cs = ImageDraw.Draw(im), [], rng.permutation(names)
        for c in cs[:3]:
            while True:
                p = rng.uniform(40, size - 40, 2)
                if all(np.hypot(*(p - q)) > 76 for q in pos):
                    break
            pos.append(p)
            (dr.ellipse if rng.random() < 0.5 else dr.rectangle)([p[0] - 28, p[1] - 28, p[0] + 28, p[1] + 28], fill=COLORS[str(c)])
        out.append((im, [(f"Is there a {c} object in the image? Answer with one word: yes or no.", ["yes", "no"], a)
                         for c, a in ((cs[0], "yes"), (cs[3], "no"))]))
    return out


def last_row_attn(attn, h, pos, rows, cols):
    """mean over heads of the softmax attention of query positions `rows` to `cols` (Llama attention weights)."""
    n, L, _ = h.shape
    d = attn.head_dim
    q = attn.q_proj(h).view(n, L, -1, d).transpose(1, 2)
    k = attn.k_proj(h).view(n, L, -1, d).transpose(1, 2)
    if k.shape[1] != q.shape[1]:
        k = k.repeat_interleave(q.shape[1] // k.shape[1], 1)
    cos, sin = (p[:, None] for p in pos)

    def rot(x):
        a, b = x.chunk(2, -1)
        return torch.cat([-b, a], -1)
    q, k = q * cos + rot(q) * sin, k * cos + rot(k) * sin
    s = (q[:, :, rows] @ k.transpose(-1, -2)).float() / d ** 0.5
    causal = torch.arange(L, device=h.device)[None, :] > rows[:, None]
    return s.masked_fill(causal, float("-inf")).softmax(-1).mean(1)[0][:, cols]        # rows x cols


class Llava:
    def __init__(self, dev, weights=None):
        import transformers as T
        self.proc = T.AutoProcessor.from_pretrained(BASE)
        kw = {"dtype": torch.float16}
        try:
            m = T.LlavaForConditionalGeneration.from_pretrained(BASE, **kw)
        except TypeError:
            m = T.LlavaForConditionalGeneration.from_pretrained(BASE, torch_dtype=torch.float16)
        if weights:
            self.load_original(m, weights)
        self.set(m.to(dev).eval(), dev)

    def set(self, m, dev):
        self.m, self.dev = m, dev
        core = getattr(m, "model", m)
        self.vt, self.proj, self.lm, self.head = core.vision_tower, core.multi_modal_projector, core.language_model, m.lm_head
        self.lm = getattr(self.lm, "model", self.lm)
        self.vlayers = [x for x in self.vt.modules() if type(x).__name__ == "CLIPEncoderLayer"]
        self.itok = getattr(m.config, "image_token_index", None) or m.config.image_token_id

    @staticmethod
    def load_original(m, mid):
        """copy language model + projector of an original-format LLaVA checkpoint into the Transformers model."""
        from huggingface_hub import snapshot_download
        d = Path(snapshot_download(mid, allow_patterns=["*.bin", "*.safetensors", "*.json"]))
        own = dict(m.named_parameters())
        lm = next(k for k in own if k.endswith("embed_tokens.weight")).removesuffix("embed_tokens.weight")
        pj = next(k for k in own if k.endswith("linear_1.weight")).removesuffix("linear_1.weight")
        hd = next(k for k in own if k.endswith("lm_head.weight"))
        files = sorted(d.glob("*.safetensors")) or sorted(d.glob("pytorch_model*.bin"))
        done = set()
        for f in files:
            if f.suffix == ".safetensors":
                from safetensors.torch import load_file
                sd = load_file(f)
            else:
                sd = torch.load(f, map_location="cpu", weights_only=True)
            for k, v in sd.items():
                if k.startswith("model.mm_projector."):
                    k2 = pj + {"0": "linear_1.", "2": "linear_2."}[k.split(".")[2]] + k.split(".")[3]
                elif k == "lm_head.weight":
                    k2 = hd
                elif k.startswith("model.") and "vision_tower" not in k:
                    k2 = lm + k[6:]
                else:
                    continue
                if k2 in own:
                    with torch.no_grad():
                        own[k2][: len(v)].copy_(v.to(own[k2].dtype))        # the converted vocabulary is padded
                    done.add(k2)
        want = {k for k in own if k.startswith((lm, pj)) or k == hd}
        if want - done:
            raise RuntimeError(f"checkpoint misses {len(want - done)} tensors, e.g. {sorted(want - done)[0]}")

    def vision(self, img):
        """CLIP features of layer -2 without [CLS] [576, D], [CLS] attention [576], normalised keys [576, D]."""
        px = self.proc.image_processor(images=img, return_tensors="pt")["pixel_values"].to(self.dev, self.head.weight.dtype)
        cap = {}
        lay = self.vlayers[-2]
        h1 = lay.register_forward_pre_hook(lambda _, a, k: cap.__setitem__("x", a[0] if a else k["hidden_states"]),
                                           with_kwargs=True)
        h2 = lay.register_forward_hook(lambda _, a, o: cap.__setitem__("y", o[0] if isinstance(o, tuple) else o))
        try:
            self.vt(px)
        finally:
            h1.remove()
            h2.remove()
        x, at = lay.layer_norm1(cap["x"]), lay.self_attn
        n, L, D = x.shape
        q = at.q_proj(x).view(n, L, at.num_heads, -1).transpose(1, 2)
        k = at.k_proj(x).view(n, L, at.num_heads, -1).transpose(1, 2)
        a = ((q[:, :, :1] @ k.transpose(-1, -2)).float() / q.shape[-1] ** 0.5).softmax(-1).mean(1)[0, 0, 1:]
        key = F.normalize(k.mean(1)[0, 1:].float(), dim=-1)
        return cap["y"][0, 1:], a, key

    def reduce(self, m, f, a, key):
        if m is None:                                        # the unreduced base model
            return f
        N = len(f)
        if m == "visionzip":
            dom = a.topk(54).indices
            rest = torch.ones(N, dtype=torch.bool, device=f.device).index_fill_(0, dom, False).nonzero()[:, 0]
            tgt = rest[torch.linspace(0, len(rest) - 1, 10, device=f.device).long()]
            other = rest[~torch.isin(rest, tgt)]
            asg = (key[other] @ key[tgt].T).argmax(1)
            s = f[tgt].float().index_add(0, asg, f[other].float())
            c = torch.ones(10, device=f.device).index_add(0, asg, torch.ones(len(other), device=f.device))
            idx = torch.cat([dom, tgt])
            t = torch.cat([f[dom].float(), s / c[:, None]])
            return t[idx.argsort()].to(f.dtype)
        if m.startswith("prumerge"):
            q1, q3 = torch.quantile(a, 0.25), torch.quantile(a, 0.75)
            keep = (a > q3 + 1.5 * (q3 - q1)).nonzero()[:, 0]
            if len(keep) < 16:
                keep = a.topk(16).indices
            if m == "prumerge_plus":
                keep = keep[a[keep].argsort(descending=True)][:144]
                rest = torch.ones(N, dtype=torch.bool, device=f.device).index_fill_(0, keep, False).nonzero()[:, 0]
                add = rest[torch.linspace(0, len(rest) - 1, 144 - len(keep), device=f.device).long()] \
                    if len(keep) < 144 else rest[:0]
                keep = torch.cat([keep, add])
            keep = keep.sort().values
            sim = key[keep] @ key.T
            sim[torch.arange(len(keep)), keep] = -2
            nb = sim.topk(min(32, N - 1), 1).indices
            w = a[nb]
            g = (f[nb].float() * w[..., None]).sum(1) + f[keep].float() * a[keep][:, None]
            return (g / (w.sum(1) + a[keep])[:, None]).to(f.dtype)
        if m == "matryoshka":
            g = int(N ** 0.5)
            return F.adaptive_avg_pool2d(f.float().T.reshape(1, -1, g, g), 6)[0].flatten(1).T.to(f.dtype)
        return f

    def forward(self, m, emb, v0, nv):
        """logits of the last position; m = in-LLM pruning method or None. Visual tokens at [v0, v0 + nv)."""
        h = emb
        pid = torch.arange(h.shape[1], device=self.dev)[None]
        self.n_final = nv
        for i, lay in enumerate(self.lm.layers):
            pos = self.lm.rotary_emb(h, pid)
            cut = {"fastv": {2: nv // 2}, "sparsevlm": {2: 300, 6: 200, 15: 110}}.get(m, {}).get(i)
            if cut and cut < nv:
                L = h.shape[1]
                x = lay.input_layernorm(h)
                vis = torch.arange(v0, v0 + nv, device=self.dev)
                txt = torch.arange(v0 + nv, L, device=self.dev)
                if m == "fastv":
                    s = last_row_attn(lay.self_attn, x, pos, txt[-1:], vis)[0]
                else:
                    A = last_row_attn(lay.self_attn, x, pos, txt, vis)
                    r = A.mean(1)
                    s = A[r >= r.mean()].mean(0)
                keep = s.topk(cut).indices.sort().values
                hv, pv = h[0, vis[keep]], pid[0, vis[keep]]
                if m == "sparsevlm":
                    drop = torch.ones(nv, dtype=torch.bool, device=self.dev).index_fill_(0, keep, False).nonzero()[:, 0]
                    rec = drop[s[drop].topk(max(1, int(0.3 * len(drop)))).indices]
                    c = rec[: max(1, len(rec) // 10)]
                    fr = h[0, vis[rec]].float()
                    asg = (F.normalize(fr, dim=-1) @ F.normalize(h[0, vis[c]].float(), dim=-1).T).argmax(1)
                    ag = torch.zeros(len(c), fr.shape[1], device=self.dev).index_add(0, asg, fr)
                    cn = torch.zeros(len(c), device=self.dev).index_add(0, asg, torch.ones(len(rec), device=self.dev))
                    ok = cn > 0
                    hv = torch.cat([hv, (ag[ok] / cn[ok, None]).to(h.dtype)])
                    pv = torch.cat([pv, pid[0, vis[c[ok]]]])
                    o = pv.argsort()
                    hv, pv = hv[o], pv[o]
                h = torch.cat([h[:, :v0], hv[None], h[:, v0 + nv:]], 1)
                pid = torch.cat([pid[:, :v0], pv[None], pid[:, v0 + nv:]], 1)
                nv = len(hv)
                self.n_final = nv
                pos = self.lm.rotary_emb(h, pid)
            L = h.shape[1]
            mask = torch.full((L, L), torch.finfo(h.dtype).min, device=self.dev, dtype=h.dtype).triu(1)[None, None]
            o = lay(h, attention_mask=mask, position_ids=pid, position_embeddings=pos)
            h = o[0] if isinstance(o, tuple) else o
        return self.head(self.lm.norm(h[:, -1:]))[0, -1]

    def answer(self, m, img, q, maxtok=6):
        tok = self.proc.tokenizer
        ids = tok(f"USER: <image>\n{q} ASSISTANT:", return_tensors="pt").input_ids[0].to(self.dev)
        v0 = int((ids == self.itok).nonzero()[0, 0])
        f = self.proj(self.reduce(m, *self.vision(img))[None])[0]
        E = self.lm.embed_tokens
        emb = torch.cat([E(ids[:v0]), f, E(ids[v0 + 1:])])[None]
        out = []
        for _ in range(maxtok):
            t = int(self.forward(m, emb, v0, len(f)).argmax())
            if t == tok.eos_token_id:
                break
            out.append(t)
            emb = torch.cat([emb, E(torch.tensor([[t]], device=self.dev))], 1)
        return tok.decode(out, skip_special_tokens=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(NOTES))
    ap.add_argument("--max-min", type=float, default=90)
    a = ap.parse_args()
    run = make_run(f"vlmtok_{a.model}", "P4_VLMTOK", "S-infer", a.max_min)
    note = NOTES[a.model]

    def go():
        w = "mucai/llava-v1.5-7b-m3" if a.model == "matryoshka" else None
        net = Llava(torch.device("cuda"), w)
        kw = dict(data=presence(), names=("present", "absent"))
        _, base, bsub = evaluate(run, lambda i, q: net.answer(None, i, q), **kw)
        (run.dir / "replies.jsonl").rename(run.dir / "replies_576_tokens.jsonl")
        if base <= LIMIT:
            return finish(run, "blocked", f"test not suitable: the unreduced model reaches only {base:.3f} ({bsub})", notes=note)
        cnt = []

        def ans(i, q):
            r = net.answer(a.model, i, q)
            cnt.append(net.n_final)
            return r
        st, acc, sub = evaluate(run, ans, **kw)
        ntok = sum(cnt) / len(cnt)
        ok = st and acc > LIMIT and ntok < 576
        return finish(run, "pass" if ok else "fail", "stable, accuracy above 0.6 with fewer visual tokens" if ok else
                      ("repeated output differs" if not st else "accuracy not above 0.6"),
                      "accuracy (colour presence, 200 yes / no questions)", round(acc, 4), 0.5,
                      f"{note}; visual tokens 576 -> {ntok:.0f} (last layer, mean); unreduced model {base:.4f}; {sub}"
                      f"; weights {w or BASE}{gpu_note()}")
    guarded(run, note, go)


if __name__ == "__main__":
    main()
