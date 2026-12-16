#!/usr/bin/env python3
"""Multi-mode & multi-node DDP self-distillation trainer for DeepSeek-V4.1-Flash DSpark (mtp.0..2).

Supports both:
  - 4-Spark parallel recipe sweep (1 recipe per Spark: main_proj, head_markov, main_plus_markov, all)
  - 4-Spark torchrun DDP (--ddp) over the 200G ConnectX-7 / LAN links

Key upgrades from Run 1 diagnostics:
  1. Fixed shipped F8_E8M0 32x32 block scales during FP8 STE (zero Step-1 scale doubling, kWoaMaxScale <= 134).
  2. Direct top-1 acceptance margin loss (`softplus(1.0 - (logit[y*] - max_{v!=y*} logit[v]))`) + light KL stabilizer,
     avoiding the logit-softening trap where pure KL drops -0.12 nats while top-1 argmax acceptance degrades.
  3. Clean teacher-forced Markov labels (no corrupted free-running mismatches against ground-truth yraw).
  4. Selective trainable parameter subsets (`--mode`) to adapt specifically to Keys-abliterated L37-39 hidden states
     and output distribution without forgetting DeepSeek's billion-token transformer blocks.
"""
import argparse
import json
import math
import os
import random
import struct
import sys
import time
from collections import defaultdict

import numpy as np
import safetensors
import safetensors.torch as st
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

DIM = 5120
HC = 4
HEADS = 64
HD = 512
RD = 64
OG = 8
ORK = 1024
WIN = 128
NB = 5
NOISE = 128799
VOCAB = 129280
MARKOV = 256
EXPERTS = 128
TOPK = 3
INTER = 2304
ROUTE_SCALE = 1.5
SWIGLU_LIMIT = 10.0
NORM_EPS = 1e-20
HC_EPS = 1e-6
HC_ITERS = 20
ROPE_THETA = 10000.0
FEAT_ROW = 3 * DIM + DIM

FP4_LUT = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32,
)


def fast_round_scale_exp(amax: torch.Tensor, max_inv: float) -> torch.Tensor:
    v = (amax.float() * max_inv).clamp_min(2.0 ** -126)
    bits = v.view(torch.int32)
    exp = (bits >> 23) & 0xFF
    man = bits & ((1 << 23) - 1)
    return (exp - 127 + (man != 0).to(torch.int32)).clamp(-126, 127)


def quant_fp8_fixed_scale(w: torch.Tensor, s_f32: torch.Tensor):
    o, inn = w.shape
    blk = w.float().view(o // 32, 32, inn // 32, 32)
    s4 = s_f32.unsqueeze(1).unsqueeze(3)
    q = (blk / s4).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    deq = (q.float() * s4).reshape(o, inn).to(torch.bfloat16)
    return q.reshape(o, inn), deq


class FP8FixedScaleSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, w: torch.Tensor, s_f32: torch.Tensor):
        _, deq = quant_fp8_fixed_scale(w.detach(), s_f32)
        return deq

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        return grad_out.float(), None


class ActQuantSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor):
        n = x.size(-1)
        xf = x.float().unflatten(-1, (n // 32, 32))
        amax = xf.abs().amax(-1, keepdim=True).clamp_min(1e-4)
        e = fast_round_scale_exp(amax, 1.0 / 448.0)
        s = torch.ldexp(torch.ones_like(amax), e)
        q = (xf / s).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float()
        return (q * s).flatten(-2).to(x.dtype)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        return grad_out


def act_quant_ste(x: torch.Tensor) -> torch.Tensor:
    return ActQuantSTE.apply(x)


def rmsnorm(x: torch.Tensor, w: torch.Tensor, eps: float = NORM_EPS) -> torch.Tensor:
    xf = x.float()
    y = xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps)
    return (y * w.float()).to(x.dtype)


def precompute_rope(max_len: int, device: torch.device):
    freqs = 1.0 / (ROPE_THETA ** (torch.arange(0, RD, 2, dtype=torch.float32, device=device) / RD))
    ang = torch.outer(torch.arange(max_len, dtype=torch.float32, device=device), freqs)
    return torch.cos(ang), torch.sin(ang)


def rope_tail(x: torch.Tensor, pos: torch.Tensor, cos_t: torch.Tensor, sin_t: torch.Tensor, inverse: bool = False):
    head_part = x[..., :-RD]
    tail = x[..., -RD:].float().unflatten(-1, (RD // 2, 2))
    c = cos_t[pos]
    s = sin_t[pos]
    if inverse:
        s = -s
    while c.ndim < tail.ndim - 1:
        c = c.unsqueeze(-2)
        s = s.unsqueeze(-2)
    x0, x1 = tail[..., 0], tail[..., 1]
    rot = torch.stack([x0 * c - x1 * s, x0 * s + x1 * c], dim=-1).flatten(-2).to(x.dtype)
    return torch.cat([head_part, rot], dim=-1)


def hc_mixes(x: torch.Tensor, fn: torch.Tensor, sc: torch.Tensor, base: torch.Tensor):
    xf = x.flatten(-2).float()
    rsqrt = torch.rsqrt(xf.square().mean(-1, keepdim=True) + NORM_EPS)
    m = F.linear(xf, fn.float()) * rsqrt
    pre = torch.sigmoid(m[..., :HC] * sc[0] + base[:HC]) + HC_EPS
    post = 2.0 * torch.sigmoid(m[..., HC : 2 * HC] * sc[1] + base[HC : 2 * HC])
    comb = (m[..., 2 * HC :] * sc[2] + base[2 * HC :]).unflatten(-1, (HC, HC))
    comb = comb.softmax(-1) + HC_EPS
    comb = comb / (comb.sum(-2, keepdim=True) + HC_EPS)
    for _ in range(HC_ITERS - 1):
        comb = comb / (comb.sum(-1, keepdim=True) + HC_EPS)
        comb = comb / (comb.sum(-2, keepdim=True) + HC_EPS)
    return pre, post, comb


def hc_pre(x: torch.Tensor, pre: torch.Tensor) -> torch.Tensor:
    return torch.sum(pre.unsqueeze(-1) * x.float(), dim=-2).to(x.dtype)


def hc_post(x: torch.Tensor, res: torch.Tensor, post: torch.Tensor, comb: torch.Tensor) -> torch.Tensor:
    y = post.unsqueeze(-1) * x.float().unsqueeze(-2) + torch.sum(comb.unsqueeze(-1) * res.float().unsqueeze(-2), dim=-3)
    return y.to(x.dtype)


class CkptReader:
    def __init__(self, ckpt_dir: str):
        self.dir = ckpt_dir
        self.idx = json.load(open(os.path.join(ckpt_dir, "model.safetensors.index.json")))["weight_map"]
        self._handles = {}

    def get(self, name: str) -> torch.Tensor:
        sh = self.idx[name]
        if sh not in self._handles:
            self._handles[sh] = safetensors.safe_open(os.path.join(self.dir, sh), framework="pt", device="cpu")
        return self._handles[sh].get_tensor(name)

    def load_fp8_pair(self, prefix: str, device="cuda"):
        w = self.get(prefix + ".weight").to(device)
        s_raw = self.get(prefix + ".scale").to(device)
        s_f32 = s_raw.float()
        o, inn = w.shape
        sf = s_f32.repeat_interleave(32, 0)[:o].repeat_interleave(32, 1)[:, :inn]
        w_f32 = (w.float() * sf).contiguous()
        return w_f32, s_f32.contiguous(), s_raw.cpu().contiguous()

    def dequant_fp4_expert(self, prefix: str, device="cuda") -> torch.Tensor:
        w = self.get(prefix + ".weight").to(device).view(torch.uint8)
        s = self.get(prefix + ".scale").to(device).float()
        lo = (w & 0x0F).long()
        hi = (w >> 4).long()
        lut = FP4_LUT.to(device)
        vals = torch.stack([lut[lo], lut[hi]], dim=-1).flatten(-2)
        sf = s.repeat_interleave(32, 1)
        return (vals * sf).to(torch.bfloat16)

    def close(self):
        self._handles.clear()


def is_trainable_key(key: str, mode: str) -> bool:
    if mode == "all":
        return True
    if mode == "main_proj":
        return key in ("mtp.0.main_proj", "mtp.0.main_norm.weight", "mtp.0.attn.wkv", "mtp.1.attn.wkv", "mtp.2.attn.wkv",
                       "mtp.0.attn.kv_norm.weight", "mtp.1.attn.kv_norm.weight", "mtp.2.attn.kv_norm.weight")
    if mode == "head_markov":
        return (key in ("mtp.0.main_norm.weight", "mtp.2.norm.weight", "mtp.2.markov_head.embed.weight",
                        "mtp.2.markov_head.head.weight", "mtp.2.confidence_head.proj.weight")
                or key.endswith((".attn_sink", ".gate.bias", ".gate.weight", "_scale", "_base", "_norm.weight")))
    if mode == "main_plus_markov":
        return key in ("mtp.0.main_proj", "mtp.0.main_norm.weight", "mtp.2.norm.weight",
                       "mtp.2.markov_head.embed.weight", "mtp.2.markov_head.head.weight",
                       "mtp.2.confidence_head.proj.weight",
                       "mtp.0.attn.wkv", "mtp.1.attn.wkv", "mtp.2.attn.wkv",
                       "mtp.2.attn.wo_b", "mtp.2.ffn.shared_experts.w2")
    raise ValueError(f"Unknown mode: {mode}")


class DSparkTrainModel(nn.Module):
    def __init__(self, ckpt_dir: str, device: torch.device, mode: str = "all", max_seq_len: int = 8192):
        super().__init__()
        self.device = device
        self.ckpt_dir = ckpt_dir
        self.mode = mode
        ck = CkptReader(ckpt_dir)

        t0 = time.perf_counter()
        self.register_buffer("embed_w", ck.get("embed.weight").to(device=device, dtype=torch.bfloat16))
        self.register_buffer("head_w", ck.get("head.weight").to(device=device, dtype=torch.bfloat16))
        self.register_buffer("main_norm_w", ck.get("norm.weight").to(device=device, dtype=torch.bfloat16))

        cos_t, sin_t = precompute_rope(max_seq_len + 16, device)
        self.register_buffer("cos_t", cos_t)
        self.register_buffer("sin_t", sin_t)

        self.fp8_names = []
        self.bf16_names = []
        self.f32_names = []
        self.fp8_scales = {}
        self.fp8_scales_raw = {}
        self.fp8_frozen_bf16 = {}
        self.pdict = nn.ParameterDict()

        def add_fp8(key):
            w_f32, s_f32, s_raw = ck.load_fp8_pair(key, device=device)
            req = is_trainable_key(key, mode)
            p = nn.Parameter(w_f32, requires_grad=req)
            self.pdict[key.replace(".", "__")] = p
            self.fp8_scales[key] = s_f32
            self.fp8_scales_raw[key] = s_raw
            if not req:
                _, deq = quant_fp8_fixed_scale(w_f32, s_f32)
                self.fp8_frozen_bf16[key] = deq
            self.fp8_names.append(key)

        def add_bf16(key):
            w = ck.get(key).to(device=device, dtype=torch.float32)
            self.pdict[key.replace(".", "__")] = nn.Parameter(w, requires_grad=is_trainable_key(key, mode))
            self.bf16_names.append(key)

        def add_f32(key):
            w = ck.get(key).to(device=device, dtype=torch.float32)
            self.pdict[key.replace(".", "__")] = nn.Parameter(w, requires_grad=is_trainable_key(key, mode))
            self.f32_names.append(key)

        add_fp8("mtp.0.main_proj")
        add_bf16("mtp.0.main_norm.weight")
        add_bf16("mtp.2.norm.weight")
        add_bf16("mtp.2.markov_head.embed.weight")
        add_bf16("mtp.2.markov_head.head.weight")
        add_bf16("mtp.2.confidence_head.proj.weight")

        for b in range(3):
            pre = f"mtp.{b}."
            for k in ["attn.wq_a", "attn.wq_b", "attn.wkv", "attn.wo_a", "attn.wo_b",
                      "ffn.shared_experts.w1", "ffn.shared_experts.w2", "ffn.shared_experts.w3"]:
                add_fp8(pre + k)
            for k in ["attn.q_norm.weight", "attn.kv_norm.weight", "attn_norm.weight", "ffn_norm.weight", "ffn.gate.weight"]:
                add_bf16(pre + k)
            for k in ["attn.attn_sink", "ffn.gate.bias",
                      "hc_attn_base", "hc_attn_fn", "hc_attn_scale",
                      "hc_ffn_base", "hc_ffn_fn", "hc_ffn_scale"]:
                add_f32(pre + k)

        self.shipped = {k: v.detach().clone() for k, v in self.pdict.items() if v.requires_grad}

        self.exp_w1, self.exp_w2, self.exp_w3 = [], [], []
        for b in range(3):
            w1s, w2s, w3s = [], [], []
            for e in range(EXPERTS):
                ep = f"mtp.{b}.ffn.experts.{e}"
                w1s.append(ck.dequant_fp4_expert(ep + ".w1", device=device))
                w2s.append(ck.dequant_fp4_expert(ep + ".w2", device=device))
                w3s.append(ck.dequant_fp4_expert(ep + ".w3", device=device))
            self.exp_w1.append(torch.stack(w1s, dim=0))
            self.exp_w2.append(torch.stack(w2s, dim=0))
            self.exp_w3.append(torch.stack(w3s, dim=0))
        ck.close()
        n_train = sum(p.numel() for p in self.pdict.values() if p.requires_grad)
        print(f"[{mode}] Loaded in {time.perf_counter()-t0:.1f}s | trainable={n_train/1e6:.1f}M | "
              f"GPU alloc={torch.cuda.memory_allocated()/1e9:.2f} GB", flush=True)

    def P(self, key: str) -> torch.Tensor:
        return self.pdict[key.replace(".", "__")]

    def W8(self, key: str) -> torch.Tensor:
        if key in self.fp8_frozen_bf16:
            return self.fp8_frozen_bf16[key]
        return FP8FixedScaleSTE.apply(self.P(key), self.fp8_scales[key])

    def lin8(self, x: torch.Tensor, key: str) -> torch.Tensor:
        return F.linear(act_quant_ste(x), self.W8(key))

    def compute_main_kv(self, mh_seq: torch.Tensor, pos_seq: torch.Tensor):
        mx = rmsnorm(self.lin8(mh_seq, "mtp.0.main_proj"), self.P("mtp.0.main_norm.weight"))
        mkvs = []
        for b in range(3):
            kv = rmsnorm(self.lin8(mx, f"mtp.{b}.attn.wkv"), self.P(f"mtp.{b}.attn.kv_norm.weight"))
            kv = act_quant_ste(rope_tail(kv, pos_seq, self.cos_t, self.sin_t))
            mkvs.append(kv)
        return mkvs

    def moe_block(self, x: torch.Tensor, b: int) -> torch.Tensor:
        orig = x.shape
        xf = x.reshape(-1, DIM)
        pre = f"mtp.{b}.ffn."
        scores = F.softplus(F.linear(xf.float(), self.P(pre + "gate.weight").float())).sqrt()
        idx = (scores + self.P(pre + "gate.bias").float()).topk(TOPK, dim=-1).indices
        w = scores.gather(1, idx)
        w = (w / (w.sum(dim=-1, keepdim=True) + 1e-20)) * ROUTE_SCALE

        sg = self.lin8(xf, pre + "shared_experts.w1").float().clamp(max=SWIGLU_LIMIT)
        su = self.lin8(xf, pre + "shared_experts.w3").float().clamp(-SWIGLU_LIMIT, SWIGLU_LIMIT)
        y = self.lin8((F.silu(sg) * su).to(torch.bfloat16), pre + "shared_experts.w2").float()

        T = xf.size(0)
        flat_e = idx.reshape(-1)
        flat_t = torch.arange(T, device=xf.device).repeat_interleave(TOPK)
        flat_w = w.reshape(-1, 1)
        order = torch.argsort(flat_e)
        se, st_idx, sw = flat_e[order], flat_t[order], flat_w[order]
        counts = torch.bincount(se, minlength=EXPERTS).tolist()
        w1_b, w2_b, w3_b = self.exp_w1[b], self.exp_w2[b], self.exp_w3[b]
        xf_q = act_quant_ste(xf)
        off = 0
        for e, cnt in enumerate(counts):
            if cnt == 0:
                continue
            ti = st_idx[off : off + cnt]
            wi = sw[off : off + cnt]
            xe = xf_q[ti]
            g = F.linear(xe, w1_b[e]).float().clamp(max=SWIGLU_LIMIT)
            u = F.linear(xe, w3_b[e]).float().clamp(-SWIGLU_LIMIT, SWIGLU_LIMIT)
            h = act_quant_ste((F.silu(g) * u * wi).to(torch.bfloat16))
            y.index_add_(0, ti, F.linear(h, w2_b[e]).float())
            off += cnt
        return y.to(torch.bfloat16).view(orig)

    def forward_anchors(self, toks_seq: torch.Tensor, mh_seq: torch.Tensor, pos_seq: torch.Tensor,
                        anchors: torch.Tensor, lo_seq: torch.Tensor, precomp_mkvs=None):
        K = anchors.size(0)
        dev = anchors.device
        w_off = torch.arange(-(WIN - 1), 1, device=dev).unsqueeze(0)
        w_idx = anchors.unsqueeze(1) + w_off
        valid = w_idx >= lo_seq[anchors].unsqueeze(1)
        w_idx_c = w_idx.clamp_min(0)
        if precomp_mkvs is None:
            uniq_idx, inv_idx = torch.unique(w_idx_c, return_inverse=True)
            mkvs_src = self.compute_main_kv(mh_seq[uniq_idx], pos_seq[uniq_idx])
        else:
            mkvs_src = precomp_mkvs
            inv_idx = w_idx_c

        in_ids = torch.full((K, NB), NOISE, dtype=torch.long, device=dev)
        in_ids[:, 0] = toks_seq[anchors + 1]
        x = F.embedding(in_ids, self.embed_w).unsqueeze(2).expand(K, NB, HC, DIM).contiguous()

        pre_mix = torch.zeros(K, NB, HC, dtype=torch.float32, device=dev)
        pre_mix[:, :, 0] = 1.0

        apos = pos_seq[anchors]
        bpos = apos.unsqueeze(1) + 1 + torch.arange(NB, device=dev).unsqueeze(0)
        full_mask = torch.cat([valid, torch.ones(K, NB, dtype=torch.bool, device=dev)], dim=1)

        for b in range(3):
            pre = f"mtp.{b}."
            res = x
            a_pre, a_post, a_comb = hc_mixes(x, self.P(pre + "hc_attn_fn"), self.P(pre + "hc_attn_scale"), self.P(pre + "hc_attn_base"))
            h = rmsnorm(hc_pre(x, pre_mix), self.P(pre + "attn_norm.weight"))

            qr = rmsnorm(self.lin8(h, pre + "attn.wq_a"), self.P(pre + "attn.q_norm.weight"))
            q = rope_tail(self.lin8(qr, pre + "attn.wq_b").unflatten(-1, (HEADS, HD)), bpos.unsqueeze(-1), self.cos_t, self.sin_t)
            kv_blk = act_quant_ste(rope_tail(rmsnorm(self.lin8(h, pre + "attn.wkv"), self.P(pre + "attn.kv_norm.weight")), bpos, self.cos_t, self.sin_t))

            wkv = mkvs_src[b][inv_idx]
            keys = torch.cat([wkv, kv_blk], dim=1).float()
            sc = torch.einsum("kmhd,knd->kmhn", q.float(), keys) * (HD ** -0.5)
            sc = sc.masked_fill(~full_mask[:, None, None, :], float("-inf"))
            sink = self.P(pre + "attn.attn_sink").float().view(1, 1, HEADS, 1).expand(K, NB, HEADS, 1)
            probs = torch.softmax(torch.cat([sc, sink], dim=-1), dim=-1)[..., :-1]
            o = torch.einsum("kmhn,knd->kmhd", probs.to(torch.bfloat16).float(), keys).to(torch.bfloat16)
            o = act_quant_ste(rope_tail(o, bpos.unsqueeze(-1), self.cos_t, self.sin_t, inverse=True).reshape(K, NB, OG, -1))
            woa = self.W8(pre + "attn.wo_a").view(OG, ORK, -1)
            ao = self.lin8(torch.einsum("ksgd,grd->ksgr", o, woa).flatten(2), pre + "attn.wo_b")
            x = hc_post(ao, res, a_post, a_comb)

            res = x
            f_pre, f_post, f_comb = hc_mixes(x, self.P(pre + "hc_ffn_fn"), self.P(pre + "hc_ffn_scale"), self.P(pre + "hc_ffn_base"))
            hf = rmsnorm(hc_pre(x, a_pre), self.P(pre + "ffn_norm.weight"))
            x = hc_post(self.moe_block(hf, b), res, f_post, f_comb)
            pre_mix = f_pre

        head_x = hc_pre(x, pre_mix)
        unbiased = F.linear(rmsnorm(head_x, self.P("mtp.2.norm.weight")).float(), self.head_w.float())
        return unbiased, head_x

    def markov_bias(self, prev_ids: torch.Tensor):
        emb = F.embedding(prev_ids, self.P("mtp.2.markov_head.embed.weight").to(torch.bfloat16))
        bias = F.linear(emb.float(), self.P("mtp.2.markov_head.head.weight").to(torch.bfloat16).float())
        return bias, emb

    def conf_logits(self, head_x: torch.Tensor, markov_emb: torch.Tensor):
        inp = torch.cat([head_x.float(), markov_emb.float()], dim=-1)
        return F.linear(inp, self.P("mtp.2.confidence_head.proj.weight").to(torch.bfloat16).float()).squeeze(-1)

    @torch.no_grad()
    def target_logits_topk(self, yraw: torch.Tensor, topk: int = 32):
        yn = rmsnorm(yraw, self.main_norm_w, NORM_EPS)
        lg = F.linear(yn.float(), self.head_w.float())
        lse = torch.logsumexp(lg, dim=-1)
        tv, ti = lg.topk(topk, dim=-1)
        return tv, ti, lse

    def set_alpha_blend(self, trained_state: dict, alpha: float):
        with torch.no_grad():
            for k, v0 in self.shipped.items():
                self.pdict[k].copy_(v0 + alpha * (trained_state[k] - v0))

    @torch.no_grad()
    def export_ckpt(self, out_dir: str):
        os.makedirs(out_dir, exist_ok=True)
        orig_idx = json.load(open(os.path.join(self.ckpt_dir, "model.safetensors.index.json")))["weight_map"]
        mtp_shards = sorted(set(orig_idx[k] for k in orig_idx if k.startswith("mtp.")))
        for sh in mtp_shards:
            src = os.path.realpath(os.path.join(self.ckpt_dir, sh))
            dst = os.path.join(out_dir, sh)
            if os.path.lexists(dst):
                os.unlink(dst)
            os.symlink(src, dst)

        tensors = {}
        new_map = {k: sh for k, sh in orig_idx.items() if k.startswith("mtp.")}
        out_shard = "mtp_trained.safetensors"
        max_woa_byte = 0
        for key in self.fp8_names:
            if not self.P(key).requires_grad:
                continue
            q, _ = quant_fp8_fixed_scale(self.P(key).detach(), self.fp8_scales[key])
            s_raw = self.fp8_scales_raw[key]
            if key.endswith(".attn.wo_a"):
                max_woa_byte = max(max_woa_byte, int(s_raw.view(torch.uint8).max().item()))
            tensors[key + ".weight"] = q.cpu().contiguous()
            tensors[key + ".scale"] = s_raw.contiguous()
            new_map[key + ".weight"] = out_shard
            new_map[key + ".scale"] = out_shard
        for key in self.bf16_names:
            if not self.P(key).requires_grad:
                continue
            tensors[key] = self.P(key).detach().to(torch.bfloat16).cpu().contiguous()
            new_map[key] = out_shard
        for key in self.f32_names:
            if not self.P(key).requires_grad:
                continue
            tensors[key] = self.P(key).detach().to(torch.float32).cpu().contiguous()
            new_map[key] = out_shard

        st.save_file(tensors, os.path.join(out_dir, out_shard))
        with open(os.path.join(out_dir, "model.safetensors.index.json"), "w") as f:
            json.dump({"metadata": {"format": "pt"}, "weight_map": new_map}, f, indent=2)
        print(f"Exported {len(tensors)} updated mtp tensors to {out_dir}/{out_shard} (max wo_a scale byte={max_woa_byte})", flush=True)


def load_sequence(feat_dir: str, entry: dict):
    toks_l, mh_l, yraw_l = [], [], []
    for ch in entry["chunks"]:
        with open(os.path.join(feat_dir, ch["file"]), "rb") as f:
            hdr = struct.unpack("<8i", f.read(32))
            M = hdr[2]
            toks = np.frombuffer(f.read(M * 4), dtype=np.int32).copy()
            raw = np.frombuffer(f.read(M * FEAT_ROW * 2), dtype=np.uint16).reshape(M, FEAT_ROW)
            mh = raw[:, : 3 * DIM].copy()
            yr = raw[:, 3 * DIM :].copy()
        toks_l.append(toks); mh_l.append(mh); yraw_l.append(yr)
    return np.concatenate(toks_l), np.concatenate(mh_l, axis=0), np.concatenate(yraw_l, axis=0)


def pack_sequences(feat_dir: str, entries: list, device: torch.device, max_anchors_per_seq: int = 0, block_stride: int = 8):
    toks_l, pos_l, lo_l, mh_l, yr_l = [], [], [], [], []
    anchors, cats, blocks = [], [], []
    off = 0
    for e in entries:
        toks, mh, yr = load_sequence(feat_dir, e)
        L = len(toks)
        pt = max(1, int(e["prompt_tokens"]))
        a_lo = min(max(1, pt - 1), max(1, L - NB - 2))
        a_hi = L - NB - 1
        if a_hi <= a_lo:
            continue
        toks_l.append(toks)
        pos_l.append(np.arange(L, dtype=np.int64))
        lo_l.append(np.full(L, off, dtype=np.int64))
        mh_l.append(mh)
        yr_l.append(yr)
        seq_an = list(range(off + a_lo, off + a_hi))
        if max_anchors_per_seq > 0 and len(seq_an) > max_anchors_per_seq:
            seq_an = seq_an[:: max(1, len(seq_an) // max_anchors_per_seq)][:max_anchors_per_seq]
        anchors.extend(seq_an)
        cats.extend([(e["category"], e["thinking"])] * len(seq_an))
        rep = 2 if e["category"] in ("prose", "creative") else 1
        for i in range(0, len(seq_an) - block_stride + 1, block_stride):
            blk = seq_an[i : i + block_stride]
            for _ in range(rep):
                blocks.append(blk)
        off += L
    return {
        "toks": torch.from_numpy(np.concatenate(toks_l).astype(np.int64)).to(device),
        "pos": torch.from_numpy(np.concatenate(pos_l)).to(device),
        "lo": torch.from_numpy(np.concatenate(lo_l)).to(device),
        "mh": torch.from_numpy(np.concatenate(mh_l, axis=0).view(np.int16)).view(torch.bfloat16).to(device),
        "yraw": torch.from_numpy(np.concatenate(yr_l, axis=0).view(np.int16)).view(torch.bfloat16).to(device),
        "anchors": torch.tensor(anchors, dtype=torch.long, device=device),
        "blocks": torch.tensor(blocks, dtype=torch.long, device=device) if blocks else torch.empty((0, block_stride), dtype=torch.long, device=device),
        "cats": cats,
    }


@torch.no_grad()
def evaluate_val(model: DSparkTrainModel, val_packs: list, device: torch.device,
                 batch_k: int = 64, relax_lp: float = math.log(0.003), relax_tgap: float = 4.5):
    model.eval()
    exact_hits = np.zeros(NB, dtype=np.float64)
    relax_hits = np.zeros(NB, dtype=np.float64)
    exact_acc_sum = relax_acc_sum = kl_sum = 0.0
    n_tot = 0
    cat_stats = defaultdict(lambda: [0.0, 0.0, 0])

    for pk in val_packs:
        L = pk["toks"].numel()
        mkvs_chunks = [model.compute_main_kv(pk["mh"][c:c+4096], pk["pos"][c:c+4096]) for c in range(0, L, 4096)]
        precomp_mkvs = [torch.cat([p[b] for p in mkvs_chunks], dim=0) for b in range(3)]
        an_all = pk["anchors"]
        Ktot = an_all.numel()
        for i0 in range(0, Ktot, batch_k):
            an = an_all[i0 : i0 + batch_k]
            K = an.numel()
            unbiased, _ = model.forward_anchors(pk["toks"], pk["mh"], pk["pos"], an, pk["lo"], precomp_mkvs=precomp_mkvs)
            tpos = an.unsqueeze(1) + 1 + torch.arange(NB, device=device).unsqueeze(0)
            tv, ti, tlse = model.target_logits_topk(pk["yraw"][tpos], topk=32)
            tgt_argmax, tgt_max = ti[:, :, 0], tv[:, :, 0]

            tf_bias, _ = model.markov_bias(pk["toks"][tpos])
            tf_lg = unbiased + tf_bias
            tf_lse = torch.logsumexp(tf_lg, dim=-1)
            q_lp_top = tf_lg.gather(-1, ti) - tf_lse.unsqueeze(-1)
            p_lp_top = tv - tlse.unsqueeze(-1)
            kl_sum += float((p_lp_top.exp() * (p_lp_top - q_lp_top)).sum(-1).mean().item()) * K

            prev = pk["toks"][an + 1]
            drafts = []
            for j in range(NB):
                bias, _ = model.markov_bias(prev)
                prev = (unbiased[:, j] + bias).argmax(dim=-1)
                drafts.append(prev)
            drafts = torch.stack(drafts, dim=1)

            ex_ok = (drafts == tgt_argmax)
            yn = rmsnorm(pk["yraw"][tpos], model.main_norm_w, NORM_EPS).float()
            d_tlogit = (yn * F.embedding(drafts, model.head_w).float()).sum(-1)
            rx_ok = ex_ok | (((d_tlogit - tlse) >= relax_lp) & ((tgt_max - d_tlogit) <= relax_tgap))

            ex_chain = torch.cumprod(ex_ok.long(), dim=1)
            rx_chain = torch.cumprod(rx_ok.long(), dim=1)
            exact_hits += ex_chain.sum(0).cpu().numpy()
            relax_hits += rx_chain.sum(0).cpu().numpy()
            ex_len = ex_chain.sum(1).cpu().numpy()
            rx_len = rx_chain.sum(1).cpu().numpy()
            exact_acc_sum += float(ex_len.sum())
            relax_acc_sum += float(rx_len.sum())
            for ci in range(K):
                cs = cat_stats[pk["cats"][i0 + ci][0]]
                cs[0] += float(ex_len[ci]); cs[1] += float(rx_len[ci]); cs[2] += 1
            n_tot += K
        del precomp_mkvs
    return {
        "n": n_tot,
        "kl": kl_sum / max(n_tot, 1),
        "exact_chain": (exact_hits / max(n_tot, 1)).round(4).tolist(),
        "exact_len": exact_acc_sum / max(n_tot, 1),
        "relax_chain": (relax_hits / max(n_tot, 1)).round(4).tolist(),
        "relax_len": relax_acc_sum / max(n_tot, 1),
        "by_cat": {k: {"exact": round(v[0] / v[2], 3), "relax": round(v[1] / v[2], 3), "n": v[2]}
                   for k, v in sorted(cat_stats.items())},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="/ckpt")
    ap.add_argument("--feats", default="/train/feats")
    ap.add_argument("--out", default="/train/out")
    ap.add_argument("--mode", default="main_proj", choices=["all", "main_proj", "head_markov", "main_plus_markov"])
    ap.add_argument("--loss", default="margin_kl", choices=["margin_kl", "kl_ce"])
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--batch-blocks", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lr-fp8", type=float, default=5e-6)
    ap.add_argument("--lr-other", type=float, default=3e-5)
    ap.add_argument("--anchor-wd", type=float, default=5e-3)
    ap.add_argument("--eval-every", type=int, default=150)
    ap.add_argument("--ddp", action="store_true")
    a = ap.parse_args()

    rank = 0
    world = 1
    if a.ddp:
        dist.init_process_group(backend="nccl")
        rank = dist.get_rank()
        world = dist.get_world_size()

    if rank == 0:
        os.makedirs(a.out, exist_ok=True)
    device = torch.device("cuda")
    torch.manual_seed(42 + rank); random.seed(42 + rank); np.random.seed(42 + rank)

    manifest = json.load(open(os.path.join(a.feats, "manifest.json")))
    train_entries = [e for e in manifest if e["split"] == "train"]
    val_entries = [e for e in manifest if e["split"] == "val"]
    max_len = max(e["seq_len"] for e in manifest)
    if rank == 0:
        print(f"=== MODE={a.mode} LOSS={a.loss} WORLD={world} STEPS={a.steps} LR={a.lr_fp8}/{a.lr_other} ANC={a.anchor_wd} ===", flush=True)

    model = DSparkTrainModel(a.ckpt, device, mode=a.mode, max_seq_len=max(max_len + 32, 4096))

    val_packs = None
    v0 = None
    if rank == 0:
        val_packs = [pack_sequences(a.feats, val_entries[s0 : s0 + 16], device, max_anchors_per_seq=120)
                     for s0 in range(0, len(val_entries), 16)]
        t0 = time.perf_counter()
        v0 = evaluate_val(model, val_packs, device)
        print(f"[STEP 0 / SHIPPED] ({time.perf_counter()-t0:.1f}s) KL={v0['kl']:.4f} | "
              f"EXACT len={v0['exact_len']:.4f} chain={v0['exact_chain']} | "
              f"RELAX len={v0['relax_len']:.4f} chain={v0['relax_chain']}", flush=True)

    fp8_set = {k.replace(".", "__") for k in model.fp8_names}
    groups = []
    p_fp8 = [p for k, p in model.pdict.items() if p.requires_grad and k in fp8_set]
    p_oth = [p for k, p in model.pdict.items() if p.requires_grad and k not in fp8_set]
    if p_fp8:
        groups.append({"params": p_fp8, "lr": a.lr_fp8, "weight_decay": 0.0, "base_lr": a.lr_fp8})
    if p_oth:
        groups.append({"params": p_oth, "lr": a.lr_other, "weight_decay": 0.0, "base_lr": a.lr_other})
    opt = torch.optim.AdamW(groups, betas=(0.9, 0.95))

    warmup = min(80, a.steps // 8)
    def lr_mult(step):
        if step < warmup:
            return float(step + 1) / float(max(warmup, 1))
        prog = float(step - warmup) / float(max(a.steps - warmup, 1))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    dw = torch.tensor([1.0, 0.85, 0.72, 0.60, 0.50], device=device)

    best_trained_score = -1e9
    best_trained_state = None
    best_trained_step = 0

    # Shard train_entries across ranks in DDP mode
    my_train = train_entries[rank::world]
    pack_size = 32
    pack_idx = 0
    rng = random.Random(42 + rank * 997)
    tr_order = list(my_train)
    rng.shuffle(tr_order)

    def next_pack():
        nonlocal pack_idx, tr_order
        if pack_idx >= len(tr_order):
            rng.shuffle(tr_order)
            pack_idx = 0
        chunk = tr_order[pack_idx : pack_idx + pack_size]
        pack_idx += pack_size
        return pack_sequences(a.feats, chunk, device, block_stride=8)

    pk = next_pack()
    bperm = torch.randperm(pk["blocks"].size(0), device=device)
    cursor = 0
    t_train = time.perf_counter()
    log_l = log_m = 0.0
    log_n = 0

    for step in range(1, a.steps + 1):
        model.train()
        mult = lr_mult(step - 1)
        for g in opt.param_groups:
            g["lr"] = g["base_lr"] * mult
        opt.zero_grad(set_to_none=True)

        for _ in range(a.grad_accum):
            if cursor + a.batch_blocks > bperm.numel():
                del pk
                pk = next_pack()
                bperm = torch.randperm(pk["blocks"].size(0), device=device)
                cursor = 0
            an = pk["blocks"][bperm[cursor : cursor + a.batch_blocks]].reshape(-1)
            cursor += a.batch_blocks

            unbiased, head_x = model.forward_anchors(pk["toks"], pk["mh"], pk["pos"], an, pk["lo"])
            tpos = an.unsqueeze(1) + 1 + torch.arange(NB, device=device).unsqueeze(0)
            tv, ti, tlse = model.target_logits_topk(pk["yraw"][tpos], topk=32)

            # Clean teacher-forced Markov inputs (exact alignment with yraw[tpos])
            bias, memb = model.markov_bias(pk["toks"][tpos])
            lg = unbiased + bias
            lse = torch.logsumexp(lg, dim=-1)
            q_lp_top = lg.gather(-1, ti) - lse.unsqueeze(-1)
            p_lp_top = tv - tlse.unsqueeze(-1)
            p_top = p_lp_top.exp()
            kl_mat = (p_top * (p_lp_top - q_lp_top)).sum(-1)

            if a.loss == "margin_kl":
                # Direct top-1 acceptance margin: logit[y*] - max_{v != y*} logit[v]
                y_star = ti[:, :, 0]  # [K, 5]
                y_lg = lg.gather(-1, y_star.unsqueeze(-1)).squeeze(-1)  # [K, 5]
                # Top-2 of draft logits to get exact max competitor without allocating full masked copy
                top2_v, top2_i = lg.topk(2, dim=-1)
                best_other = torch.where(top2_i[:, :, 0] == y_star, top2_v[:, :, 1], top2_v[:, :, 0])
                margin = y_lg - best_other  # > 0 iff draft argmax == target argmax!
                # Focus gradient on decision boundary (sigmoid/softplus hinge), weighted by target confidence p(y*)
                conf_w = (tv[:, :, 0] - tlse).exp().clamp(0.15, 1.0)
                margin_loss = F.softplus(1.0 - margin) * conf_w
                loss_distill = ((0.75 * margin_loss + 0.25 * kl_mat) * dw).sum(-1).mean() / dw.sum()
                log_m += float((margin > 0).float().mean().item())
            else:
                ce_mat = -q_lp_top[:, :, 0]
                loss_distill = ((0.50 * kl_mat + 0.50 * ce_mat) * dw).sum(-1).mean() / dw.sum()
                log_m += float((lg.argmax(-1) == ti[:, :, 0]).float().mean().item())

            loss_anc = torch.zeros((), device=device)
            if a.anchor_wd > 0:
                for k, v0_p in model.shipped.items():
                    loss_anc = loss_anc + (model.pdict[k] - v0_p).square().mean()
                loss_anc = a.anchor_wd * loss_anc

            loss = (loss_distill + loss_anc) / a.grad_accum
            loss.backward()
            log_l += float(loss_distill.item()); log_n += 1

        if a.ddp:
            for p in model.pdict.values():
                if p.requires_grad and p.grad is not None:
                    dist.all_reduce(p.grad, op=dist.ReduceOp.AVG)

        torch.nn.utils.clip_grad_norm_([p for p in model.pdict.values() if p.requires_grad], 1.0)
        opt.step()

        if rank == 0 and step % 50 == 0:
            el = time.perf_counter() - t_train
            print(f"[{a.mode}] step {step:4d}/{a.steps} | loss={log_l/log_n:.4f} d_acc={log_m/log_n:.4f} | {el/step*1000:.0f} ms/step", flush=True)
            log_l = log_m = 0.0; log_n = 0

        if rank == 0 and (step % a.eval_every == 0 or step == a.steps):
            te = time.perf_counter()
            vr = evaluate_val(model, val_packs, device)
            score = vr["relax_len"] + 0.5 * vr["exact_len"]
            tag = ""
            if score > best_trained_score:
                best_trained_score = score
                best_trained_step = step
                best_trained_state = {k: model.pdict[k].detach().cpu().clone() for k in model.shipped}
                tag = " *BEST*"
            print(f"[{a.mode} VAL step {step:4d}] ({time.perf_counter()-te:.1f}s) KL={vr['kl']:.4f} | "
                  f"EXACT={vr['exact_len']:.4f} ({vr['exact_len']-v0['exact_len']:+.4f}) chain={vr['exact_chain']} | "
                  f"RELAX={vr['relax_len']:.4f} ({vr['relax_len']-v0['relax_len']:+.4f}) chain={vr['relax_chain']} | "
                  f"prose={vr['by_cat'].get('prose')}{tag}", flush=True)

    if rank == 0:
        print(f"\n=== [{a.mode}] ALPHA-BLEND SWEEP (best_step={best_trained_step}) ===", flush=True)
        trained_gpu = {k: v.to(device) for k, v in best_trained_state.items()}
        best_alpha = 0.0
        best_alpha_score = v0["relax_len"] + 0.5 * v0["exact_len"]
        alpha_results = {"0.0": v0}
        for alpha in [0.15, 0.30, 0.50, 0.75, 1.0]:
            model.set_alpha_blend(trained_gpu, alpha)
            va = evaluate_val(model, val_packs, device)
            sc = va["relax_len"] + 0.5 * va["exact_len"]
            alpha_results[str(alpha)] = va
            print(f"  [{a.mode}] alpha={alpha:.2f}: KL={va['kl']:.4f} | EXACT={va['exact_len']:.4f} ({va['exact_len']-v0['exact_len']:+.4f}) "
                  f"| RELAX={va['relax_len']:.4f} ({va['relax_len']-v0['relax_len']:+.4f}) | prose={va['by_cat'].get('prose')}", flush=True)
            if sc > best_alpha_score:
                best_alpha_score = sc
                best_alpha = alpha

        summary = {"mode": a.mode, "loss": a.loss, "shipped": v0, "best_step": best_trained_step, "best_alpha": best_alpha, "alpha_results": alpha_results}
        with open(os.path.join(a.out, "train_summary.json"), "w") as f:
            json.dump(summary, f, indent=2)
        if best_alpha > 0.0:
            model.set_alpha_blend(trained_gpu, best_alpha)
            model.export_ckpt(os.path.join(a.out, "export_ckpt"))
            print(f"IMPROVED [{a.mode}] alpha={best_alpha}: EXACT {v0['exact_len']:.4f}->{alpha_results[str(best_alpha)]['exact_len']:.4f}, "
                  f"RELAX {v0['relax_len']:.4f}->{alpha_results[str(best_alpha)]['relax_len']:.4f}", flush=True)
        else:
            print(f"NO_GAIN [{a.mode}] (shipped alpha=0.0 remained best)", flush=True)
    if a.ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
