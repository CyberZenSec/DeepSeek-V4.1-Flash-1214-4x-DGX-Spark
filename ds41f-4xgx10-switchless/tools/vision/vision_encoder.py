"""dsgx10 vision encoder: DeepSeek-V4.1 1017's ViT + aligner as a small side process.

It turns images into the LLM's embedding rows for an image span, using the checkpoint's own
reference code (inference/vision.py, inference/image_processor.py, mounted read-only), so the
preprocessing, the 2D RoPE, the 3x3 aligner and the span layout are the publisher's:

    [IMAGE_START] + ([IMAGE] * n_llm_w + [IMAGE_NEW_LINE]) * n_llm_h + [IMAGE_END]

Every row of the span is returned (bf16, 5120 wide): the delimiters are the learned image_start /
image_newline / image_end vectors, the IMAGE slots the aligner rows in reading order. The engine puts
them in place of the token embeddings at the span's positions (prefill only).

Protocol (TCP, 127.0.0.1 only): request  = u32 len, JSON {"images": [record, ...], "max_rows": N}
                                reply    = u32 len, JSON {"ok", "error", "images": [{rows, hash, ...}]},
                                           u64 len, the rows of every image, bf16, in order.
A record is what encoding.py's image blocks give: {"url": data-URL | http(s) URL} or {"data": b64}.
"max_rows" (optional) lowers --max-rows for one request: the cap on the rows of all its images together.
Over it the reply is {"ok": false, "code": "too_many_rows", "error"} and encoding stops at that image.
"""

import argparse
import gc
import hashlib
import io
import json
import os
import socket
import socketserver
import struct
import subprocess
import sys
import tempfile
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image, ImageOps

from jpeg_recovery import recover_truncated_jpeg

Image.MAX_IMAGE_PIXELS = 40_000_000  # PIL refuses images over twice this (decompression bombs)

p = argparse.ArgumentParser()
p.add_argument("--model", default="/model")
p.add_argument("--host", default="127.0.0.1")
p.add_argument("--port", type=int, default=18950)
p.add_argument("--max-images", type=int, default=100)
# The rows (image tokens) of all the images of one request together. Memory follows rows, not the number
# of images: each row is 10 KiB here, again in the front-end and again in the engine. dsfront sends its
# own cap (--max-image-rows, the same default) with each request; the lower of the two applies.
p.add_argument("--max-rows", type=int, default=40000)
p.add_argument("--max-bytes", type=int, default=32 << 20)  # per fetched image
p.add_argument("--max-video-bytes", type=int, default=128 << 20)
p.add_argument("--video-timeout-s", type=float, default=60)
p.add_argument("--idle-unload-s", type=float, default=0)   # 0: keep the weights resident
p.add_argument("--cache-mb", type=int, default=1024)      # span rows kept per image hash; 0: off
a = p.parse_args()

sys.path.insert(0, os.path.join(a.model, "inference"))
import image_processor as ip  # noqa: E402  (the checkpoint's own code)
import vision as _vision  # noqa: E402
from vision import Aligner, ViT  # noqa: E402

# The reference calls scaled_dot_product_attention on 3D strided views ([heads, n, d] after a
# transpose), which only the MATH backend takes (42 ms per layer at 3.8k patches on GB10). The same
# function on a contiguous 4D view runs the flash kernel (0.65 ms); outputs agree to bf16 rounding.
import torch.nn.functional as _F  # noqa: E402


class _FShim:
    def __getattr__(self, n):
        return getattr(_F, n)

    @staticmethod
    def scaled_dot_product_attention(q, k, v, *a, **kw):
        if q.dim() == 3:
            return _F.scaled_dot_product_attention(q.unsqueeze(0).contiguous(), k.unsqueeze(0).contiguous(),
                                                   v.unsqueeze(0).contiguous(), *a, **kw)[0]
        return _F.scaled_dot_product_attention(q, k, v, *a, **kw)


if os.environ.get("VISION_SDPA_REF", "0") != "1":
    _vision.F = _FShim()

cfg = json.load(open(os.path.join(a.model, "inference", "config.json")))
args = SimpleNamespace(**cfg)
assert args.vision_n_layers > 0

_model = None
_fast_body = None
_fast_body_compiled = None
_lock = threading.Lock()
_video_lock = threading.Lock()
_decode_pool = ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 4))
_last = time.time()

# Span rows by image content: the ViT is the expensive part (~0.3-1.2 s per image) and the prompt
# cache never covers it, so an image encoded once is served from here when it comes back - a
# transcript re-sent every turn would otherwise re-encode the same figures again and again. Keyed
# on the same sha256 the reply carries as "hash", ordered by use, evicted oldest-first.
_cache = OrderedDict()
_cache_bytes = 0


def log(*x):
    print(time.strftime("%H:%M:%S"), *x, flush=True)


class _FastViTBody(torch.nn.Module):
    """Batched wrapper over the loaded ViT weights ([B, N, patch_dim] -> [B, N, vision_dim]).
    Only (B, N) vary at runtime, so torch.compile(..., dynamic=True) specializes one Triton-fused
    graph across every image resolution and batch size with zero runtime recompilation.
    """

    def __init__(self, vit_mod):
        super().__init__()
        self.vit = vit_mod

    def forward(self, patches_flat: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        B, N = patches_flat.shape[0], patches_flat.shape[1]
        x = self.vit.patch_embed.proj(patches_flat)
        for blk in self.vit.blocks:
            xf = x.float()
            h = (blk.norm1.weight * (xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + blk.norm1.eps))).to(x.dtype)
            q, k, v = (t.view(B, N, blk.attn.n_heads, blk.attn.head_dim) for t in blk.attn.wqkv(h).chunk(3, dim=-1))
            qf = q.float()
            q1, q2 = qf.chunk(2, dim=-1)
            q = torch.cat([q1 * cos - q2 * sin, q2 * cos + q1 * sin], dim=-1).to(x.dtype)
            kf = k.float()
            k1, k2 = kf.chunk(2, dim=-1)
            k = torch.cat([k1 * cos - k2 * sin, k2 * cos + k1 * sin], dim=-1).to(x.dtype)
            o = _F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
            x = x + blk.attn.wo(o.transpose(1, 2).reshape(B, N, -1))
            xf = x.float()
            h = (blk.norm2.weight * (xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + blk.norm2.eps))).to(x.dtype)
            gate, up = blk.mlp.w1(h).chunk(2, dim=-1)
            x = x + blk.mlp.w2(_F.silu(gate) * up)
        xf = x.float()
        return (self.vit.norm.weight * (xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + self.vit.norm.eps))).to(x.dtype)


def _align_and_assemble_batch(x_vit: torch.Tensor, grid, aligner, delim) -> torch.Tensor:
    """Batched 3x3 Aligner + O(1) slice span assembly (zero boolean-mask host sync)."""
    n_h, n_w, lh, lw = grid
    B, _, C = x_vit.shape
    r = aligner.downsample_ratio
    x = x_vit.view(B, n_h, n_w, C)
    ph, pw = (-n_h) % r, (-n_w) % r
    if ph or pw:
        x = _F.pad(x, (0, 0, 0, pw, 0, ph))
    # Exact F.unfold channel-major ordering: [B, C, lh, r, lw, r] -> [B, lh*lw, C*r*r]
    x = x.permute(0, 3, 1, 2).reshape(B, C, lh, r, lw, r).permute(0, 2, 4, 1, 3, 5).reshape(B, lh * lw, C * r * r)
    feats = aligner.w2(_F.gelu(aligner.w1(x))).to(torch.bfloat16)
    rows = lh * (lw + 1) + 2
    spans = torch.empty((B, rows, feats.shape[2]), dtype=torch.bfloat16, device=feats.device)
    spans[:, 0] = delim["image_start"]
    spans[:, -1] = delim["image_end"]
    body = spans[:, 1:-1].view(B, lh, lw + 1, feats.shape[2])
    body[:, :, :lw] = feats.view(B, lh, lw, feats.shape[2])
    body[:, :, lw] = delim["image_newline"]
    return spans


def load():
    """ViT, aligner and the three delimiter vectors, bf16 on the GPU (the reference's dtypes)."""
    global _model, _fast_body, _fast_body_compiled
    if _model is not None:
        return _model
    from safetensors import safe_open

    t0 = time.time()
    idx = json.load(open(os.path.join(a.model, "model.safetensors.index.json")))["weight_map"]
    want = [k for k in idx if k.startswith(("vision.", "aligner.", "image_"))]
    sd = {}
    for f in sorted({idx[k] for k in want}):
        with safe_open(os.path.join(a.model, f), framework="pt", device="cpu") as h:
            for k in want:
                if idx[k] == f:
                    sd[k] = h.get_tensor(k)
    torch.set_default_dtype(torch.bfloat16)
    with torch.device("cuda"):  # keep thread-local default device identical across main & worker threads
        vit, aligner = ViT(args), Aligner(args)
        vit.load_state_dict({k[len("vision."):]: v for k, v in sd.items() if k.startswith("vision.")}, strict=True)
        aligner.load_state_dict({k[len("aligner."):]: v for k, v in sd.items() if k.startswith("aligner.")}, strict=True)
        vit.eval(), aligner.eval()
        delim = {k: sd[k].to("cuda", torch.bfloat16) for k in ("image_start", "image_newline", "image_end")}
        _fast_body = _FastViTBody(vit).eval()
    if os.environ.get("VISION_COMPILE", "1") != "0" and os.environ.get("VISION_SDPA_REF", "0") != "1":
        _fast_body_compiled = torch.compile(_fast_body, dynamic=True)
    else:
        _fast_body_compiled = None
    _model = (vit, aligner, delim)
    log(f"loaded {len(sd)} tensors in {time.time() - t0:.1f} s; cuda allocated {torch.cuda.memory_allocated() / 2**30:.2f} GiB"
        + (" (torch.compile on)" if _fast_body_compiled is not None else ""))
    return _model


class MediaError(ValueError):
    """A request's image or video cannot be taken; the message is ours and goes to the client as it is."""


def _public(host, kind="image"):
    """Only public addresses are fetched (no loopback, private, link-local or reserved: no SSRF into the
    cluster); VISION_ALLOW_PRIVATE=1 lifts it for tests. `kind` names the input in the message."""
    import ipaddress

    if os.environ.get("VISION_ALLOW_PRIVATE", "0") == "1":
        return
    for fam, _, _, _, sa in socket.getaddrinfo(host, None):
        ip = ipaddress.ip_address(sa[0])
        if not ip.is_global or ip.is_multicast:
            raise MediaError("%s URL host %s is not a public address" % (kind, host))


def fetch(record, max_bytes=None, kind="image"):
    """Image (or, for kind "video", clip) bytes from a record (image_processor.load_image_bytes, with a
    size cap for URLs). The messages name the input by `kind`."""
    limit = a.max_bytes if max_bytes is None else max_bytes
    url = record.get("url")
    if isinstance(url, str) and url.startswith(("http://", "https://")):
        from urllib.parse import urlsplit
        from urllib.request import HTTPRedirectHandler, Request, build_opener

        class Redir(HTTPRedirectHandler):
            def redirect_request(self, req, fp, code, msg, hdrs, newurl):
                _public(urlsplit(newurl).hostname or "", kind)
                return super().redirect_request(req, fp, code, msg, hdrs, newurl)

        _public(urlsplit(url).hostname or "", kind)
        with build_opener(Redir).open(Request(url, headers={"User-Agent": "dsgx10-vision/1"}), timeout=20) as r:
            b = r.read(limit + 1)
        if len(b) > limit:
            raise MediaError("%s larger than %d bytes" % (kind, limit))
        return b
    if isinstance(url, str) and url and not url.startswith("data:"):
        raise MediaError("%s url must be a data: URL or http(s)" % kind)  # no local paths over the API
    src = record.get("source")
    if isinstance(src, dict) and src.get("url") and not src.get("data"):
        return fetch({"url": src["url"]}, limit, kind)
    raw = ip.load_image_bytes(record)
    if len(raw) > limit:
        raise MediaError("%s larger than %d bytes" % (kind, limit))
    return raw


def fetch_video(record):
    """A clip's bytes. Our own refusals (MediaError) go to the client as they are; anything a library
    raises while fetching or unpacking (urllib's "<urlopen error [Errno -2] ...>", base64's "Incorrect
    padding", a socket timeout) is logged and replaced by plain words."""
    from urllib.error import HTTPError

    try:
        return fetch(record, a.max_video_bytes, "video")
    except MediaError:
        raise
    except HTTPError as e:
        raise MediaError("could not fetch the video: the server answered HTTP %d" % e.code) from e
    except Exception as e:  # noqa: BLE001
        log("video fetch failed:", repr(e))
        url = record.get("url") or (record.get("source") or {}).get("url") if isinstance(record, dict) else None
        if isinstance(url, str) and url.startswith(("http://", "https://")):
            raise MediaError("could not fetch the video from its URL") from e
        raise MediaError("the video data is not valid base64") from e


def decode_videos(req):
    videos = req.get("videos")
    budget = req.get("frame_budget", a.max_images)
    if not isinstance(budget, int) or isinstance(budget, bool) or budget < 1:
        raise MediaError("invalid video frame budget")
    budget = min(budget, a.max_images)
    if not isinstance(videos, list) or not 1 <= len(videos) <= budget:
        raise MediaError("not enough frame budget for the videos")
    results = []
    with _video_lock:
        for record in videos:
            count = record.get("max_frames", 32)
            if not isinstance(count, int) or isinstance(count, bool) or not 1 <= count <= a.max_images:
                raise MediaError("max_frames must be an integer between 1 and %d" % a.max_images)
            count = min(count, budget // len(videos))
            raw = fetch_video(record)
            with tempfile.TemporaryDirectory(prefix="vision-video-") as tmp:
                clip = Path(tmp) / "clip"
                clip.write_bytes(raw)
                try:
                    result = subprocess.run(
                        [sys.executable, str(Path(__file__).with_name("video_frames.py")), str(clip), "--max-frames", str(count)],
                        capture_output=True, timeout=a.video_timeout_s, check=False,
                    )
                except subprocess.TimeoutExpired as e:
                    raise MediaError("video decoding timed out") from e
            # The decoder answers in plain words (video_frames.VideoError). Whatever else comes out of the
            # subprocess (a crash, no JSON, a library's error text on stderr) is logged here and the
            # client is told the clip is not a readable video.
            if result.stderr.strip():
                log("video decoder stderr:", result.stderr[-400:].decode(errors="replace").strip())
            try:
                decoded = json.loads(result.stdout)
            except (ValueError, UnicodeError):
                decoded = None
            if not isinstance(decoded, dict) or result.returncode or not decoded.get("ok"):
                said = decoded.get("error") if isinstance(decoded, dict) else None
                if not isinstance(said, str) or not said or result.returncode not in (0, 1):
                    log("video decoder failed: exit %s, %d B of output" % (result.returncode, len(result.stdout)))
                    said = "not a readable video"
                raise MediaError(said)
            if not isinstance(decoded.get("duration"), (int, float)) or not isinstance(decoded.get("frames"), list):
                raise MediaError("not a readable video")
            results.append({"duration": decoded["duration"], "frames": decoded["frames"]})
            log(f"video {len(raw)} B, {decoded['duration']:.3f} s -> {len(decoded['frames'])} timestamped frames")
    return results


def _normalize_exif(raw: bytes) -> bytes:
    """Apply EXIF orientation (tag 274 != 1) before ip.load_image plans the vision grid.
    Images without a non-identity EXIF orientation pass through unchanged (zero copy).
    """
    try:
        with Image.open(io.BytesIO(raw)) as img:
            orient = img.getexif().get(274)
            if orient in (None, 1):
                return raw
            oriented = ImageOps.exif_transpose(img)
            if oriented.mode != "RGB":
                oriented = oriented.convert("RGB")
            buf = io.BytesIO()
            oriented.save(buf, format="PNG", compress_level=1)
            return buf.getvalue()
    except Exception:
        return raw


@torch.inference_mode()
def measure(raw: bytes):
    """One image read and cut into ViT patches, and the layout of its span (the reference's load_image
    and image_token_types): CPU work. `types.numel()` is the rows the image will take, known here,
    before the ViT has run on it."""
    raw = _normalize_exif(raw)
    with torch.device("cuda"):  # the same default device as `encode`, as before the two were split
        patches, n_vit_h, n_vit_w, n_llm_h, n_llm_w = ip.load_image({"data": raw}, args)
        types = ip.image_token_types(n_llm_h, n_llm_w)
    return patches, types, (n_vit_h, n_vit_w, n_llm_h, n_llm_w)


@torch.inference_mode()
def encode(patches, types, grid):
    """A measured image's span rows [n, 5120] bf16 and its grid (the reference's encode_image +
    merge_image_embeddings, for one span)."""
    vit, aligner, delim = load()
    with torch.device("cuda"):  # set_default_device is per thread; the RoPE tables are made here
        return _encode(patches, types, grid, vit, aligner, delim)


def _encode(patches, types, grid, vit, aligner, delim):
    n_vit_h, n_vit_w, n_llm_h, n_llm_w = grid
    feats = aligner(vit(patches.to("cuda"), n_vit_h, n_vit_w), n_vit_h, n_vit_w)  # [n_llm_h * n_llm_w, 5120]
    assert feats.shape[0] == n_llm_h * n_llm_w, (feats.shape, n_llm_h, n_llm_w)
    t = types.to("cuda")
    span = torch.empty((t.numel(), feats.shape[1]), dtype=torch.bfloat16, device="cuda")
    span[t == ip.IMAGE_START] = delim["image_start"]
    span[t == ip.IMAGE_END] = delim["image_end"]
    span[t == ip.IMAGE_NEW_LINE] = delim["image_newline"]
    span[t == ip.IMAGE] = feats.to(torch.bfloat16)
    return span, (n_vit_h, n_vit_w, n_llm_h, n_llm_w)


class TooManyRows(ValueError):
    """The images of one request take more rows than the cap (the reply's code: too_many_rows)."""


def row_limit(req):
    """The cap on a request's rows in total: --max-rows, or the request's own max_rows when lower."""
    limit = a.max_rows
    asked = req.get("max_rows")
    if isinstance(asked, int) and not isinstance(asked, bool) and asked > 0:
        limit = min(limit, asked)
    return limit


def _mem_avail_mib():
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) // 1024
    except Exception:
        pass
    return 999999


def measure_with_recovery(raw: bytes):
    """Keep the original bytes as the cache key and retry only the failed image."""
    try:
        return measure(raw)
    except OSError as exc:
        if not str(exc).startswith("image file is truncated"):
            raise
        if os.getenv("VISION_RECOVER_TRUNCATED_JPEG", "1") != "1":
            raise
        png = recover_truncated_jpeg(raw)
        if png is None:
            raise
        return measure(png)


def _decode_u8_single_pass(raw: bytes):
    """Single-pass PIL decode + EXIF orientation + grid plan + pad/resize -> writable uint8 [H, W, 3] + grid.
    Avoids double PIL decode and PNG re-encoding for EXIF-rotated images, and keeps payload 4x smaller
    (uint8 vs float32) until normalized directly on GPU.
    """
    p = args.vision_patch_size
    with Image.open(io.BytesIO(raw)) as src:
        orient = src.getexif().get(274)
        if orient not in (None, 1):
            src = ImageOps.exif_transpose(src)
        image = src.convert("RGB")
    n_llm_h, n_llm_w, best_h, best_w = ip.plan_image_grid(image.width, image.height, args)
    n_vit_h, n_vit_w = best_h // p, best_w // p
    if args.vision_max_wh_ratio is not None and image.width >= args.vision_max_wh_ratio * image.height:
        image = image.resize((best_w, best_h))
    else:
        image = ImageOps.pad(image, (best_w, best_h), color=(127, 127, 127))
    arr = np.array(image, dtype=np.uint8, copy=True)
    rows = ip.num_image_tokens(n_llm_h, n_llm_w)
    return arr, rows, (n_vit_h, n_vit_w, n_llm_h, n_llm_w)


def _decode_u8_with_recovery(raw: bytes):
    try:
        return _decode_u8_single_pass(raw)
    except OSError as exc:
        if not str(exc).startswith("image file is truncated"):
            raise
        if os.getenv("VISION_RECOVER_TRUNCATED_JPEG", "1") != "1":
            raise
        png = recover_truncated_jpeg(raw)
        if png is None:
            raise
        return _decode_u8_single_pass(png)


@torch.inference_mode()
def _encode_u8_batch(arrs, grid):
    """Encode a list of uint8 [H, W, 3] arrays sharing `grid` on GPU -> list[bytes] of bf16 spans."""
    vit, aligner, delim = load()
    n_vit_h, n_vit_w, _, _ = grid
    p = args.vision_patch_size
    B = len(arrs)
    stack_u8 = torch.from_numpy(np.stack(arrs, axis=0))
    if stack_u8.numel() <= 16_000_000:
        stack_u8 = stack_u8.pin_memory()
    g_u8 = stack_u8.to("cuda", non_blocking=True)
    # Exact reference normalize formula: ((float32 / 255) - 0.5) / 0.5 -> bf16
    xf = ((g_u8.to(torch.float32) / 255.0 - 0.5) / 0.5).to(torch.bfloat16)
    patches_flat = (
        xf.permute(0, 3, 1, 2)
        .reshape(B, 3, n_vit_h, p, n_vit_w, p)
        .permute(0, 2, 4, 1, 3, 5)
        .reshape(B, n_vit_h * n_vit_w, 3 * p * p)
    )
    with torch.device("cuda"):  # get_vision_cos_sin builds RoPE tables on the default device
        cos, sin = _vision.get_vision_cos_sin(n_vit_h, n_vit_w, vit.rope_dim, vit.rope_theta)
    cos4, sin4 = cos.unsqueeze(0), sin.unsqueeze(0)
    body = _fast_body_compiled if _fast_body_compiled is not None else _fast_body
    if _fast_body_compiled is not None:
        torch._dynamo.mark_dynamic(patches_flat, 1)
        torch._dynamo.mark_dynamic(cos4, 1)
        torch._dynamo.mark_dynamic(sin4, 1)
        if B > 1:
            torch._dynamo.mark_dynamic(patches_flat, 0)
    x_vit = body(patches_flat, cos4, sin4)
    spans = _align_and_assemble_batch(x_vit, grid, aligner, delim)
    cpu_spans = spans.view(torch.int16).cpu()
    return [memoryview(cpu_spans[i].numpy()).tobytes() for i in range(B)]


_DEFAULT_MEASURE = None
_DEFAULT_ENCODE = None


def _cache_put(key: bytes, rows: int, grid, blob: bytes):
    global _cache_bytes
    if a.cache_mb > 0 and key not in _cache and len(blob) <= (a.cache_mb << 20):
        if _mem_avail_mib() < 4096:
            _cache.clear()
            _cache_bytes = 0
        else:
            _cache[key] = {"rows": rows, "hash": int.from_bytes(key[:8], "little"), "grid": grid, "blob": blob}
            _cache_bytes += len(blob)
            while _cache_bytes > (a.cache_mb << 20) and _cache:
                _, evicted = _cache.popitem(last=False)
                _cache_bytes -= len(evicted["blob"])


def _handle_fast(recs, limit, return_chunks=False):
    """Parallel CPU decode + grouped-by-grid batched compiled ViT on GPU (exact protocol & cap semantics)."""
    max_batch = max(1, int(os.environ.get("VISION_BATCH", "4")))
    n = len(recs)
    # Phase 1: fetch & hash (parallel when > 1 record)
    if n > 1:
        raws = list(_decode_pool.map(fetch, recs))
    else:
        raws = [fetch(recs[0])]
    keys = [hashlib.sha256(b).digest() for b in raws]

    out = [None] * n
    blobs = [None] * n
    total = 0
    # Collect uncached indices to decode in bounded waves so TooManyRows stops early without wasted ViT work
    uncached = []
    seen_miss = {}  # key -> first index in uncached
    for i in range(n):
        hit = _cache.get(keys[i])
        if hit is not None:
            total += hit["rows"]
            if total > limit:
                raise TooManyRows("at most %d image tokens per request; the first %d of %d images already take %d"
                                  % (limit, i + 1, n, total))
            _cache.move_to_end(keys[i])
            blobs[i] = hit["blob"]
            out[i] = {"rows": hit["rows"], "hash": hit["hash"], "grid": hit["grid"], "ms": 0.0,
                      "bytes": len(raws[i]), "cached": True}
            log(f"image {len(raws[i])} B -> {hit['grid'][2]}x{hit['grid'][3]} tokens ({hit['rows']} rows) cached "
                f"[{len(_cache)} images, {_cache_bytes / 2**20:.0f} MiB]")
        else:
            uncached.append(i)

    if not uncached:
        return (out, blobs) if return_chunks else (out, b"".join(blobs))

    # Phase 2: decode unique uncached images in parallel (CPU) & enforce exact prompt-order row limit
    t_dec0 = time.perf_counter()
    unique_miss = []
    for i in uncached:
        if keys[i] not in seen_miss:
            seen_miss[keys[i]] = len(unique_miss)
            unique_miss.append(i)
    if len(unique_miss) > 1:
        decoded_unique = list(_decode_pool.map(lambda idx: _decode_u8_with_recovery(raws[idx]), unique_miss))
    else:
        decoded_unique = [_decode_u8_with_recovery(raws[unique_miss[0]])]
    dec_ms = 1e3 * (time.perf_counter() - t_dec0)

    # Check cumulative row limit strictly in original prompt order across hits + misses
    total = 0
    for i in range(n):
        if out[i] is not None:
            total += out[i]["rows"]
        else:
            _, rows_i, _ = decoded_unique[seen_miss[keys[i]]]
            total += rows_i
        if total > limit:
            raise TooManyRows("at most %d image tokens per request; the first %d of %d images already take %d"
                              % (limit, i + 1, n, total))

    # Phase 3: group unique misses by (n_vit_h, n_vit_w, n_llm_h, n_llm_w) and encode in batches <= max_batch
    groups = OrderedDict()
    for u_idx, req_i in enumerate(unique_miss):
        arr, rows_i, grid = decoded_unique[u_idx]
        groups.setdefault(grid, []).append((u_idx, req_i, arr, rows_i))

    encoded_blobs = [None] * len(unique_miss)
    encoded_ms = [0.0] * len(unique_miss)
    for grid, items in groups.items():
        for start in range(0, len(items), max_batch):
            chunk = items[start:start + max_batch]
            t_b0 = time.perf_counter()
            chunk_blobs = _encode_u8_batch([c[2] for c in chunk], grid)
            b_ms = 1e3 * (time.perf_counter() - t_b0)
            per_img_ms = (b_ms + dec_ms * (len(chunk) / len(unique_miss))) / len(chunk)
            for (u_idx, req_i, _, rows_i), blob in zip(chunk, chunk_blobs):
                encoded_blobs[u_idx] = blob
                encoded_ms[u_idx] = per_img_ms
                _cache_put(keys[req_i], rows_i, grid, blob)
                log(f"image {len(raws[req_i])} B -> {grid[2]}x{grid[3]} tokens ({rows_i} rows) in {per_img_ms:.0f} ms (batch={len(chunk)})")

    # Fill all uncached slots (including intra-request duplicates) in prompt order
    for i in uncached:
        u_idx = seen_miss[keys[i]]
        _, rows_i, grid = decoded_unique[u_idx]
        blob = encoded_blobs[u_idx]
        blobs[i] = blob
        first_i = unique_miss[u_idx]
        is_dup = i != first_i
        out[i] = {"rows": rows_i, "hash": int.from_bytes(keys[i][:8], "little"), "grid": grid,
                  "ms": 0.0 if is_dup else round(encoded_ms[u_idx], 1), "bytes": len(raws[i])}
        if is_dup:
            out[i]["cached"] = True

    if torch.cuda.is_available() and _mem_avail_mib() < 6144:
        torch.cuda.empty_cache()
    return (out, blobs) if return_chunks else (out, b"".join(blobs))


def _handle_chunks(req):
    recs = req.get("images") or []
    if not recs or len(recs) > a.max_images:
        raise ValueError("between 1 and %d images per request" % a.max_images)
    limit = row_limit(req)
    if (measure is _DEFAULT_MEASURE and encode is _DEFAULT_ENCODE and torch.cuda.is_available()
            and os.environ.get("VISION_FAST", "1") != "0" and os.environ.get("VISION_SDPA_REF", "0") != "1"):
        with _lock:
            return _handle_fast(recs, limit, return_chunks=True)
    imgs, data = handle(req)
    return imgs, ([data] if data else [])


def handle(req):
    recs = req.get("images") or []
    if not recs or len(recs) > a.max_images:
        raise ValueError("between 1 and %d images per request" % a.max_images)
    limit, total = row_limit(req), 0
    if (measure is _DEFAULT_MEASURE and encode is _DEFAULT_ENCODE and torch.cuda.is_available()
            and os.environ.get("VISION_FAST", "1") != "0" and os.environ.get("VISION_SDPA_REF", "0") != "1"):
        with _lock:
            return _handle_fast(recs, limit)
    global _cache_bytes
    out, blobs = [], []
    encoded = False
    with _lock:
        try:
            for k, r in enumerate(recs, 1):
                raw = fetch(r)
                key = hashlib.sha256(raw).digest()
                hit = _cache.get(key)
                if hit is not None:  # the rows of an image already sent: no ViT, no rows copied again
                    total += hit["rows"]
                    if total > limit:
                        raise TooManyRows("at most %d image tokens per request; the first %d of %d images already take %d"
                                          % (limit, k, len(recs), total))
                    _cache.move_to_end(key)
                    blobs.append(hit["blob"])
                    out.append({"rows": hit["rows"], "hash": hit["hash"], "grid": hit["grid"], "ms": 0.0,
                                "bytes": len(raw), "cached": True})
                    log(f"image {len(raw)} B -> {hit['grid'][2]}x{hit['grid'][3]} tokens ({hit['rows']} rows) cached "
                        f"[{len(_cache)} images, {_cache_bytes / 2**20:.0f} MiB]")
                    continue
                t0 = time.time()
                patches, types, grid = measure_with_recovery(raw)
                total += types.numel()
                if total > limit:  # stop here, before the ViT runs on this image: it and the rest are never encoded
                    raise TooManyRows("at most %d image tokens per request; the first %d of %d images already take %d"
                                      % (limit, k, len(recs), total))
                encoded = True
                span, g = encode(patches, types, grid)
                assert span.shape[0] == types.numel(), (span.shape, types.numel())
                torch.cuda.synchronize()
                ms = 1e3 * (time.time() - t0)
                rows = span.shape[0]
                blob = span.view(torch.int16).cpu().numpy().tobytes()
                del patches, types, span
                blobs.append(blob)
                out.append({"rows": rows, "hash": int.from_bytes(key[:8], "little"), "grid": g, "ms": round(ms, 1),
                            "bytes": len(raw)})
                log(f"image {len(raw)} B -> {g[2]}x{g[3]} tokens ({rows} rows) in {ms:.0f} ms")
                _cache_put(key, rows, g, blob)
        finally:
            if encoded and torch.cuda.is_available() and _mem_avail_mib() < 6144:
                gc.collect()
                torch.cuda.empty_cache()
    return out, b"".join(blobs)


_DEFAULT_MEASURE = measure
_DEFAULT_ENCODE = encode


def warm():
    """PR #18 (@habituallyidle / MiaAI-Lab) + dynamic torch.compile warm-up for both B=1 and B=2..4
    at (1024, 768) (N=4070) so the first real 1-image or multi-image request runs with zero runtime
    recompilation."""
    t0 = time.time()
    try:
        with _lock:
            load()
            if _fast_body_compiled is not None and os.environ.get("VISION_FAST", "1") != "0":
                for sz, bsz in (((1024, 768), 1), ((1024, 768), 4)):
                    buf = io.BytesIO()
                    Image.new("RGB", sz, (127, 127, 127)).save(buf, "PNG")
                    arr, rows, g = _decode_u8_single_pass(buf.getvalue())
                    _ = _encode_u8_batch([arr] * bsz, g)
                torch.cuda.synchronize()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            else:
                buf = io.BytesIO()
                Image.new("RGB", (64, 64), (127, 127, 127)).save(buf, "PNG")
                patches, types, grid = measure(buf.getvalue())
                span, g = encode(patches, types, grid)
                rows = int(span.shape[0])
                del patches, types, span
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        log(f"warm-up: {g[2]}x{g[3]} tokens ({rows} rows) in {time.time() - t0:.1f} s")
    except Exception as e:  # noqa: BLE001
        log("warm-up failed (the first image will say why):", repr(e))


def recv_exact(s, n):
    b = bytearray()
    while len(b) < n:
        c = s.recv(min(1 << 20, n - len(b)))
        if not c:
            raise ConnectionError("closed")
        b += c
    return bytes(b)


class H(socketserver.BaseRequestHandler):
    def handle(self):
        global _last
        s = self.request
        while True:
            try:
                (n,) = struct.unpack("<I", recv_exact(s, 4))
            except ConnectionError:
                return
            if n > (256 << 20):
                return
            try:
                req = json.loads(recv_exact(s, n))
                if "videos" in req:
                    try:
                        hdr, chunks = {"ok": True, "videos": decode_videos(req)}, []
                    except MediaError:
                        raise
                    except Exception as e:  # noqa: BLE001  (not one of our refusals: its text stays in the log)
                        log("video error:", repr(e))
                        raise MediaError("the video could not be processed") from e
                else:
                    imgs, chunks = _handle_chunks(req)
                    hdr = {"ok": True, "images": imgs}
            except Exception as e:  # noqa: BLE001  (the error goes back to the client as a 400)
                log("error:", repr(e))
                hdr, chunks = {"ok": False, "error": str(e)[:500]}, []
                if isinstance(e, TooManyRows):
                    hdr["code"] = "too_many_rows"
            _last = time.time()
            j = json.dumps(hdr).encode()
            total_bytes = sum(len(c) for c in chunks)
            s.sendall(struct.pack("<I", len(j)) + j + struct.pack("<Q", total_bytes))
            for c in chunks:
                if c:
                    s.sendall(c)


class S(socketserver.ThreadingMixIn, socketserver.TCPServer):
    allow_reuse_address = True
    daemon_threads = True


def unloader():
    global _model
    while a.idle_unload_s > 0:
        time.sleep(30)
        with _lock:
            if _model is not None and time.time() - _last > a.idle_unload_s:
                _model = None
                torch.cuda.empty_cache()
                log("idle: weights unloaded")


if __name__ == "__main__":
    if os.environ.get("VISION_PRELOAD", "0") == "1":
        load()
    srv = S((a.host, a.port), H, bind_and_activate=False)
    srv.server_bind()
    warm()
    _last = time.time()
    threading.Thread(target=unloader, daemon=True).start()
    srv.server_activate()
    log(f"listening on {a.host}:{a.port}; image cache {a.cache_mb} MiB" if a.cache_mb > 0
        else f"listening on {a.host}:{a.port}; image cache off")
    srv.serve_forever()
