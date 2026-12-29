"""The DECIMER 3 network in PyTorch (used by DECIMER.v3.torch_model; imports torch).

A port of the decimer3_jax model (models.py) for the one architecture of the
DECIMER 3 release models: an EfficientNetV2 stem (GroupNorm) with multi-scale
fusion, a ViT with registers, 2D RoPE, QK-norm and LayerScale, and a pre-RMSNorm
Transformer decoder with RoPE, QK-norm, cross-attention, a SwiGLU MLP and logits
tied to the token embedding. The module names follow the flax parameter names, so
that DECIMER.v3.torch_model.flax_to_torch maps a checkpoint 1:1.

Things that must match flax exactly (see training/export_torch/README.md):
- Conv padding "SAME": at stride 2 on an even input flax pads only the bottom and
  right (one row and column), not both sides;
- GroupNorm (8 channels per group), LayerNorm and RMSNorm use eps 1e-6; GroupNorm
  and LayerNorm take two-pass statistics (white image backgrounds make the one-pass
  variance E[x^2] - E[x]^2 lose precision);
- GELU is the tanh approximation (flax nn.gelu);
- RoPE rotates the two halves of the head dimension (not interleaved pairs); the
  image tokens use base 100 with 1-based row and column indices (registers: 0),
  the text tokens base rope_base;
- QK-norm comes before RoPE; cross-attention has QK-norm but no RoPE.
"""
from typing import Dict, List

import torch
import torch.nn.functional as F
from torch import nn

EPS = 1e-6


# --------------------------------------------------------------------------- norms
def _moments(x: torch.Tensor, dim: int):
    """Mean (with one correction pass) and two-pass variance over `dim`."""
    m = x.mean(dim, keepdim=True)
    m = m + (x - m).mean(dim, keepdim=True)
    d = x - m
    return d, (d * d).mean(dim, keepdim=True)


class GroupNorm(nn.Module):
    """flax nn.GroupNorm(group_size=8) on NCHW input (groups of consecutive channels)."""

    def __init__(self, channels: int, group_size: int = 8):
        super().__init__()
        self.group_size = group_size
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))

    def forward(self, x):
        b, c = x.shape[:2]
        d, v = _moments(x.reshape(b, c // self.group_size, -1), -1)
        y = (d * torch.rsqrt(v + EPS)).reshape(x.shape)
        return torch.addcmul(self.bias.view(1, -1, 1, 1), y, self.weight.view(1, -1, 1, 1))


class LayerNorm(nn.Module):
    """flax nn.LayerNorm() (last axis, scale and bias)."""

    def __init__(self, width: int):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))
        self.bias = nn.Parameter(torch.zeros(width))

    def forward(self, x):
        d, v = _moments(x, -1)
        return torch.addcmul(self.bias, d * torch.rsqrt(v + EPS), self.weight)


class RMSNorm(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))

    def forward(self, x):
        return x * torch.rsqrt((x * x).mean(-1, keepdim=True) + EPS) * self.weight


# --------------------------------------------------------------------------- RoPE
def rope_tables(positions: int, dim: int, base: float):
    """(cos, sin), each (positions, dim / 2) float32, as decimer3_jax.models.rope."""
    inv = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    ang = torch.arange(positions, dtype=torch.float32)[:, None] * inv
    return torch.cos(ang), torch.sin(ang)


def rope(x, cos, sin):
    """x: (..., T, H, D); cos, sin: (T, D/2). Rotates the two halves of D."""
    x1, x2 = x.chunk(2, dim=-1)
    cos, sin = cos[:, None, :], sin[:, None, :]
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)


# --------------------------------------------------------------------------- CNN
def _same_pads(n: int, k: int, s: int):
    out = -(-n // s)
    total = max((out - 1) * s + k - n, 0)
    return total // 2, total - total // 2


class Conv(nn.Module):
    """flax nn.Conv(kernel (k, k), strides s, padding "SAME", no bias)."""

    def __init__(self, cin: int, cout: int, k: int, stride: int = 1, groups: int = 1):
        super().__init__()
        self.k, self.stride, self.groups = k, stride, groups
        self.weight = nn.Parameter(torch.empty(cout, cin // groups, k, k))

    def forward(self, x):
        top, bottom = _same_pads(x.shape[2], self.k, self.stride)
        left, right = _same_pads(x.shape[3], self.k, self.stride)
        if top == bottom and left == right:
            return F.conv2d(x, self.weight, None, self.stride, (top, left), 1, self.groups)
        x = F.pad(x, (left, right, top, bottom))
        return F.conv2d(x, self.weight, None, self.stride, 0, 1, self.groups)


class FusedMBConv(nn.Module):
    def __init__(self, cin: int, out: int, expand: int, stride: int, group_size: int):
        super().__init__()
        self.expand = expand
        self.residual = stride == 1 and cin == out
        if expand != 1:
            self.Conv_0 = Conv(cin, cin * expand, 3, stride)
            self.GroupNorm_0 = GroupNorm(cin * expand, group_size)
            self.Conv_1 = Conv(cin * expand, out, 1)
            self.GroupNorm_1 = GroupNorm(out, group_size)
        else:
            self.Conv_0 = Conv(cin, out, 3, stride)
            self.GroupNorm_0 = GroupNorm(out, group_size)

    def forward(self, x):
        if self.expand != 1:
            y = F.silu(self.GroupNorm_0(self.Conv_0(x)))
            y = self.GroupNorm_1(self.Conv_1(y))
        else:
            y = self.GroupNorm_0(self.Conv_0(x))
            if not self.residual:
                y = F.silu(y)
        return x + y if self.residual else y


class MBConv(nn.Module):
    def __init__(self, cin: int, out: int, expand: int, stride: int, group_size: int, se: float = 0.25):
        super().__init__()
        mid = cin * expand
        self.residual = stride == 1 and cin == out
        self.Conv_0 = Conv(cin, mid, 1)
        self.GroupNorm_0 = GroupNorm(mid, group_size)
        self.Conv_1 = Conv(mid, mid, 3, stride, groups=mid)
        self.GroupNorm_1 = GroupNorm(mid, group_size)
        self.Dense_0 = nn.Linear(mid, max(1, int(cin * se)))
        self.Dense_1 = nn.Linear(max(1, int(cin * se)), mid)
        self.Conv_2 = Conv(mid, out, 1)
        self.GroupNorm_2 = GroupNorm(out, group_size)

    def forward(self, x):
        y = F.silu(self.GroupNorm_0(self.Conv_0(x)))
        y = F.silu(self.GroupNorm_1(self.Conv_1(y)))
        s = y.mean(dim=(2, 3))
        s = torch.sigmoid(self.Dense_1(F.silu(self.Dense_0(s))))
        y = self.GroupNorm_2(self.Conv_2(y * s[:, :, None, None]))
        return x + y if self.residual else y


class EfficientNetV2(nn.Module):
    """Stem + stages (decimer3_jax EfficientNetV2S with return_stride8=True). NCHW in,
    returns the last features and those of the first stride-8 stage."""

    def __init__(self, arch: dict):
        super().__init__()
        gs = arch["group_size"]
        cin = arch["stem_channels"]
        self.stem = Conv(3, cin, 3, 2)
        self.GroupNorm_0 = GroupNorm(cin, gs)
        self.blocks: List[str] = []
        self.stage_ends: List[str] = []
        for s, (kind, expand, stride, ch, layers) in enumerate(arch["cnn_stages"]):
            for i in range(layers):
                block = FusedMBConv if kind == "fused" else MBConv
                name = f"stage{s + 1}_{i}"
                self.add_module(name, block(cin, ch, expand, stride if i == 0 else 1, gs))
                self.blocks.append(name)
                cin = ch
            self.stage_ends.append(self.blocks[-1])

    def forward(self, x):
        h_in = x.shape[2]
        x = F.silu(self.GroupNorm_0(self.stem(x)))
        f8 = None
        for name in self.blocks:
            x = getattr(self, name)(x)
            if f8 is None and name in self.stage_ends and x.shape[2] * 8 == h_in:
                f8 = x
        if f8 is None:
            raise ValueError("no stride-8 stage in the CNN")
        return x, f8


# --------------------------------------------------------------------------- ViT encoder
class MlpBlock(nn.Module):
    def __init__(self, width: int, mlp_dim: int):
        super().__init__()
        self.Dense_0 = nn.Linear(width, mlp_dim)
        self.Dense_1 = nn.Linear(mlp_dim, width)

    def forward(self, x):
        return self.Dense_1(F.gelu(self.Dense_0(x), approximate="tanh"))


class EncoderBlock(nn.Module):
    """decimer3_jax EncoderBlockV2: attention with biases, RMS QK-norm, 2D RoPE, LayerScale."""

    def __init__(self, width: int, heads: int, mlp_dim: int, qk_norm: bool):
        super().__init__()
        self.heads = heads
        hd = width // heads
        self.LayerNorm_0 = LayerNorm(width)
        self.query = nn.Linear(width, width)
        self.key = nn.Linear(width, width)
        self.value = nn.Linear(width, width)
        self.qk_norm = qk_norm
        if qk_norm:
            self.q_norm, self.k_norm = RMSNorm(hd), RMSNorm(hd)
        self.out = nn.Linear(width, width)
        self.ls1 = nn.Parameter(torch.ones(width))
        self.LayerNorm_1 = LayerNorm(width)
        self.MlpBlock_0 = MlpBlock(width, mlp_dim)
        self.ls2 = nn.Parameter(torch.ones(width))

    def forward(self, x, rope_rc):
        b, n, d = x.shape
        y = self.LayerNorm_0(x)
        q = self.query(y).view(b, n, self.heads, -1)
        k = self.key(y).view(b, n, self.heads, -1)
        v = self.value(y).view(b, n, self.heads, -1)
        if self.qk_norm:
            q, k = self.q_norm(q), self.k_norm(k)
        if rope_rc is not None:
            q, k = rope2d(q, rope_rc), rope2d(k, rope_rc)
        y = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
        y = self.out(y.transpose(1, 2).reshape(b, n, d))
        x = x + y * self.ls1
        return x + self.MlpBlock_0(self.LayerNorm_1(x)) * self.ls2


def rope2d(x, rope_rc):
    """decimer3_jax rope2d: first half of D rotated by the row, second half by the column."""
    (rc, rs), (cc, cs) = rope_rc
    d = x.shape[-1] // 2
    return torch.cat([rope(x[..., :d], rc, rs), rope(x[..., d:], cc, cs)], dim=-1)


class Transformer(nn.Module):
    def __init__(self, arch: dict):
        super().__init__()
        self.depth = arch["enc_depth"]
        for i in range(self.depth):
            self.add_module(f"encoderblock_{i}", EncoderBlock(arch["enc_width"], arch["enc_heads"],
                                                              arch["enc_mlp_dim"], arch["enc_qk_norm"]))
        self.encoder_norm = LayerNorm(arch["enc_width"])

    def forward(self, x, rope_rc):
        for i in range(self.depth):
            x = getattr(self, f"encoderblock_{i}")(x, rope_rc)
        return self.encoder_norm(x)


class ImageEncoder(nn.Module):
    """CNN stem with multi-scale fusion -> stem_proj -> + pos_embedding -> registers -> ViT.
    Input NCHW in [-1, 1]; returns (B, N, width) without the registers."""

    def __init__(self, arch: dict):
        super().__init__()
        width = arch["enc_width"]
        self.cnn = EfficientNetV2(arch)
        stages = arch["cnn_stages"]
        self.stem_proj = nn.Linear(stages[-1][3] + 4 * stride8_channels(stages), width)
        grid = arch["image_size"] // 16
        self.grid = grid
        self.pos_embedding = nn.Parameter(torch.zeros(1, grid * grid, width))
        self.n_registers = arch["registers"]
        self.registers = nn.Parameter(torch.zeros(1, self.n_registers, width))
        self.Transformer = Transformer(arch)
        hd = width // arch["enc_heads"]
        cos, sin = rope_tables(grid + 1, hd // 2, arch["rope2d_base"])
        r = torch.arange(grid * grid)
        zero = torch.zeros(self.n_registers, dtype=torch.long)
        rows = torch.cat([zero, r // grid + 1])
        cols = torch.cat([zero, r % grid + 1])
        self.register_buffer("rope_rows", torch.stack([cos[rows], sin[rows]]), persistent=False)
        self.register_buffer("rope_cols", torch.stack([cos[cols], sin[cols]]), persistent=False)

    def forward(self, images):
        f, f8 = self.cnn(images)
        b, c8, h8, w8 = f8.shape
        # 2x2 space-to-depth in the flax channel order (dy, dx, c), then NHWC
        f8 = f8.view(b, c8, h8 // 2, 2, w8 // 2, 2).permute(0, 2, 4, 3, 5, 1).reshape(b, h8 // 2, w8 // 2, 4 * c8)
        f = torch.cat([f.permute(0, 2, 3, 1), f8], dim=-1)
        x = self.stem_proj(f)
        h, w = x.shape[1:3]
        if (h, w) != (self.grid, self.grid):
            raise ValueError(f"feature grid {(h, w)}, the model needs {(self.grid, self.grid)}")
        x = x.reshape(b, h * w, -1) + self.pos_embedding
        x = torch.cat([self.registers.expand(b, -1, -1), x], dim=1)
        rope_rc = ((self.rope_rows[0], self.rope_rows[1]), (self.rope_cols[0], self.rope_cols[1]))
        x = self.Transformer(x, rope_rc)
        return x[:, self.n_registers:]


# --------------------------------------------------------------------------- decoder
class Attention(nn.Module):
    """decimer3_jax Attention: q/k/v/out without bias, RMS QK-norm over the head dim."""

    def __init__(self, width: int, heads: int, qk_norm: bool):
        super().__init__()
        self.heads = heads
        self.query = nn.Linear(width, width, bias=False)
        self.key = nn.Linear(width, width, bias=False)
        self.value = nn.Linear(width, width, bias=False)
        self.out = nn.Linear(width, width, bias=False)
        self.qk_norm = qk_norm
        if qk_norm:
            self.q_norm, self.k_norm = RMSNorm(width // heads), RMSNorm(width // heads)

    def q(self, x):
        q = self.query(x).view(x.shape[0], x.shape[1], self.heads, -1)
        return self.q_norm(q) if self.qk_norm else q

    def kv(self, x):
        b, t = x.shape[:2]
        k = self.key(x).view(b, t, self.heads, -1)
        if self.qk_norm:
            k = self.k_norm(k)
        return k, self.value(x).view(b, t, self.heads, -1)


class SwiGLU(nn.Module):
    def __init__(self, width: int, hidden: int):
        super().__init__()
        self.gate = nn.Linear(width, hidden, bias=False)
        self.up = nn.Linear(width, hidden, bias=False)
        self.down = nn.Linear(hidden, width, bias=False)

    def forward(self, x):
        return self.down(F.silu(self.gate(x)) * self.up(x))


class DecoderLayer(nn.Module):
    def __init__(self, width: int, heads: int, mlp_dim: int, qk_norm: bool):
        super().__init__()
        self.norm_sa, self.norm_ca, self.norm_mlp = RMSNorm(width), RMSNorm(width), RMSNorm(width)
        self.self_attn = Attention(width, heads, qk_norm)
        self.cross_attn = Attention(width, heads, qk_norm)
        self.mlp = SwiGLU(width, mlp_dim)

    def step(self, x, pos: int, cos, sin, cache: Dict[str, torch.Tensor]):
        """x: (B, 1, D). cache: k, v (B, H, L, hd) written at pos; ck, cv (B, H, N, hd)."""
        b = x.shape[0]
        h = self.norm_sa(x)
        sa = self.self_attn
        k1, v1 = sa.kv(h)
        k1 = rope(k1, cos, sin)
        q = rope(sa.q(h), cos, sin)
        cache["k"][:, :, pos] = k1[:, 0]
        cache["v"][:, :, pos] = v1[:, 0]
        o = F.scaled_dot_product_attention(q.transpose(1, 2), cache["k"][:, :, :pos + 1],
                                           cache["v"][:, :, :pos + 1])
        x = x + sa.out(o.transpose(1, 2).reshape(b, 1, -1))
        ca = self.cross_attn
        qc = ca.q(self.norm_ca(x))
        o = F.scaled_dot_product_attention(qc.transpose(1, 2), cache["ck"], cache["cv"])
        x = x + ca.out(o.transpose(1, 2).reshape(b, 1, -1))
        return x + self.mlp(self.norm_mlp(x))


class TextDecoder(nn.Module):
    def __init__(self, arch: dict):
        super().__init__()
        width = arch["dec_width"]
        self.heads = arch["dec_heads"]
        self.embed = nn.Embedding(arch["vocab_padded"], width)
        self.mem_proj = nn.Linear(arch["enc_width"], width)
        self.depth = arch["dec_depth"]
        for i in range(self.depth):
            self.add_module(f"layer_{i}", DecoderLayer(width, self.heads, arch["dec_mlp_dim"], arch["dec_qk_norm"]))
        self.final_norm = RMSNorm(width)
        cos, sin = rope_tables(arch["max_len"], width // self.heads, arch["rope_base"])
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    def layers(self):
        return [getattr(self, f"layer_{i}") for i in range(self.depth)]

    def init_cache(self, memory, max_steps: int) -> List[Dict[str, torch.Tensor]]:
        mem = self.mem_proj(memory)
        b = memory.shape[0]
        caches = []
        for layer in self.layers():
            ck, cv = layer.cross_attn.kv(mem)
            hd = ck.shape[-1]
            caches.append({"k": mem.new_zeros(b, self.heads, max_steps, hd),
                           "v": mem.new_zeros(b, self.heads, max_steps, hd),
                           "ck": ck.transpose(1, 2).contiguous(), "cv": cv.transpose(1, 2).contiguous()})
        return caches

    def step(self, token, pos: int, caches):
        """token: (B,) int64. Returns the logits (B, vocab_padded) float32."""
        x = self.embed(token)[:, None]
        cos, sin = self.rope_cos[pos:pos + 1], self.rope_sin[pos:pos + 1]
        for layer, cache in zip(self.layers(), caches):
            x = layer.step(x, pos, cos, sin, cache)
        return self.final_norm(x)[:, 0] @ self.embed.weight.T


class Decimer3(nn.Module):
    def __init__(self, arch: dict):
        super().__init__()
        self.arch = dict(arch)
        self.img = ImageEncoder(arch)
        self.dec = TextDecoder(arch)


def stride8_channels(stages) -> int:
    """Channels of the first stage whose output has stride 8 (the stem has stride 2)."""
    stride = 2
    for _, _, s, ch, _ in stages:
        stride *= s
        if stride == 8:
            return ch
    raise ValueError("no stride-8 stage in the CNN")
