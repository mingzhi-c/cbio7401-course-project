from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class Config:
    dim: int = 768
    hidden_dim: int = 2304
    n_layers: int = 12
    head_dim: int = 64
    num_key_value_heads: int = 4
    vocab_size: int = 151936
    rope_base: float = 500000.0
    patch_size: int = 50
    n_channels: int = 2
    n_patches: int = 180
    spectrum: int = 0


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        y = x.float()
        y = y * torch.rsqrt(y.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (self.weight * y).type_as(x)


class MLP(nn.Module):
    def __init__(self, dim, hidden_dim):
        super().__init__()
        self.gate_proj = nn.Linear(dim, hidden_dim, bias=False)
        self.up_proj = nn.Linear(dim, hidden_dim, bias=False)
        self.down_proj = nn.Linear(hidden_dim, dim, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


def rope(pos, head_dim, base):
    inv_freq = base ** -(torch.arange(0, head_dim, 2, device=pos.device) / head_dim)
    angle = (pos[:, None] * inv_freq).repeat(1, 2)[:, None]
    return angle.cos(), angle.sin()


def apply_rope(x, cos, sin):
    x1, x2 = x.chunk(2, -1)
    return (x * cos + torch.cat((-x2, x1), -1) * sin).type_as(x)


def repeat_kv(x, n_rep):
    return x[:, :, :, None].expand(-1, -1, -1, n_rep, -1).flatten(2, 3)


def init_weights(model):
    for module in model.modules():
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, std=0.02)


class Attention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.head_dim = config.head_dim
        self.n_rep = config.dim // config.head_dim // config.num_key_value_heads
        kv_dim = config.num_key_value_heads * config.head_dim
        self.q_proj = nn.Linear(config.dim, config.dim, bias=False)
        self.k_proj = nn.Linear(config.dim, kv_dim, bias=False)
        self.v_proj = nn.Linear(config.dim, kv_dim, bias=False)
        self.o_proj = nn.Linear(config.dim, config.dim, bias=False)
        self.q_norm = RMSNorm(config.head_dim)
        self.k_norm = RMSNorm(config.head_dim)

    def forward(self, x, rope):
        b, l, _ = x.shape
        q = apply_rope(self.q_norm(self.q_proj(x).view(b, l, -1, self.head_dim)), *rope)
        k = apply_rope(self.k_norm(self.k_proj(x).view(b, l, -1, self.head_dim)), *rope)
        v = self.v_proj(x).view(b, l, -1, self.head_dim)
        q = q.transpose(1, 2)
        k = repeat_kv(k, self.n_rep).transpose(1, 2)
        v = repeat_kv(v, self.n_rep).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.o_proj(y.transpose(1, 2).flatten(2))


class TransformerBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.self_attn = Attention(config)
        self.mlp = MLP(config.dim, config.hidden_dim)
        self.input_norm = RMSNorm(config.dim)
        self.post_attention_norm = RMSNorm(config.dim)

    def forward(self, x, rope):
        x = x + self.self_attn(self.input_norm(x), rope)
        return x + self.mlp(self.post_attention_norm(x))


class SleepQA(nn.Module):
    def __init__(self, config=Config()):
        super().__init__()
        self.config = config
        self.patch = nn.Linear(config.patch_size + config.spectrum * (config.patch_size // 2 + 1), config.dim, bias=False)
        self.channel = nn.Embedding(config.n_channels, config.dim)
        self.time = nn.Embedding(config.n_patches, config.dim)
        self.embedding = nn.Embedding(config.vocab_size, config.dim)
        self.layers = nn.ModuleList([TransformerBlock(config) for _ in range(config.n_layers)])
        self.norm = RMSNorm(config.dim)
        self.head = nn.Linear(config.dim, config.vocab_size, bias=False)
        self.head.weight = self.embedding.weight
        init_weights(self)

    def forward(self, signal, ids):
        signal = (signal - signal.mean(-1, keepdim=True)) / (signal.std(-1, keepdim=True) + 1e-6)
        patches = signal.unflatten(-1, (-1, self.config.patch_size))
        if self.config.spectrum:
            patches = torch.cat((patches, torch.log1p(torch.fft.rfft(patches, norm="ortho").abs())), -1)
        patches = self.patch(patches)
        patches = patches + self.channel.weight[:, None] + self.time.weight[:patches.shape[2]]
        x = torch.cat((patches.flatten(1, 2), self.embedding(ids)), 1)
        rotary = rope(torch.arange(x.shape[1], device=x.device), self.config.head_dim, self.config.rope_base)
        for block in self.layers:
            x = block(x, rotary)
        return self.norm(x[:, -ids.shape[1]:])


if __name__ == "__main__":
    model = SleepQA()
    print(model(torch.randn(2, 2, 3000), torch.randint(0, 151936, (2, 40))).shape)
