import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer

from train import ROOT, parse_args, train

SEP = 50257
ELECTRODES = (39, 43)
PATCH = 200
QUESTION = "Question: {question} Answer: ("


class Attention(nn.Module):
    def __init__(self, dim, n_heads, bias):
        super().__init__()
        self.n_heads = n_heads
        self.c_attn = nn.Linear(dim, 3 * dim, bias=bias)
        self.c_proj = nn.Linear(dim, dim, bias=bias)

    def forward(self, x, mask):
        q, k, v = [part.unflatten(-1, (self.n_heads, -1)).transpose(1, 2) for part in self.c_attn(x).chunk(3, -1)]
        return self.c_proj(F.scaled_dot_product_attention(q, k, v, attn_mask=mask).transpose(1, 2).flatten(2))


class MLP(nn.Module):
    def __init__(self, dim, bias):
        super().__init__()
        self.c_fc = nn.Linear(dim, 4 * dim, bias=bias)
        self.c_proj = nn.Linear(4 * dim, dim, bias=bias)

    def forward(self, x):
        return self.c_proj(F.gelu(self.c_fc(x)))


class Block(nn.Module):
    def __init__(self, dim, n_heads, bias):
        super().__init__()
        self.ln_1 = nn.LayerNorm(dim, bias=bias)
        self.attn = Attention(dim, n_heads, bias)
        self.ln_2 = nn.LayerNorm(dim, bias=bias)
        self.mlp = MLP(dim, bias)

    def forward(self, x, mask):
        x = x + self.attn(self.ln_1(x), mask)
        return x + self.mlp(self.ln_2(x))


class TemporalConv(nn.Module):
    def __init__(self, dim, channels=16):
        super().__init__()
        self.conv1 = nn.Conv2d(1, channels, (1, 15), (1, 8), (0, 7))
        self.norm1 = nn.GroupNorm(4, channels)
        self.conv2 = nn.Conv2d(channels, channels, (1, 3), padding=(0, 1))
        self.norm2 = nn.GroupNorm(4, channels)
        self.conv3 = nn.Conv2d(channels, channels, (1, 3), padding=(0, 1))
        self.norm3 = nn.GroupNorm(4, channels)
        self.l = nn.Sequential(nn.Linear(400, dim), nn.GELU())

    def forward(self, x):
        x = F.gelu(self.norm1(self.conv1(x[:, None])))
        x = F.gelu(self.norm2(self.conv2(x)))
        x = F.gelu(self.norm3(self.conv3(x)))
        return self.l(x.permute(0, 2, 3, 1).flatten(2))


class Tokenizer(nn.Module):
    def __init__(self, dim, n_layers, n_heads):
        super().__init__()
        self.patch_embed = TemporalConv(dim)
        self.pos_embed = nn.Embedding(256, dim)
        self.time_embed = nn.Embedding(64, dim)
        self.blocks = nn.ModuleList([Block(dim, n_heads, False) for _ in range(n_layers)])
        self.fc_norm = nn.LayerNorm(dim, eps=1e-6)

    def forward(self, patches, electrode, second, mask):
        time = self.time_embed.weight
        if second.max() >= len(time):
            time = F.interpolate(time.T[None], int(second.max()) + 1, mode="linear", align_corners=True)[0].T
        x = self.patch_embed(patches) + self.pos_embed(electrode) + time[second]
        for block in self.blocks:
            x = block(x, mask)
        return self.fc_norm(x)


class GPT(nn.Module):
    def __init__(self, dim, n_layers, n_heads, bias):
        super().__init__()
        self.transformer = nn.ModuleDict({
            "wte": nn.Embedding(50304, dim),
            "wpe": nn.Embedding(1024, dim),
            "h": nn.ModuleList([Block(dim, n_heads, bias) for _ in range(n_layers)]),
            "ln_f": nn.LayerNorm(dim, bias=bias),
        })
        self.lm_head = nn.Linear(dim, 50304 + 8192, bias=False)


class NeuroLM(nn.Module):
    def __init__(self, n_layer, n_head, n_embd, bias, **unused):
        super().__init__()
        self.tokenizer = Tokenizer(n_embd, 12, 12).requires_grad_(False)
        self.pos_embed = nn.Embedding(256, n_embd)
        self.GPT2 = GPT(n_embd, n_layer, n_head, bias)

    @property
    def head(self):
        return self.GPT2.lm_head

    def forward(self, signal, ids):
        signal = torch.fft.irfft(torch.fft.rfft(signal), 2 * signal.shape[-1]) * 2 / 100
        present = signal.abs().amax(-1) > 0
        seconds = signal.shape[-1] // PATCH
        patches = signal.unflatten(-1, (seconds, PATCH)).transpose(1, 2).flatten(1, 2)
        electrode = torch.tensor(ELECTRODES, device=signal.device).repeat(seconds)
        second = torch.arange(seconds, device=signal.device).repeat_interleave(len(ELECTRODES))
        present = present.repeat(1, seconds)
        eeg = self.tokenizer(patches, electrode, second, present[:, None, None]) + self.pos_embed(electrode)
        ids = F.pad(ids, (1, 0), value=SEP)
        position = torch.cat((second, torch.arange(seconds, seconds + ids.shape[1], device=signal.device)))
        visible = torch.cat((present, torch.ones_like(ids, dtype=torch.bool)), 1)
        mask = (position[:, None] >= position) & visible[:, None, None]
        x = torch.cat((eeg, self.GPT2.transformer.wte(ids)), 1) + self.GPT2.transformer.wpe(position)
        for block in self.GPT2.transformer.h:
            x = block(x, mask)
        return self.GPT2.transformer.ln_f(x[:, 1 - ids.shape[1]:])


if __name__ == "__main__":
    torch.manual_seed(42)
    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    tokenizer.pad_token = tokenizer.eos_token
    checkpoint = torch.load(ROOT + "neurolm/NeuroLM-B.weights.pt", map_location="cpu")
    model = NeuroLM(**checkpoint["model_args"])
    model.load_state_dict(checkpoint["model"])
    train(parse_args(out=ROOT + "runs/neurolm"), model.cuda(), tokenizer, QUESTION)
