import json
import os
import sys
import time
from collections import Counter
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torch.utils.tensorboard import SummaryWriter
from transformers import AutoTokenizer

from model import Config, SleepQA
from rules import describe
from score import score

ROOT = os.path.expanduser("~/sleepsqa/")
LETTERS = "ABCDE"
CHAT = "<|im_start|>user\n{question}<|im_end|>\n<|im_start|>assistant\n"
CUE = "\nProvide key feature cues first, then answer."


@dataclass
class Args:
    train: str = ROOT + "sqa/train_v2"
    test: str = ROOT + "sqa/test_v3"
    out: str = ROOT + "runs/answer"
    evidence: int = 0
    evidence_rate: float = 1.0
    balance: int = 0
    think: int = 0
    spectrum: int = 0
    signal: int = 1
    batch_size: int = 256
    steps: int = 20000
    lr: float = 2e-4
    warmup_steps: int = 1000
    decay_fraction: float = 0.1
    eval_every: int = 2000
    log_every: int = 50
    num_workers: int = 8
    dim: int = 768
    n_layers: int = 12


class SQA(Dataset):
    def __init__(self, path, tokenizer, template, evidence, evidence_rate=1.0, balance=0, cue=0):
        with open(path + ".jsonl") as file:
            self.rows = [json.loads(line) for line in file]
        self.signals = {name: torch.from_numpy(np.load(os.path.dirname(path) + "/" + name)) for name in sorted({row["file"] for row in self.rows})}
        self.seconds = torch.tensor([row["seconds"] for row in self.rows])
        keep = torch.rand(len(self.rows), generator=torch.Generator().manual_seed(42)) < evidence_rate
        think = ["<think>" + describe(row["rule"], row["task"]) + "</think>\n" if evidence and kept else "" for row, kept in zip(self.rows, keep.tolist())]
        prompt = [template.format(question=row["question"] + (CUE if cue and block else "")) for row, block in zip(self.rows, think)]
        tokens = tokenizer([head + block for head, block in zip(prompt, think)], padding=True, return_tensors="pt")
        self.ids, self.last = tokens.input_ids, tokens.attention_mask.sum(1) - 1
        self.start = tokenizer(prompt, padding=True, return_tensors="pt").attention_mask.sum(1)
        letter_ids = tokenizer.convert_tokens_to_ids(list(LETTERS))
        self.answer = torch.tensor([letter_ids[LETTERS.index(row["answer"])] for row in self.rows])
        self.n_options = torch.tensor([row["question"].count("(") for row in self.rows])
        counts = Counter(row["task"] for row in self.rows)
        cells = Counter((row["task"], row["label"]) for row in self.rows)
        classes = Counter(task for task, label in cells)
        share = [cells[row["task"], row["label"]] * classes[row["task"]] / counts[row["task"]] if balance else 1 for row in self.rows]
        self.weights = torch.tensor([counts[row["task"]] ** -0.5 / part for row, part in zip(self.rows, share)])

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        return self.signals[self.rows[index]["file"]][self.rows[index]["index"]], self.ids[index], self.last[index], self.start[index], self.answer[index], self.n_options[index], index


def answer_logits(model, signal, ids, last, args):
    hidden = model(signal.float() * args.signal, ids[:, :last.max() + 1])
    return model.head(hidden[torch.arange(len(ids)), last]).float()


def generate(model, signal, ids, start, args, close, newline, limit=280):
    rows = torch.arange(len(ids), device="cuda")
    text = torch.cat((ids[:, :start.max()], ids.new_zeros(len(ids), limit + 2)), 1)
    text = text * (torch.arange(text.shape[1], device="cuda") < start[:, None])
    last, active = start - 1, torch.ones_like(start, dtype=torch.bool)
    for _ in range(limit):
        token = answer_logits(model, signal, text, last, args).argmax(1)
        last = last + active
        text[rows[active], last[active]] = token[active]
        active = active & (token != close)
        if not active.any():
            break
    last = last + active
    text[rows[active], last[active]] = close
    text[rows, last + 1] = newline
    return text, last + 1


def think_losses(model, signal, ids, last, start, answer, args, tau=5.0):
    width = last.max()
    hidden = model(signal.float() * args.signal, ids[:, :width + 1])
    answer_loss = F.cross_entropy(model.head(hidden[torch.arange(len(ids)), last]).float(), answer, reduction="none")
    position = torch.arange(width, device="cuda")
    mask = (position >= start[:, None] - 1) & (position < last[:, None])
    token_loss = F.cross_entropy(model.head(hidden[:, :width][mask]).float(), ids[:, 1:width + 1][mask], reduction="none")
    think_loss = torch.zeros_like(answer_loss).index_add_(0, torch.nonzero(mask)[:, 0], token_loss) / mask.sum(1).clamp(min=1)
    return (answer_loss + torch.exp(-answer_loss.detach() / tau) * think_loss).mean(), think_loss.sum() / (start <= last).sum().clamp(min=1)


def augment(signal):
    both = signal[:, 1].abs().amax(1) > 0
    random = torch.rand(2, len(signal), device=signal.device)
    signal = torch.where((both & (random[0] < 0.5))[:, None, None], signal.flip(1), signal)
    return signal * torch.stack((torch.ones_like(both), ~(both & (random[1] < 0.3))), 1)[:, :, None]


@torch.no_grad()
def evaluate(model, dataset, letter_ids, args, name, close=None):
    model.eval()
    predictions = {}
    for batch in DataLoader(dataset, batch_sampler=[chunk.tolist() for value in dataset.seconds.unique() for chunk in torch.nonzero(dataset.seconds == value)[:, 0].split(args.batch_size)]):
        signal, ids, last, start, answer, n_options, index = [tensor.cuda() for tensor in batch]
        with torch.autocast("cuda", torch.bfloat16):
            if close:
                ids, last = generate(model, signal, ids, start, args, *close)
            logits = answer_logits(model, signal, ids, last, args)[:, letter_ids]
        logits = logits.masked_fill(torch.arange(len(LETTERS), device="cuda") >= n_options[:, None], -float("inf"))
        predictions.update({dataset.rows[i]["id"]: LETTERS[j] for i, j in zip(index.tolist(), logits.argmax(1).tolist())})
    model.train()
    with open(f"{args.out}/predictions_{name}.jsonl", "w") as file:
        file.writelines(json.dumps({"id": key, "answer": value}) + "\n" for key, value in predictions.items())
    score(dataset.rows, predictions)


def train(args, model, tokenizer, template):
    os.makedirs(args.out, exist_ok=True)
    letter_ids = torch.tensor(tokenizer.convert_tokens_to_ids(list(LETTERS)), device="cuda")
    train_set = SQA(args.train, tokenizer, template, args.evidence, args.evidence_rate, args.balance, args.think)
    test_sets = {evidence: SQA(args.test, tokenizer, template, evidence, cue=args.think) for evidence in sorted({0, args.evidence} if args.evidence_rate < 1 else {args.evidence})}
    close = tokenizer.encode("</think>\n")
    writer = SummaryWriter(args.out, flush_secs=30)
    tied = model.head.weight
    decay = [param for param in model.parameters() if param.dim() == 2 and param is not tied]
    no_decay = [param for param in model.parameters() if param.dim() != 2 or param is tied]
    optimizer = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1}, {"params": no_decay, "weight_decay": 0.0}], betas=(0.9, 0.95))
    generator = torch.Generator().manual_seed(42)
    groups = torch.stack([train_set.weights * (train_set.seconds == value) for value in train_set.seconds.unique()])
    pick = torch.multinomial(groups.sum(1), args.steps, replacement=True, generator=generator)
    batches = [torch.multinomial(groups[i], args.batch_size, replacement=True, generator=generator).tolist() for i in pick.tolist()]
    loader = iter(DataLoader(train_set, batch_sampler=batches, num_workers=args.num_workers, pin_memory=True))
    start_time = time.time()
    for step in range(1, args.steps + 1):
        signal, ids, last, start, answer, n_options, index = [tensor.cuda(non_blocking=True) for tensor in next(loader)]
        with torch.autocast("cuda", torch.bfloat16):
            if args.think:
                loss, think_loss = think_losses(model, augment(signal), ids, last, start, answer, args)
            else:
                loss = F.cross_entropy(answer_logits(model, augment(signal), ids, last, args), answer)
        loss.backward()
        lr = args.lr * min(step / args.warmup_steps, 1, (args.steps - step + 1) / (args.decay_fraction * args.steps))
        for group in optimizer.param_groups:
            group["lr"] = lr
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        if step % args.log_every == 0:
            speed = args.log_every / (time.time() - start_time)
            writer.add_scalar("train/loss", loss.item(), step)
            writer.add_scalar("train/lr", lr, step)
            if args.think:
                writer.add_scalar("train/think_loss", think_loss.item(), step)
            print(f"step {step}/{args.steps} loss {loss.item():.4f} lr {lr:.2e} grad {grad_norm.item():.3f} steps/s {speed:.2f}", flush=True)
            start_time = time.time()
        if step % args.eval_every == 0 or step == args.steps:
            for evidence, test_set in test_sets.items():
                print(f"step {step} evidence {evidence} test", flush=True)
                evaluate(model, test_set, letter_ids, args, f"evidence{evidence}_step{step:06d}")
            if args.think:
                print(f"step {step} generated test", flush=True)
                evaluate(model, test_sets[1], letter_ids, args, f"generated_step{step:06d}", close)
            torch.save(model.state_dict(), f"{args.out}/model.pt")
            start_time = time.time()


def parse_args(**defaults):
    overrides = {key: type(getattr(Args, key))(value) for key, value in (arg.split("=", 1) for arg in sys.argv[1:])}
    return Args(**{**defaults, **overrides})


if __name__ == "__main__":
    torch.manual_seed(42)
    args = parse_args()
    tokenizer = AutoTokenizer.from_pretrained(ROOT + "tokenizer")
    tokenizer.padding_side = "right"
    train(args, SleepQA(Config(dim=args.dim, hidden_dim=3 * args.dim, n_layers=args.n_layers, spectrum=args.spectrum)).cuda(), tokenizer, CHAT)
