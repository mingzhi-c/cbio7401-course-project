import json, os, sys
import numpy as np
import torch
sys.path.insert(0, os.path.expanduser("~/sleepsqa/code"))
from transformers import AutoTokenizer
from model import Config, SleepQA
from neurolm import NeuroLM, QUESTION
from train import CHAT, LETTERS, ROOT, SQA, Args, evaluate


def scale(factor):
    return lambda signal, rng: signal * factor


def noise(decibel):
    return lambda signal, rng: signal + rng.standard_normal(signal.shape, dtype=np.float32) * signal.std(-1, keepdims=True) * 10 ** (-decibel / 20)


def drop(channel):
    return lambda signal, rng: signal * (np.arange(signal.shape[1]) != channel)[None, :, None]


conditions = {**{f"scale{factor}": scale(factor) for factor in [0.1, 0.2, 0.5, 1, 2, 5, 10]}, **{f"noise{decibel}": noise(decibel) for decibel in [20, 10, 5, 0]}, **{f"drop{channel}": drop(channel) for channel in [0, 1]}}
names = sys.argv[1].split(",") if len(sys.argv) > 1 else list(conditions)
rows = [json.loads(line) for line in open(ROOT + "sqa/test_v3_30.jsonl")]
source = {name: np.load(ROOT + "sqa/" + name).astype(np.float32) for name in sorted({row["file"] for row in rows})}
args = Args(out=ROOT + "runs/perturb")
os.makedirs(args.out, exist_ok=True)
for name in names:
    for file, signal in source.items():
        np.save(ROOT + f"sqa/perturb_{name}_{file}", conditions[name](signal, np.random.default_rng(0)).astype(np.float32))
    open(ROOT + f"sqa/perturb_{name}.jsonl", "w").writelines(json.dumps({**row, "file": f"perturb_{name}_{row['file']}"}) + "\n" for row in rows)
tokenizer = AutoTokenizer.from_pretrained(ROOT + "tokenizer"); tokenizer.padding_side = "right"
letters = torch.tensor(tokenizer.convert_tokens_to_ids(list(LETTERS)), device="cuda")
close = tokenizer.encode("</think>\n")
gpt2 = AutoTokenizer.from_pretrained("gpt2"); gpt2.pad_token = gpt2.eos_token; gpt2.padding_side = "right"
gpt2_letters = torch.tensor(gpt2.convert_tokens_to_ids(list(LETTERS)), device="cuda")
ours = SleepQA(Config()).cuda(); ours.load_state_dict(torch.load(ROOT + "runs/think_v2/model.pt"))
neurolm = NeuroLM(**torch.load(ROOT + "neurolm/NeuroLM-B.weights.pt", map_location="cpu")["model_args"]); neurolm.load_state_dict(torch.load(ROOT + "runs/neurolm_v2/model.pt", map_location="cpu")); neurolm.cuda()
print("parameters ours", sum(p.numel() for p in ours.parameters()), "neurolm", sum(p.numel() for p in neurolm.parameters()), flush=True)
with torch.no_grad():
    for name in names:
        path = ROOT + f"sqa/perturb_{name}"
        print("==", name, "ours", flush=True); evaluate(ours, SQA(path, tokenizer, CHAT, 1, cue=1), letters, args, f"{name}_ours", close)
        print("==", name, "neurolm", flush=True); evaluate(neurolm, SQA(path, gpt2, QUESTION, 0), gpt2_letters, args, f"{name}_neurolm")
        for file in source:
            os.remove(ROOT + f"sqa/perturb_{name}_{file}")
truth = {row["id"]: row for row in rows}
stored = {"ours": "runs/think_v2/predictions_generated_step020000.jsonl", "neurolm": "runs/neurolm_v2/predictions_evidence0_step020000.jsonl"}
for name in names:
    for model in ["ours", "neurolm"]:
        answer = {json.loads(line)["id"]: json.loads(line)["answer"] for line in open(f"{args.out}/predictions_{name}_{model}.jsonl")}
        saved = {json.loads(line)["id"]: json.loads(line)["answer"] for line in open(ROOT + stored[model])}
        tasks = {task: np.mean([answer[key] == row["answer"] for key, row in truth.items() if row["task"] == task]) for task in ["sleep_staging", "spindle", "k_complex", "arousal"]}
        print("SUMMARY", name, model, "all %.3f" % np.mean([answer[key] == row["answer"] for key, row in truth.items()]), " ".join(f"{task} {value:.3f}" for task, value in tasks.items()), "same_as_stored %d" % sum(answer[key] == saved[key] for key in truth))
