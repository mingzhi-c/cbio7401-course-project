import os, sys
import torch
from transformers import AutoTokenizer
sys.path.insert(0, os.path.expanduser("~/sleepsqa/code"))
from neurolm import NeuroLM, QUESTION
from train import LETTERS, ROOT, SQA, evaluate, parse_args
args = parse_args(out=ROOT + "runs/neurolm", test=ROOT + "sqa/test_v3_30")
tokenizer = AutoTokenizer.from_pretrained("gpt2"); tokenizer.pad_token = tokenizer.eos_token; tokenizer.padding_side = "right"
model = NeuroLM(**torch.load(ROOT + "neurolm/NeuroLM-B.weights.pt", map_location="cpu")["model_args"])
model.load_state_dict(torch.load(ROOT + "runs/neurolm/model.pt", map_location="cpu"))
evaluate(model.cuda(), SQA(args.test, tokenizer, QUESTION, 0), torch.tensor(tokenizer.convert_tokens_to_ids(list(LETTERS)), device="cuda"), args, "test_v3_30")
