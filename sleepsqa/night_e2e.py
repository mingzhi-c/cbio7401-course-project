import json, os, re, sys
from multiprocessing import Pool
import numpy as np, torch
from transformers import AutoTokenizer
sys.path.insert(0, os.path.expanduser("~/sleepsqa/code"))
from build_sqa import EPOCH, LETTERS, QUESTIONS, ROOT, STAGES, TEST_SHHS, central, extract, load, staging_items
from build_night import metrics
from model import Config, SleepQA
from rules import describe
from train import CHAT
def night(record):
    return record["subject_id"], extract(("SHHS", {k: v for k, v in record.items() if k not in ("label", "task_meta")}, central(record), staging_items(record)))
if __name__ == "__main__":
    rows = [json.loads(line) for line in open(ROOT + "sqa/test_night.jsonl")]
    length = {row["subject_id"]: row["seconds"] // EPOCH for row in rows}
    with Pool(48) as pool:
        nights = dict(pool.map(night, [record for record in load("SHHS", TEST_SHHS) if record["subject_id"] in length]))
    tokenizer = AutoTokenizer.from_pretrained(ROOT + "tokenizer"); tokenizer.padding_side = "right"
    letter_ids = tokenizer.convert_tokens_to_ids(list(LETTERS))
    question = CHAT.format(question=QUESTIONS["sleep_staging"] + " Options: " + " ".join(f"({letter}){stage}" for letter, stage in zip(LETTERS, STAGES)))
    truth = {subject: np.array([STAGES.index(row["label"]) for row in found]) for subject, (signals, found) in nights.items()}
    def report(name, predicted):
        t, p = np.concatenate(list(truth.values())), np.concatenate([predicted[s][[row["start_sec"] // EPOCH for row in nights[s][1]]] for s in truth])
        print(f"== {name}: epoch accuracy on {len(truth)} SHHS test nights {np.mean(t == p):.3f} recall W N1 N2 N3 R {[round(float(np.mean(p[t == s] == s)), 2) for s in range(5)]} epochs {len(t)}")
        answers = {}
        for row in rows:
            edges = [float(x) for x in re.findall(r"\([A-E]\)(?:below )?([\d.]+)", row["question"])][1:]
            answers[row["id"]] = LETTERS[int(np.digitize(metrics(predicted[row["subject_id"]])[row["task"]], edges))]
        for task in sorted({row["task"] for row in rows}):
            part = [row for row in rows if row["task"] == task]
            error = [abs(metrics(predicted[row["subject_id"]])[task] - row["detail"]["value"]) for row in part]
            print(f"   {task:24s} n {len(part)} accuracy {np.mean([answers[row['id']] == row['answer'] for row in part]):.3f} median absolute error {np.nanmedian(error):.1f}")
        with open(f"{ROOT}runs/night_{name}.jsonl", "w") as file:
            file.writelines(json.dumps({"id": key, "answer": value}) + "\n" for key, value in answers.items())
    full = {}
    for subject, (signals, found) in nights.items():
        full[subject] = np.zeros(length[subject], int); full[subject][[row["start_sec"] // EPOCH for row in found]] = truth[subject]
    report("expert stages + code", full)
    for name, evidence in (("answer_v2", 0), ("evidence_v2", 1)):
        model = SleepQA(Config()).cuda(); model.load_state_dict(torch.load(f"{ROOT}runs/{name}/model.pt")); model.eval()
        predicted = {}
        for subject, (signals, found) in nights.items():
            tokens = tokenizer([question + ("<think>" + describe(row["rule"], "sleep_staging") + "</think>\n" if evidence else "") for row in found], padding=True, return_tensors="pt")
            last, x, out = tokens.attention_mask.sum(1) - 1, torch.from_numpy(np.stack(signals)), []
            for i in range(0, len(x), 512):
                with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
                    hidden = model(x[i:i + 512].cuda().float(), tokens.input_ids[i:i + 512].cuda())
                    out += model.head(hidden[torch.arange(len(hidden)), last[i:i + 512]]).float()[:, letter_ids].argmax(1).tolist()
            predicted[subject] = np.zeros(length[subject], int); predicted[subject][[row["start_sec"] // EPOCH for row in found]] = out
        report(name + " stages + code", predicted)
