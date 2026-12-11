import json
import sys

from sklearn.metrics import accuracy_score, f1_score


def score(rows, predictions):
    groups = {}
    for row in rows:
        groups.setdefault(row["task"], []).append((row["answer"], predictions.get(row["id"], "")))
        groups.setdefault(row["task"] + "/" + row["dataset"], []).append(groups[row["task"]][-1])
    for name, pairs in sorted(groups.items()):
        truth, predicted = zip(*pairs)
        print(f"{name:40s} n {len(pairs):5d}  accuracy {accuracy_score(truth, predicted):.3f}  macro-F1 {f1_score(truth, predicted, labels=sorted(set(truth)), average='macro'):.3f}")


if __name__ == "__main__":
    with open(sys.argv[1]) as file:
        rows = [json.loads(line) for line in file]
    with open(sys.argv[2]) as file:
        predictions = {row["id"]: row["answer"] for row in map(json.loads, file)}
    score(rows, predictions)
