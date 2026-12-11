import json
import sys

import numpy as np

from score import score

READOUT = {"spindle": "spindles", "k_complex": "k_complexes", "arousal": "frequency_shifts"}

with open(sys.argv[1]) as file:
    rows = [json.loads(line) for line in file]
for label in sorted({row["label"] for row in rows if row["task"] == "sleep_staging"}):
    rules = [row["rule"] for row in rows if row["task"] == "sleep_staging" and row["label"] == label]
    means = {name: np.mean([rule["rhythm"][name] for rule in rules]) for name in rules[0]["rhythm"]}
    means.update({name: np.mean([rule[name] for rule in rules]) for name in ("amplitude", "slow_wave_activity")})
    means.update({name: np.mean([len(rule[name]) > 0 for rule in rules]) for name in READOUT.values()})
    print(f"{label:20s} n {len(rules):6d} " + " ".join(f"{name} {value:.2f}" for name, value in means.items()))
binary = [row for row in rows if row["task"] in READOUT]
score(binary, {row["id"]: row["question"][row["question"].index(")Yes" if row["rule"][READOUT[row["task"]]] else ")No") - 1] for row in binary})
