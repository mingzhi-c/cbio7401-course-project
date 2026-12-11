import json
import sys
from multiprocessing import Pool

import numpy as np
from tqdm import tqdm

from build_sqa import ROOT
from rules import measure


def work(job):
    name, index = job
    return measure(np.array(SIGNALS[name][index], np.float32))


if __name__ == "__main__":
    rows = []
    for source in sys.argv[2:]:
        with open(f"{ROOT}sqa/{source}.jsonl") as file:
            for row in map(json.loads, file):
                row.pop("evidence", None)
                rows.append({"file": source + ".npy", "seconds": 30, **row})
    SIGNALS = {name: np.load(ROOT + "sqa/" + name, mmap_mode="r") for name in {row["file"] for row in rows}}
    with Pool(64) as pool:
        for row, rule in zip(rows, tqdm(pool.imap(work, [(row["file"], row["index"]) for row in rows], chunksize=500), total=len(rows))):
            row["rule"] = rule
    with open(f"{ROOT}sqa/{sys.argv[1]}.jsonl", "w") as file:
        file.writelines(json.dumps(row) + "\n" for row in rows)
    print("rows", len(rows))
