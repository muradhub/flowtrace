"""Run E1-E4 on the held-out seeds and write ``results/*.csv``.

    python -m experiments.run_all            # all seeds (about 40 minutes on 8 CPU cores)
    python -m experiments.run_all --seeds 100 101

Rows of seeds not being run are kept from the existing CSV files, so banks can be run one
process at a time (which keeps peak memory to one bank).
"""

from __future__ import annotations

import argparse
import time
import warnings

import pandas as pd

from experiments import e1_benchmark, e2_generalisation, e3_label_bias, e4_ablation
from experiments.common import RESULTS, SEEDS, log, setup_logging, study, write


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs="*", default=list(SEEDS))
    args = p.parse_args()
    setup_logging("run_all")
    warnings.filterwarnings("ignore", category=UserWarning)
    out = {}
    for name in ("e1_benchmark", "e1_schemes", "e2_generalisation", "e3_label_bias", "e4_ablation"):
        path = RESULTS / f"{name}.csv"
        old = pd.read_csv(path) if path.exists() else pd.DataFrame({"seed": []})
        out[name] = [old[~old["seed"].isin(args.seeds)]]
    t0 = time.time()
    for seed in args.seeds:
        s = study(seed)
        scores = e1_benchmark.detector_scores(s, seed)
        bench, schemes = e1_benchmark.run(s, seed, scores)
        out["e1_benchmark"].append(bench)
        out["e1_schemes"].append(schemes)
        cap = bench[bench["budget"] == s.mcfg.alerts_per_week].set_index("detector")
        log.info("seed %d E1 detection at capacity: %s", seed, cap["detection_rate"].round(2).to_dict())
        out["e2_generalisation"].append(e2_generalisation.run(s, seed, scores))
        log.info("seed %d E2 done", seed)
        out["e3_label_bias"].append(e3_label_bias.run(s, seed, scores))
        log.info("seed %d E3 done", seed)
        out["e4_ablation"].append(e4_ablation.run(s, seed))
        log.info("seed %d E4 done (%.0f min elapsed)", seed, (time.time() - t0) / 60)
        for name, parts in out.items():  # write after every seed so a long run can be inspected
            write(pd.concat(parts, ignore_index=True), f"{name}.csv")


if __name__ == "__main__":
    main()
