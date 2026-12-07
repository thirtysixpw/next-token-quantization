import csv
import math

import numpy as np

from .metrics import FIELDS
from .run import MODES, digest, index


def require(condition, message):
    if not condition:
        raise ValueError(message)


def validate(root):
    run, docs, tokens = index(root)
    tables = {}
    for name, fields in FIELDS.items():
        path = root / (name + ".csv")
        require(
            run.get("export_hashes", {}).get(path.name) == digest(path),
            f"Changed CSV: {name}",
        )
        with path.open(encoding="utf8") as f:
            reader = csv.DictReader(f)
            require(reader.fieldnames == fields.split(), f"Invalid schema: {name}")
            tables[name] = list(reader)
    positions = tables["positions"]
    n = run["N"]
    require(len(positions) == n, "Invalid position count")
    flips = {m: 0 for m in MODES}
    matched = {"tune": [], "eval": []}
    deltas = []
    singleton = ("h2_summary", "h3_summary")
    require(all(len(tables[k]) == 1 for k in singleton), "Invalid summary count")
    s = tables["h2_summary"][0]
    for doc, t in zip(docs, tokens, strict=True):
        for j, target in enumerate(t["token_ids"][1:], 1):
            i = int(doc["first_row"]) + j - 1
            r = positions[i]
            require(
                (
                    int(r["row_index"]),
                    int(r["doc_id"]),
                    r["split"],
                    int(r["target_index"]),
                    int(r["target_id"]),
                )
                == (i, t["doc_id"], doc["split"], j, target),
                "Wrong position key or target",
            )
            for m in ("q8", "q4"):
                flip = int(r["flip_" + m])
                require(
                    flip == (r["top1_" + m] != r["top1_base"]), "Inconsistent leader"
                )
                flips[m] += flip
            match = r["flip_q4"] == "0"
            if match:
                matched[r["split"]].append(t["doc_id"])
            require(
                bool(r["kl_q4_after"])
                == (bool(s["alpha"]) and match and r["split"] == "eval"),
                "Wrong corrected KL mask",
            )
            d = float(r["delta_nll_q4"])
            require(
                math.isclose(
                    float(r["nll_q4"]) - float(r["nll_base"]), d, abs_tol=1e-12
                ),
                "Wrong delta",
            )
            deltas.append(d)
    metrics = tables["metrics"]
    require([m["mode"] for m in metrics] == list(MODES), "Invalid modes")
    for m in metrics:
        require(
            int(m["n_positions"]) == n
            and int(m["top1_agree_count"]) == n - flips[m["mode"]],
            "Metric counts differ from positions",
        )
    bins = tables["h1_margin"]
    total = bins[-1]
    require(total["scope"] == "all_stratified", "Missing stratified total")
    for field in ("n", "n11", "n10", "n01", "n00"):
        require(
            sum(int(b[field]) for b in bins[:-1]) == int(total[field]), "Wrong H1 total"
        )
    a, b, c, d = (int(total[k]) for k in ("n11", "n10", "n01", "n00"))
    require(
        a + b + c + d == n and a + b == flips["q8"] and a + c == flips["q4"],
        "Inconsistent H1 counts",
    )
    for part, ids in matched.items():
        require(
            len(ids) == int(s[f"n_{part}_matched"])
            and len(set(ids)) == int(s[f"n_{part}_docs_matched"]),
            "Inconsistent H2 mask counts",
        )
    selected = [r for r in tables["h2_search"] if int(r["selected"])]
    require(
        [r["alpha"] for r in selected] == ([s["alpha"]] if s["alpha"] else []),
        "Invalid H2 selection",
    )
    h = tables["h3_summary"][0]
    d = np.asarray(deltas)
    require(
        [int(h[k]) for k in ("n_better", "n_worse", "n_equal")]
        == [np.sum(d < 0), np.sum(d > 0), np.sum(d == 0)]
        and int(h["n"]) == n,
        "Invalid H3 counts",
    )
    ratio = float(metrics[2]["ppl"]) / float(metrics[0]["ppl"])
    require(
        all(
            math.isclose(x, ratio, rel_tol=1e-10)
            for x in (
                math.exp(d.mean()),
                math.exp(float(h["mean_delta_nll"])),
                float(h["ppl_ratio_q4"]),
            )
        ),
        "Inconsistent PPL ratio",
    )
