"""Position-weighted metrics. Only the current vocabulary block is held in RAM."""

import math
import tempfile
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax

from .run import MODES, array, digest, index, save, table

FIELDS = {
    "positions": "row_index doc_id split target_index target_id top1_base top2_base top1_q8 top1_q4 p1_base p2_base margin_pp margin_bin flip_q8 flip_q4 kl_q8 kl_q4 nll_base nll_q8 nll_q4 delta_nll_q4 kl_q4_after",
    "metrics": "mode n_positions top1_agree_count top1_agreement mean_kl kl_p50 kl_p90 kl_p95 kl_p99 mean_nll ppl ppl_ratio_to_base",
    "h1_margin": "scope bin_id lower_pp upper_pp n n11 n10 n01 n00 flip_rate_q8 flip_rate_q4 expected_11 expected_00 lift excess_pp",
    "h2_search": "trial alpha n_positions mean_kl_tune selected",
    "h2_summary": "status alpha at_bound n_tune_matched n_eval_matched n_tune_docs_matched n_eval_docs_matched mean_kl_before_tune mean_kl_after_tune mean_kl_before_eval mean_kl_after_eval left_fraction removed_fraction",
    "h3_summary": "status n n_better n_worse n_equal mean_delta_nll mean_abs_delta_nll retained_fraction mean_positive_part mean_negative_part delta_p01 delta_p05 delta_p50 delta_p95 delta_p99 ppl_base ppl_q4 ppl_ratio_q4",
}


def kl(lp, lq):
    values = (np.exp(lp) * (lp - lq)).sum(axis=1)
    if not np.isfinite(values).all() or (values < -1e-9).any():
        raise ValueError("Invalid KL")
    return np.maximum(values, 0)


def position_rows(arrays, docs, tokens, batch):
    rows = []
    for doc, token in zip(docs, tokens, strict=True):
        targets = token["token_ids"][1:]
        for j in range(0, len(targets), batch):
            target = targets[j : j + batch]
            start = int(doc["first_row"]) + j
            sl = slice(start, start + len(target))
            idx = np.arange(len(target))
            logs, leaders = {}, {}
            for mode in MODES:
                z = arrays[mode][sl].astype(np.float64)
                if not np.isfinite(z).all():
                    raise ValueError(f"{mode}: nonfinite logits at block {start}")
                leaders[mode] = z.argmax(axis=1)
                logs[mode] = log_softmax(z, axis=1)
                if mode == "base":
                    z[idx, leaders[mode]] = -np.inf
                    second = z.argmax(axis=1)
            base = leaders["base"]
            p1 = np.exp(logs["base"][idx, base])
            p2 = np.exp(logs["base"][idx, second])
            kls = {m: kl(logs["base"], logs[m]) for m in ("q8", "q4")}
            for k, t in enumerate(target):
                row = dict(
                    row_index=start + k,
                    doc_id=token["doc_id"],
                    split=doc["split"],
                    target_index=j + k + 1,
                    target_id=t,
                    top2_base=second[k],
                    p1_base=p1[k],
                    p2_base=p2[k],
                    margin_pp=100 * (p1[k] - p2[k]),
                )
                for mode in MODES:
                    row["top1_" + mode] = leaders[mode][k]
                    row["nll_" + mode] = -logs[mode][k, t]
                    if mode != "base":
                        row["flip_" + mode] = int(base[k] != leaders[mode][k])
                        row["kl_" + mode] = kls[mode][k]
                row["delta_nll_q4"] = row["nll_q4"] - row["nll_base"]
                rows.append(row)
    return rows


def basic(rows):
    result = []
    for mode in MODES:
        n = len(rows)
        agree = n - sum(r.get("flip_" + mode, 0) for r in rows)
        values = [r.get("kl_" + mode, 0) for r in rows]
        nll = np.mean([r["nll_" + mode] for r in rows])
        ppl = math.exp(nll)
        row = dict(
            mode=mode,
            n_positions=n,
            top1_agree_count=agree,
            top1_agreement=agree / n,
            mean_kl=np.mean(values),
            mean_nll=nll,
            ppl=ppl,
            ppl_ratio_to_base=ppl / result[0]["ppl"] if result else 1,
        )
        for q in (50, 90, 95, 99):
            row[f"kl_p{q}"] = np.quantile(values, q / 100)
        result.append(row)
    return result


def contingency(counts, expected=None):
    a, b, c, d = map(int, counts)
    n = a + b + c + d
    row = dict(n=n, n11=a, n10=b, n01=c, n00=d)
    if n:
        e11, e00 = (
            expected
            if expected is not None
            else ((a + b) * (a + c) / n, (d + c) * (d + b) / n)
        )
        row.update(
            flip_rate_q8=(a + b) / n,
            flip_rate_q4=(a + c) / n,
            expected_11=e11,
            expected_00=e00,
            lift=a / e11 if e11 else None,
            excess_pp=100 * (a - e11) / n,
        )
    return row


def h1(rows):
    margins = [r["margin_pp"] for r in rows]
    edges = np.unique(np.quantile(margins, [0.25, 0.5, 0.75]))
    counts = np.zeros((len(edges) + 1, 4), dtype=int)
    for r, i in zip(rows, np.searchsorted(edges, margins, side="left")):
        r["margin_bin"] = i
        counts[i, 3 - 2 * r["flip_q8"] - r["flip_q4"]] += 1
    bins = [
        dict(
            scope="bin",
            bin_id=i,
            lower_pp=edges[i - 1] if i else None,
            upper_pp=edges[i] if i < len(edges) else None,
            **contingency(c),
        )
        for i, c in enumerate(counts)
    ]
    expected = [
        sum(b.get(key, 0) for b in bins) for key in ("expected_11", "expected_00")
    ]
    return bins + [
        dict(scope="all_stratified", **contingency(counts.sum(axis=0), expected))
    ]


def scaled(arrays, indices, alpha, batch):
    for start in range(0, len(indices), batch):
        ids = indices[start : start + batch]
        lp = log_softmax(arrays["base"][ids].astype(np.float64), axis=1)
        lq = log_softmax(alpha * arrays["q4"][ids].astype(np.float64), axis=1)
        yield kl(lp, lq)


def h2(rows, arrays, batch, warnings):
    trials, summary = [], {}
    masks = {}
    for split in ("tune", "eval"):
        ids = [r["row_index"] for r in rows if r["split"] == split and not r["flip_q4"]]
        masks[split] = ids
        summary[f"n_{split}_matched"] = len(ids)
        summary[f"n_{split}_docs_matched"] = len({rows[i]["doc_id"] for i in ids})
        if ids:
            summary["mean_kl_before_" + split] = np.mean(
                [rows[i]["kl_q4"] for i in ids]
            )
    tune, eval_ids = masks["tune"], masks["eval"]
    if not tune or not eval_ids:
        return trials, dict(
            summary, status="no_tune_rows" if not tune else "no_eval_rows"
        )

    def objective(alpha):
        value = sum(block.sum() for block in scaled(arrays, tune, alpha, batch)) / len(
            tune
        )
        trials.append(
            dict(
                trial=len(trials) + 1,
                alpha=alpha,
                n_positions=len(tune),
                mean_kl_tune=value,
                selected=0,
            )
        )
        return value

    try:
        optimum = minimize_scalar(
            objective,
            method="bounded",
            bounds=(0.125, 8.0),
            options=dict(xatol=1e-4, maxiter=64),
        )
        if not optimum.success:
            raise RuntimeError(optimum.message)
    except (RuntimeError, ArithmeticError) as exc:
        warnings.append(str(exc))
        return trials, dict(summary, status="optimizer_failed")

    candidates = [(objective(a), abs(a - 1), a) for a in (0.125, 1.0, 8.0, optimum.x)]
    after, _, alpha = min(candidates)
    next(t for t in trials if t["alpha"] == alpha)["selected"] = 1
    values = np.concatenate(list(scaled(arrays, eval_ids, alpha, batch)))
    for i, v in zip(eval_ids, values):
        rows[i]["kl_q4_after"] = v
    before = summary["mean_kl_before_eval"]
    summary.update(
        alpha=alpha,
        at_bound=int(alpha in (0.125, 8.0)),
        mean_kl_after_tune=after,
        mean_kl_after_eval=values.mean(),
        status="ok" if before else "zero_eval_kl",
    )
    if before:
        summary["left_fraction"] = values.mean() / before
        summary["removed_fraction"] = 1 - summary["left_fraction"]
    return trials, summary


def h3(rows, metrics):
    d = np.array([r["delta_nll_q4"] for r in rows])
    m, a = d.mean(), np.abs(d).mean()
    row = dict(
        status="ok" if a else "no_change",
        n=len(d),
        n_better=int(sum(d < 0)),
        n_worse=int(sum(d > 0)),
        n_equal=int(sum(d == 0)),
        mean_delta_nll=m,
        mean_abs_delta_nll=a,
        retained_fraction=abs(m) / a if a else None,
        mean_positive_part=np.maximum(d, 0).mean(),
        mean_negative_part=np.maximum(-d, 0).mean(),
        ppl_base=metrics[0]["ppl"],
        ppl_q4=metrics[2]["ppl"],
        ppl_ratio_q4=math.exp(m),
    )
    for q in (1, 5, 50, 95, 99):
        row[f"delta_p{q:02}"] = np.quantile(d, q / 100)
    return row


def export(root, batch):
    run, docs, tokens = index(root)
    arrays = {m: array(root, run, m) for m in MODES}
    rows = position_rows(arrays, docs, tokens, batch)
    metrics = basic(rows)
    bins = h1(rows)
    warnings = []
    trials, summary = h2(rows, arrays, batch, warnings)
    results = dict(
        positions=rows,
        metrics=metrics,
        h1_margin=bins,
        h2_search=trials,
        h2_summary=[summary],
        h3_summary=[h3(rows, metrics)],
    )
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        for name, data in results.items():
            table(Path(tmp) / (name + ".csv"), FIELDS[name].split(), data)
        hashes = {}
        for path in Path(tmp).iterdir():
            hashes[path.name] = digest(path)
            path.replace(root / path.name)
    run.update(export_hashes=hashes, warnings=warnings)
    save(root / "run.json", run)
