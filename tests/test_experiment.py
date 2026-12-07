import csv
import json
import math
import sys
from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.special import log_softmax

from ntq import metrics as met
from ntq import run
from ntq.validate import validate


def read(root, name):
    with (root / name).open() as f:
        return list(csv.DictReader(f))


def test_articles_split():
    rows = [" ", " = A =\n", "", "  text \r\n", " = = Sub = = ", " = B = "]
    assert list(run.articles(rows)) == [
        (1, "A", " = A =\n\n  text \n = = Sub = = "),
        (5, "B", " = B = "),
    ]
    for invalid in (["bad", " = B = "], [" "]):
        with pytest.raises(ValueError):
            list(run.articles(invalid))
    assert run.split_ids(list(range(10))) == run.split_ids(list(reversed(range(10))))


def test_reference():
    p = np.log([[0.6, 0.3, 0.1]])
    assert met.kl(p, np.log([[0.6, 0.1, 0.3]]))[0] == pytest.approx(
        0.2 * math.log(3), abs=1e-9
    )
    assert met.kl(p, p)[0] == 0
    q = np.log([[0.9, 0.1]])
    assert met.kl(np.log([[0.75, 0.25]]), log_softmax(0.5 * q, axis=1))[
        0
    ] == pytest.approx(0, abs=1e-9)
    h = met.contingency([30, 70, 90, 810])
    assert [h[k] for k in ("expected_11", "expected_00", "lift", "excess_pp")] == [
        12,
        792,
        2.5,
        1.8,
    ]
    rows = [{"delta_nll_q4": v} for v in (math.log(2), -math.log(2))]
    ppl = math.exp(np.mean(-np.log([0.2, 0.1])))
    summary = met.h3(rows, [{"ppl": ppl}] * 3)
    assert summary["mean_abs_delta_nll"] == pytest.approx(math.log(2), abs=1e-9)
    assert summary["retained_fraction"] == 0
    assert summary["ppl_ratio_q4"] == 1
    assert ppl == pytest.approx(math.sqrt(50), abs=1e-9)


@pytest.fixture
def fixture(tmp_path):
    root = tmp_path
    manifest = run.make_index(
        root, ["= A =", "= B ="], lambda _: [0, 1, 2, 3], 4, 1025, None
    )
    z = np.array([[1, 1, 0, 0], [1, 2, 3, 4], [2, 4, 0, 4]] * 2, dtype=np.float32)
    for mode in run.MODES:
        np.save(root / f"logits_{mode}.npy", z)
        manifest["modes"][mode] = dict(
            status="ready", signature=run.signature(manifest, mode)
        )
    run.save(root / "run.json", manifest)
    return root


def test_export(fixture):
    met.export(fixture, 2)
    validate(fixture)
    rows = read(fixture, "positions.csv")
    assert [r["target_id"] for r in rows] == ["1", "2", "3"] * 2
    assert [r["target_index"] for r in rows] == ["1", "2", "3"] * 2
    assert (rows[0]["top1_base"], rows[0]["top2_base"]) == ("0", "1")
    assert read(fixture, "h2_summary.csv")[0]["status"] == "zero_eval_kl"
    assert read(fixture, "h3_summary.csv")[0]["retained_fraction"] == ""
    csvs = list(fixture.glob("*.csv"))
    hashes = list(map(run.digest, csvs))
    met.export(fixture, 2)
    assert list(map(run.digest, csvs)) == hashes


@pytest.mark.parametrize("part", ["tune", "eval"])
def test_empty_h2(fixture, part):
    docs = read(fixture, "documents.csv")
    start = int(next(d for d in docs if d["split"] == part)["first_row"])
    z = np.load(fixture / "logits_q4.npy", mmap_mode="r+")
    z[start : start + 3, 2] = 100
    z.flush()
    met.export(fixture, 2)
    validate(fixture)
    assert read(fixture, "h2_summary.csv")[0]["status"] == f"no_{part}_rows"
    assert read(fixture, "h2_search.csv") == []


def test_search_failure(fixture, monkeypatch):
    monkeypatch.setattr(
        met,
        "minimize_scalar",
        lambda *a, **kw: SimpleNamespace(success=False, message="test failure"),
    )
    met.export(fixture, 1)
    validate(fixture)
    assert read(fixture, "h2_summary.csv")[0]["status"] == "optimizer_failed"
    assert "test failure" in json.loads((fixture / "run.json").read_text())["warnings"]


def test_empty_bin():
    bins = met.h1([dict(margin_pp=0, flip_q8=0, flip_q4=0)] * 2)
    assert bins[1]["n"] == 0 and "expected_11" not in bins[1]


def test_corrupt_index_and_logits(fixture):
    path = fixture / "token_ids.jsonl"
    original = path.read_bytes()
    path.write_bytes(original + b"\n")
    with pytest.raises(ValueError, match="hash mismatch"):
        met.export(fixture, 2)
    path.write_bytes(original)
    with (fixture / "logits_base.npy").open("rb+") as f:
        f.truncate(140)
    with pytest.raises((ValueError, OSError)):
        met.export(fixture, 2)


def test_mock_forward(fixture, monkeypatch):
    import torch

    seen = []

    class MockModel:
        config = SimpleNamespace(vocab_size=4)
        hf_device_map = {"": "cpu"}

        def eval(self):
            return self

        def named_modules(self):
            return []

        def __call__(self, input_ids, attention_mask, **kw):
            seen.append(input_ids.tolist())
            assert kw == {"logits_to_keep": 0, "use_cache": False}
            assert attention_mask.tolist() == [[1, 1, 1]]
            return SimpleNamespace(logits=torch.ones((1, 3, 4)))

    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(
            AutoModelForCausalLM=SimpleNamespace(
                from_pretrained=lambda *a, **kw: MockModel()
            ),
            BitsAndBytesConfig=dict,
        ),
    )
    cpu = SimpleNamespace(
        float32=torch.float32,
        ones_like=torch.ones_like,
        tensor=lambda values, device: torch.tensor(values, device="cpu"),
        inference_mode=torch.inference_mode,
        autocast=lambda *a, **kw: nullcontext(),
    )
    manifest, _, tokens = run.index(fixture)
    meta = run.infer_one(fixture, manifest, tokens, "base", cpu)
    assert meta["status"] == "ready" and seen == [[[0, 1, 2]]] * 2
    assert np.load(fixture / "logits_base.npy").shape == (6, 4)


def test_calibration_on_held_out_docs(fixture):
    base = np.load(fixture / "logits_base.npy")
    np.save(fixture / "logits_q4.npy", 2 * base)
    met.export(fixture, 1)
    validate(fixture)
    s = read(fixture, "h2_summary.csv")[0]
    assert s["status"] == "ok"
    assert float(s["alpha"]) == pytest.approx(0.5, abs=1e-4)
    assert float(s["mean_kl_after_eval"]) < 1e-9
    assert float(s["mean_kl_before_eval"]) > 0.01
    rows = read(fixture, "positions.csv")
    assert all(bool(r["kl_q4_after"]) == (r["split"] == "eval") for r in rows)


def test_failed_mode_resumes(fixture, monkeypatch):
    manifest, _, _ = run.index(fixture)
    manifest.update(V=49152, modes={})
    run.save(fixture / "run.json", manifest)
    cuda = SimpleNamespace(
        is_available=lambda: True,
        get_device_capability=lambda i: (8, 0),
        get_device_name=lambda i: "mock",
        empty_cache=lambda: None,
    )
    flags = SimpleNamespace(allow_tf32=True)
    fake = SimpleNamespace(
        cuda=cuda,
        version=SimpleNamespace(cuda="mock"),
        backends=SimpleNamespace(cuda=SimpleNamespace(matmul=flags), cudnn=flags),
    )
    monkeypatch.setitem(sys.modules, "torch", fake)
    monkeypatch.setattr(
        run.subprocess, "run", lambda *a, **kw: SimpleNamespace(stdout="mock")
    )
    calls = []

    def forward(root, manifest, tokens, mode, torch):
        calls.append(mode)
        if calls == ["base", "q8"]:
            (root / "logits_q8.partial.npy").write_bytes(b"partial")
            raise RuntimeError("interrupted")
        np.save(
            root / f"logits_{mode}.npy",
            np.zeros((manifest["N"], manifest["V"]), np.float32),
        )
        return dict(status="ready", signature=run.signature(manifest, mode))

    monkeypatch.setattr(run, "infer_one", forward)
    with pytest.raises(RuntimeError, match="interrupted"):
        run.infer(fixture)
    assert run.index(fixture)[0]["modes"]["q8"]["status"] == "failed"
    run.infer(fixture)
    assert calls == ["base", "q8", "q8", "q4"]
    assert not (fixture / "logits_q8.partial.npy").exists()


def test_h3_ppl_compensation():
    docs = [{"doc_id": 0, "first_row": 0, "split": "eval"}]
    tokens = [{"doc_id": 0, "token_ids": [1, 0, 0]}]
    base = np.log([[0.2, 0.8], [0.1, 0.9]])
    q4 = base[::-1]
    rows = met.position_rows(dict(base=base, q8=base, q4=q4), docs, tokens, 2)
    summary = met.h3(rows, met.basic(rows))
    got = [
        summary[k]
        for k in (
            "mean_delta_nll",
            "mean_abs_delta_nll",
            "retained_fraction",
            "ppl_base",
            "ppl_q4",
        )
    ]
    np.testing.assert_allclose(
        got, [0, math.log(2), 0, math.sqrt(50), math.sqrt(50)], rtol=0, atol=1e-9
    )
