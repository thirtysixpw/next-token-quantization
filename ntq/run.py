"""Corpus index, run manifest and CUDA inference."""

import csv
import hashlib
import json
import platform
import re
import shutil
import subprocess
import sys
import uuid
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np

MODEL = "HuggingFaceTB/SmolLM2-360M"
REV = "3ce05f63c246c44616da500b47b01f082f4d3bcc"
CORPUS = "Salesforce/wikitext"
DATA_REV = "00aa25585682d4957f9e86edc73f59be7419af99"
CONFIG = "wikitext-2-raw-v1"
MODES = ("base", "q8", "q4")
DOC = "doc_id title split n_tokens_full n_tokens_used first_row n_positions".split()
SCHEMES = {
    "base": {},
    "q8": dict(
        load_in_8bit=True,
        llm_int8_threshold=6.0,
        llm_int8_enable_fp32_cpu_offload=False,
    ),
    "q4": dict(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype="float32",
        bnb_4bit_use_double_quant=False,
    ),
}
FORWARD = dict(use_cache=False, logits_to_keep=0)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8"
    )
    tmp.replace(path)


def table(path, fields, rows):
    with path.open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def articles(rows):
    start, title = None, None
    lines = []
    for i, raw in enumerate(rows):
        line = raw.rstrip("\r\n")
        match = re.fullmatch(r"=[ \t]+(?![= \t])(.+?)[ \t]+=", line.strip())
        if match:
            if lines:
                yield start, title, "\n".join(lines)
            start, title, lines = i, match[1], []
        elif not lines:
            if line.strip():
                raise ValueError("Text before first article")
            continue
        lines.append(line)
    if not lines:
        raise ValueError("No article headings")
    yield start, title, "\n".join(lines)


def split_ids(ids):
    if len(ids) < 2:
        raise ValueError("At least two usable documents required")
    n = max(1, min(len(ids) - 1, int(0.2 * len(ids) + 0.5)))
    return set(np.random.default_rng(42).permutation(sorted(ids))[:n])


def make_index(root, rows, encode, vocab, limit, max_docs):
    if (root / "run.json").exists():
        raise ValueError("Run already prepared")
    docs, tokens, skipped = [], [], []
    offset = 0
    for i, title, article in articles(rows):
        ids = encode(article)
        used = ids[:limit]
        if len(used) < 2:
            skipped.append(i)
            continue
        n = len(used) - 1
        docs.append(
            dict(
                doc_id=i,
                title=title,
                n_tokens_full=len(ids),
                n_tokens_used=len(used),
                first_row=offset,
                n_positions=n,
            )
        )
        tokens.append(dict(doc_id=i, token_ids=used))
        offset += n
        if len(docs) == max_docs:
            break
    tune = split_ids([d["doc_id"] for d in docs])
    for d in docs:
        d["split"] = "tune" if d["doc_id"] in tune else "eval"
    table(root / "documents.csv", DOC, docs)
    with (root / "token_ids.jsonl").open("w") as f:
        for t in tokens:
            print(json.dumps(t), file=f)
    libraries = {}
    for pkg in (
        "torch",
        "numpy",
        "scipy",
        "bitsandbytes",
        "transformers",
        "accelerate",
        "datasets",
        "huggingface-hub",
    ):
        try:
            libraries[pkg] = version(pkg)
        except PackageNotFoundError:
            pass
    run = dict(
        run_id=str(uuid.uuid4()),
        command=sys.argv,
        model_id=MODEL,
        model_revision=REV,
        tokenizer_id=MODEL,
        tokenizer_revision=REV,
        corpus_id=CORPUS,
        corpus_revision=DATA_REV,
        corpus_config=CONFIG,
        corpus_split="validation",
        seed=42,
        max_tokens=limit,
        max_docs=max_docs,
        skipped=skipped,
        N=offset,
        V=vocab,
        n_docs=len(docs),
        splits={
            s: dict(
                docs=sum(d["split"] == s for d in docs),
                positions=sum(d["n_positions"] for d in docs if d["split"] == s),
            )
            for s in ("tune", "eval")
        },
        logits_bytes=3 * offset * vocab * 4,
        libraries=libraries,
        os=platform.platform(),
        python=sys.version,
        code_sha256={p.name: digest(p) for p in Path(__file__).parent.glob("*.py")},
        index={p: digest(root / p) for p in ("documents.csv", "token_ids.jsonl")},
        modes={},
        warnings=[],
        dtype="float32",
        forward=FORWARD,
        quantization=SCHEMES,
    )
    save(root / "run.json", run)
    return run


def prepare(root, limit, max_docs):
    from datasets import load_dataset
    from huggingface_hub import hf_hub_download
    from transformers import AutoTokenizer

    file = hf_hub_download(
        CORPUS,
        f"{CONFIG}/validation-00000-of-00001.parquet",
        repo_type="dataset",
        revision=DATA_REV,
    )
    rows = load_dataset("parquet", data_files={"validation": file}, split="validation")
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REV)
    run = make_index(
        root,
        rows["text"],
        lambda s: tokenizer.encode(s, add_special_tokens=False),
        49152,
        limit,
        max_docs,
    )
    print(f"{run['N']} positions, {run['logits_bytes'] / 2**30:.2f} GiB logits")


def index(root):
    run = json.loads((root / "run.json").read_text())
    for name in ("documents.csv", "token_ids.jsonl"):
        if digest(root / name) != run["index"][name]:
            raise ValueError(f"Index hash mismatch: {name}")
    with (root / "documents.csv").open(encoding="utf8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != DOC:
            raise ValueError("Invalid documents schema")
        docs = list(reader)
    tokens = [
        json.loads(s) for s in (root / "token_ids.jsonl").read_text().splitlines()
    ]
    offset, previous = 0, -1
    tune = split_ids([int(d["doc_id"]) for d in docs])
    for d, t in zip(docs, tokens, strict=True):
        i, ids = t["doc_id"], t["token_ids"]
        if not (
            i == int(d["doc_id"])
            and i > previous
            and int(d["first_row"]) == offset
            and d["split"] == ("tune" if i in tune else "eval")
            and len(ids)
            == min(int(d["n_tokens_full"]), run["max_tokens"])
            == int(d["n_tokens_used"])
            and len(ids) - 1 == int(d["n_positions"]) > 0
            and all(type(x) is int and 0 <= x < run["V"] for x in ids)
        ):
            raise ValueError("Inconsistent document index")
        offset += len(ids) - 1
        previous = i
    if offset != run["N"] or len(docs) != run["n_docs"]:
        raise ValueError("Incorrect run dimensions")
    return run, docs, tokens


def signature(run, mode):
    return dict(
        index=run["index"],
        model=run["model_revision"],
        quant=SCHEMES[mode],
        dtype="float32",
        forward=FORWARD,
        attention="eager",
        tf32=False,
        implementation=digest(Path(__file__)),
        shape=[run["N"], run["V"]],
    )


def array(root, run, mode):
    meta = run["modes"].get(mode, {})
    if meta.get("status") != "ready" or meta.get("signature") != signature(run, mode):
        raise ValueError(f"{mode}: missing or incompatible logits")
    a = np.load(root / f"logits_{mode}.npy", mmap_mode="r", allow_pickle=False)
    if a.shape != (run["N"], run["V"]) or a.dtype != np.float32:
        raise ValueError(f"{mode}: invalid array")
    return a


def infer_one(root, run, tokens, mode, torch):
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    kwargs = dict(
        revision=REV,
        dtype=torch.float32,
        device_map={"": 0},
        attn_implementation="eager",
    )
    if mode != "base":
        config = SCHEMES[mode].copy()
        if mode == "q4":
            config["bnb_4bit_compute_dtype"] = torch.float32
        kwargs["quantization_config"] = BitsAndBytesConfig(**config)
    model = AutoModelForCausalLM.from_pretrained(MODEL, **kwargs).eval()
    layer_type = {"q8": "Linear8bitLt", "q4": "Linear4bit"}.get(mode)
    layers = [
        name
        for name, layer in model.named_modules()
        if type(layer).__name__ == layer_type
    ]
    if (layer_type and not layers) or model.config.vocab_size != run["V"]:
        raise ValueError("Unexpected quantization layers or vocabulary")
    path = root / f"logits_{mode}.partial.npy"
    a = np.lib.format.open_memmap(
        path, mode="w+", dtype="float32", shape=(run["N"], run["V"])
    )
    offset = 0
    with torch.inference_mode(), torch.autocast("cuda", enabled=False):
        for doc in tokens:
            ids = torch.tensor([doc["token_ids"][:-1]], device="cuda:0")
            logits = model(
                input_ids=ids, attention_mask=torch.ones_like(ids), **FORWARD
            ).logits
            block = logits[0].float().cpu().numpy()
            if block.shape != (ids.shape[1], run["V"]) or not np.isfinite(block).all():
                raise ValueError("Invalid forward result")
            a[offset : offset + len(block)] = block
            offset += len(block)
            del logits, block
    if offset != len(a):
        raise ValueError("Incomplete forward")
    a.flush()
    del a
    path.replace(root / f"logits_{mode}.npy")
    return dict(
        status="ready",
        signature=signature(run, mode),
        layers=layers,
        n_quantized=len(layers),
        device_map=model.hf_device_map,
    )


def infer(root):
    import torch

    run, _, tokens = index(root)
    if (run["model_id"], run["model_revision"], run["V"]) != (MODEL, REV, 49152):
        raise ValueError("Unexpected model configuration")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability(0) < (7, 5):
        raise ValueError("Requires CUDA GPU with compute capability >= 7.5")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    driver = subprocess.run(
        ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
        capture_output=True,
        text=True,
        check=True,
    )
    run.update(
        gpu=torch.cuda.get_device_name(0),
        cuda=torch.version.cuda,
        driver=driver.stdout.strip(),
    )
    pending = []
    for mode in MODES:
        try:
            array(root, run, mode)
        except (ValueError, OSError, EOFError):
            pending.append(mode)
    for mode in pending:
        (root / f"logits_{mode}.partial.npy").unlink(missing_ok=True)
    required = sum(run["N"] * run["V"] * 4 + 256 for _ in pending)
    if shutil.disk_usage(root).free < required:
        raise OSError(f"Need {required} free bytes to write pending modes")
    for mode in pending:
        run.pop("export_hashes", None)
        run["modes"][mode] = dict(status="running")
        save(root / "run.json", run)
        try:
            run["modes"][mode] = infer_one(root, run, tokens, mode, torch)
        except Exception as exc:
            run["modes"][mode] = dict(status="failed", error=str(exc))
            raise
        finally:
            save(root / "run.json", run)
        torch.cuda.empty_cache()
