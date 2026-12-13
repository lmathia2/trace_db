"""Does search by meaning find the failures that word search (``failure_search``) misses? A sample test.

Same questions, same gold steps, same measures as ``failure_search``. Two things change, separately:

- the ranker: BM25, similarity of embeddings, or both merged by rank (reciprocal rank fusion);
- the text of a step: ``full`` is everything stored for it, ``new`` only what the step added. They differ
  for TRAIL, whose model calls were logged with the whole conversation so far.

Candidates are every step of the labelled runs plus a uniform random sample of the other steps. "Inside the
failed run" is therefore exact. "In the sample" is not whole-pool recall: the pool has thousands of times
more steps. ``pool_rank`` extrapolates from the sample, and for BM25 that estimate is checked against the
exact ranks of a finished ``failure-search`` run.

Models run locally from pinned files; no text leaves the machine. A step is cut into pieces and scores as
its best piece.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
from collections import Counter, defaultdict
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from trace_db.bench import failure_search as fs
from trace_db.bench import guarded, paths
from trace_db.bench.memory import GB

SCHEMA = "trace-bench/meaning-search/v1"
MODELS: dict[str, dict[str, Any]] = {
    "gemma2": {"dir": "google__embeddinggemma-2", "query": "task: search result | query: ",
               "doc": "title: none | text: ", "config": {"vision_config": None, "audio_config": None}},
    "qwen3": {"dir": "Qwen__Qwen3-Embedding-0.6B", "doc": "", "config": {},
              "query": "Instruct: Given a description of a mistake made by an AI agent, retrieve the step of "
                       "the agent's log where the mistake happens\nQuery:"},
}  # fmt: skip
PIECE, OVERLAP = 2000, 200  # characters
MAX_TOKENS = 1024
BATCH_TOKENS = 8192  # larger batches were not faster and used several times the memory
JOB_CHARS = 6_000_000
PER_GROUP = 50  # sampled steps per drawn row group
RRF = 60

Key = tuple[str, str]


def new_text(text: str) -> str:
    """What the step added. Only OpenInference records (TRAIL) repeat earlier text; others are unchanged."""
    if not text.startswith('{"timestamp"'):
        return text
    r, end = json.JSONDecoder().raw_decode(text)
    if not {"span_attributes", "span_name"} <= set(r):  # session logs also start with a time
        return text
    a = r["span_attributes"]
    tool = a.get("openinference.span.kind") == "TOOL"
    keep = [r["span_name"]]
    keep += [str(v) for k, v in a.items()
             if k == "output.value" or k.startswith("llm.output_messages.")
             or (tool and k in ("input.value", "tool.parameters"))]  # fmt: skip
    keep += [json.dumps(r[k], ensure_ascii=False) for k in ("events", "logs") if r.get(k)]
    return "\n".join([*dict.fromkeys(keep), text[end:].strip()]).strip()


def pieces(text: str) -> list[str]:
    """Overlapping parts that together cover the text."""
    step = PIECE - OVERLAP
    return [text[i : i + PIECE] for i in range(0, max(len(text) - OVERLAP, 1), step)]


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", "surrogatepass")).hexdigest()[:32]


# --------------------------------------------------------------------------- candidates


def draw(sizes: list[tuple[str, int, int]], n: int, seed: int) -> dict[str, dict[int, int]]:
    """file -> row group -> steps to take. Row groups are drawn in proportion to their rows, with
    replacement, and the same number of rows is taken per draw, so every step is equally likely."""
    rng = random.Random(seed)
    out: dict[str, dict[int, int]] = defaultdict(lambda: defaultdict(int))
    for f, g, _ in rng.choices(sizes, weights=[s[2] for s in sizes], k=-(-n // PER_GROUP)):
        out[f][g] += PER_GROUP
    return {f: dict(sorted(g.items())) for f, g in sorted(out.items())}


def _sizes_job(files: list[str]) -> list[tuple[str, int, int]]:
    import pyarrow.parquet as pq

    out = []
    for f in files:
        m = pq.ParquetFile(f).metadata
        out += [(f, g, m.row_group(g).num_rows) for g in range(m.num_row_groups)]
    return out


def _sample_job(a: dict[str, Any]) -> dict[str, Any]:
    """The drawn steps of some files. Steps without text and steps of labelled runs are not candidates."""
    import polars as pl
    import pyarrow.parquet as pq

    out, drawn = [], 0
    text = pl.concat_str([pl.col(c) for c in fs.COLUMNS], separator="\n", ignore_nulls=True)
    for path, groups in a["draw"].items():
        f = pq.ParquetFile(path)
        for g, k in groups.items():
            n = f.metadata.row_group(g).num_rows
            rng = random.Random(f"{a['seed']}/{Path(path).parent.name}/{Path(path).name}/{g}")
            rows = sorted(set(rng.choices(range(n), k=k)))
            drawn += len(rows)
            t: Any = pl.from_arrow(f.read_row_group(g, columns=["trace_id", "span_id", *fs.COLUMNS]).take(rows))
            t = t.select("trace_id", "span_id", text.alias("text"))
            out.append(t.filter((pl.col("text").str.len_bytes() > 0) & ~pl.col("trace_id").is_in(a["labelled"])))
    pl.concat(out).write_parquet(a["out"])
    return {"drawn": drawn, "kept": sum(len(t) for t in out)}


def _prepare_job(a: dict[str, Any]) -> dict[str, int]:
    """One table of candidate texts, and one of distinct pieces sorted by length."""
    import polars as pl

    own = sorted(set(fs._runs_job({"files": a["files"], "traces": a["labelled"]})))
    other = sorted({r for p in a["parts"] for r in pl.read_parquet(p).iter_rows()})
    texts: list[tuple[Any, ...]] = []
    cut: list[tuple[int, str]] = []
    seen: dict[str, str] = {}
    for trace, span, full in own + other:
        new = new_text(full)
        for variant, t in (("both", full),) if new == full else (("full", full), ("new", new)):
            row = len(texts)
            texts.append((trace, span, variant, t, len(t.encode("utf-8", "replace"))))
            for p in pieces(t):
                h = _sha(p)
                seen.setdefault(h, p)
                cut.append((row, h))
    schema = ["trace_id", "span_id", "variant", "text", "len"]
    pl.DataFrame(texts, schema=schema, orient="row").with_row_index("row").write_parquet(a["texts"])
    uniq = sorted(seen.items(), key=lambda x: (len(x[1]), x[0]))
    pl.DataFrame(uniq, schema=["sha", "text"], orient="row").with_row_index("piece").write_parquet(a["pieces"])
    at = {h: i for i, (h, _) in enumerate(uniq)}
    pl.DataFrame([(r, at[h]) for r, h in cut], schema=["row", "piece"], orient="row").write_parquet(a["cut"])
    return {"own": len(own), "sample": len(other), "pieces": len(uniq), "cuts": len(cut),
            "chars": sum(len(t) for _, t in uniq)}  # fmt: skip


# --------------------------------------------------------------------------- embeddings


def _embed_job(a: dict[str, Any]) -> int:
    """Unit vectors (float16) of some pieces or of the questions."""
    os.environ["HF_HUB_OFFLINE"] = "1"
    import numpy as np
    import polars as pl
    import torch
    from sentence_transformers import SentenceTransformer

    spec = MODELS[a["model"]]
    if "texts" in a:
        texts = a["texts"]
    else:
        t = pl.scan_parquet(a["pieces"]).slice(a["start"], a["n"]).collect()
        texts = t["text"].to_list()
    m: Any = SentenceTransformer(str(Path(a["models"]) / spec["dir"]), device=a["device"], local_files_only=True,
                                 model_kwargs={"dtype": torch.bfloat16}, config_kwargs=spec["config"])  # fmt: skip
    m.eval()
    tok = getattr(m.tokenizer, "tokenizer", m.tokenizer)
    ids = tok([spec[a["side"]] + x for x in texts], truncation=True, max_length=MAX_TOKENS)["input_ids"]
    order = sorted(range(len(ids)), key=lambda i: len(ids[i]), reverse=True)
    out = np.zeros((len(ids), m.get_embedding_dimension()), "float32")
    i = 0
    while i < len(order):
        width = min(MAX_TOKENS, -(-len(ids[order[i]]) // 64) * 64)  # few distinct widths, longest first
        b = order[i : i + max(1, BATCH_TOKENS // width)]
        x = tok.pad({"input_ids": [ids[j] for j in b]}, padding="max_length", max_length=width, return_tensors="pt")
        x = x.to(a["device"])
        with torch.inference_mode():
            v = m({"input_ids": x["input_ids"], "attention_mask": x["attention_mask"]})["sentence_embedding"]
        out[b] = v.float().cpu().numpy()
        i += len(b)
        if a["device"] == "mps" and torch.mps.driver_allocated_memory() > 3 * GB:
            torch.mps.empty_cache()
    norm = np.linalg.norm(out, axis=1, keepdims=True)
    if not np.isfinite(out).all() or (norm == 0).any():
        raise ValueError("the model returned unusable vectors")
    tmp = Path(a["out"]).with_suffix(".tmp.npy")
    np.save(tmp, (out / norm).astype("float16"))
    os.replace(tmp, a["out"])
    return len(ids)


# --------------------------------------------------------------------------- ranking


def ranks(score: Any) -> tuple[Any, Any]:
    """Per column: how many rows score higher, and how many the same (itself included)."""
    import numpy as np

    hi, eq = np.empty(score.shape, "int32"), np.empty(score.shape, "int32")
    for j in range(score.shape[1]):
        s = np.sort(score[:, j])
        right = np.searchsorted(s, score[:, j], "right")
        hi[:, j] = len(s) - right
        eq[:, j] = right - np.searchsorted(s, score[:, j], "left")
    return hi, eq


def fuse(a: Any, b: Any) -> Any:
    """Reciprocal rank fusion of two score tables. A score of 0 means not found and adds nothing."""
    import numpy as np

    out = np.zeros(a.shape, "float64")
    for s in (a, b):
        out += np.where(s > 0, 1 / (RRF + 1 + ranks(s)[0]), 0)
    return np.round(out, 12)


def _score_job(a: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    """For each ranker and gold step: its place in its own run and among all candidates."""
    import numpy as np
    import polars as pl

    qs, model = a["questions"], a["model"]
    texts: Any = pl.read_parquet(a["texts"])
    cut: Any = pl.read_parquet(a["cut"])
    own = set(a["labelled"])
    out: dict[str, list[dict[str, Any]]] = {}
    col = {q["qid"]: j for j, q in enumerate(qs)}
    for variant in ("full", "new"):
        t = texts.filter(pl.col("variant").is_in(["both", variant]))
        keys = t.select("trace_id", "span_id").rows()
        at = {k: i for i, k in enumerate(keys)}
        score: dict[str, Any] = {}
        bm = np.zeros((len(t), len(qs)), "float32")
        for i in range(0, len(t), 20_000):
            for doc, qid, s in fs._score(t[i : i + 20_000].select("trace_id", "span_id", "text", "len"),
                                         model).iter_rows():  # fmt: skip
                bm[i + doc, col[qid]] = s
        score["words"] = bm
        where = np.full(int(texts["row"].max()) + 1, -1, "int64")
        where[t["row"].to_numpy()] = np.arange(len(t))
        doc = where[cut["row"].to_numpy()]
        piece = cut["piece"].to_numpy()[doc >= 0]
        doc = doc[doc >= 0]  # ascending: pieces of a step are adjacent
        starts = np.flatnonzero(np.r_[True, doc[1:] != doc[:-1]])
        for name, files in a["vectors"].items():
            v = np.concatenate([np.load(f, mmap_mode="r") for f in files["pieces"]]).astype("float32")
            q = np.load(files["questions"]).astype("float32")
            sim = np.empty((len(t), len(qs)), "float32")
            for j in range(0, len(qs), 64):  # 0..1, so that 0 can mean "not found" everywhere
                sim[:, j : j + 64] = np.maximum.reduceat(((v @ q[j : j + 64].T) + 1)[piece] / 2, starts, axis=0)
            score[name] = sim
            del v
        is_own = np.array([k[0] in own for k in keys])
        runs: dict[str, list[int]] = defaultdict(list)
        for mine_at in np.flatnonzero(is_own).tolist():
            runs[keys[mine_at][0]].append(mine_at)
        names = [*score, *(f"words+{n}" for n in a["vectors"])]
        for name in names:
            both = name.startswith("words+")
            s = fuse(score["words"], score[name[6:]]) if both else score[name]
            golds = []
            for q in qs:
                j = col[q["qid"]]
                for trace, span in q["gold"]:
                    place = at[(trace, span)]
                    r = np.array(runs[trace])
                    # inside a run the merge uses the places inside that run
                    mine = fuse(score["words"][r, j : j + 1], score[name[6:]][r, j : j + 1])[:, 0] if both else s[r, j]
                    g = mine[int(np.flatnonzero(r == place)[0])]
                    x = s[place, j]
                    golds.append({"qid": q["qid"], "trace_id": trace, "span_id": span, "score": float(x),
                                  "run_steps": len(r), "run_above": int((mine > g).sum()),
                                  "run_equal": int((mine == g).sum()), "pool_above": int((s[:, j] > x).sum()),
                                  "pool_equal": int((s[:, j] == x).sum()),
                                  "other_above": int((s[~is_own, j] > x).sum())})  # fmt: skip
            out[f"{name} · {variant}"] = golds
    return out


def recall(qs: list[dict[str, Any]], golds: list[dict[str, Any]], scope: str, depth: int = 10) -> dict[str, float]:
    """Share of each question's marked steps that are in the first ``depth``."""
    by: dict[str, list[float]] = defaultdict(list)
    for g in golds:
        ok = scope == "run" or g["score"] > 0
        by[g["qid"]].append(fs.found(g[f"{scope}_above"], g[f"{scope}_equal"], depth) if ok else 0.0)
    return {q["qid"]: sum(by[q["qid"]]) / len(by[q["qid"]]) for q in qs}


def gain(qs: list[dict[str, Any]], a: dict[str, float], b: dict[str, float], draws: int = 2000) -> dict[str, float]:
    """Mean of a - b over questions, with a 95% interval that resamples whole runs: questions about one
    run are not independent."""
    by: dict[str, list[float]] = defaultdict(list)
    for q in qs:
        by[q["gold"][0][0]].append(a[q["qid"]] - b[q["qid"]])
    groups = [(sum(v), len(v)) for _, v in sorted(by.items())]
    rng = random.Random(0)
    means = []
    for _ in range(draws):
        d = rng.choices(groups, k=len(groups))
        means.append(sum(x for x, _ in d) / sum(n for _, n in d))
    means.sort()
    return {"mean": round(sum(x for x, _ in groups) / len(qs), 4), "lo": round(means[int(0.025 * draws)], 4),
            "hi": round(means[int(0.975 * draws) - 1], 4)}  # fmt: skip


def _groups(qs: list[dict[str, Any]]) -> Iterator[tuple[str, list[dict[str, Any]]]]:
    yield "all", qs
    for s in sorted({q["source"] for q in qs}):
        for k in ("described", "quote", "vague"):
            if part := [q for q in qs if q["source"] == s and q["kind"] == k]:
                yield f"{s} · {k}", part


def run(base: Path, files: list[str], *, n: int = 100_000, seed: int = 0, models: tuple[str, ...] = ("gemma2",),
        work: Path | None = None, model_dir: Path | None = None, device: str = "mps", max_gb: float = 16.0,
        out_root: Path | None = None) -> Path:  # fmt: skip
    """``base``: the finished failure-search run whose questions, word weights and exact ranks are used.
    ``files``: the store files that run searched."""
    from trace_db.bench import runner, workload_pool

    work = work or paths.SHARED / "search-sample" / f"{base.name}-{n}-{seed}"
    model_dir = model_dir or paths.SHARED / "raw" / "models"
    work.mkdir(parents=True, exist_ok=True)
    lim = guarded.Limits(budget=int(max_gb * GB), workers=1)
    peaks = [0]

    def each(fn: Any, jobs: list[guarded.Job]) -> Iterator[Any]:
        for r in guarded.run(fn, jobs, lim):
            if r.status != "ok":
                raise RuntimeError(f"{r.id} {r.status}: {r.value}")
            peaks.append(r.peak)
            yield r.value

    qs = json.loads((base / "questions.json").read_text())
    word_model = json.loads((base / "model.json").read_text())
    exact = json.loads((base / "golds.json").read_text())
    labelled = sorted({g[0] for q in qs for g in q["gold"]})
    texts, piece_file, cut, info_file = (work / f for f in ("texts.parquet", "pieces.parquet", "cut.parquet",
                                                            "info.json"))  # fmt: skip
    if not info_file.exists():
        (sizes,) = each(_sizes_job, [guarded.Job("sizes", files, 1 * GB)])
        want = draw(sizes, n, seed)
        names = sorted(want)
        jobs = []
        for i in range(0, len(names), 50):
            a = {"draw": {f: want[f] for f in names[i : i + 50]}, "seed": seed, "labelled": labelled,
                 "out": str(work / f"part-{i:05d}.parquet")}  # fmt: skip
            jobs.append(guarded.Job(f"sample-{i:05d}", a, 2 * GB))
        drawn: Counter[str] = Counter()
        for v in each(_sample_job, jobs):
            drawn.update(v)
        a = {"files": fs._files_of(files, labelled), "labelled": labelled,
             "parts": [j.payload["out"] for j in jobs], "texts": str(texts), "pieces": str(piece_file),
             "cut": str(cut)}  # fmt: skip
        (info,) = each(_prepare_job, [guarded.Job("prepare", a, 4 * GB)])
        info |= {"drawn": drawn["drawn"], "rows": sum(s[2] for s in sizes)}
        info_file.write_text(json.dumps(info))
    info = json.loads(info_file.read_text())
    print(json.dumps(info), flush=True)

    vectors: dict[str, Any] = {}
    per = max(500, int(info["pieces"] * JOB_CHARS / info["chars"]))
    for name in models:
        d = work / name
        d.mkdir(exist_ok=True)
        common = {"model": name, "models": str(model_dir), "device": device}
        q_out = d / "questions.npy"
        jobs = [guarded.Job("questions", {**common, "side": "query", "texts": [q["text"] for q in qs],
                                          "out": str(q_out)}, 4 * GB)]  # fmt: skip
        parts = []
        for i in range(0, info["pieces"], per):
            out = d / f"pieces-{i:08d}.npy"
            parts.append(str(out))
            a = {**common, "side": "doc", "pieces": str(piece_file), "start": i, "n": per, "out": str(out)}
            jobs.append(guarded.Job(f"{name}-{i:08d}", a, 4 * GB))
        jobs = [j for j in jobs if not Path(j.payload["out"]).exists()]
        done = 0
        for v in each(_embed_job, jobs):
            done += v
            print(f"{name}: {done:,} embedded, largest job {max(peaks) / GB:.1f} GB", flush=True)
        vectors[name] = {"pieces": parts, "questions": str(q_out)}

    a = {"questions": qs, "model": word_model, "texts": str(texts), "cut": str(cut), "vectors": vectors,
         "labelled": labelled}  # fmt: skip
    (golds,) = each(_score_job, [guarded.Job("score", a, 6 * GB)])

    # one sampled step stands for this many steps of the pool
    weight = json.loads((base / "scorecard.json").read_text())["steps_ranked"] / info["sample"]
    report: dict[str, Any] = {}
    first = "words · full"
    for name, gs in golds.items():
        by = {q["qid"]: [g for g in gs if g["qid"] == q["qid"]] for q in qs}
        r: dict[str, Any] = {}
        for label, part in _groups(qs):
            mine = [g for q in part for g in by[q["qid"]]]
            est = sorted(min(g["pool_above"] - g["other_above"] + weight * g["other_above"] for g in by[q["qid"]])
                         for q in part)  # fmt: skip
            r[label] = {"run": fs.metrics(part, gs, "run"), "sample": fs.metrics(part, gs, "pool"),
                        "median_pool_above": round(est[len(est) // 2]), "steps": len(mine)}  # fmt: skip
            for scope, s in (("run", "run"), ("pool", "sample")):
                r[label][f"{s}_gain"] = gain(part, recall(part, gs, scope), recall(part, golds[first], scope))
        report[name] = r
    real = {(g["qid"], g["trace_id"], g["span_id"]): g for g in exact}
    pairs = [(g["other_above"] * weight, real[(g["qid"], g["trace_id"], g["span_id"])]["pool_above"])
             for g in golds[first] if g["score"] > 0]  # fmt: skip
    same = sum(abs(g["score"] - real[(g["qid"], g["trace_id"], g["span_id"])]["score"]) < 1e-3 for g in golds[first])
    big = [(e, t) for e, t in pairs if t >= 100 * weight]
    check = {"gold_steps": len(golds[first]), "same_word_score": same, "weight": round(weight, 1),
             "steps_above_100_sampled": len(big),
             "median_ratio_estimate_to_exact": round(sorted(e / t for e, t in big)[len(big) // 2], 3) if big else None,
             "within_25_percent": sum(0.75 <= e / t <= 1.25 for e, t in big)}  # fmt: skip
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    out = (out_root or paths.RUNS / workload_pool.TIER / "meaning_search") / f"{stamp}_{paths.EXPERIMENT}"
    out.mkdir(parents=True)
    pins = model_dir / "revisions.json"
    sc = {"schema": SCHEMA, "run_id": out.name, "base_run": base.name, "seed": seed, "candidates": info,
          "models": {m: MODELS[m] for m in models},
          "model_revisions": json.loads(pins.read_text()) if pins.exists() else None,
          "settings": {"piece": PIECE, "overlap": OVERLAP, "max_tokens": MAX_TOKENS, "rrf": RRF},
          "sample_check": check, "results": report, "largest_job_bytes": max(peaks), "git": runner._git(),
          "hardware": runner._hardware()}  # fmt: skip
    (out / "golds.json").write_text(json.dumps(golds))
    (out / "scorecard.json").write_text(json.dumps(sc, indent=1))
    (out / "summary.md").write_text(render(sc))
    print(render(sc))
    return out


def render(sc: dict[str, Any]) -> str:
    c = sc["candidates"]
    lines = [f"# Meaning search · {sc['run_id']}", "",
             f"Candidates: {c['own']:,} steps of the labelled runs and {c['sample']:,} sampled steps.", "",
             f"Sample check: {json.dumps(sc['sample_check'])}", ""]  # fmt: skip
    labels = list(next(iter(sc["results"].values())))
    for label in labels:
        n = next(iter(sc["results"].values()))[label]["run"]["questions"]
        lines += [f"## {label} ({n} questions)", "",
                  "| ranker · text | in failed run: recall@10 | gain (95% CI) | MRR "
                  "| in sample: recall@10 | gain (95% CI) | median steps above in pool (est.) |",
                  "|---|---|---|---|---|---|---|"]  # fmt: skip
        for name, r in sc["results"].items():
            m = r[label]
            g, h = m["run_gain"], m["sample_gain"]
            lines.append(f"| {name} | {m['run']['recall@10']['mean']:.3f} "
                         f"| {g['mean']:+.3f} ({g['lo']:+.3f} to {g['hi']:+.3f}) | {m['run']['mrr']:.3f} "
                         f"| {m['sample']['recall@10']['mean']:.3f} "
                         f"| {h['mean']:+.3f} ({h['lo']:+.3f} to {h['hi']:+.3f}) "
                         f"| {m['median_pool_above']:,} |")  # fmt: skip
        lines.append("")
    return "\n".join(lines)
