"""Score every design sequence with a language model and write derived/scores/<slug>/.

    python -m n400parts.score --config configs/laptop.toml
    python -m n400parts.score --config configs/laptop.toml --models gpt2 --selftest
    python -m n400parts.score --config configs/laptop.toml --benchmark
    python -m n400parts.score --config configs/laptop.toml --dry-run
    python -m n400parts.score --config configs/laptop.toml --check devarda

What is scored, per model
    full        every displayed sentence once, with BOS, reading every target
    full_nobos  the same without BOS
    norm        every normalised sentence once (punctuation removed,
                sentence-initial case rule applied), reading every target
    bag         for every target, each distinct random order of its
                normalised context from derived/design/bag_draws.tsv, as
                [BOS] + context + target; the original order is not scored
                again but copied from the norm pass
    ctrl        for every target, each distinct random context from
                derived/design/ctrl_draws.tsv
Draws that produce the same sequence are scored once and carry a
multiplicity. The design files are verified against their manifest first.

Output (committed; integers and numbers only)
    derived/scores/<slug>/draws.tsv.gz   item, cond, draw, mult, is_identity,
                                         n_tok, lp_tok, lp_bow_before, lp_bow_after
    derived/scores/<slug>/manifest.json  model id and revision, tokenizer hash,
                                         library versions, platform, times,
                                         config hash, design and output hashes,
                                         the hashes of the decision files and
                                         the keep_case type ids the sequences
                                         were built with, the item list, the
                                         repository commit and whether tracked
                                         files had uncommitted changes
Scoring is resumable: results are written in shards under
derived/scores/<slug>/work/ (not committed) and finished shards are skipped
when the command is run again. The first run writes work/stamp.json with
everything the scores depend on (design hashes, case decisions, model and
revision, tokenizer, configuration, item list); a later run whose inputs
differ is refused with a message naming the difference, so shards of another
run never enter the output, and every finished shard is checked against the
design before it is reused. Delete the work/ folder to start a model afresh.

read_scores() loads a finished table with its manifest and checks the
manifest against the file, the committed design and the current case
decisions; everything that uses scores reads them through it.

The model-independent part of this module (building the sequences and
assembling the table) has no torch dependency and is also run with the toy
models in the tests. The Hugging Face adapter is imported only when a real
model is scored.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import platform
import subprocess
import sys
import time
import tomllib
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import pandas as pd

from . import __version__, data, decompose, design, lists, text, wordprob
from .fetch import repo_root, sha256_file
from .wordprob import TokenLM

DEFAULT_CONFIG = "configs/laptop.toml"
SHARD_ITEMS = 100  # targets per bag or control shard
STAMP_FILE = "stamp.json"
DRAWS_FILE = "draws.tsv.gz"
MANIFEST_FILE = "manifest.json"
# Stamp entries that a resumed run must reproduce, with what they stand for in messages.
STAMP_FIELDS = {
    "model": "the model id",
    "revision": "the resolved model revision",
    "tokenizer_sha256": "the tokenizer",
    "n_logits": "the number of logits",
    "design_sha256": "the design files",
    "keep_case_type_ids": "the sentence-initial case decisions (data/lists/sentence_initial_case.tsv)",
    "config_sha256": "the configuration file",
    "items": "the set of targets",
}


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class Config:
    models: list[str]
    batch_size: int = 16
    out_dir: Path = Path("derived/scores")
    design_dir: Path = Path("derived/design")
    revisions: dict[str, str] = field(default_factory=dict)
    threads: int | None = None
    path: Path | None = None
    text: str = ""

    @property
    def hash(self) -> str:
        return hashlib.sha256(self.text.encode("utf-8")).hexdigest()


def read_config(path: Path | str) -> Config:
    path = Path(path)
    body = path.read_text(encoding="utf-8")
    table = tomllib.loads(body)
    scoring = table.get("scoring", {})
    models = list(scoring.get("models", []))
    if not models:
        raise ValueError(f"{path}: [scoring] models must list at least one model")
    root = repo_root()
    return Config(
        models=models,
        batch_size=int(scoring.get("batch_size", 16)),
        out_dir=root / scoring.get("out_dir", "derived/scores"),
        design_dir=root / scoring.get("design_dir", "derived/design"),
        revisions=dict(table.get("revisions", {})),
        threads=scoring.get("threads"),
        path=path,
        text=body,
    )


def model_slug(model: str) -> str:
    """Folder name for a model id: its last path component, lowercased (EleutherAI/pythia-160m -> pythia-160m)."""
    slug = model.rstrip("/").split("/")[-1].lower()
    if not slug or any(c not in "abcdefghijklmnopqrstuvwxyz0123456789._-" for c in slug):
        raise ValueError(f"cannot derive a folder name from model id {model!r}")
    return slug


# ---------------------------------------------------------------------------
# Corpus
# ---------------------------------------------------------------------------

@dataclass
class Corpus:
    """The sentences in both forms, the target table (item, sent_nr, word_pos, k) and the case decisions used."""

    displayed: dict[int, list[str]]
    normalised: dict[int, list[str]]
    targets: pd.DataFrame
    tokens: pd.DataFrame | None = None  # the token table the corpus was built from
    keep_case_ids: tuple[int, ...] = ()  # type ids whose sentence-initial tokens kept their capital

    def target_word(self, item: int) -> str:
        row = self.targets.loc[self.targets["item"] == item].iloc[0]
        return self.normalised[int(row["sent_nr"])][int(row["word_pos"]) - 1]


def corpus_from_tokens(tokens: pd.DataFrame, analysable_items: Iterable[int], keep_case_ids: Iterable[int],
                       type_id_of: dict[str, int]) -> Corpus:
    tokens = tokens.sort_values(["sent_nr", "word_pos"]).reset_index(drop=True)
    keep = tuple(sorted(int(i) for i in keep_case_ids))
    norm = text.normalised_words(tokens, keep, type_id_of)
    displayed, normalised = {}, {}
    for sent_nr, group in tokens.groupby("sent_nr", sort=True):
        if group["word_pos"].tolist() != list(range(1, len(group) + 1)):
            raise ValueError(f"sentence {sent_nr}: word positions are not 1..n")
        displayed[int(sent_nr)] = group["word"].tolist()
        normalised[int(sent_nr)] = norm[group.index].tolist()
    targets = design.targets(tokens, analysable_items)
    for row in targets.itertuples(index=False):
        word = normalised[int(row.sent_nr)][int(row.word_pos) - 1]
        if word != displayed[int(row.sent_nr)][int(row.word_pos) - 1]:
            raise ValueError(f"item {row.item}: the target is changed by normalisation")
    return Corpus(displayed=displayed, normalised=normalised, targets=targets, tokens=tokens, keep_case_ids=keep)


def current_keep_case_ids(raw: Path | None = None) -> tuple[int, ...]:
    """The committed sentence-initial case decisions, as sorted type ids of the fetched data."""
    eeg = data.read_eeg(raw)
    analysable = data.prepare_eeg(eeg, data.read_subjects(raw), raw)
    types = data.type_table(data.tokens(eeg), analysable["item"])
    return tuple(sorted(lists.sentence_initial_keep_case(types)))


def load_corpus(raw: Path | None = None) -> Corpus:
    """The fetched corpus with the committed case decisions applied."""
    eeg = data.read_eeg(raw)
    tokens = data.tokens(eeg)
    analysable = data.prepare_eeg(eeg, data.read_subjects(raw), raw)
    types = data.type_table(tokens, analysable["item"])
    keep = lists.sentence_initial_keep_case(types)
    return corpus_from_tokens(tokens, analysable["item"], keep, data.type_id_map(types))


def first_targets(corpus: Corpus, n: int) -> Corpus:
    """The corpus restricted to its first n targets (for smoke tests)."""
    keep = set(corpus.targets["item"].iloc[:n])
    return replace(corpus, targets=corpus.targets[corpus.targets["item"].isin(keep)])


# ---------------------------------------------------------------------------
# Shards
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Shard:
    name: str
    cond: str
    items: tuple[int, ...]  # targets covered (every target for the sentence conditions)


def shards(corpus: Corpus, items_per_shard: int = SHARD_ITEMS) -> list[Shard]:
    items = tuple(int(i) for i in corpus.targets["item"])
    out = [Shard(cond, cond, items) for cond in ("full", "full_nobos", "norm")]
    for cond in ("bag", "ctrl"):
        for n, start in enumerate(range(0, len(items), items_per_shard)):
            out.append(Shard(f"{cond}-{n:03d}", cond, items[start:start + items_per_shard]))
    return out


def sentence_requests(lm: TokenLM, corpus: Corpus, cond: str) -> list[wordprob.Request]:
    words = corpus.displayed if cond in ("full", "full_nobos") else corpus.normalised
    bos = cond != "full_nobos"
    out = []
    for sent_nr, group in corpus.targets.groupby("sent_nr", sort=True):
        positions = [int(p) for p in group["word_pos"]]
        keys = [(int(i), cond, 0) for i in group["item"]]
        out.append(wordprob.sentence_request(lm, words[int(sent_nr)], positions, bos=bos, keys=keys))
    return out


def context_requests(lm: TokenLM, corpus: Corpus, cond: str, distinct: pd.DataFrame,
                     items: Sequence[int]) -> list[wordprob.Request]:
    """Requests for the distinct bag orders (identity excluded) or control contexts of the given items."""
    rows = distinct[distinct["item"].isin(set(items))]
    sent_of = dict(zip(corpus.targets["item"], corpus.targets["sent_nr"], strict=True))
    pos_of = dict(zip(corpus.targets["item"], corpus.targets["word_pos"], strict=True))
    out = []
    for row in rows.itertuples(index=False):
        item = int(row.item)
        sent_nr = int(sent_of[item])
        target = corpus.normalised[sent_nr][int(pos_of[item]) - 1]
        if cond == "bag":
            if int(row.is_identity):
                continue  # read from the norm pass instead
            context = [corpus.normalised[sent_nr][p - 1] for p in design.parse_perm(row.perm)]
        else:
            context = [corpus.normalised[s][p - 1] for s, p in design.parse_refs(row.refs)]
        out.append(wordprob.context_request(lm, context, target, bos=True, key=(item, cond, int(row.draw))))
    return out


def run_shard(lm: TokenLM, corpus: Corpus, shard: Shard, bag_distinct: pd.DataFrame, ctrl_distinct: pd.DataFrame,
              batch_size: int = 16, progress: Callable[[int, int], None] | None = None) -> pd.DataFrame:
    """Score one shard; returns rows in the draws-table layout (identity bag draws are added in assemble)."""
    if shard.cond in ("full", "full_nobos", "norm"):
        requests = sentence_requests(lm, corpus, shard.cond)
        mult = None
    else:
        distinct = bag_distinct if shard.cond == "bag" else ctrl_distinct
        requests = context_requests(lm, corpus, shard.cond, distinct, shard.items)
        mult = dict(zip(zip(distinct["item"], distinct["draw"], strict=True), distinct["mult"], strict=True))
    scored = wordprob.score_requests(lm, requests, batch_size=batch_size, progress=progress)
    rows = []
    for (item, cond, draw), s in scored.items():
        rows.append((item, cond, draw, 1 if mult is None else int(mult[(item, draw)]), 0,
                     s.n_tok, s.lp_tok, s.lp_bow_before, s.lp_bow_after))
    return pd.DataFrame(rows, columns=decompose.DRAW_COLUMNS)


def expected_shard_rows(shard: Shard, corpus: Corpus, bag_distinct: pd.DataFrame,
                        ctrl_distinct: pd.DataFrame) -> set[tuple[int, int, int]]:
    """The (item, draw, mult) triples a finished shard must hold, from the targets and the design."""
    if shard.cond in ("full", "full_nobos", "norm"):
        return {(int(i), 0, 1) for i in corpus.targets["item"]}
    distinct = bag_distinct if shard.cond == "bag" else ctrl_distinct
    rows = distinct[distinct["item"].isin(set(shard.items))]
    if shard.cond == "bag":
        rows = rows[rows["is_identity"] == 0]
    return set(zip(rows["item"].astype(int), rows["draw"].astype(int), rows["mult"].astype(int), strict=True))


def shard_problem(frame: pd.DataFrame, shard: Shard, corpus: Corpus, bag_distinct: pd.DataFrame,
                  ctrl_distinct: pd.DataFrame) -> str | None:
    """Why a shard table cannot be used, or None when it holds exactly the rows the design asks for."""
    if list(frame.columns) != decompose.DRAW_COLUMNS:
        return "unexpected columns"
    if frame.isna().any().any():
        return "missing values"
    if not (frame["cond"] == shard.cond).all():
        return "rows of another condition"
    if (frame["is_identity"] != 0).any():
        return "identity rows, which are copied from the norm pass instead"
    if frame.duplicated(["item", "draw"]).any():
        return "duplicated (item, draw) rows"
    found = set(zip(frame["item"].astype(int), frame["draw"].astype(int), frame["mult"].astype(int), strict=True))
    expected = expected_shard_rows(shard, corpus, bag_distinct, ctrl_distinct)
    if found != expected:
        return (f"{len(expected - found)} of the {len(expected)} (item, draw, mult) rows the design asks for are "
                f"missing and {len(found - expected)} rows do not belong")
    return None


def read_shard(path: Path, shard: Shard, corpus: Corpus, bag_distinct: pd.DataFrame,
               ctrl_distinct: pd.DataFrame) -> tuple[pd.DataFrame | None, str | None]:
    """A shard file from work/ and the reason it cannot be reused (None when it can)."""
    try:
        frame = pd.read_csv(path, sep="\t")
    except (ValueError, OSError) as err:
        return None, f"cannot be read ({err})"
    problem = shard_problem(frame, shard, corpus, bag_distinct, ctrl_distinct)
    return (frame, None) if problem is None else (None, problem)


def identity_rows(norm_rows: pd.DataFrame, bag_distinct: pd.DataFrame) -> pd.DataFrame:
    """Bag rows for the identity order, copied from the norm pass with the identity's multiplicity."""
    ident = bag_distinct[bag_distinct["is_identity"] == 1][["item", "draw", "mult"]]
    merged = ident.merge(norm_rows[["item", "n_tok", "lp_tok", "lp_bow_before", "lp_bow_after"]], on="item", how="left")
    if merged["lp_tok"].isna().any():
        raise ValueError("norm pass missing for items with identity draws")
    merged["cond"] = "bag"
    merged["is_identity"] = 1
    return merged[decompose.DRAW_COLUMNS]


def assemble(frames: Iterable[pd.DataFrame], bag_distinct: pd.DataFrame) -> pd.DataFrame:
    """Combine shard results into the draws table, adding the identity bag rows."""
    table = pd.concat(list(frames), ignore_index=True)
    norm_rows = table[table["cond"] == "norm"]
    table = pd.concat([table, identity_rows(norm_rows, bag_distinct)], ignore_index=True)
    order = {c: i for i, c in enumerate(decompose.CONDITIONS)}
    table["_c"] = table["cond"].map(order)
    table = table.sort_values(["item", "_c", "draw"]).drop(columns="_c").reset_index(drop=True)
    if table.duplicated(["item", "cond", "draw"]).any():
        raise ValueError("duplicate (item, cond, draw) rows after assembling the shards")
    return table[decompose.DRAW_COLUMNS]


def score_corpus(lm: TokenLM, corpus: Corpus, bag: pd.DataFrame, ctrl: pd.DataFrame, batch_size: int = 16,
                 items_per_shard: int = SHARD_ITEMS) -> pd.DataFrame:
    """Score everything in memory (used with the toy models in the tests)."""
    bag_distinct = design.distinct(bag, "perm")
    ctrl_distinct = design.distinct(ctrl, "refs")
    frames = [run_shard(lm, corpus, shard, bag_distinct, ctrl_distinct, batch_size)
              for shard in shards(corpus, items_per_shard)]
    return assemble(frames, bag_distinct)


def sequence_counts(corpus: Corpus, bag: pd.DataFrame, ctrl: pd.DataFrame) -> dict[str, int]:
    """How many sequences a model has to process, by condition."""
    bag_distinct = design.distinct(bag, "perm")
    n_sentences = corpus.targets["sent_nr"].nunique()
    return {
        "full": n_sentences, "full_nobos": n_sentences, "norm": n_sentences,
        "bag": int((bag_distinct["is_identity"] == 0).sum()),
        "ctrl": int(len(design.distinct(ctrl, "refs"))),
    }


# ---------------------------------------------------------------------------
# Provenance: what the scores depend on
# ---------------------------------------------------------------------------

def items_digest(items: Iterable[int]) -> dict:
    """The number of targets and the SHA-256 of their sorted, comma-separated item ids."""
    ids = sorted(int(i) for i in items)
    return {"n": len(ids), "sha256": hashlib.sha256(",".join(str(i) for i in ids).encode("ascii")).hexdigest()}


def lists_hashes() -> dict[str, str | None]:
    """SHA-256 of the committed decision files in data/lists/ (None for a file that does not exist)."""
    files = (lists.closed_class_file(), lists.sentence_initial_case_file())
    return {path.name: sha256_file(path) if path.is_file() else None for path in files}


def git_state() -> tuple[str | None, bool | None]:
    """The checkout's commit and whether tracked files have uncommitted changes; None when git cannot tell."""
    root = str(repo_root())
    try:
        head = subprocess.run(["git", "-C", root, "rev-parse", "HEAD"], capture_output=True, text=True)
        status = subprocess.run(["git", "-C", root, "status", "--porcelain", "--untracked-files=no"],
                                capture_output=True, text=True)
    except FileNotFoundError:
        return None, None
    if head.returncode != 0 or status.returncode != 0:
        return None, None
    return head.stdout.strip(), bool(status.stdout.strip())


def make_stamp(model: str, model_info: dict | None, corpus: Corpus, design_manifest: dict, config: Config) -> dict:
    """Everything the scores of one model depend on, as written to work/stamp.json."""
    info = model_info or {}
    return {
        "model": model,
        "revision": info.get("revision"),
        "tokenizer_sha256": info.get("tokenizer_sha256"),
        "n_logits": info.get("n_logits"),
        "design_sha256": design.design_hashes(design_manifest),
        "lists_sha256": lists_hashes(),
        "keep_case_type_ids": list(corpus.keep_case_ids),
        "config_sha256": config.hash,
        "items": items_digest(corpus.targets["item"]),
        "started": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "runs": 1,
    }


def _brief(value) -> str:
    body = json.dumps(value, sort_keys=True)
    return body if len(body) <= 72 else body[:69] + "..."


def check_stamp(work: Path, stamp: dict) -> dict:
    """Write the stamp on a first run; on a resumed run, refuse unless the inputs are the same.

    Returns the stamp on file, with its run count increased.
    """
    path = work / STAMP_FILE
    if not path.is_file():
        if any(p.suffix == ".tsv" for p in work.iterdir()):
            raise ValueError(f"{work} holds shards but no {STAMP_FILE}, so what they were scored from is unknown. "
                             "Delete the folder to score the model afresh.")
        write_json(path, stamp)
        return stamp
    old = json.loads(path.read_text(encoding="utf-8"))
    for key, meaning in STAMP_FIELDS.items():
        if old.get(key) != stamp[key]:
            raise ValueError(
                f"cannot resume {work}: {meaning} changed since its shards were written "
                f"({key}: {_brief(old.get(key))} -> {_brief(stamp[key])}). Restore the earlier inputs to resume, "
                "or delete the folder to score the model afresh.")
    old["runs"] = int(old.get("runs", 1)) + 1
    write_json(path, old)
    return old


# ---------------------------------------------------------------------------
# Resumable scoring of one model
# ---------------------------------------------------------------------------

def write_atomic(path: Path, write: Callable[[Path], None]) -> None:
    tmp = path.with_name(path.name + ".tmp")
    write(tmp)
    tmp.replace(path)


def write_json(path: Path, body: dict) -> None:
    def write(p: Path) -> None:
        with open(p, "w", encoding="utf-8") as fh:
            json.dump(body, fh, indent=2)
            fh.write("\n")

    write_atomic(path, write)


def cpu_name() -> str:
    """The processor's model name where the system exposes it, else the architecture."""
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def score_model(lm, model: str, corpus: Corpus, bag: pd.DataFrame, ctrl: pd.DataFrame, design_manifest: dict,
                config: Config, out_root: Path | None = None, log: Callable[[str], None] = print,
                items_per_shard: int = SHARD_ITEMS, model_info: dict | None = None) -> Path:
    """Score one model shard by shard (reusing finished shards) and write draws.tsv.gz and manifest.json."""
    out_root = config.out_dir if out_root is None else out_root
    out = out_root / model_slug(model)
    work = out / "work"
    work.mkdir(parents=True, exist_ok=True)
    stamp = check_stamp(work, make_stamp(model, model_info, corpus, design_manifest, config))
    items = set(int(i) for i in corpus.targets["item"])
    bag, ctrl = bag[bag["item"].isin(items)], ctrl[ctrl["item"].isin(items)]  # the corpus may be a subset
    bag_distinct = design.distinct(bag, "perm")
    ctrl_distinct = design.distinct(ctrl, "refs")
    frames = []
    all_shards = shards(corpus, items_per_shard)
    for n, shard in enumerate(all_shards, start=1):
        path = work / f"{shard.name}.tsv"
        if path.is_file():
            frame, problem = read_shard(path, shard, corpus, bag_distinct, ctrl_distinct)
            if problem is None:
                frames.append(frame)
                log(f"[{model}] shard {n}/{len(all_shards)} {shard.name}: already done")
                continue
            log(f"[{model}] shard {n}/{len(all_shards)} {shard.name}: {problem}; scoring it again")
        t0 = time.time()
        frame = run_shard(lm, corpus, shard, bag_distinct, ctrl_distinct, config.batch_size)
        write_atomic(path, lambda p: frame.to_csv(p, sep="\t", index=False, lineterminator="\n", float_format="%.10g"))
        frame, problem = read_shard(path, shard, corpus, bag_distinct, ctrl_distinct)  # read back: fresh and resumed runs agree
        if problem is not None:
            raise RuntimeError(f"shard {shard.name} does not fit the design after scoring: {problem}")
        frames.append(frame)
        log(f"[{model}] shard {n}/{len(all_shards)} {shard.name}: {len(frame)} rows in {time.time() - t0:.1f} s")
    table = assemble(frames, bag_distinct)
    draws_path = out / DRAWS_FILE
    write_atomic(draws_path, lambda p: table.to_csv(p, sep="\t", index=False, lineterminator="\n",
                                                     float_format="%.10g", compression={"method": "gzip", "mtime": 0}))
    commit, dirty = git_state()
    manifest = {
        "model": model,
        "slug": model_slug(model),
        **(model_info or {}),
        "n400parts": __version__,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "platform": platform.platform(),
        "cpu": cpu_name(),
        "started": stamp["started"],  # the first run's start; the table may have taken several runs
        "finished": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "runs": stamp["runs"],
        "config_sha256": config.hash,
        "design_sha256": design.design_hashes(design_manifest),
        "lists_sha256": lists_hashes(),
        "keep_case_type_ids": list(corpus.keep_case_ids),
        "items": items_digest(corpus.targets["item"]),
        "output": {"file": draws_path.name, "sha256": sha256_file(draws_path), "rows": int(len(table))},
        "sequences": sequence_counts(corpus, bag, ctrl),
        "batch_size": config.batch_size,
        "repo_commit": commit,
        "repo_dirty": dirty,
    }
    write_json(out / MANIFEST_FILE, manifest)
    log(f"[{model}] wrote {draws_path} ({len(table)} rows) and {out / MANIFEST_FILE}")
    return out


def scores_dir(slug: str, out_dir: Path | None = None) -> Path:
    return (repo_root() / "derived" / "scores" if out_dir is None else Path(out_dir)) / slug


def read_scores(slug: str, out_dir: Path | None = None, design_dir: Path | None = None,
                keep_case_ids: Iterable[int] | None = None) -> tuple[pd.DataFrame, dict]:
    """The scored table of a model and its manifest, after checking what the table was produced from.

    The manifest's output hash must match the file, its design hashes must
    be those of the design files in design_dir (default derived/design) or of
    the first design that they extend (the returned manifest then says under
    design_depth how many draws per target the table covers), and its
    keep_case type ids must equal keep_case_ids (default: the committed
    decisions in data/lists/sentence_initial_case.tsv, read with the fetched
    data). A mismatch means the scores were produced from other inputs than
    the ones in use and have to be produced again.
    """
    folder = scores_dir(slug, out_dir)
    path = folder / DRAWS_FILE
    manifest_path = folder / MANIFEST_FILE
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found; score the model first")
    if not manifest_path.is_file():
        raise FileNotFoundError(f"{manifest_path} not found; score the model again")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for key in ("output", "design_sha256", "keep_case_type_ids", "items"):
        if key not in manifest:
            raise ValueError(f"{manifest_path} lacks {key}: it was written by an earlier version of the scoring "
                             "command. Score the model again.")
    found = sha256_file(path)
    if found != manifest["output"]["sha256"]:
        raise ValueError(f"{path} does not match the SHA-256 in {manifest_path} (expected "
                         f"{manifest['output']['sha256']}, found {found}); the file was changed after it was written")
    depth = design.depth_of(design.read_manifest(design_dir), manifest["design_sha256"])
    if depth is None:
        raise ValueError(f"{path} was scored with other design files than the ones in "
                         f"{design.design_dir() if design_dir is None else design_dir}; score the model again")
    manifest["design_depth"] = {"m_bag": depth[0], "m_ctrl": depth[1]}
    keep = sorted(int(i) for i in (current_keep_case_ids() if keep_case_ids is None else keep_case_ids))
    if sorted(int(i) for i in manifest["keep_case_type_ids"]) != keep:
        raise ValueError(f"{path} was scored with other sentence-initial case decisions than "
                         "data/lists/sentence_initial_case.tsv holds now; score the model again once the decisions "
                         "are final")
    draws = pd.read_csv(path, sep="\t")
    if draws["item"].nunique() != int(manifest["items"]["n"]):
        raise ValueError(f"{path} holds {draws['item'].nunique()} targets, its manifest says {manifest['items']['n']}")
    return draws, manifest


def read_parts(slug: str, corrected: bool = True, m_bag: int | None = None, m_ctrl: int | None = None,
               out_dir: Path | None = None, design_dir: Path | None = None) -> tuple[pd.DataFrame, dict]:
    """The decomposition of every target (decompose.summarise) from a model's scores, and their manifest.

    The design tables are cut to the draws the scores cover. m_bag and m_ctrl
    ask for fewer draws still (the first ones), which shows what a smaller
    design would have given; asking for more than the scores hold is an error.
    The manifest gains used_draws with the numbers actually used.
    """
    draws, manifest = read_scores(slug, out_dir, design_dir)
    have = manifest["design_depth"]
    use_bag = have["m_bag"] if m_bag is None else int(m_bag)
    use_ctrl = have["m_ctrl"] if m_ctrl is None else int(m_ctrl)
    if use_bag > have["m_bag"] or use_ctrl > have["m_ctrl"] or use_bag < 1 or use_ctrl < 1:
        raise ValueError(f"the scores of {slug} cover {have['m_bag']} bag and {have['m_ctrl']} control draws per "
                         f"target; {use_bag} and {use_ctrl} were asked for")
    bag, ctrl, _ = design.read_design(design_dir, m_bag=use_bag, m_ctrl=use_ctrl)
    if (use_bag, use_ctrl) != (have["m_bag"], have["m_ctrl"]):
        draws = decompose.restrict(draws, bag, ctrl)
    manifest["used_draws"] = {"m_bag": use_bag, "m_ctrl": use_ctrl}
    return decompose.summarise(draws, bag, ctrl, corrected=corrected), manifest


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=DEFAULT_CONFIG, help=f"TOML configuration (default: {DEFAULT_CONFIG})")
    parser.add_argument("--models", default=None, help="comma-separated model ids, overriding the config")
    parser.add_argument("--selftest", action="store_true", help="check each model's adapter and stop")
    parser.add_argument("--benchmark", action="store_true", help="time 500 random sequences per model and stop")
    parser.add_argument("--dry-run", action="store_true", help="show what would be scored, without loading a model")
    parser.add_argument("--check", choices=["devarda"], help="run a validation check on existing scores (no torch)")
    parser.add_argument("--items", type=int, default=None, help="score only the first N targets (for smoke tests)")
    parser.add_argument("--out", type=Path, default=None, help="output root (default: from the config)")
    args = parser.parse_args(argv)

    try:
        config = read_config(repo_root() / args.config if not Path(args.config).is_absolute() else args.config)
        if args.models:
            config.models = [m.strip() for m in args.models.split(",") if m.strip()]
        out_root = args.out if args.out is not None else config.out_dir

        if args.check == "devarda":
            from . import checks

            slug = "gpt2"
            if args.models and len(config.models) == 1:
                slug = model_slug(config.models[0])
                if slug != "gpt2":
                    print(f"note: the released values are GPT-2 small's, so comparing {slug} with them is only a "
                          f"smoke test; it still writes results/checks/devarda_{slug}_*", file=sys.stderr)
            return checks.devarda_main(config, out_root, slug=slug)

        corpus = load_corpus()
        bag, ctrl, design_manifest = design.read_design(config.design_dir)
        design.check_design(bag, ctrl, corpus.targets, corpus.tokens)
        if args.items is not None:
            corpus = first_targets(corpus, args.items)
            keep = set(corpus.targets["item"])
            bag, ctrl = bag[bag["item"].isin(keep)], ctrl[ctrl["item"].isin(keep)]
        counts = sequence_counts(corpus, bag, ctrl)
        print(f"targets: {len(corpus.targets)}; sequences per model: " + ", ".join(f"{k} {v}" for k, v in counts.items())
              + f"; total {sum(counts.values())}")
        if args.dry_run:
            for model in config.models:
                print(f"would score {model} -> {out_root / model_slug(model)}")
            return 0

        from . import lm_hf

        if config.threads:
            lm_hf.set_threads(int(config.threads))
        for model in config.models:
            revision = config.revisions.get(model)
            lm = lm_hf.HFModel(model, revision=revision)
            info = lm.info()
            print(f"[{model}] loaded; revision {info.get('revision')}; {info['n_logits']} logits, "
                  f"{int(lm.bow_mask.sum())} beginning-of-word ids")
            if args.selftest:
                report = lm_hf.selftest(lm, corpus, bag, config.batch_size)
                print(f"[{model}] selftest: " + "; ".join(f"{k} {v}" for k, v in report.items()))
                continue
            if args.benchmark:
                report = lm_hf.benchmark(lm, corpus, bag, ctrl, config.batch_size, total=sum(counts.values()))
                print(f"[{model}] benchmark: " + "; ".join(f"{k} {v}" for k, v in report.items()))
                continue
            score_model(lm, model, corpus, bag, ctrl, design_manifest, config, out_root, model_info=info)
    # DecisionError, AlignmentError and tomllib's error are ValueErrors; DesignError and FetchError are
    # RuntimeErrors; a model that cannot be loaded (no cached weights, Hub unreachable) raises OSError.
    except (ValueError, RuntimeError, OSError) as err:
        print(f"error: {err}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
