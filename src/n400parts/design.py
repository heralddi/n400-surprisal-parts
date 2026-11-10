"""Design files: the random orders and random contexts that the language models score.

For every analysable target word (item = 100 * sent_nr + word_pos) with
k = word_pos - 1 context words, two kinds of draws are made once, in this
repository, and committed under derived/design/:

bag draws (bag_draws.tsv: item, draw, perm, is_identity)
    M_BAG = 300 orders of the context positions 1..k, drawn uniformly with
    replacement from all k! orders, the original order included. The same
    estimator is used for every k; nothing is enumerated exactly. perm lists
    the positions space-separated, so "3 1 2" puts the third context word
    first. is_identity is 1 when perm is the original order.
control draws (ctrl_draws.tsv: item, draw, refs)
    M_CTRL = 500 contexts of k word tokens, sampled without replacement from
    the tokens of the other 204 sentences and listed in random order. refs
    lists them as sent_nr:word_pos, space-separated. The words themselves are
    looked up in the fetched data at scoring time, normalised as described in
    text.py.

Every draw comes from numpy's PCG64 seeded with the seed sequence
(20261105, item, condition), where condition is 1 for bag draws and 2 for
control draws, so each item's draws can be regenerated on their own.

The committed files are the ground truth: the scoring step reads them and
checks their SHA-256 against derived/design/manifest.json, and never
regenerates them. Both tables hold integers only. They are stored
gzip-compressed (bag_draws.tsv.gz, ctrl_draws.tsv.gz); the SHA-256 values in
the manifest are those of the uncompressed tables.

The first design (2026-11-09) had 50 bag draws and 20 control draws per
target. Quality control of the first scores showed that this left too much
Monte Carlo noise in the decomposition (results/qc/), so the tables were
extended. Every item draws from its own generator, one draw after the other,
so the extended tables begin with the first design: cut to draw < 50 and
draw < 20 they are identical to it, byte for byte. FIRST_DESIGN and the
manifest's "extends" entry record this and the tests check it. Scores made
with the first design therefore remain valid for those first draws.
"""

from __future__ import annotations

import argparse
import datetime as dt
import gzip
import hashlib
import io
import json
import sys
from collections.abc import Iterable, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from .fetch import load_sources, repo_root, sha256_file

SEED = 20261105
M_BAG = 300
M_CTRL = 500
CONDITION_CODES = {"bag": 1, "ctrl": 2}
BAG_FILE = "bag_draws.tsv"    # the tables' names: keys of the manifest; stored with STORED_SUFFIX appended
CTRL_FILE = "ctrl_draws.tsv"
STORED_SUFFIX = ".gz"
MANIFEST_FILE = "manifest.json"
# The first design: draws per target and the SHA-256 of its two tables.
FIRST_DESIGN = {
    "m_bag": 50,
    "m_ctrl": 20,
    "files": {
        BAG_FILE: "0bd9be1356c0af56a42e0595541cc472b969c14d50c821bb1e9113c2a6ca950f",
        CTRL_FILE: "a98ef9a9f855c3e4580499a643c7fe213be9c0a7def0be706b8639d761878409",
    },
}


class DesignError(RuntimeError):
    """The design files are missing, altered or inconsistent with the data."""


def design_dir() -> Path:
    return repo_root() / "derived" / "design"


def generator(item: int, condition: str) -> np.random.Generator:
    """PCG64 seeded from (SEED, item, condition code)."""
    code = CONDITION_CODES[condition]
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence([SEED, int(item), code])))


# ---------------------------------------------------------------------------
# Targets and pools
# ---------------------------------------------------------------------------

def targets(tokens: pd.DataFrame, analysable_items: Iterable[int]) -> pd.DataFrame:
    """The analysable tokens as targets: item, sent_nr, word_pos and k = word_pos - 1, sorted by item."""
    keep = tokens["item"].isin(set(int(i) for i in analysable_items))
    out = tokens.loc[keep, ["item", "sent_nr", "word_pos"]].copy()
    out["k"] = out["word_pos"] - 1
    if (out["k"] < 1).any():
        raise DesignError("a target has no context words; sentence-initial words cannot be targets")
    return out.sort_values("item").reset_index(drop=True)


def format_perm(perm: Sequence[int]) -> str:
    return " ".join(str(int(p)) for p in perm)


def parse_perm(text: str) -> tuple[int, ...]:
    return tuple(int(p) for p in text.split())


def format_refs(refs: Sequence[tuple[int, int]]) -> str:
    return " ".join(f"{int(s)}:{int(p)}" for s, p in refs)


def parse_refs(text: str) -> list[tuple[int, int]]:
    out = []
    for ref in text.split():
        sent, pos = ref.split(":")
        out.append((int(sent), int(pos)))
    return out


# ---------------------------------------------------------------------------
# Draws
# ---------------------------------------------------------------------------

def bag_draws_for_item(item: int, k: int, m: int = M_BAG) -> list[tuple[int, ...]]:
    """m orders of the positions 1..k, uniform with replacement over all k! orders."""
    rng = generator(item, "bag")
    return [tuple(int(p) + 1 for p in rng.permutation(k)) for _ in range(m)]


def control_draws_for_item(item: int, k: int, pool: np.ndarray, m: int = M_CTRL) -> list[list[tuple[int, int]]]:
    """m contexts of k tokens from pool (rows sent_nr, word_pos), without replacement, in random order."""
    if k > len(pool):
        raise DesignError(f"item {item}: k = {k} exceeds the pool of {len(pool)} tokens")
    rng = generator(item, "ctrl")
    draws = []
    for _ in range(m):
        chosen = rng.choice(len(pool), size=k, replace=False)
        draws.append([(int(pool[i, 0]), int(pool[i, 1])) for i in chosen])
    return draws


def make_bag_draws(target_table: pd.DataFrame, m: int = M_BAG) -> pd.DataFrame:
    rows = []
    for item, k in zip(target_table["item"], target_table["k"], strict=True):
        identity = tuple(range(1, int(k) + 1))
        for draw, perm in enumerate(bag_draws_for_item(int(item), int(k), m)):
            rows.append((int(item), draw, format_perm(perm), int(perm == identity)))
    return pd.DataFrame(rows, columns=["item", "draw", "perm", "is_identity"])


def make_ctrl_draws(target_table: pd.DataFrame, tokens: pd.DataFrame, m: int = M_CTRL) -> pd.DataFrame:
    """Control contexts for every target, sampled from the tokens of the other sentences."""
    all_refs = tokens[["sent_nr", "word_pos"]].to_numpy(dtype=int)
    all_refs = all_refs[np.lexsort((all_refs[:, 1], all_refs[:, 0]))]
    rows = []
    for item, sent_nr, k in zip(target_table["item"], target_table["sent_nr"], target_table["k"], strict=True):
        pool = all_refs[all_refs[:, 0] != int(sent_nr)]
        for draw, refs in enumerate(control_draws_for_item(int(item), int(k), pool, m)):
            rows.append((int(item), draw, format_refs(refs)))
    return pd.DataFrame(rows, columns=["item", "draw", "refs"])


def representatives(draws: pd.DataFrame, column: str) -> pd.DataFrame:
    """For every (item, draw), the smallest draw index of the same item with the same sequence.

    Draws are scored once per distinct sequence; the scored row carries the
    representative's draw index and the multiplicity. This table maps every
    original draw back to its representative.
    """
    first = draws.groupby(["item", column], sort=False)["draw"].transform("min")
    return pd.DataFrame({"item": draws["item"], "draw": draws["draw"], "rep": first.astype(int)})


def distinct(draws: pd.DataFrame, column: str) -> pd.DataFrame:
    """One row per distinct sequence of an item: the representative draw index and the multiplicity."""
    grouped = draws.groupby(["item", column], sort=False)
    out = grouped["draw"].agg(draw="min", mult="size").reset_index()
    columns = ["item", "draw", "mult", column] + (["is_identity"] if "is_identity" in draws.columns else [])
    if "is_identity" in draws.columns:
        out = out.merge(draws[["item", column, "is_identity"]].drop_duplicates(), on=["item", column], how="left")
    return out[columns].sort_values(["item", "draw"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Files
# ---------------------------------------------------------------------------

def table_bytes(table: pd.DataFrame) -> bytes:
    """The table as tab-separated text; the SHA-256 values in the manifest are taken over these bytes."""
    return table.to_csv(sep="\t", index=False, lineterminator="\n").encode("utf-8")


def stored_path(folder: Path, name: str) -> Path:
    """Where a table is stored: its name with .gz appended."""
    return Path(folder) / (name + STORED_SUFFIX)


def write_table(path: Path, table: pd.DataFrame) -> str:
    """Write the table gzip-compressed, without a timestamp so the file is reproducible; return the content SHA-256."""
    content = table_bytes(table)
    with open(path, "wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, compresslevel=9, mtime=0) as fh:
        fh.write(content)
    return hashlib.sha256(content).hexdigest()


def read_bytes(path: Path) -> bytes:
    """The uncompressed content of a stored table."""
    try:
        with gzip.open(path, "rb") as fh:
            return fh.read()
    except (OSError, EOFError) as err:
        raise DesignError(f"{path} cannot be read ({err}); restore it from git") from err


def parse_table(content: bytes) -> pd.DataFrame:
    table = pd.read_csv(io.BytesIO(content), sep="\t", keep_default_na=False, dtype=str)
    return table.astype({"item": int, "draw": int} | ({"is_identity": int} if "is_identity" in table.columns else {}))


def read_table(path: Path) -> pd.DataFrame:
    return parse_table(read_bytes(path))


def cut(bag: pd.DataFrame, ctrl: pd.DataFrame, m_bag: int | None = None,
        m_ctrl: int | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Both tables restricted to their first draws (draw < m); None keeps a table whole."""
    if m_bag is not None:
        bag = bag[bag["draw"] < int(m_bag)].reset_index(drop=True)
    if m_ctrl is not None:
        ctrl = ctrl[ctrl["draw"] < int(m_ctrl)].reset_index(drop=True)
    return bag, ctrl


def content_hashes(bag: pd.DataFrame, ctrl: pd.DataFrame) -> dict[str, str]:
    """SHA-256 of each table's tab-separated text, keyed like the manifest."""
    return {BAG_FILE: hashlib.sha256(table_bytes(bag)).hexdigest(),
            CTRL_FILE: hashlib.sha256(table_bytes(ctrl)).hexdigest()}


def extends_first_design(bag: pd.DataFrame, ctrl: pd.DataFrame) -> bool:
    """Whether the tables, cut to the first design's draws, are the first design byte for byte."""
    if not len(bag) or not len(ctrl):
        return False
    if (bag.groupby("item").size().min() < FIRST_DESIGN["m_bag"]
            or ctrl.groupby("item").size().min() < FIRST_DESIGN["m_ctrl"]):
        return False
    return content_hashes(*cut(bag, ctrl, FIRST_DESIGN["m_bag"], FIRST_DESIGN["m_ctrl"])) == FIRST_DESIGN["files"]


def write_design(out: Path, bag: pd.DataFrame, ctrl: pd.DataFrame, extra: dict | None = None) -> dict:
    """Write both tables and a manifest with their SHA-256; return the manifest."""
    out.mkdir(parents=True, exist_ok=True)
    hashes = {name: write_table(stored_path(out, name), table) for name, table in ((BAG_FILE, bag), (CTRL_FILE, ctrl))}
    manifest = {
        "seed": SEED,
        "conditions": CONDITION_CODES,
        "m_bag": int(bag.groupby("item").size().iloc[0]) if len(bag) else M_BAG,
        "m_ctrl": int(ctrl.groupby("item").size().iloc[0]) if len(ctrl) else M_CTRL,
        "n_items": int(bag["item"].nunique()),
        "n_distinct_bag_sequences": int(len(distinct(bag, "perm"))),
        "n_distinct_ctrl_sequences": int(len(distinct(ctrl, "refs"))),
        "files": {name: {"sha256": hashes[name], "rows": int(len(table)), "stored_as": stored_path(out, name).name}
                  for name, table in ((BAG_FILE, bag), (CTRL_FILE, ctrl))},
        "numpy": np.__version__,
        "written": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d"),
    }
    first = (FIRST_DESIGN["m_bag"], FIRST_DESIGN["m_ctrl"])
    if (manifest["m_bag"], manifest["m_ctrl"]) != first and extends_first_design(bag, ctrl):
        manifest["extends"] = {
            "m_bag": FIRST_DESIGN["m_bag"],
            "m_ctrl": FIRST_DESIGN["m_ctrl"],
            "files": dict(FIRST_DESIGN["files"]),
            "note": "cut to these first draws, the tables are identical to the first design (2026-11-09)",
        }
    manifest.update(extra or {})
    with open(out / MANIFEST_FILE, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)
        fh.write("\n")
    return manifest


def read_manifest(folder: Path | None = None) -> dict:
    folder = design_dir() if folder is None else folder
    path = folder / MANIFEST_FILE
    if not path.is_file():
        raise DesignError(f"{path} not found; the design files have not been generated")
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def _verified_contents(folder: Path, manifest: dict) -> dict[str, bytes]:
    contents = {}
    for name in (BAG_FILE, CTRL_FILE):
        path = stored_path(folder, name)
        if not path.is_file():
            raise DesignError(f"{path} not found")
        content = read_bytes(path)
        expected = manifest["files"][name]["sha256"]
        found = hashlib.sha256(content).hexdigest()
        if found != expected:
            raise DesignError(f"{path} does not match {MANIFEST_FILE}: expected SHA-256 {expected}, found {found}. "
                              "The committed design files are the ground truth; restore them from git.")
        contents[name] = content
    return contents


def verify_design(folder: Path | None = None) -> dict:
    """Check both tables against the manifest's SHA-256; return the manifest."""
    folder = design_dir() if folder is None else folder
    manifest = read_manifest(folder)
    _verified_contents(folder, manifest)
    return manifest


def read_design(folder: Path | None = None, m_bag: int | None = None,
                m_ctrl: int | None = None) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """The bag and control tables and the manifest, after verifying the hashes.

    m_bag and m_ctrl cut the tables to their first draws, for scores that
    were made with fewer draws per target than the design now holds.
    """
    folder = design_dir() if folder is None else folder
    manifest = read_manifest(folder)
    contents = _verified_contents(folder, manifest)
    bag, ctrl = cut(parse_table(contents[BAG_FILE]), parse_table(contents[CTRL_FILE]), m_bag, m_ctrl)
    return bag, ctrl, manifest


def design_hashes(manifest: dict) -> dict[str, str]:
    return {name: entry["sha256"] for name, entry in manifest["files"].items()}


def depth_of(manifest: dict, hashes: dict[str, str]) -> tuple[int, int] | None:
    """The draws per target (bag, control) covered by scores that were made with the design `hashes`.

    That is the whole design when the hashes are its own, the first design
    when they are those of the design it extends, and None when they belong
    to neither.
    """
    if hashes == design_hashes(manifest):
        return int(manifest["m_bag"]), int(manifest["m_ctrl"])
    earlier = manifest.get("extends")
    if earlier and hashes == earlier["files"]:
        return int(earlier["m_bag"]), int(earlier["m_ctrl"])
    return None


def source_summary() -> dict[str, str]:
    """The pinned commit and hash of the EEG file the design was built from (from data/sources.toml)."""
    source = load_sources()["af2019"]
    return {"af2019_commit": source.commit, "data_EEG_sha256": source.files["analysis/data_EEG.csv"]}


# ---------------------------------------------------------------------------
# Checks against the data
# ---------------------------------------------------------------------------

def check_design(bag: pd.DataFrame, ctrl: pd.DataFrame, target_table: pd.DataFrame, tokens: pd.DataFrame) -> None:
    """Raise DesignError unless the tables fit the targets: counts, k, valid refs, other sentences only."""
    k_of = dict(zip(target_table["item"], target_table["k"], strict=True))
    sent_of = dict(zip(target_table["item"], target_table["sent_nr"], strict=True))
    for name, table in ((BAG_FILE, bag), (CTRL_FILE, ctrl)):
        if set(table["item"]) != set(k_of):
            raise DesignError(f"{name}: items differ from the analysable targets")
    valid = set(zip(tokens["sent_nr"].astype(int), tokens["word_pos"].astype(int), strict=True))
    for item, perm, is_identity in zip(bag["item"], bag["perm"], bag["is_identity"], strict=True):
        positions = parse_perm(perm)
        if sorted(positions) != list(range(1, k_of[item] + 1)):
            raise DesignError(f"{BAG_FILE}: item {item}: perm {perm!r} is not an order of 1..{k_of[item]}")
        if int(is_identity) != int(positions == tuple(range(1, k_of[item] + 1))):
            raise DesignError(f"{BAG_FILE}: item {item}: is_identity disagrees with perm {perm!r}")
    for item, refs in zip(ctrl["item"], ctrl["refs"], strict=True):
        parsed = parse_refs(refs)
        if len(parsed) != k_of[item] or len(set(parsed)) != len(parsed):
            raise DesignError(f"{CTRL_FILE}: item {item}: expected {k_of[item]} distinct refs, got {refs!r}")
        if any(s == sent_of[item] for s, _ in parsed):
            raise DesignError(f"{CTRL_FILE}: item {item}: a control token comes from the item's own sentence")
        if any(ref not in valid for ref in parsed):
            raise DesignError(f"{CTRL_FILE}: item {item}: a ref does not exist in the data")


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------

def build(tokens: pd.DataFrame, analysable_items: Iterable[int]) -> tuple[pd.DataFrame, pd.DataFrame]:
    table = targets(tokens, analysable_items)
    bag = make_bag_draws(table)
    ctrl = make_ctrl_draws(table, tokens)
    check_design(bag, ctrl, table, tokens)
    return bag, ctrl


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate (once) or verify the design files under derived/design/.",
        epilog="The committed files are the ground truth; --force is needed to overwrite them.")
    parser.add_argument("--out", type=Path, default=None, help="output folder (default: derived/design)")
    parser.add_argument("--force", action="store_true", help="overwrite existing design files")
    parser.add_argument("--verify", action="store_true",
                        help="check the files against the manifest and the fetched data; write nothing")
    args = parser.parse_args(argv)
    out = args.out or design_dir()

    from . import data  # imported here so that `--verify` of hashes alone stays cheap to import

    try:
        eeg = data.read_eeg()
        tokens = data.tokens(eeg)
        analysable = data.prepare_eeg(eeg, data.read_subjects())
        table = targets(tokens, analysable["item"])
        if args.verify:
            bag, ctrl, manifest = read_design(out)
            check_design(bag, ctrl, table, tokens)
            note = ""
            if "extends" in manifest:
                if not extends_first_design(bag, ctrl):
                    raise DesignError(f"{out}: the tables do not begin with the first design named in {MANIFEST_FILE}")
                note = (f"; the first {FIRST_DESIGN['m_bag']} bag and {FIRST_DESIGN['m_ctrl']} control draws "
                        "are the first design")
            print(f"{out}: {len(bag)} bag rows and {len(ctrl)} control rows for {len(table)} targets; "
                  f"hashes match{note}")
            return 0
        if (out / MANIFEST_FILE).exists() and not args.force:
            print(f"error: {out / MANIFEST_FILE} exists; the design files are generated once. "
                  "Use --verify to check them or --force to overwrite.", file=sys.stderr)
            return 1
        bag, ctrl = build(tokens, analysable["item"])
        if not extends_first_design(bag, ctrl):
            raise DesignError("the generated tables do not begin with the first design; numpy may have changed "
                              "its random streams. Nothing was written.")
        manifest = write_design(out, bag, ctrl, {"source": source_summary()})
        print(f"wrote {len(bag)} bag rows ({manifest['n_distinct_bag_sequences']} distinct sequences) and "
              f"{len(ctrl)} control rows for {manifest['n_items']} targets to {out}")
    except (DesignError, FileNotFoundError) as err:
        print(f"error: {err}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
