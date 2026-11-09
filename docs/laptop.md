# Scoring the design sequences on a laptop

The language-model scoring is the one step that does not run in the analysis
container. It needs torch, a few gigabytes of disk for the packages and the
model weights, and internet access to the Hugging Face Hub on first use.
Everything below is run from a fresh clone.

## 1. Set up

```
git clone https://github.com/heralddi/n400-surprisal-parts.git
cd n400-surprisal-parts
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e '.[dev,laptop]'
```

`laptop` installs torch 2.12.1, transformers 5.12.1 and tokenizers. The
default torch wheel on PyPI includes GPU support and is large; a CPU-only
wheel does the same job here:

```
pip install torch==2.12.1 --index-url https://download.pytorch.org/whl/cpu
pip install -e '.[dev,laptop]'
```

Then fetch the pinned data and run the fast tests (both without torch):

```
make fetch
make test
```

## 2. Look before scoring

```
python -m n400parts.score --config configs/laptop.toml --dry-run
```

This verifies the committed design files against derived/design/manifest.json
and prints how many sequences each model will process: 205 sentences for each
of full, full_nobos and norm, 38,181 distinct bag orders other than the
original one, and 29,717 distinct control contexts, 68,513 sequences per
model with the committed design.

```
python -m n400parts.score --config configs/laptop.toml --selftest
```

downloads GPT-2 small, prints its resolved revision, checks that batched and
unbatched scoring agree within 1e-4 nats on 50 sequences, and that a space
followed by a word tokenises to a token that starts with the space marker.
The first run needs the Hugging Face Hub to be reachable; without it, or with
a mistyped model id, the command stops with a one-line error.

```
python -m n400parts.score --config configs/laptop.toml --benchmark
```

times 500 random sequences and prints the seconds per 1,000 sequences and the
projected total for the whole run. If it is slow, set `threads` in
configs/laptop.toml to the number of physical cores, or raise `batch_size`.

## 3. Score

```
python -m n400parts.score --config configs/laptop.toml
```

(`make score` is the same command.) Results are written in shards under
derived/scores/gpt2/work/; an interrupted run is resumed by running the same
command again, and finished shards are skipped. The first run writes
work/stamp.json with everything the scores depend on (design hashes, case
decisions, model revision, tokenizer, configuration file, set of targets); a
later run whose inputs differ is refused with a message naming the
difference, and a shard whose rows do not fit the design is scored again. So
do not edit configs/laptop.toml or the case decisions between an interruption
and the resumed run. At the end the shards are assembled into
derived/scores/gpt2/draws.tsv.gz and manifest.json; the manifest records the
same inputs, and the analysis refuses scores whose manifest does not match
the committed design and decisions. To score a model from scratch, delete its
work/ folder.

To add the optional secondary models, remove the leading `# ` from their
lines in configs/laptop.toml, or name them on the command line:

```
python -m n400parts.score --config configs/laptop.toml --models gpt2-medium,EleutherAI/pythia-160m
```

## 4. Check

```
python -m n400parts.score --config configs/laptop.toml --check devarda
```

compares the uncorrected full_nobos GPT-2 small surprisal with the released
values of de Varda et al. (2024) for the analysable, text-matched,
single-token words and writes results/checks/devarda_gpt2.tsv,
devarda_gpt2_multitoken.tsv (the six multi-token words, listed separately)
and devarda_gpt2_summary.json, which also counts and lists the analysable
targets without a text-matched released row. It needs no torch. The command
exits with status 1 when the largest difference exceeds the provisional
tolerance of 1e-3 nats; that is a finding to record, not something to tune
away. The check always writes to results/checks/ in the repository, also with
`--out`; naming another model with `--models` compares that model with
GPT-2 small's released values, which is only a smoke test and is flagged as
such.

Optionally, compare with the wordsprobability package (its compatibility
with transformers 5 has not been checked; if the import fails, say so in the
notes and skip this):

```
pip install -e '.[check]'
python scripts/check_wordsprobability.py
```

It writes only results/checks/wordsprobability_<model>.json.

## 5. Review the word-type lists

The committed lists in data/lists/ name word types by id only. To see the
words:

```
make review-lists
```

writes data/review/closed_class_review.tsv and
data/review/sentence_initial_case_review.tsv (ignored by git; they contain
words of the corpus). Edit the label or keep_case column, then write the
decisions back:

```
python scripts/make_review_lists.py --apply
```

`--apply` keeps the header comments of the committed files but replaces their
Status entry with the date of the review.

Scoring must be run after the sentence-initial case decisions are final,
because they change the normalised sequences (a resumed run with changed
decisions is refused, and the analysis refuses scores made with other
decisions than the committed ones); the closed-class labels do not affect
scoring.

## 6. What to commit

- derived/scores/<model>/draws.tsv.gz and manifest.json for every scored
  model;
- results/checks/devarda_gpt2*.tsv and *.json, and
  results/checks/wordsprobability_*.json if produced
  (results/checks/by_item_gpt2_slope.json needs no scores and is already
  committed);
- data/lists/*.tsv after the review.

Never commit data/raw/, data/review/ or derived/scores/*/work/ (all ignored
by git), and never regenerate derived/design/: the committed design files are
the ground truth and every score refers to their hashes.
