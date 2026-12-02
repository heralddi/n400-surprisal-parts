# Running it

The analysis was run with Python 3.12 on Linux; the fast tests also pass on
macOS. It needs no torch, spaCy or PyMC:

```
git clone https://github.com/heralddi/n400-surprisal-parts.git
cd n400-surprisal-parts
python3.12 -m venv .venv
. .venv/bin/activate
pip install -e '.[dev]'
make fetch            # about 10 MB of pinned source files into data/raw/
make test             # fast tests, including checks on the fetched data
make reproduce        # Aurnhammer & Frank (2019); networks already in results/ are skipped (see below)
make decomp-a         # surprisal regressed on surface, syntactic and semantic predictors (no EEG data)
make qc               # Monte Carlo noise and sanity checks of decomposition B (no EEG data)
make bridge           # the syntactic predictors against the order and the bag part (no EEG data)
make design-analysis  # what the planned N400 models can detect, from simulated responses
make n400             # the planned N400 models (docs/analysis_plan.md)
make figures          # the figures, from the reports of make n400 and make bayes
make test-slow        # reference fits against published values, simulation checks
```

Each step writes its files over the committed ones in results/ (and
`make figures` over those in figures/), so `git status` and `git diff` show
whether a rerun reproduced them; the last digits can differ between machines.
The PNG files can differ byte for byte even when the figures show the same
numbers, because their bytes depend on the version of matplotlib. On four
cores, `make test` takes about 3 minutes, `make design-analysis`
about 12, `make n400` about 5, `make bayes` about 10 and `make test-slow`
about 5.

Three steps need an environment of their own. Their outputs are committed,
so everything above runs without them:

```
make score     # scoring environment with torch (laptop.md): GPT-2 scores of the design sequences
make annotate  # parse environment (parsing.md): spaCy and Benepar features of the sentences
make bayes     # stats environment: Bayesian model of decomposition B
```

The stats environment is `pip install -e '.[dev,stats]'` with Python 3.13
and a C++ compiler. Each environment has its own tests: `pytest -m torch` in
the scoring environment, `make test-parse` in the parse environment and
`make test-stats` in the stats environment. `make score` writes over the
committed scores in derived/scores/gpt2/; to compare a new scoring run with
them instead, give it another output root:
`python -m n400parts.score --config configs/laptop.toml --out <folder>`.
After a new scoring run, `make after-scoring` rewrites the reports that are
computed from the scores without the N400 amplitudes (no torch), and
tests/test_results.py names every report that records which scores it was
computed from; docs/laptop.md gives the order of the rest.

`make reproduce` resumes an interrupted run, so in a fresh clone, where the
committed tables already hold all 162 networks, it only refits the baseline
model and repeats the closer look at the networks that differ most. To refit
every network from scratch (a minute or two with four workers), write to a new
folder outside the clone and point the closer look at it as well:

```
python scripts/reproduce_af2019.py --out ../af2019-refit/af2019_reproduction.tsv
python scripts/check_af2019_mismatches.py --table ../af2019-refit/af2019_reproduction.tsv --out ../af2019-refit/af2019_mismatches.tsv
```

The first writes the comparison with the published fits to
`af2019_reproduction.tsv`, the details of every fit to `af2019_fits.tsv` and
the baseline fit to `af2019_baseline.json`; the scripts in `scripts/` explain
what each column means.
