PYTHON ?= python

.PHONY: fetch test test-slow test-parse test-stats reproduce score after-scoring review-lists annotate decomp-a qc bridge design-analysis n400 bayes figures

# Download the pinned source files into data/raw/ and check their SHA-256.
fetch:
	$(PYTHON) scripts/fetch_data.py

# Fast tests. The data tests fail (rather than skip) without `make fetch`.
test:
	REQUIRE_DATA=1 $(PYTHON) -m pytest -m "not slow and not torch and not parse and not stats"

# Reference fits against the published results and the simulation checks.
test-slow:
	REQUIRE_DATA=1 $(PYTHON) -m pytest -m slow

# The real parsing pipeline on invented sentences (parse environment only,
# see docs/parsing.md).
test-parse:
	REQUIRE_PARSE=1 $(PYTHON) -m pytest -m parse

# The Bayesian model on an invented experiment (environment with the stats
# extra only: `pip install -e '.[dev,stats]'`).
test-stats:
	$(PYTHON) -m pytest -m stats

# Refit all 162 networks, then look closer at the networks that differ most
# from the published fits. Networks already in results/ are skipped, so that an
# interrupted run resumes; to refit from scratch, write elsewhere with --out
# (see scripts/reproduce_af2019.py --help and the README).
reproduce:
	$(PYTHON) scripts/reproduce_af2019.py
	$(PYTHON) scripts/check_af2019_mismatches.py

# Score the design sequences with the language models in configs/laptop.toml
# (laptop only: needs `pip install -e '.[laptop]'`; see docs/laptop.md).
score:
	$(PYTHON) -m n400parts.score --config configs/laptop.toml

# After a model was scored (again): the reports that are computed from the
# scores without the N400 amplitudes (no torch). Commit them with the scores.
# The design analysis, the N400 models, the Bayesian model and the figures
# start from the scores as well (docs/laptop.md gives the order);
# tests/test_results.py fails for any report left behind.
after-scoring:
	$(PYTHON) -m n400parts.score --config configs/laptop.toml --check devarda
	$(PYTHON) scripts/run_qc.py gpt2
	$(PYTHON) scripts/fit_surprisal_features.py gpt2
	$(PYTHON) scripts/fit_bridge.py gpt2

# Local review files (data/review/, not committed) showing the words behind
# the type ids of data/lists/*.tsv.
review-lists:
	$(PYTHON) scripts/make_review_lists.py

# Parse the displayed sentences with spaCy and Benepar and write the numeric
# features to derived/annotation/ (parse environment only: needs
# `pip install -e '.[parse]'` and the Benepar model; see docs/parsing.md).
# Existing features are compared, not overwritten; `--verify` runs anywhere.
annotate:
	@echo "annotate runs in the parse environment (docs/parsing.md), not in the analysis or scoring one"
	$(PYTHON) -m n400parts.annotate

# Regress surprisal on surface, syntactic and semantic predictors and split it
# into components, for the released GPT-2 values and for the project's own
# scores (no EEG data involved).
decomp-a:
	$(PYTHON) scripts/fit_surprisal_features.py devarda
	$(PYTHON) scripts/fit_surprisal_features.py gpt2

# Monte Carlo noise and sanity checks of the context decomposition
# (no EEG data involved).
qc:
	$(PYTHON) scripts/run_qc.py gpt2

# The syntactic predictors against the order part and the bag part of the
# context decomposition (question 4; no EEG data; needs the extended design).
bridge:
	$(PYTHON) scripts/fit_bridge.py gpt2

# How precisely the planned N400 models can estimate what they are meant to
# estimate, from the design and from simulated responses (the recorded N400
# is not used). One linear-algebra thread per process: the fits are small.
design-analysis:
	OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $(PYTHON) scripts/run_design_analysis.py --jobs 4

# The planned N400 models: decomposition A and B, the positive control, the
# robustness variants and the held-out comparison (docs/analysis_plan.md).
n400:
	OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $(PYTHON) scripts/fit_n400.py gpt2 --recorded --jobs 4

# The Bayesian re-estimation of the model of decomposition B (environment
# with the stats extra only), after `make n400`; the report of `make n400`
# is then rebuilt so that it states which category comes first.
bayes:
	$(PYTHON) scripts/fit_bayes.py gpt2 --recorded
	$(PYTHON) scripts/fit_n400.py gpt2 --report-only

# The figures of the main results, from results/n400_gpt2*.json (figures/);
# run again after `make n400` or `make bayes`.
figures:
	$(PYTHON) scripts/make_figures.py
