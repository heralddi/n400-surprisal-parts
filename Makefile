PYTHON ?= python

.PHONY: fetch test test-slow test-parse reproduce score review-lists annotate

# Download the pinned source files into data/raw/ and check their SHA-256.
fetch:
	$(PYTHON) scripts/fetch_data.py

# Fast tests. The data tests fail (rather than skip) without `make fetch`.
test:
	REQUIRE_DATA=1 $(PYTHON) -m pytest -m "not slow and not torch and not parse"

# Reference fits against the published results and the simulation checks.
test-slow:
	REQUIRE_DATA=1 $(PYTHON) -m pytest -m slow

# The real parsing pipeline on invented sentences (parse environment only,
# see docs/parsing.md).
test-parse:
	REQUIRE_PARSE=1 $(PYTHON) -m pytest -m parse

# Refit all 162 networks (resumable, see scripts/reproduce_af2019.py --help),
# then look closer at the networks that differ most from the published fits.
reproduce:
	$(PYTHON) scripts/reproduce_af2019.py
	$(PYTHON) scripts/check_af2019_mismatches.py

# Score the design sequences with the language models in configs/laptop.toml
# (laptop only: needs `pip install -e '.[laptop]'`; see docs/laptop.md).
score:
	$(PYTHON) -m n400parts.score --config configs/laptop.toml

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
