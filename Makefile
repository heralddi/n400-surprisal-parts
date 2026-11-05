PYTHON ?= python

.PHONY: fetch test test-slow reproduce

# Download the pinned source files into data/raw/ and check their SHA-256.
fetch:
	$(PYTHON) scripts/fetch_data.py

# Fast tests. The data tests fail (rather than skip) without `make fetch`.
test:
	REQUIRE_DATA=1 $(PYTHON) -m pytest -m "not slow and not torch"

# Reference fits against the published results and the simulation checks.
test-slow:
	REQUIRE_DATA=1 $(PYTHON) -m pytest -m slow

# Refit all 162 networks (resumable, see scripts/reproduce_af2019.py --help),
# then look closer at the networks that differ most from the published fits.
reproduce:
	$(PYTHON) scripts/reproduce_af2019.py
	$(PYTHON) scripts/check_af2019_mismatches.py
