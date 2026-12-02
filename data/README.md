# Data provenance and terms

Nothing in this folder except this file, `sources.toml` and the word-type
decisions in `lists/` (type ids and labels, without the words) is part of the
repository. The source data are fetched at pinned commits into `data/raw/`,
which git ignores, and are never re-hosted.

## How the data are fetched

`make fetch` (or `python scripts/fetch_data.py`) does, for each source key:

1. `git clone --filter=blob:none --no-checkout <repo> data/raw/<key>`
2. `git -C data/raw/<key> checkout <commit> -- <paths>`
3. compares every file with its SHA-256 in `sources.toml` and stops with an
   error on any mismatch.

Running it again only re-checks the hashes. Delete `data/raw/<key>` to force a
fresh download.

## af2019 (primary source)

- Repository: <https://github.com/caurnhammer/AurnhammerFrank_CogSci2019>
- Commit: `9f407b41f98b787c3d96de71fecfcef670073c23` (2024-03-06)
- Files (SHA-256 in `sources.toml`):
  - `analysis/data_EEG.csv`: single-trial N400 and baseline amplitudes with word
    covariates and reject flags
  - `analysis/subjects.csv`: participant table with exclusion flags
  - `analysis/surprisal.csv`: surprisal (in nats) from every trained RNN for
    every word token
  - `analysis/lmm_EEG.csv`: the published model fits that
    `scripts/reproduce_af2019.py` reproduces
  - `analysis/do_lmm.jl`, `analysis/read_data.jl`: the original analysis code,
    fetched for reference only
- Terms: the repository is licensed Apache-2.0. Its README gives the citation
  of Aurnhammer & Frank (2019) and points to <https://osf.io/pnv4h/> for the
  data. The EEG data come from Frank et al. (2015) and the sentences from
  Frank et al. (2013). This project cites all three papers wherever it uses
  these data, and re-hosts neither the data nor the sentences.

## devarda (validation only)

- Repository: <https://github.com/Andrea-de-Varda/prediction-resource>
- Commit: `47b7f923a27111da428d3802d9ab52c6db835ba8`
- File: `all_measures.csv` (SHA-256 in `sources.toml`)
- Terms, as stated in that repository's README: the authors' own data (cloze
  responses, predictability ratings, cloze distributions and surprisal
  estimates) are under CC BY 4.0 and their code under MIT. The sentences and
  the reading-time and EEG measures of Frank et al. are not covered by that
  licence and remain under their original terms. Cite de Varda et al. (2024),
  and Frank et al. (2013, 2015) for their measures.
- Notes for joining: the file's `sent_id` does not always equal the corpus
  sentence number, so rows are matched on the rebuilt sentence text and the
  word position instead. Its `is_start_end` column is stale (the authors'
  `plot.py` recomputes it at run time), so it is never used.

## What may be committed

- numbers keyed by integer ids (`item = 100 * sent_nr + word_pos`);
- integer design files;
- fitted statistics;
- figures.

Raw EEG data, corpus sentences and words from the corpus are never committed,
and `data/raw/` is never uploaded as a CI artifact. Documentation and unit-test
fixtures use invented sentences only.

## References

- Aurnhammer, C., & Frank, S. L. (2019). Comparing gated and simple recurrent
  neural network architectures as models of human sentence processing. In
  *Proceedings of the 41st Annual Conference of the Cognitive Science Society*
  (pp. 112-118). Austin, TX: Cognitive Science Society.
- de Varda, A. G., Marelli, M., & Amenta, S. (2024). Cloze probability,
  predictability ratings, and computational estimates for 205 English
  sentences, aligned with existing EEG and reading time data. *Behavior
  Research Methods, 56*(5), 5190-5213.
  <https://doi.org/10.3758/s13428-023-02261-8>
- Frank, S. L., Fernandez Monsalve, I., Thompson, R. L., & Vigliocco, G.
  (2013). Reading time data for evaluating broad-coverage models of English
  sentence processing. *Behavior Research Methods, 45*(4), 1182-1190.
  <https://doi.org/10.3758/s13428-012-0313-y>
- Frank, S. L., Otten, L. J., Galli, G., & Vigliocco, G. (2015). The ERP
  response to the amount of information conveyed by words in sentences.
  *Brain and Language, 140*, 1-11.
  <https://doi.org/10.1016/j.bandl.2014.10.006>
