# n400-surprisal-parts

Single-trial N400 amplitudes and the surprisal of GPT-2 small, with surprisal
taken apart in two ways: by linguistic structure, and by what the preceding
words contribute (which words they are, and their order). The EEG data are
those of Frank et al. (2015), as released with Aurnhammer and Frank (2019).

**Status: version 1.0.** All analyses of the
[analysis plan](docs/analysis_plan.md) except the optional and exploratory
ones have been run for GPT-2 small. The plan was written before this project
scored or annotated the sentences, and it was committed with all its
amendments before the planned N400 models were fitted to the recorded data;
until then, the N400 code had been run on simulated responses only. Section 9
of the plan lists what had been done with these data before it was written,
including a by-item regression of the mean N400 on the GPT-2 surprisal
released by de Varda et al. (2024).

In brief, for GPT-2 small (one language model; the plan asks for the same
outcome in every usable model before a general claim):

- GPT-2 surprisal predicts the single-trial N400. Its chi-squared lies within
  the range of the 18 fully trained recurrent networks of Aurnhammer and Frank
  (2019), above the simple recurrent networks and below the gated ones; its
  slope per SD of surprisal and its z are smaller in size than those of every
  network, with overlapping intervals.
- Decomposition A: per bit, the syntactic and the semantic part of surprisal
  do not differ detectably from the residual, but the design could detect only
  large differences. The syntactic measures themselves improve the N400 model
  beyond surprisal.
- Decomposition B: the order part of surprisal has a reliable slope, in the
  direction of a surprisal effect. Whether a bit of order information counts
  more than a bit of information about which words came before stays open:
  the Bayesian model, whose more conservative reading the plan puts first,
  does not detect a difference; maximum likelihood, with the same estimate,
  just does.
- The plan's expectation that the syntactic measures account for the order
  part more than for the bag part is not supported, and none of the four
  parts tested detectably improves held-out prediction beyond a flexible
  function of surprisal.

## Question

Surprisal is the negative logarithm of a word's probability given the words
before it. Here it is in bits (base 2), so one bit more means half the
probability. Language-model surprisal predicts the size of the N400 (Frank et
al., 2015; Aurnhammer & Frank, 2019), but a surprisal value mixes several
kinds of information. This project splits the surprisal of GPT-2 small
(S_full) in two independent ways and asks, for each, which part the N400
follows.

- **Decomposition A, by linguistic structure.** Over the target words, S_full
  is regressed by ordinary least squares on surface variables (log frequency,
  length, position), on four syntactic measures (number of dependents and
  distance to the head, from a dependency parse by spaCy, Honnibal et al.,
  2020; syntactic depth and number of constituents closed, from a constituency
  parse by Benepar, Kitaev & Klein, 2018; the measures of Lopopolo et al.,
  2021), and on semantic distance (one minus the cosine similarity between
  the word's static vector and the mean vector of the words before it). The
  fitted syntactic part (S_syntax), the fitted semantic part (S_semantic) and
  the residual (S_resid) are components of surprisal; the surface part is
  carried by the control variables of the N400 model. Is one bit of each
  component associated with the same change in the N400?
- **Decomposition B, by ablation of the context.** Each target word is scored
  in four conditions: after its sentence as displayed (S_full); after the same
  words with punctuation removed and the first word in lower case unless it is
  a name or a form of I (S_norm); after those words in random orders (S_bag);
  and after as many random words from other sentences (S_ctrl). S_bag and
  S_ctrl come from the word's probability averaged over the random orders and
  over the random contexts. The differences split surprisal into the
  information carried by which words came before, regardless of order (the bag
  of words: I_bag = S_ctrl - S_bag), by their order (I_order = S_bag - S_norm)
  and by punctuation and capitals (I_format = S_norm - S_full), so that
  S_full = S_ctrl - I_bag - I_order - I_format for every word. Does one bit of
  order information go with the same change in the N400 as one bit of bag
  information?

A bridge question links the two (do the syntactic measures account for the
order part more than for the bag part?), and a secondary one asks whether any
part improves the prediction of held-out trials beyond a flexible function of
surprisal.

## Method in brief

- Word probabilities come from GPT-2 small (Radford et al., 2019), scored on
  a laptop CPU and corrected for the way the model splits words into tokens
  (Pimentel & Meister, 2024). Uncorrected and without a beginning-of-sequence
  token (BOS), they agree with the GPT-2 surprisal released by de Varda et al.
  (2024) to within 0.0003 nats over 1,476 target words (the 1,481 that GPT-2
  keeps whole, less the five of the one sentence whose text differs in the
  released file); corrected and uncorrected, they agree with the
  wordsprobability package to within 0.00003 nats (results/checks/).
- Decomposition B averages over 300 draws of the order of the context words
  (with replacement, so short contexts repeat orders) and 500 random contexts
  per word, drawn once with fixed seeds (derived/design/). The Monte Carlo
  noise of every term was checked before any N400 model was fitted
  (results/qc/).
- The N400 models are linear mixed models of the single-trial N400 amplitude,
  built on the model of Aurnhammer and Frank (2019): the baseline amplitude,
  log frequency, word length and word position (with their interactions) as
  controls, random intercepts for participants and items, and by-participant
  slopes. Each analysis puts the parts in question in place of the surprisal
  term or, in model A5, next to it; decomposition B also has a closed- against
  open-class term. The models
  are fitted by maximum likelihood with the mixed-model code of this
  repository (src/n400parts/lmm.py), which reproduces 160 of the 162 published
  fits of Aurnhammer and Frank (2019) (see below). The model of
  decomposition B is also estimated in a Bayesian model (PyMC; Abril-Pla et
  al., 2023).
- Before the N400 was analysed, a design analysis worked out from simulated
  responses which effects these models can detect
  (results/design_analysis.md).

## Results

GPT-2 small; 32,033 trials of 24 participants on 1,487 target words in 205
sentences (the first and last word of a sentence, words with attached
punctuation and clitics are never targets). Slopes are in microvolts per bit
unless stated otherwise; a negative slope means that more surprisal goes with
a more negative N400. Intervals are 95% intervals: Wald intervals for
maximum-likelihood estimates, sentence-bootstrap intervals for changes in
chi-squared and for the bridge, and posterior intervals for the Bayesian
model; "reliably" means that the interval excludes zero. The categories are
those of the decision tables in sections 6 and 7 of the plan. Every
maximum-likelihood fit converged; the Bayesian model met the convergence
criteria on its second, longer run (amendment 10). The full reports are
[results/n400_gpt2.md](results/n400_gpt2.md) and
[results/n400_gpt2_bayes.md](results/n400_gpt2_bayes.md), with every number
in the .json file of the same name.

**Positive control.** GPT-2 surprisal predicts the N400 in the model of
Aurnhammer and Frank (2019): -0.041 per bit (z = -4.36; chi-squared 35.4
against the model without surprisal), from corrected word probabilities with
BOS, the primary variant. The chi-squared lies within the range of the 18
fully trained recurrent networks of the reproduction (24.9 to 51.0), above the
simple recurrent networks and below the gated ones, but the slope per SD of
surprisal (-0.19 microvolts) and z are smaller in size than those of every
network (-0.20 to -0.28 microvolts; z -5.0 to -7.2), with overlapping
intervals. As in the original analysis, the chi-squared tests the slope
together with its by-participant variance, and the slope varies more between
participants for GPT-2 than for any network (by-participant SD 0.12 microvolts
per SD of surprisal, at most 0.09 for the networks). Without BOS, GPT-2
surprisal fits better (chi-squared 45.8). The figure shows all four variants
of the plan: corrected or uncorrected word probabilities, with or without BOS.

![The surprisal effect of GPT-2 small in four variants, per SD of surprisal, next to the 18 fully trained networks of Aurnhammer and Frank (2019), with Wald 95% intervals](figures/positive_control.png)

**Decomposition A.** In the surprisal regression (no EEG data), surface,
syntactic and semantic variables account for 56% of the variance of GPT-2
surprisal over the target words; entered last, the syntactic block adds 0.7
and the semantic block 1.2 percentage points
(results/decompA_gpt2_summary.json).

- Model A4 puts S_syntax, S_semantic and S_resid in place of surprisal.
  Category **A-i**, no detectable difference between the parts. All three
  components have reliably negative slopes: S_resid -0.037 [-0.056, -0.019],
  S_syntax -0.147 [-0.269, -0.025] and S_semantic -0.124 [-0.221, -0.028].
  The structural slopes are steeper, but neither differs reliably from that of
  the residual (contrasts -0.110 [-0.232, +0.013] and -0.087 [-0.185,
  +0.011]). This is not evidence that the parts count alike: the design
  analysis had shown that these contrasts detect, with 80% power, only
  differences of 2.3 to 2.9 times the mean surprisal effect of the 18
  networks (0.059 per bit).
- Removing the syntactic and the semantic part from surprisal together
  weakens the surprisal effect: its chi-squared falls by 8.5 [1.1, 17.9].
  Removing the syntactic part alone gives no detectable change (3.7 [-1.5,
  9.8]), which is not evidence that the syntactic part plays no role. Drops
  are expected to be positive even when every part counts like the rest
  (design analysis, scenario A-1), so a drop alone does not show that the
  structural parts count more.
- The secondary model A5 adds the four syntactic measures and semantic
  distance, standardised, to S_full. Together the syntactic measures improve
  the fit beyond surprisal (likelihood-ratio chi-squared 25.0, 4 df, p < 0.001
  after Holm correction over the two tests), with slopes of both signs;
  semantic distance does not reach the 0.05 level (chi-squared 3.8, 1 df,
  p = 0.053). The likelihood-ratio tests are the planned tests; the Wald
  intervals of single predictors in the figure are descriptive.
- In the robustness variants (R1 uncorrected word probabilities, R2 content
  words only, R5 the dependency or the constituency measures only), A4 gives
  A-i as well. R4, without the log-frequency terms, gives A-ii; the plan reads
  R4 as showing how much a conclusion leans on the frequency control, not as
  a second answer (amendment 7).

![Model A4: slopes per bit of the three components of surprisal and their two contrasts with the residual; model A5: slopes per SD of the structural predictors, in a model that also contains surprisal (not drawn); with Wald 95% intervals](figures/decomposition_a.png)

**Decomposition B.** Category **B-A**, one number is enough, from the
Bayesian model: the order part has a reliably positive slope (+0.074
[+0.036, +0.112]; the information terms reduce surprisal, so this is the
direction of a surprisal effect), and the interval of Delta, the slope of the
order part minus that of the bag part, contains zero (+0.049 [-0.002,
+0.098]). The slope of the bag part, +0.025 [-0.001, +0.053], is not reliably
different from zero. By maximum likelihood, the interval of Delta just
excludes zero (+0.049 [+0.001, +0.097]), which is category B-D,
order-weighted, and the planned test against one shared coefficient for the
two parts gives p = 0.048. Where the two analyses differ, the plan puts the
more conservative category first. As with A-i, B-A is not evidence that a bit
of order information and a bit of bag information count alike: the design
analysis had shown that Delta detects, with 80% power, only differences of
about 0.061 per bit, and the estimate is a little below that.

Of the robustness variants of decomposition B (maximum likelihood), two give
B-A (R1, uncorrected word probabilities; R3, the bag estimate without the
original order) and two B-D (R2, content words only; R4, no log-frequency
terms). The split-half reliability of I_bag, 0.9795, is just below the 0.98
the plan asks for (amendment 8); with both slopes divided by the reliability
of their predictor, Delta stays at +0.049.

![The four terms of decomposition B and Delta, by maximum likelihood and in the Bayesian model, with 95% intervals](figures/decomposition_b.png)

**Bridge** (no EEG data). Entered last, the syntactic measures add 1.38
percentage points to the R-squared of the order part and 1.64 to that of the
bag part, a difference of -0.26 [-2.10, +1.36]. The expectation written down
in the plan, a larger increment for the order part, is not supported.

**Held-out prediction.** Adding I_order, I_bag, S_syntax or S_semantic to the
controls and a spline of surprisal does not detectably improve the prediction
of held-out trials (gains of at most 0.0001 nats per trial), whether blocks of
one participant and one sentence or whole sentences are held out (sign-flip
tests, all p > 0.1 before Holm correction).

`make figures` draws the three figures from the .json reports.

## Data

No data are re-hosted here. `make fetch` downloads the source files at pinned
commits into `data/raw/` (which git ignores) and checks each file's SHA-256
against [data/sources.toml](data/sources.toml).

- EEG data, RNN surprisal and the published model fits:
  [caurnhammer/AurnhammerFrank_CogSci2019](https://github.com/caurnhammer/AurnhammerFrank_CogSci2019)
  (Aurnhammer & Frank, 2019). The EEG recordings come from Frank et al. (2015)
  and the sentences from Frank et al. (2013).
- Predictability norms and language-model surprisal:
  [Andrea-de-Varda/prediction-resource](https://github.com/Andrea-de-Varda/prediction-resource)
  (de Varda et al., 2024). Used to check this project's scores, as a stand-in
  in the surprisal regression of decomposition A before those scores existed
  (no EEG data), and in the by-item N400 regression listed in section 9 of
  the plan.

What this project computes from them is committed as numbers keyed by
integer ids: the random orders and contexts of decomposition B
(derived/design/), the GPT-2 scores (derived/scores/gpt2/), the linguistic
annotation (derived/annotation/) and every result. No sentence or word of the
corpus is committed. Anyone using these data should cite Frank et al. (2013,
2015) and Aurnhammer and Frank (2019), and de Varda et al. (2024) for their
measures; licence terms and the rules for what may be committed are in
[data/README.md](data/README.md).

## Reproduction of Aurnhammer and Frank (2019)

`scripts/reproduce_af2019.py` refits all 162 published single-trial N400
models (three architectures, nine training stages, six repetitions) with the
maximum-likelihood fitter in `src/n400parts/lmm.py`. 160 of the 162 fits agree
with the published values within the tolerances the script checks:
differences below 0.05 in chi-squared, 0.001 in the surprisal slope and 0.01
in its z.

The other two are SRN networks: repetition 3 after the first training stage
and repetition 5 after the last (epochs 1 and 9 in the published table). In
both, the refit reaches a lower deviance than the published fit, and
refitting with the by-participant surprisal slope variance fixed at zero comes
close to the published values, so the original fits appear to have stopped at
or near that boundary. `scripts/check_af2019_mismatches.py` writes this
comparison to `results/af2019_mismatches.tsv`. Nothing was tuned to make the
numbers agree.

## Running it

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
make score     # scoring environment with torch (docs/laptop.md): GPT-2 scores of the design sequences
make annotate  # parse environment (docs/parsing.md): spaCy and Benepar features of the sentences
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

## Layout

```
docs/           the analysis plan with its dated amendments; how to score (laptop.md) and parse (parsing.md)
data/           the pinned sources (sources.toml) and the word-type decisions by type id (lists/)
src/n400parts/  the package: data, mixed models, scoring, the decompositions, the N400 models
scripts/        the steps the Makefile runs, and two checks run by hand
configs/        the scoring configuration
derived/        design, scores and annotation, as numbers keyed by integer ids
results/        every reported number (.json, .tsv) and the reports (.md)
figures/        the figures of the main results
notes/          the eye check of twenty parses (section 8 of the plan)
tests/          fast, slow, torch, parse and stats tests
```

## References

- Abril-Pla, O., Andreani, V., Carroll, C., Dong, L., Fonnesbeck, C. J.,
  Kochurov, M., Kumar, R., Lao, J., Luhmann, C. C., Martin, O. A., Osthege,
  M., Vieira, R., Wiecki, T., & Zinkov, R. (2023). PyMC: A modern, and
  comprehensive probabilistic programming framework in Python. *PeerJ
  Computer Science, 9*, e1516. <https://doi.org/10.7717/peerj-cs.1516>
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
- Honnibal, M., Montani, I., Van Landeghem, S., & Boyd, A. (2020). spaCy:
  Industrial-strength natural language processing in Python. Zenodo.
  <https://doi.org/10.5281/zenodo.1212303>
- Kitaev, N., & Klein, D. (2018). Constituency parsing with a self-attentive
  encoder. In *Proceedings of the 56th Annual Meeting of the Association for
  Computational Linguistics* (pp. 2676-2686).
  <https://doi.org/10.18653/v1/P18-1249>
- Lopopolo, A., van den Bosch, A., Petersson, K. M., & Willems, R. M. (2021).
  Distinguishing syntactic operations in the brain: Dependency and
  phrase-structure parsing. *Neurobiology of Language, 2*(1), 152-175.
  <https://doi.org/10.1162/nol_a_00029>
- Pimentel, T., & Meister, C. (2024). How to compute the probability of a
  word. In *Proceedings of the 2024 Conference on Empirical Methods in
  Natural Language Processing* (pp. 18358-18375).
  <https://doi.org/10.18653/v1/2024.emnlp-main.1020>
- Radford, A., Wu, J., Child, R., Luan, D., Amodei, D., & Sutskever, I.
  (2019). Language models are unsupervised multitask learners. Technical
  report.

## Licence

Code: MIT, see [LICENSE](LICENSE). The data keep their original terms; see
[data/README.md](data/README.md).
