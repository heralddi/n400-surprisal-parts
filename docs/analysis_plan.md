# Analysis plan

Written on 2026-11-09, before any language-model score or linguistic
annotation existed for these data. This document fixes what will be computed
and how it will be read, so that the choices cannot drift once the results
are visible. Later changes are added as dated amendments at the end; the text
above the amendments is not edited.

## 1. Questions

Surprisal from a language model predicts the single-trial N400 on these
sentences (Frank et al., 2015; Aurnhammer & Frank, 2019). A surprisal value
mixes several kinds of information. This plan takes it apart in two
independent ways and asks, for each, which part the N400 follows.

**Decomposition A, by linguistic structure.** Regress each word's surprisal
on surface variables (frequency, length, position), on syntactic measures
read off dependency and constituency parses, and on a semantic-distance
measure from static word vectors. The fitted parts and the residual are
components of surprisal. Lopopolo et al. (2021) used the same syntactic
measures to separate dependency- and phrase-structure-based processing in
the brain.

1. How much of the surprisal of GPT-2 small on these sentences is accounted
   for by surface, syntactic and semantic variables?
2. Does surprisal lose predictive power for the N400 when its syntactic (or
   syntactic and semantic) part is removed, and which of the three components
   predicts the N400 on its own?

**Decomposition B, by ablation of the context.** Split surprisal into the
information carried by which words appeared earlier in the sentence (the bag)
and the information carried by their order, relative to a random-context
baseline, without any annotation.

3. Does the N400 weight the bag and the order part alike, or one of them
   more?

**Bridge.** 4. Do the syntactic measures of decomposition A account for the
order part of decomposition B more than for the bag part?

Secondary: does any component improve held-out prediction of the N400 beyond
a flexible function of the total surprisal?

Nothing here is about brain mechanisms, about the P600 or earlier components
(the data hold only the N400 window), or about sentences other than the 205
of this corpus.

## 2. Data and exclusions

- EEG and covariates: data_EEG.csv of Aurnhammer & Frank (2019), fetched at
  the pinned commit and verified by hash (data/sources.toml): 24 participants,
  1,931 word tokens in 205 sentences, 46,344 trials.
- Analysable trials: neither reject flag set and no excluded participant
  (none is flagged): 32,033 trials over 1,487 tokens and 525 word types.
  Sentence-initial and sentence-final words, words with attached punctuation
  and clitics are never targets; every target has at least one context word.
- Covariates are z-scored over all rows before exclusion, as in the original
  analysis. tests/test_data.py checks every number in this section.
- The released file of de Varda et al. (2024) is used to validate the scored
  probabilities (section 8) and, until this project's own GPT-2 scores exist,
  as a stand-in for them in the surprisal-on-features regression of
  decomposition A only (question 1, no N400 involved). Its sent_id column is
  never used for joining.

## 3. Definitions

Text. The displayed sentence is the words exactly as shown, punctuation
attached. The normalised word strips leading and trailing punctuation and
keeps word-internal apostrophes and hyphens. A sentence-initial word is
lowercased when it is normalised unless its type is marked keep_case in
data/lists/sentence_initial_case.tsv (names and I-forms). No analysable
target is changed by normalisation.

Word types and lists. A type is the casefolded normalised word; its integer
id is its rank among all 711 types of the corpus (n400parts.data.type_table).
data/lists/closed_class.tsv labels every analysable type closed or open:
closed covers determiners, pronouns (possessives included), prepositions and
particles, conjunctions and subordinators, auxiliaries and modals, negation
and infinitival to; a type with several uses takes its majority use in these
sentences. The labels were proposed by the engineer and are reviewed by the
author before the N400 is analysed; the review happens on a local copy of the
words (scripts/make_review_lists.py), and only ids and labels are committed.

Linguistic predictors (decomposition A), computed once per token from the
displayed sentences and committed by integer item id:

- surface: log frequency (the corpus's ENCOW column), word length in
  characters, word position in the sentence;
- dependency parse (spaCy, Honnibal et al., 2020): number of direct
  dependents of the word, and head distance, the absolute difference in word
  position between the word and its syntactic head (0 for the root);
- constituency parse (Benepar, Kitaev & Klein, 2018, on top of spaCy):
  syntactic depth, the number of phrasal nodes above the word in the tree,
  and closure count, the number of phrasal nodes whose last word this is;
- semantic distance: 1 minus the cosine similarity between the static vector
  of the word and the mean static vector of the preceding words of the
  sentence (300-dimensional vectors of the spaCy model; words without a
  vector are recorded as missing and excluded from the semantic term only).

The parser versions, model names and hashes go into the annotation manifest.
Parses are not corrected by hand.

Design (derived/design/, generated once, committed, verified by SHA-256 at
every use). For each target with k context words:

- bag draws: M_bag = 50 orders of the k context positions, drawn uniformly
  with replacement from all k! orders (the original order included), the same
  estimator for every k;
- control draws: M_ctrl = 20 contexts of k tokens sampled without replacement
  from the tokens of the other 204 sentences, in random order.

Every draw comes from numpy's PCG64 seeded with (20261105, item, condition).
The manifest records 74,350 bag rows (39,019 distinct sequences) and 29,740
control rows (29,717 distinct sequences) for the 1,487 targets; a model
processes 38,181 distinct bag orders other than the original one, 29,717
control contexts and 3 x 205 whole sentences (python -m n400parts.score
--dry-run).

Scored sequence. [BOS] + context tokens + target tokens, where the target
string is a space followed by the word. Three quantities are read, in nats:
lp_tok, the sum of the target subwords' log-probabilities; lp_bow_before, the
log-probability that a word begins at the first target position;
lp_bow_after, the same read from the logits at the last target token. The
beginning-of-word set is every vocabulary id whose token string starts with
the byte-level space marker plus the end-of-text id, exactly as in the
wordsprobability package of Pimentel & Meister (2024).

Word probability. The corrected log-probability is
log p(w|c) = lp_tok + lp_bow_after - lp_bow_before (Pimentel & Meister, 2024);
the uncorrected one is lp_tok. Surprisal is in bits: nats / ln 2. The
corrected version is primary.

Conditions and parts (decomposition B). For every target:

- S_full: after the displayed sentence prefix (full_nobos: the same without
  BOS, used only for the de Varda check);
- S_norm: after the normalised prefix in its original order;
- S_bag: -log2 of the mean probability over the 50 bag draws (draws that give
  the same sequence are scored once and weighted by their multiplicity; the
  original order is read from the norm pass);
- S_ctrl: -log2 of the mean probability over the 20 control draws.

I_bag = S_ctrl - S_bag, I_order = S_bag - S_norm, I_format = S_norm - S_full,
so that S_full = S_ctrl - I_bag - I_order - I_format exactly. With k = 1,
I_order = 0 by construction. Each mixture carries a Monte Carlo standard error
(delta method) and split-half values from the even- and odd-numbered draws.

## 4. Language models

GPT-2 small (Hub id gpt2) is the primary and only required model. gpt2-medium,
EleutherAI/pythia-160m and EleutherAI/pythia-410m are optional secondary
models with the same tokenisation convention; if they are scored, they are
analysed with the same code and reported alongside, with Holm correction over
the three (sections 6 and 7). Scoring runs on a laptop CPU in float32; the
model revision, tokenizer hash, library versions and output hashes go into
derived/scores/<model>/manifest.json, together with the hashes of the design
files and of the decision files and the keep_case type ids the sequences were
built with. Scores whose manifest does not match the committed design and the
current case decisions are refused by the loader (n400parts.score.read_scores)
and have to be produced again.

## 5. Before the N400 is looked at

Decomposition A, question 1 (no N400 involved). Per language model, an
ordinary least-squares regression of the corrected S_full (bits) of the
1,487 analysable targets on the three blocks of predictors, all
standardised. Reported: coefficients with 95% intervals; R-squared of the
full model; the R-squared increments of the syntactic and the semantic block
when added last (so the order of entry plays no role); and the components

- S_surface, S_syntax, S_semantic: the fitted contribution of each block,
  each centred;
- S_resid: the residual;
- S_full_minus_syntax = S_full - S_syntax, the syntax-residualized
  surprisal, and S_full_minus_struct = S_full - S_syntax - S_semantic.

Quality control of the predictors of decomposition B, per model, with no N400
involved:

- the identity above holds for every target;
- split-half reliability (Spearman-Brown) of I_bag and of I_order over the
  1,487 targets is at least 0.98; otherwise every target is rescored with
  doubled M and this is noted as an amendment;
- mean I_bag > 0 and mean I_order > 0, each with a sentence-bootstrap 95%
  interval excluding 0; mean I_order is larger for closed-class than for
  open-class targets (token permutation test);
- also reported: variance inflation factors, the correlation matrix of all
  components of both decompositions, the number of multi-token targets, and a
  summary of the Monte Carlo errors.

A model that fails either positivity check is excluded from the inference of
decomposition B and reported descriptively only.

A design analysis then computes, from the variance components of the
reproduced baseline model and the fully trained RNN slopes converted to
per-bit units, the expected standard errors of the estimands below and the
probability of each decision outcome under three scenarios per decomposition,
by normal approximation and by 20 simulate-and-refit replicates per scenario
for GPT-2 small. Its results are added as a dated amendment before the N400
is analysed.

## 6. Decomposition A and the N400 (primary)

All models are the Aurnhammer & Frank (2019) model, fitted by maximum
likelihood, with the surprisal term(s) replaced as stated; the controls
(baseline, log frequency, length, position and their interactions, the
participant and item random effects) stay as in the original.

- A1, full: S_full.
- A2, syntax removed: S_full_minus_syntax.
- A3, structure removed: S_full_minus_struct.
- A4, components: S_surface + S_syntax + S_semantic + S_resid as four
  predictors, each with a by-participant random slope, components in bits,
  centred, not scaled.

Estimands and inference:

- the change in the surprisal chi-squared (model against the baseline
  without surprisal) from A1 to A2 and from A1 to A3, with a parametric
  bootstrap 95% interval (200 replicates, trials resampled within
  participant);
- in A4, the coefficients beta_syntax, beta_semantic and beta_resid in
  microvolts per bit with Wald 95% intervals, and the contrasts
  beta_syntax - beta_resid and beta_semantic - beta_resid.

Decision table for question 2 (95% intervals; "> 0" and "< 0" mean that the
interval excludes 0 on that side; a negative coefficient means that more
surprisal gives a more negative N400):

| Category | Condition |
|---|---|
| A-i, surprisal as such | beta_resid < 0 and both contrasts contain 0 |
| A-ii, structure-weighted | beta_syntax < 0 or beta_semantic < 0, and the corresponding contrast excludes 0 |
| A-iii, structure-only | beta_resid interval contains 0 and at least one of beta_syntax, beta_semantic < 0 |
| A-iv, inconclusive | none of the above |

The chi-squared drops are reported alongside the category; a drop whose
interval excludes 0 is described as "removing the syntactic (or structural)
part weakens the surprisal effect", and nothing more.

## 7. Decomposition B and the N400, the bridge, robustness

Decomposition B, per language model (GPT-2 small primary):

```
N400 ~ S_ctrl + I_bag + I_order + I_format + closed + baseline
       + log_freq * nr_char * word_pos
       + (1 | subj) + (0 + S_ctrl | subj) + (0 + I_bag | subj) + (0 + I_order | subj)
       + (0 + baseline | subj) + (0 + log_freq | subj) + (0 + nr_char | subj)
       + (0 + word_pos | subj) + (1 | item)
```

Coding: the four surprisal terms are in bits, centred at the mean over
analysable trials and not scaled; the controls are z-scored as in Aurnhammer
& Frank (2019); closed is sum-coded (+0.5 closed, -0.5 open).

Estimand: Delta = beta_order - beta_bag, in microvolts per bit. Inference:
Wald 95% intervals; a 1-df likelihood-ratio test against the model in which
I_bag and I_order share one coefficient (random effects unchanged);
rho = beta_order / beta_bag with a delta-method interval, reported only when
the interval for beta_bag excludes 0; Holm correction across the secondary
models.

Decision table for question 3:

| Category | Condition |
|---|---|
| B-A, one number is enough | beta_order > 0 and the Delta interval contains 0 |
| B-B, bag-like | Delta < 0 and the beta_order interval contains 0 |
| B-C, partial | Delta < 0 and beta_order > 0 |
| B-D, order-weighted | Delta > 0 |
| B-E, inconclusive | both the beta_order and the Delta interval contain 0 |

A general claim needs the same category in every usable model. The same
structure is re-estimated in a Bayesian model (PyMC) with weakly informative
priors fixed in the repository's code; if the two categories differ, both are
reported and the more conservative one goes first.

Bridge (question 4, no N400 involved): ordinary least-squares regressions of
I_order and of I_bag on the same standardised predictors as decomposition A,
with the R-squared increment of the syntactic block when added last reported
for each; the expectation written down here is that the increment is larger
for I_order than for I_bag. The difference gets a sentence-bootstrap 95%
interval.

Positive control: the original model with the language model's S_full in
place of RNN surprisal, for corrected and uncorrected, BOS and no-BOS
variants, shown next to the 18 fully trained RNN fits.

Robustness, all reported and none selected after the fact:

| Variant | Change |
|---|---|
| R1 | uncorrected word probabilities (both decompositions) |
| R2 | open-class (content) targets only (both decompositions) |
| R3 | bag estimator without the original order (k = 1 dropped) |
| R4 | log-frequency terms dropped from the N400 model (both decompositions) |
| R5 | decomposition A with the dependency measures only, and with the constituency measures only |

Secondary: a held-out comparison over 10 folds of participant x sentence
blocks, scoring per-trial Gaussian log-likelihood, with a baseline of the
controls plus a 4-df natural cubic spline of S_full and the alternatives
adding I_order, I_bag, S_syntax or S_semantic; paired sign-flip tests with
Holm correction over the tests run.

Exploratory, labelled as such wherever it appears: correlated participant
slopes (24 participants only), the next-token KL update and embedding-cosine
columns if they are ever computed, the optional secondary models, and
anything not listed above.

## 8. Validation of the scored probabilities

- de Varda check: our full_nobos, uncorrected GPT-2 small surprisal against
  the released s_GPT2, restricted to analysable, text-matched, single-token
  words. The analysable words of the one sentence whose text differs in their
  file are counted and listed as unmatched in devarda_gpt2_summary.json, and
  the six words that GPT-2 splits into several tokens are listed in
  devarda_gpt2_multitoken.tsv; neither is treated as a reference.
  Provisional target: max |diff| < 1e-3 nats; the tolerance is revisited in
  an amendment if the comparison shows a systematic but explainable offset.
- wordsprobability check: the package's per-word surprisals for the 205
  displayed sentences against our full-pass values, corrected and
  uncorrected; target < 1e-3 nats. Only the summary is committed.
- Annotation check: parses of twenty randomly chosen sentences are inspected
  by eye and any disagreement with the parser is noted, not corrected.

## 9. Earlier looks at these data

Everything done with these data before this plan, in this project:

- the counts and invariants in section 2, and the reproduction of all 162
  published N400 fits of Aurnhammer & Frank (2019)
  (results/af2019_reproduction.tsv: 160 agree within tolerance; the two that
  do not were examined by refitting with one variance fixed at zero,
  results/af2019_mismatches.tsv);
- an ordinary-least-squares positive control of the N400 on RNN surprisal,
  in scratch work outside the repository;
- a by-item ordinary-least-squares regression of the mean analysable N400 on
  the released GPT-2 small surprisal, first done in scratch work and
  reproduced by scripts/by_item_gpt2_slope.py
  (results/checks/by_item_gpt2_slope.json): -0.055 microvolts per bit over
  the 1,482 text-matched targets and -0.061 over the 1,476 of them that GPT-2
  keeps as one token. An earlier look, not a result;
- a check of the leverage of the de Varda rows on that regression;
- P600 and N400-P600 correlation numbers computed on a stale subset of the
  trials; they are invalid and are not used for anything.

No one has seen I_bag, I_order, I_format or any linguistic predictor of these
sentences, because they do not exist yet. The surprisal-on-features
regression of question 1 is run before the N400 models, first with the
released GPT-2 surprisal and then with this project's own scores; its
coefficients do not change the N400 analyses specified above.

## References

Aurnhammer & Frank (2019); de Varda, Marelli & Amenta (2024); Frank, Otten,
Galli & Vigliocco (2015); Honnibal, Montani, Van Landeghem & Boyd (2020),
spaCy; Kitaev & Klein (2018), Benepar; Lopopolo, Van den Bosch, Petersson &
Willems (2021), Neurobiology of Language 2(1); Pimentel & Meister (2024). Full
references are in data/README.md and will be in the README.

## Amendments

Each amendment is dated and says what changed and why. All of the following
were written before any model of the N400 with the new predictors was fitted.

### 2026-11-10 (1): review of the word-type decisions

The proposed closed-class labels and sentence-initial case decisions were
reviewed against the sentences on 2026-11-09. Six labels changed from closed
to open: five numerals, which are now open as a rule, and one quantifier. No
case decision changed. The first GPT-2 scores were made after the review;
their manifest records the case decisions they used, and the labels do not
affect scoring. The notes of the five numerals in data/lists/closed_class.tsv
were reworded afterwards to state the rule.

### 2026-11-10 (2): more draws per target

Quality control of the first GPT-2 scores (results/qc/gpt2_m50_20.md; no EEG
data involved) gave split-half reliabilities of 0.853 for I_bag and 0.944 for
I_order, below the 0.98 that section 5 requires. Section 5 says to rescore
with doubled M. The error variances estimated from the split halves predict
that doubling would reach only about 0.92 and 0.97, so the rule as written
cannot meet its own criterion. Most of the noise comes from the control
condition: 20 random contexts estimate S_ctrl poorly, and the log of so noisy
a mean is also biased upward, by about 0.11 bits at the median target.

The design is therefore extended to M_bag = 300 and M_ctrl = 500, for which
the same calculation predicts 0.988 and 0.990. The extended tables begin with
the first design (cut to 50 and 20 draws they have its SHA-256 values), so
the first scores remain valid for those draws. With the extension a model
processes 907,177 sequences (python -m n400parts.score --dry-run). The values
M_bag = 50 and M_ctrl = 20 of section 3 and the counts that follow from them
are replaced accordingly; every other definition stands.

After the extended design is scored, the quality control is run again and
reported whatever it shows. There is no further round: if a reliability is
still below 0.98, the analyses go ahead as planned, the shortfall is stated
next to the results, and the coefficients of decomposition B are additionally
reported corrected for attenuation (each divided by the reliability of its
predictor) as a sensitivity analysis.

### 2026-11-10 (3): the component model of decomposition A

Section 6 lists S_surface among the predictors of model A4. S_surface is an
exact linear combination of log frequency, length and position, which are
already controls of the N400 model, so its coefficient is not identified. A4
is fitted with S_syntax, S_semantic and S_resid, each with a by-participant
slope; the surface part of surprisal is carried by the controls. The
estimands and the decision table of section 6 do not involve S_surface and
are unchanged. In the surprisal regression the surface block is exactly the
three corpus columns that serve as controls (log_freq, nr_char, word_pos).

### 2026-11-10 (4): the interval for the change in chi-squared

Section 6 describes the interval for the change in chi-squared from A1 to A2
and A3 as a parametric bootstrap with trials resampled within participant,
which is not a coherent procedure. It is a nonparametric bootstrap over
sentences: the 205 sentences are resampled with replacement, all trials of a
resampled sentence are kept together, the models are refitted, with 200
replicates and a percentile interval.

### 2026-11-10 (5): first results that involve no EEG data

For the record: these were computed before the N400 analyses and do not
change them. The regression of GPT-2 small surprisal on the predictors of
decomposition A explains 55.7% of its variance over the 1,487 targets (56.9%
for the released GPT-2 values over 1,476 targets); entered last, the
syntactic block adds 0.7 (1.3) and the semantic block 1.2 (0.8) percentage
points (results/decompA_gpt2_summary.json,
results/decompA_devarda_summary.json). S_syntax and S_semantic therefore vary
little, with standard deviations of 0.43 and 0.53 bits against 3.05 for
S_resid, which limits how precisely their coefficients can be estimated; the
design analysis quantifies this. In the first-round scores mean I_bag is 2.13
bits and mean I_order 1.71 bits, both intervals exclude zero, I_order is
larger for closed-class than for open-class targets (1.85 against 1.53 bits,
permutation p < 0.001), and the two parts are nearly uncorrelated
(results/qc/gpt2_m50_20.json).
