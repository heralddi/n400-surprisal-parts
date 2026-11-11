# n400-surprisal-parts

**Status: work in progress.** Nothing here is a finished result yet.

## Question

Frank et al. (2015) and Aurnhammer and Frank (2019) found that language-model
surprisal predicts the size of the N400. A single surprisal value, however,
hides where the predictive information comes from. This project splits each
word's surprisal into the part carried by which words came earlier in the
sentence (the bag of context words) and the part carried by their order, and
asks whether single-trial N400 amplitudes weight the two parts alike. The first
step is a reproduction of the RNN surprisal fits of Aurnhammer and Frank (2019)
on the same EEG data.

## Data

No data are re-hosted here. `make fetch` downloads the source files at pinned
commits into `data/raw/` (which git ignores) and checks each file's SHA-256
against [data/sources.toml](data/sources.toml).

- EEG data, RNN surprisal and the published model fits:
  [caurnhammer/AurnhammerFrank_CogSci2019](https://github.com/caurnhammer/AurnhammerFrank_CogSci2019)
  (Aurnhammer & Frank, 2019). The EEG recordings come from Frank et al. (2015)
  and the sentences from Frank et al. (2013).
- Predictability norms and language-model surprisal, used for validation only:
  [Andrea-de-Varda/prediction-resource](https://github.com/Andrea-de-Varda/prediction-resource)
  (de Varda et al., 2024).

Full references, licence terms and the rules for what may be committed are in
[data/README.md](data/README.md).

## Reproduction of Aurnhammer and Frank (2019)

`scripts/reproduce_af2019.py` refits all 162 published single-trial N400
models (three architectures, nine training stages, six repetitions) with the
maximum-likelihood fitter in `src/n400parts/lmm.py`. 160 of the 162 fits agree
with the published values within the tolerances the script checks
(|Δχ²| < 0.05, |Δb| < 0.001, |Δz| < 0.01).

The other two are SRN networks (epoch 1, repetition 3; epoch 9, repetition 5).
In both, the refit reaches a lower deviance than the published fit, and
refitting with the by-participant surprisal slope variance fixed at zero comes
close to the published values, so the original fits appear to have stopped at
or near that boundary. `scripts/check_af2019_mismatches.py` writes this
comparison to `results/af2019_mismatches.tsv`. Nothing was tuned to make the
numbers agree.

## Running it

```
pip install -e '.[dev]'
make fetch       # pinned source files into data/raw/
make test        # fast tests, including checks on the fetched data
make test-slow   # reference fits against published values, simulation checks
make reproduce   # refit every network, then look closer at the largest differences
make score       # laptop only: language-model scoring of the design sequences (see docs/laptop.md)
make annotate    # parse environment only: spaCy and Benepar features of the sentences (see docs/parsing.md)
make decomp-a    # surprisal regressed on surface, syntactic and semantic predictors (no EEG data)
make qc          # Monte Carlo noise and sanity checks of the context decomposition (no EEG data)
make bridge      # the syntactic predictors against the order and the bag part (no EEG data)
make design-analysis  # precision of the planned N400 models, from the design and simulated responses
make n400        # the planned N400 models (docs/analysis_plan.md); needs the scores of the extended design
make bayes       # stats environment only: Bayesian re-estimation of the model of decomposition B
```

`make reproduce` writes the comparison with the published fits to
`results/af2019_reproduction.tsv`, the details of every fit to
`results/af2019_fits.tsv`, and a closer look at the networks that differ most
from the published fits to `results/af2019_mismatches.tsv`. The scripts in
`scripts/` explain what each column means.

## Licence

Code: MIT, see [LICENSE](LICENSE). The data keep their original terms; see
[data/README.md](data/README.md).
