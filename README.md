# n400-surprisal-parts

Language-model surprisal predicts the size of the N400, but a surprisal value
lumps several kinds of information together. I wanted to know which of them
the N400 follows. So I took the surprisal of GPT-2 small apart in two ways and
refitted the single-trial N400 models of Aurnhammer and Frank (2019) with the
parts in place of surprisal. The EEG data are theirs: 24 participants reading
205 English sentences, recorded by Frank et al. (2015).

- **A, by linguistic structure.** Surprisal is regressed on surface variables
  (frequency, length, position), four syntactic measures from a dependency
  and a constituency parse, and a semantic distance. The fitted syntactic
  part, the fitted semantic part and the residual are the components.
- **B, by ablation of the context.** Each word is scored after its real
  context, after the same words in random orders, and after random words from
  other sentences. The differences give the information carried by which
  words came before (the bag) and by their order.

I wrote the [analysis plan](docs/analysis_plan.md) before scoring or parsing
anything, and committed it with its amendments before fitting the planned
models to the recorded N400. Until then the N400 code had only run on
simulated responses. Section 9 of the plan lists the looks at these data that
came before it, among them a quick by-item regression of the N400 on
published GPT-2 surprisal.

## Results

One language model and one data set, so none of this is a general claim.

- First a check: GPT-2 surprisal predicts the N400 in the original model
  (-0.041 microvolts per bit, chi-squared 35.4). The chi-squared is within the
  range of the 18 fully trained networks of the original paper; the slope per
  SD and z are smaller in size than those of every one of them.
- **A.** Per bit, the syntactic and the semantic part of surprisal do not
  differ detectably from the residual. The design analysis I ran beforehand
  says these contrasts could only have detected differences two to three
  times the size of the networks' average surprisal effect, so this means
  "can't tell", not "the same". The four syntactic measures themselves do
  improve the N400 model beyond surprisal (likelihood-ratio chi-squared 25.0
  on 4 df, p < 0.001).
- **B.** The order part has a reliable slope, in the direction of a surprisal
  effect. Whether a bit of order information counts for more than a bit of
  bag information sits right on the edge: by maximum likelihood the interval
  of the difference just excludes zero (+0.049 [+0.001, +0.097] microvolts
  per bit), in the Bayesian model it just includes it ([-0.002, +0.098]). The
  plan says to report the more conservative reading first, and that is its
  category B-A: no detectable difference between the two.
- The plan expected the syntactic measures to account for the order part
  better than for the bag part. That is not what I found: the difference is
  about zero, with a wide interval. And none of the four parts I tested
  detectably improves the prediction of held-out trials beyond a flexible
  function of surprisal.

![The four terms of decomposition B and the difference between the order and the bag slope, by maximum likelihood and in the Bayesian model, with 95% intervals](figures/decomposition_b.png)

The long version, with definitions, every number and the caveats, is in
[docs/results.md](docs/results.md). The tables are in
[results/n400_gpt2.md](results/n400_gpt2.md) and
[results/n400_gpt2_bayes.md](results/n400_gpt2_bayes.md), and the other two
figures are in [figures/](figures/).

## Running it

Python 3.12. The analysis itself needs no torch, spaCy or PyMC:

```
git clone https://github.com/heralddi/n400-surprisal-parts.git
cd n400-surprisal-parts
python3.12 -m venv .venv
. .venv/bin/activate
pip install -e '.[dev]'
make fetch            # about 10 MB of source files into data/raw/
make test             # fast tests, about 3 minutes
make reproduce        # the fits of Aurnhammer & Frank (2019)
make decomp-a qc bridge
make design-analysis  # about 12 minutes on four cores
make n400             # the planned N400 models, about 5 minutes
make figures
```

GPT-2 scoring, parsing and the Bayesian model each need an environment of
their own; their outputs are committed, so the steps above run without them.
[docs/running.md](docs/running.md) has the details, including how to refit
all the published models from scratch.

## Data

No data are re-hosted here. `make fetch` downloads the source files at pinned
commits and checks their SHA-256 ([data/sources.toml](data/sources.toml)):

- EEG data, RNN surprisal and published fits from
  [caurnhammer/AurnhammerFrank_CogSci2019](https://github.com/caurnhammer/AurnhammerFrank_CogSci2019).
  The recordings are those of Frank et al. (2015), the sentences those of
  Frank et al. (2013).
- GPT-2 surprisal and norms from
  [Andrea-de-Varda/prediction-resource](https://github.com/Andrea-de-Varda/prediction-resource)
  (de Varda et al., 2024), which I used to check my own scores and, before
  those existed, as a stand-in for them (the plan says where).

What I compute from them is committed as numbers keyed by integer ids; no
sentence or word of the corpus is in the repository. If you use these data,
cite the papers above. The terms are in [data/README.md](data/README.md).

## Reproduction of Aurnhammer and Frank (2019)

Before any of the above I checked that my mixed-model code
(`src/n400parts/lmm.py`) gives the published numbers. It refits all 162
published models, and 160 agree within the tolerances the script checks
(0.05 in chi-squared, 0.001 in the slope, 0.01 in z). The other two are SRN
networks where my fit reaches a lower deviance than the published one;
refitting with the by-participant slope variance fixed at zero comes close to
the published values, so the original fits seem to have stopped at that
boundary (`results/af2019_mismatches.tsv`).

## References

- Aurnhammer, C., & Frank, S. L. (2019). Comparing gated and simple recurrent
  neural network architectures as models of human sentence processing.
  *Proceedings of CogSci 2019*, 112-118.
- de Varda, A. G., Marelli, M., & Amenta, S. (2024). Cloze probability,
  predictability ratings, and computational estimates for 205 English
  sentences, aligned with existing EEG and reading time data. *Behavior
  Research Methods, 56*(5), 5190-5213.
- Frank, S. L., Fernandez Monsalve, I., Thompson, R. L., & Vigliocco, G.
  (2013). Reading time data for evaluating broad-coverage models of English
  sentence processing. *Behavior Research Methods, 45*(4), 1182-1190.
- Frank, S. L., Otten, L. J., Galli, G., & Vigliocco, G. (2015). The ERP
  response to the amount of information conveyed by words in sentences.
  *Brain and Language, 140*, 1-11.

The full list is at the end of [docs/results.md](docs/results.md).

MIT licence for the code ([LICENSE](LICENSE)); the data keep their own terms.
