# Parsing the sentences

The linguistic predictors of decomposition A (docs/analysis_plan.md, section
3) come from a dependency parse, a constituency parse and static word vectors
of the 205 displayed sentences. `src/n400parts/annotate.py` computes them once
and writes them, as numbers keyed by the integer item id, to
`derived/annotation/`. Those files are committed, and every analysis reads
them from there. The parses themselves contain the sentences of the corpus;
they are written to `data/review/`, which git ignores.

The surface variables of the analysis (log frequency, word length, word
position) are not part of the annotation. They are taken from `data_EEG.csv`
when the features are used.

## 1. Why a separate environment

The constituency parser, Benepar, needs transformers below version 5. The
scoring environment (docs/laptop.md) pins transformers 5, so the two cannot
share one virtual environment. Parsing therefore has its own, described by
the `parse` extra in `pyproject.toml`. Nothing else in the repository imports
spaCy or Benepar: the analysis, `--verify` and the tests on the committed
files run without them.

## 2. Setting it up

From the root of a clone:

```
python3.12 -m venv parse-venv
source parse-venv/bin/activate
pip install -e '.[dev,parse]'
python -c "import benepar; benepar.download('benepar_en3')"
make fetch
```

`parse` installs spaCy 3.8, Benepar 0.2.0, torch 2.12.1, transformers below
version 5, and the spaCy model `en_core_web_md` 3.8.0. The model is not on
PyPI: `pyproject.toml` names its wheel in the spaCy model releases on GitHub
as a direct reference, so pip downloads it from there. Should pip refuse the
direct reference, install the wheel by hand and repeat the install:

```
pip install https://github.com/explosion/spacy-models/releases/download/en_core_web_md-3.8.0/en_core_web_md-3.8.0-py3-none-any.whl
```

As on the laptop, a CPU-only torch wheel is enough and much smaller; install
it first with
`pip install torch==2.12.1 --index-url https://download.pytorch.org/whl/cpu`.

`benepar.download('benepar_en3')` puts the Benepar model where NLTK keeps its
data: by default the `nltk_data` folder of the home directory, or an existing
folder named by the environment variable `NLTK_DATA`. If you use `NLTK_DATA`,
set it when the annotation runs as well.

## 3. Running it

```
python -m n400parts.annotate
```

(`make annotate` is the same command.) It parses the 205 sentences and
writes:

| File | Content | Committed |
|---|---|---|
| `derived/annotation/features.tsv` | one row per word token: `sent_nr`, `word_pos`, `item`, `n_tokens`, `n_dependents`, `head_distance`, `depth`, `closure`, `semantic_distance`, `has_vector`, `upos_code`; numbers only, an empty field for a missing semantic distance | yes |
| `derived/annotation/upos_codes.tsv` | the part-of-speech tag name behind every `upos_code` | yes |
| `derived/annotation/manifest.json` | library and model names, versions and hashes; SHA-256 and row count of both files; counts; seed and sentence numbers of the eye-check sample | yes |
| `data/review/parses.txt` | every sentence with its dependency arcs, its bracketed constituency parse and the features of its words | never |
| `data/review/parse_check_sample.txt` | the same for the twenty sentences of the eye check | never |

The committed files are never regenerated implicitly. When they already
exist, the command parses the corpus again and compares the new features with
the committed ones. If they are identical it writes the two review files and
leaves the committed files untouched, which is also how a fresh clone gets its
review files. If they differ it stops with an error that names the columns
concerned and writes nothing; `--force` replaces the committed files, and
that is a change every later analysis has to be rerun for.

```
python -m n400parts.annotate --verify
```

checks `features.tsv` and `upos_codes.tsv` against the SHA-256 and the row
counts in the manifest. It needs neither spaCy nor the fetched data and runs
in any environment; `annotate.read_features`, which the analysis uses,
performs the same check before it returns the table.

```
python -m n400parts.annotate --sentence "Mia didn't stop, sadly."
```

prints the parse and the features of one sentence in the format of the review
files and writes nothing. While the models load, the libraries print two
notices about the T5 tokenizer and one warning from torch-struct; they do not
concern the result.

## 4. What is parsed

Each displayed sentence, the words as shown with their punctuation attached
and joined with single spaces, is one spaCy document. The pipeline is
`en_core_web_md` with two additions: a component in front of the dependency
parser that marks the whole document as one sentence, and the Benepar
constituency parser (`benepar_en3`) at the end. Without the first addition
the dependency parser may cut a sentence of the corpus in two and Benepar
would return two trees. For a sentence that the parser does not split anyway,
the component changes nothing, and the run stops if it ever does. The
manifest counts and lists the sentences that would have been split. Parses
are never corrected by hand.

Benepar also predicts part-of-speech tags and writes them over spaCy's
fine-grained tags. The review files therefore show spaCy's own tags in the
table of dependency arcs and Benepar's inside the tree, and say so under a
sentence where the two differ. No rule uses the fine-grained tags;
`upos_code` is spaCy's universal tag.

A word is a whitespace-delimited token of the displayed sentence. spaCy may
cut it into several tokens: attached punctuation, clitics such as n't or 's,
the parts of a hyphenated word. Tokens are assigned to words by their
character offsets. A token that does not lie inside exactly one word, or a
word without a token, stops the run, so the count of alignment failures in a
written manifest is always 0.

## 5. The rules, with an example

| Column | Rule |
|---|---|
| main token | The token that stands for the word wherever a rule needs a single token. Punctuation tokens (no letter and no digit) are set aside. Of the others it is the one nearest to the root of the dependency tree, and the last of them when several are equally near. |
| `n_tokens` | The number of spaCy tokens of the word. |
| `n_dependents` | Direct dependents of any token of the word that are tokens of other words. Punctuation marks are tokens like any other: a comma or full stop counts as a dependent of the word its arc points to. |
| `head_distance` | The absolute difference between the position of the word and the position of the word that holds the head of its main token, in words; 0 for the word that holds the root. |
| `depth` | Phrasal nodes above the main token's leaf in the Benepar tree, the top node included. A unary chain counts once per node. The preterminal (part-of-speech) node is not counted. |
| `closure` | Phrasal nodes whose last leaf is a token of the word. Attached punctuation is a token of its word, so a constituent that ends in a comma or a full stop closes on the word displayed with that mark. |
| `semantic_distance` | 1 minus the cosine between the static vector of the main token and the mean static vector of the main tokens of the preceding words of the sentence that have a vector. Missing when the main token has no vector or no preceding word has one, so always for the first word. |
| `has_vector` | 1 when the main token has a vector, else 0. |
| `upos_code` | The universal part-of-speech tag of the main token as an integer code. |

Depth and closure are read off the bracketed parse string by plain functions
(`phrasal_nodes`, `leaf_depths`, `leaf_closures`) that need no spaCy, and the
run checks for every sentence that the string describes the same tree as
Benepar's own constituent spans.

An invented sentence, as printed by the `--sentence` command above:

```
=== sentence 1: 4 words, 7 tokens ===
Mia didn't stop, sadly.

dependency arcs (tokens are numbered from 1; word is the position of the word a token belongs to)
  token  word  text   upos   tag  relation  head
  1      1     Mia    PROPN  NNP  nsubj     4 stop
  2      2     did    AUX    VBD  aux       4 stop
  3      2     n't    PART   RB   neg       4 stop
  4      3     stop   VERB   VB   ROOT      root
  5      3     ,      PUNCT  ,    punct     4 stop
  6      4     sadly  ADV    RB   advmod    4 stop
  7      4     .      PUNCT  .    punct     4 stop

constituency parse
  (S (NP (NNP Mia)) (VP (VBD did) (RB n't) (VP (VB stop) (, ,) (ADVP (RB sadly)))) (. .))

  (S
    (NP (NNP Mia))
    (VP
      (VBD did)
      (RB n't)
      (VP
        (VB stop)
        (, ,)
        (ADVP (RB sadly))))
    (. .))

features of the words
  word  text    n_tokens  main_token  upos   n_dependents  head_distance  depth  closure  semantic_distance
  1     Mia     1         Mia         PROPN  0             2              2      1        missing
  2     didn't  2         n't         PART   0             1              2      0        1.004
  3     stop,   2         stop        VERB   5             0              3      0        0.415
  4     sadly.  2         sadly       ADV    0             1              4      4        0.532
```

Reading it word by word:

- The auxiliary and n't both depend on the verb, so they are equally near the
  root and the later one, n't, is the main token of the second word. Its head
  is in the third word: head distance 1.
- The third word holds the root, so its head distance is 0. Its dependents
  are the subject, both tokens of the second word, the adverb and the final
  full stop, which is displayed with the fourth word: 5. Its own comma is a
  token of the same word and is not counted.
- The verb's leaf lies under S, the outer VP and the inner VP: depth 3. The
  adverb adds its ADVP: depth 4.
- The NP closes on the first word. The ADVP and both VPs end at the adverb,
  and S ends at the full stop attached to it: closure 4 for the fourth word.
  No node ends at the verb or at its comma: closure 0 for the third word.
- The first word has no preceding word, so its semantic distance is missing.

tests/test_annotate.py holds this parse written out by hand, checks the rules
against it without spaCy, and checks in the parse environment that the
pipeline returns exactly this output.

## 6. The committed annotation in numbers

Taken from `derived/annotation/manifest.json`, and compared with it by
tests/test_annotate.py:

- words: 1,931 in 205 sentences, cut into 2,184 tokens; words with more than one token: 252
- analysable targets: 1,487; with more than one token: 1
- sentences the dependency parser would have split on its own: 2 (sentence numbers 98, 176)
- alignment failures: 0
- words without a vector: 1; analysable targets without a vector: 0
- words without a semantic distance: 206; analysable targets without one: 1
- vector table of the model: 684,830 keys, 20,000 rows, 10,112 distinct rows, 300 dimensions
- distinct main-token forms and distinct vectors: 697 and 243 over all words, 524 and 194 over the analysable targets
- made with spaCy 3.8.18 and en_core_web_md 3.8.0, Benepar 0.2.0 and benepar_en3, torch 2.12.1, transformers 4.57.6

Two of these need a comment.

A semantic distance is missing for the first word of every sentence and
wherever else the rule above says so; the test of the committed file checks
that these are the only missing values. A target without a semantic distance
is left out of the semantic term only, as the analysis plan states.

The vector table of `en_core_web_md` is small. Many keys share a row and many
rows are identical, so different words often have the same vector: the
distinct main-token forms of this corpus outnumber their distinct vectors
several times over, as the line on forms and vectors shows. The semantic
distance is therefore a coarse measure. It is what the analysis plan specifies (the
vectors of the spaCy model); whether a model with a larger table should
replace it is a decision for a dated amendment of the plan, not something the
annotation changes on its own.

## 7. The eye check

The analysis plan (section 8) asks for the parses of twenty randomly chosen
sentences to be inspected by eye. The sample is drawn by `annotate.py` with
numpy's default generator and the seed 20261109 from the sorted sentence
numbers; the seed and the twenty numbers are in the manifest, and the
sentences with their parses are in `data/review/parse_check_sample.txt`.

Read each sampled sentence against its dependency arcs and its constituency
parse. Record every disagreement with the parser in `notes/parse_check.md`,
by sentence number and type of disagreement only (attachment, head choice,
label, tokenisation, part of speech), and never quote the sentence or any of
its words. Disagreements are noted, not corrected: the committed features
stay as the parser produced them.

## 8. Tests

`pytest -m parse` runs the tests that need the real pipeline; they use
invented sentences only and need no fetched data. They are skipped where
spaCy, Benepar or a model is missing; with `REQUIRE_PARSE=1` they fail
instead (`make test-parse`). The weekly workflow `.github/workflows/repro.yml`
builds the parse environment from scratch, downloads both models and runs
them. The other tests in tests/test_annotate.py (the rules on hand-written
parses, the file handling, the committed files against their manifest and
the fetched data) are part of `make test` and need no spaCy.

## 9. What to commit

- `derived/annotation/features.tsv`, `upos_codes.tsv` and `manifest.json`;
- `notes/parse_check.md` once the eye check is done.

Never commit `data/review/`: it holds the sentences and their words.
