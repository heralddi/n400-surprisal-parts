# Eye check of the parses

The analysis plan (section 8) asks for the parses of twenty randomly chosen
sentences to be inspected by eye, with every disagreement noted and none
corrected. docs/parsing.md, section 7, describes how the sample is drawn and
how the check is done.

Sentence numbers of the sample: 59, 64, 65, 75, 82, 92, 96, 108, 135, 137, 138, 144, 154, 155, 157, 158, 181, 192, 198, 235.

They are drawn with the seed recorded in derived/annotation/manifest.json;
the sentences and their parses are in data/review/parse_check_sample.txt,
which is not committed.

Rules for this file: a disagreement is recorded by sentence number and type
only. No sentence and no word of the corpus is quoted here. Types:
attachment, head choice, label, tokenisation, part of speech, other.

Status: not checked yet.

| Sentence | Parse (dependency or constituency) | Type of disagreement |
|---|---|---|
