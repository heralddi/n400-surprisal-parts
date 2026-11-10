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

Status: checked on 2026-11-10. The parses of 17 of the 20 sentences are
accepted as they are; three contain an analysis one would correct. Nothing
was corrected, as the plan says.

| Sentence | Verdict | Parse concerned | Type of disagreement | Words and features affected |
|---|---|---|---|---|
| 59 | agree | | | |
| 64 | agree | | | |
| 65 | agree | | | |
| 75 | disagree (borderline) | dependency | attachment: a prepositional phrase is attached to the verb, where the object noun is the more plausible head; the constituency parse groups it with the object | position 6: head_distance; positions 2 and 5: n_dependents |
| 82 | agree | | | |
| 92 | agree | | | |
| 96 | agree | | | |
| 108 | agree | | | |
| 135 | agree | | | |
| 137 | agree | | | |
| 138 | agree | | | |
| 144 | agree | | | |
| 154 | agree | | | |
| 155 | agree | | | |
| 157 | agree | | | |
| 158 | agree | | | |
| 181 | agree | | | |
| 192 | disagree | both | head choice: a gerund clause that is the complement of the main verb is analysed as a modifier of the preceding noun | positions 5 and 8: head_distance and n_dependents; in the constituency parse only a node label is concerned, so depth and closure are unaffected |
| 198 | agree | | | |
| 235 | disagree | constituency | attachment (coordination scope): a participle coordinated inside the predicate is made a third verb phrase next to the two finite ones; the dependency parse has it right | positions 4 to 6: depth; positions 4 and 6: closure |

Not counted as disagreements:

- In sentences 75 and 144 the two parsers differ on a modifier that follows
  the object: the dependency parse attaches it to the verb, the constituency
  parse groups it with the object. In 144 both analyses are defensible.
- The two parsers tag some particles and adverbs differently (sentences 64,
  138, 155 and 235); no structure changes.
- In sentence 155 two parallel conjuncts get a nested and a flat object
  phrase, so depth at positions 3 and 4 and closure at position 4 are one
  higher than at positions 9 and 10.
