"""Text handling: displayed text, normalised words and the sentence-initial case rule.

Three forms of every word token are used:

displayed
    The word exactly as it appears in the data, with any punctuation attached
    (for example a trailing comma or full stop). The displayed sentence is the
    displayed words joined with single spaces; it is what the participants read
    and what the `full` condition scores.
normalised
    The displayed word with leading and trailing punctuation removed.
    Word-internal apostrophes and hyphens are kept. Bag, control and `norm`
    sequences are built from normalised words.
sentence-initial case rule
    A sentence-initial word is written with a capital only because it starts
    the sentence, so when it is moved to another position (bag and control
    sequences) or scored in the `norm` condition, its first letter is
    lowercased, unless its type is marked keep_case in
    data/lists/sentence_initial_case.tsv. That file covers names and the
    I-forms among the sentence-initial types. Words that are not
    sentence-initial are never changed.

Decisions are keyed by integer type ids (see data.type_table), so that no
word of the corpus has to be committed.
"""

from __future__ import annotations

import string
from collections.abc import Collection, Mapping, Sequence

import pandas as pd

PUNCTUATION = string.punctuation


def normalise_word(word: str) -> str:
    """Strip leading and trailing punctuation; keep internal apostrophes and hyphens."""
    out = word.strip(PUNCTUATION)
    if not out:
        raise ValueError(f"word {word!r} is empty after stripping punctuation")
    return out


def type_key(word: str) -> str:
    """The case-insensitive key that defines a word type: the normalised word, casefolded."""
    return normalise_word(word).casefold()


def lowercase_initial(word: str) -> str:
    """Lowercase the first character only, which undoes sentence-initial capitalisation."""
    return word[:1].lower() + word[1:]


def sentence_initial_form(word: str, keep_case: bool) -> str:
    """The normalised form of a sentence-initial word under the case rule."""
    norm = normalise_word(word)
    return norm if keep_case else lowercase_initial(norm)


def displayed_sentence(words: Sequence[str]) -> str:
    return " ".join(words)


def normalised_words(tokens: pd.DataFrame, keep_case_ids: Collection[int],
                     type_id_of: Mapping[str, int]) -> pd.Series:
    """Normalised word for every row of a token table (columns word, word_pos).

    keep_case_ids holds the type ids whose sentence-initial tokens keep their
    capital; type_id_of maps type keys (see type_key) to type ids and must
    cover every token.
    """
    keep = set(int(i) for i in keep_case_ids)
    out = []
    for word, pos in zip(tokens["word"], tokens["word_pos"], strict=True):
        if int(pos) == 1:
            out.append(sentence_initial_form(word, type_id_of[type_key(word)] in keep))
        else:
            out.append(normalise_word(word))
    return pd.Series(out, index=tokens.index, name="norm")
