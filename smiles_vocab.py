"""Character vocabulary for the SMILES generation notebook.

Extracted from ``6_2526_Generating_molecules_for_drug_discovery_(kind_of).ipynb``
so the mapping logic can be unit-tested outside the notebook.

The notebook version of ``map_char_to_int`` / ``map_int_to_char`` always
appended the end token ``"\\n"`` at index ``len(unic_chars)``.  That is only
correct when the end token is *not* already in ``unic_chars``.  In the
full-data path of the notebook the newline is appended to every SMILES
string *before* ``unic_characters`` is called, so ``"\\n"`` is already in
the list (at sorted position 0).  The old code then overwrote its entry,
leaving index 0 unused by the encoder, making ``max(char_to_int.values()) + 1``
one larger than the real vocabulary, and decoding both index 0 and the last
index to ``"\\n"``.  The model therefore got one extra, never-trained output
class that generation could still sample as an end token.

The functions below keep the notebook convention (end token last) while
guaranteeing contiguous indices ``0 .. n - 1`` and exact inverse mappings,
whether or not the end token is already present in the input.
"""

END_TOKEN = "\n"


def unic_characters(string):
    """Return the sorted list of unique characters in ``string``."""
    return sorted(set(string))


def _ordered_chars(unic_chars):
    """Deduplicate ``unic_chars`` and move the end token to the end."""
    chars = []
    for char in unic_chars:
        if not isinstance(char, str) or len(char) != 1:
            raise ValueError(f"vocabulary entries must be single characters, got {char!r}")
        if char != END_TOKEN and char not in chars:
            chars.append(char)
    chars.append(END_TOKEN)
    return chars


def map_char_to_int(unic_chars):
    """Map each character to a contiguous index, end token last.

    Works whether or not ``"\\n"`` is already in ``unic_chars``; the result
    always has ``len(result)`` entries covering exactly ``range(len(result))``.
    """
    return {char: i for i, char in enumerate(_ordered_chars(unic_chars))}


def map_int_to_char(unic_chars):
    """Inverse of :func:`map_char_to_int` for the same ``unic_chars``."""
    return {i: char for i, char in enumerate(_ordered_chars(unic_chars))}


def vocabulary_size(char_to_int):
    """Return the vocabulary size, rejecting mappings with index holes.

    Use this instead of ``max(char_to_int.values()) + 1``, which silently
    inflates the size (and the model's output layer) when an index is unused.
    """
    if sorted(char_to_int.values()) != list(range(len(char_to_int))):
        raise ValueError(
            f"vocabulary indices must be contiguous from 0, got {sorted(char_to_int.values())}"
        )
    return len(char_to_int)
