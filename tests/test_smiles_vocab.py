"""Tests for smiles_vocab (stdlib unittest; also runnable under pytest)."""

import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from smiles_vocab import (
    END_TOKEN,
    map_char_to_int,
    map_int_to_char,
    unic_characters,
    vocabulary_size,
)

# Character set recorded in the notebook output (cell "Unique characters: 33").
# It already contains the end token, which is what triggered the bug.
NOTEBOOK_CHARS = [
    "\n", "#", "(", ")", "+", "-", "/", "1", "2", "3", "4", "5", "6", "7",
    "=", "@", "B", "C", "F", "H", "I", "N", "O", "S", "[", "\\", "]",
    "c", "l", "n", "o", "r", "s",
]


class TestSmilesVocab(unittest.TestCase):
    def test_end_token_absent_is_appended_last(self):
        # Original notebook behaviour on raw SMILES (no newline yet).
        char_to_int = map_char_to_int(["C", "N", "O"])
        self.assertEqual(char_to_int, {"C": 0, "N": 1, "O": 2, END_TOKEN: 3})

    def test_end_token_already_present_leaves_no_hole(self):
        # Full-data path: "\n" appended to SMILES before unic_characters().
        smiles = ["CCO\n", "CC(=O)N\n", "c1ccccc1\n"]
        unique = unic_characters("".join(smiles))
        self.assertIn(END_TOKEN, unique)
        char_to_int = map_char_to_int(unique)
        int_to_char = map_int_to_char(unique)
        # No unused index, no inflated size.
        self.assertEqual(sorted(char_to_int.values()), list(range(len(unique))))
        self.assertEqual(vocabulary_size(char_to_int), len(unique))
        # End token appears exactly once in each direction, in last place.
        self.assertEqual(char_to_int[END_TOKEN], len(unique) - 1)
        self.assertEqual(list(int_to_char.values()).count(END_TOKEN), 1)
        # Exact inverses.
        for char, idx in char_to_int.items():
            self.assertEqual(int_to_char[idx], char)

    def test_notebook_charset_size_is_33_not_34(self):
        char_to_int = map_char_to_int(NOTEBOOK_CHARS)
        self.assertEqual(len(NOTEBOOK_CHARS), 33)
        self.assertEqual(vocabulary_size(char_to_int), 33)
        self.assertEqual(sorted(char_to_int.values()), list(range(33)))
        self.assertEqual(char_to_int[END_TOKEN], 32)

    def test_duplicates_in_input_are_deduplicated(self):
        char_to_int = map_char_to_int(["C", "C", END_TOKEN, "O", END_TOKEN])
        self.assertEqual(char_to_int, {"C": 0, "O": 1, END_TOKEN: 2})

    def test_encode_decode_roundtrip(self):
        unique = unic_characters("CC(=O)NC1=CC=C(O)C=C1\n")
        char_to_int = map_char_to_int(unique)
        int_to_char = map_int_to_char(unique)
        text = "CC(=O)N\n"
        encoded = [char_to_int[c] for c in text]
        self.assertEqual("".join(int_to_char[i] for i in encoded), text)

    def test_vocabulary_size_rejects_hole(self):
        # The old mapping for NOTEBOOK_CHARS had exactly this shape of hole.
        with self.assertRaises(ValueError):
            vocabulary_size({"C": 1, "O": 2, END_TOKEN: 3})

    def test_non_single_character_entry_rejected(self):
        with self.assertRaises(ValueError):
            map_char_to_int(["CC", "O"])


if __name__ == "__main__":
    unittest.main()
