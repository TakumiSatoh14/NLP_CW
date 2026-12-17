"""
Unit tests for the small helper functions: reading the model's answer,
matching Wikipedia titles, and the sufficiency gate's decision.
No API key or data download is needed.

Run from the repository root:
    python -m unittest discover -s tests -v
"""
import unittest

from rag_baseline import parse_answer
from multihop_rag import (
    clean_answer,
    parse_json_response,
    normalize_title,
    strip_parenthetical,
    parse_gate_output,
)


class TestAnswerParsing(unittest.TestCase):
    """Getting a short, clean answer out of the model's output."""

    def test_direct_answer(self):
        self.assertEqual(parse_answer("Answer: London"), "London")

    def test_multiline_answer(self):
        self.assertEqual(
            parse_answer("Answer: London\nExplanation"),
            "London",
        )

    def test_clean_answer(self):
        self.assertEqual(clean_answer("Final Answer: Paris."), "Paris")

    def test_empty_answer(self):
        self.assertEqual(clean_answer(None), "")

    def test_json_response(self):
        self.assertEqual(
            parse_json_response('{"answer": "London"}'),
            {"answer": "London"},
        )

    def test_invalid_json(self):
        self.assertEqual(parse_json_response("invalid"), {})


class TestTitleMatching(unittest.TestCase):
    """Preparing titles for the hop-2 title lookup."""

    def test_normalize_title(self):
        self.assertEqual(normalize_title("New York"), "new york")

    def test_strip_parenthetical(self):
        self.assertEqual(
            strip_parenthetical("Drake (musician)"),
            "Drake",
        )


class TestSufficiencyGate(unittest.TestCase):
    """Reading the gate's decision from call 1."""

    def test_sufficient_answer(self):
        out = {
            "text": '{"status": "SUFFICIENT", "answer": "London"}',
            "prompt_tokens": 0,
            "completion_tokens": 0,
        }

        result = parse_gate_output(out, "Which city?")
        self.assertEqual(result["status"], "SUFFICIENT")
        self.assertEqual(result["answer"], "London")

    def test_missing_answer(self):
        # SUFFICIENT but no answer: the gate should search instead, using the
        # question as the query because no search query was given
        out = {
            "text": '{"status": "SUFFICIENT", "answer": ""}',
            "prompt_tokens": 0,
            "completion_tokens": 0,
        }

        result = parse_gate_output(out, "Which city?")
        self.assertEqual(result["status"], "SEARCH")
        self.assertEqual(result["search_query"], "Which city?")


if __name__ == "__main__":
    unittest.main()