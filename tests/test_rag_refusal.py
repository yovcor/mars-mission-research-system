import sys
import unittest
from pathlib import Path
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from generation.rag import DEFAULT_MIN_SIM, REFUSAL, SYSTEM, answer_question


class RagRefusalTests(unittest.TestCase):
    def setUp(self):
        self.chunk = {
            "chunk_id": "doc::0001",
            "doc_id": "doc",
            "title": "NASA report",
            "year": "2025",
            "page_start": 1,
            "page_end": 1,
            "text": "The report states the answer.",
            "similarity": 0.70,
            "gate_sim": 0.70,
        }
        self.retriever = Mock()
        self.llm = Mock(return_value="The answer is supported [1].")

    def test_default_threshold_is_calibrated_value(self):
        self.assertEqual(DEFAULT_MIN_SIM, 0.70)

    def test_below_threshold_refuses_without_calling_llm(self):
        self.retriever.search.return_value = [{**self.chunk, "gate_sim": 0.69}]

        result = answer_question("Question?", self.retriever, self.llm)

        self.assertEqual(result["answer"], REFUSAL)
        self.assertTrue(result["declined_by_gate"])
        self.llm.assert_not_called()

    def test_at_threshold_allows_answer_generation(self):
        self.retriever.search.return_value = [self.chunk]

        result = answer_question("Question?", self.retriever, self.llm)

        self.assertEqual(result["answer"], "The answer is supported [1].")
        self.assertFalse(result["declined_by_gate"])
        self.llm.assert_called_once()

    def test_prompt_refuses_only_when_context_is_insufficient(self):
        self.assertIn("Refuse only if none of the passages contain enough information", SYSTEM)


if __name__ == "__main__":
    unittest.main()
