import sys
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.api import app


class AskApiTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)
        self.result = {
            "question": "What is the answer?",
            "answer": "The answer is 42 [1].",
            "cited": [1],
            "chunks": [
                {
                    "doc_id": "NASA-123",
                    "title": "Mars Mission Report",
                    "year": 2024,
                    "page_start": 3,
                    "page_end": 4,
                    "ntrs_url": "https://example.test/report",
                    "text": "The source passage says 42.",
                },
                {
                    "doc_id": "NASA-456",
                    "title": "Related Report",
                    "year": "2023",
                    "page_start": 9,
                    "page_end": 9,
                    "ntrs_url": "https://example.test/related",
                    "text": "Another retrieved passage.",
                },
            ],
            "declined_by_gate": False,
            "gate_sim": 0.81,
            "latency": {"retrieve": 0.2, "generate": 1.3},
        }

    def test_health_endpoint(self):
        response = self.client.get("/health")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"status": "ok"})

    @patch("app.api.answer_with_sources")
    def test_ask_returns_citations_and_retrieved_passages(self, answer):
        answer.return_value = self.result

        response = self.client.post(
            "/ask",
            json={"question": "  What is the answer?  ", "k": 2},
        )

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        answer.assert_called_once_with("What is the answer?", k=2)
        self.assertEqual(payload["answer"], self.result["answer"])
        self.assertEqual(payload["citations"][0]["number"], 1)
        self.assertEqual(len(payload["source_passages"]), 2)
        self.assertTrue(payload["source_passages"][0]["cited"])
        self.assertFalse(payload["source_passages"][1]["cited"])
        self.assertEqual(payload["source_passages"][0]["text"], "The source passage says 42.")

    @patch("app.api.answer_with_sources")
    def test_gate_refusal_has_no_citations_but_retains_sources(self, answer):
        answer.return_value = {
            **self.result,
            "answer": "I can't answer that from the NASA reports in this collection.",
            "cited": [],
            "declined_by_gate": True,
            "latency": {"retrieve": 0.1, "generate": 0.0},
        }

        response = self.client.post("/ask", json={"question": "Out of scope?"})

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertTrue(payload["declined_by_gate"])
        self.assertEqual(payload["citations"], [])
        self.assertEqual(len(payload["source_passages"]), 2)

    def test_rejects_blank_and_out_of_range_requests(self):
        blank = self.client.post("/ask", json={"question": "   "})
        too_many_passages = self.client.post(
            "/ask",
            json={"question": "Question?", "k": 11},
        )

        self.assertEqual(blank.status_code, 422)
        self.assertEqual(too_many_passages.status_code, 422)


if __name__ == "__main__":
    unittest.main()
