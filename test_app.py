import os, unittest
from unittest.mock import patch, Mock
import requests
os.environ.pop("LLM_API_KEY", None)
from app import app
from rag import NOT_FOUND

class AppTest(unittest.TestCase):
    def ask(self, q, history=()):
        return app.test_client().post("/api/ask", json={"question": q, "history": list(history)})

    def test_answer_has_source(self):
        r = self.ask("What is the fraud helpline number?").get_json()
        self.assertIn("1800-346-2273", r["answer"])
        self.assertTrue(r["sources"])

    def test_out_of_scope(self):
        self.assertEqual(self.ask("Who won the cricket world cup?").get_json()["answer"], NOT_FOUND)

    def test_empty_question(self):
        self.assertEqual(self.ask(" ").status_code, 400)

    @patch.dict(os.environ, {"LLM_API_KEY": "x"})
    def test_llm_answer(self):
        reply = Mock()
        reply.json.return_value = {"choices": [{"message": {"content": "Mocked [1]"}}]}
        with patch("rag.requests.post", return_value=reply):
            self.assertEqual(self.ask("What is the fraud helpline number?").get_json()["answer"], "Mocked [1]")

    @patch.dict(os.environ, {"LLM_API_KEY": "x"})
    def test_llm_down(self):
        with patch("rag.requests.post", side_effect=requests.ConnectionError):
            r = self.ask("What is the fraud helpline number?")
        self.assertEqual(r.status_code, 200)
        self.assertIn("unavailable", r.get_json()["answer"])

if __name__ == "__main__":
    unittest.main()
