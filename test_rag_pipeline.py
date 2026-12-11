"""Automated unit and integration tests for the Grounded Dataset RAG Chatbot."""
from __future__ import annotations

import io
import os
import unittest
from unittest.mock import patch

from eval_suite import DEFAULT_FAQ_TESTS, evaluate_retrieval
from rag import (
    REFUSAL,
    SYSTEM_PROMPT,
    LLMConfig,
    LLMConfigurationError,
    RAG,
    load_dataset_with_stats,
    prepare_documents,
)


class TestDatasetCleaningAndChunking(unittest.TestCase):
    def test_faq_csv_loads_cleanly(self):
        df, stats = load_dataset_with_stats("faq.csv")
        self.assertGreaterEqual(stats.clean_rows, 25)
        self.assertEqual(stats.missing_removed, 0)
        self.assertEqual(stats.duplicates_removed, 0)
        self.assertEqual(stats.columns, ["category", "question", "answer"])
        self.assertEqual(len(df), stats.clean_rows)

    def test_sample_courses_json_loads_cleanly(self):
        df, stats = load_dataset_with_stats("sample_courses.json")
        self.assertEqual(stats.clean_rows, 8)
        self.assertIn("course_code", stats.columns)

    def test_dirty_csv_cleaning_counts_missing_and_duplicates(self):
        dirty_csv = (
            "question,answer\n"
            "  What is X? , X is 10  \n"
            "What is X?,X is 10\n"
            "Missing answer,   \n"
            ",Missing question\n"
            "What is Y?,Y is 20\n"
        ).encode("utf-8")
        df, stats = load_dataset_with_stats(io.BytesIO(dirty_csv), filename="dirty.csv")
        self.assertEqual(stats.raw_rows, 5)
        self.assertEqual(stats.missing_removed, 2)
        self.assertEqual(stats.duplicates_removed, 1)
        self.assertEqual(stats.clean_rows, 2)
        self.assertEqual(df.iloc[0]["question"], "What is X?")

    def test_wrapped_json_and_long_chunking(self):
        wrapped = '{"faqs": [{"topic": "LongPolicy", "body": "' + " ".join(["word"] * 260) + '"}]}'
        df, stats = load_dataset_with_stats(io.BytesIO(wrapped.encode("utf-8")), filename="wrapped.json")
        self.assertEqual(stats.clean_rows, 1)
        chunks = prepare_documents(df, max_words=100, overlap_words=20)
        self.assertGreaterEqual(len(chunks), 3)
        self.assertTrue(chunks[1].text.startswith("topic: LongPolicy | "))


class TestRetrievalAndGrounding(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.faq_df, _ = load_dataset_with_stats("faq.csv")
        cls.rag = RAG(cls.faq_df)

    def test_retrieval_recall_on_all_benchmark_cases(self):
        ret_df, summary = evaluate_retrieval(self.rag, cases=DEFAULT_FAQ_TESTS, k=3, min_score=0.30)
        self.assertEqual(len(ret_df), len(DEFAULT_FAQ_TESTS))
        self.assertEqual(summary["recall_at_k"], 1.0, f"Missed retrieval:\n{ret_df}")
        self.assertEqual(summary["in_dataset_gate_pass_rate"], 1.0)
        self.assertGreater(summary["mean_in_score"], summary["mean_out_score"])

    def test_layer1_refusal_blocks_without_calling_llm(self):
        with patch("rag.generate_with_llm") as mock_llm:
            resp = self.rag.answer("What is the capital of France?", k=3, min_score=0.30)
        mock_llm.assert_not_called()
        self.assertFalse(resp.grounded)
        self.assertEqual(resp.answer, REFUSAL)
        self.assertEqual(resp.provider, "Retrieval Gate")

    def test_layer2_sends_mandated_prompt_and_only_retrieved_context(self):
        captured = {}

        def fake_llm(messages, config):
            captured["messages"] = messages
            captured["config"] = config
            return "The central library is open from 8:00 AM to 8:00 PM on weekdays [1]."

        with patch("rag.generate_with_llm", side_effect=fake_llm):
            resp = self.rag.answer(
                "What are the library timings?",
                k=3,
                min_score=0.30,
                llm_config=LLMConfig(provider="Groq", model="openai/gpt-oss-20b"),
            )

        self.assertTrue(resp.grounded)
        self.assertIn("8:00 AM to 8:00 PM", resp.answer)
        sys_msg = captured["messages"][0]["content"]
        usr_msg = captured["messages"][1]["content"]
        self.assertIn("Answer using only the retrieved context.", sys_msg)
        self.assertIn(REFUSAL, sys_msg)
        self.assertIn("Context:\n", usr_msg)
        self.assertIn("Question: What are the library timings?", usr_msg)
        self.assertEqual(captured["config"].temperature, 0.0)

    def test_layer2_refusal_variant_normalizes_cleanly(self):
        with patch("rag.generate_with_llm", return_value="Sorry, I could not find this information in the provided dataset."):
            resp = self.rag.answer("Does the college offer an MBA program?", k=3, min_score=0.30)
        self.assertFalse(resp.grounded)
        self.assertEqual(resp.answer, REFUSAL)

    def test_unicode_citation_and_keyword_normalization(self):
        with patch("rag.generate_with_llm", return_value="Deadline is **30\u202fJune each year**【1】."):
            resp = self.rag.answer("What is the last date to apply for admission?", k=3, min_score=0.30)
        self.assertTrue(resp.grounded)
        self.assertEqual(resp.answer, "Deadline is **30 June each year**[1].")
        from eval_suite import _keywords_match

        self.assertTrue(_keywords_match("30\u202fJune", ("30 june",)))

    def test_missing_groq_key_raises_clean_configuration_error(self):
        with patch.dict(os.environ, {"GROQ_API_KEY": ""}, clear=False):
            with self.assertRaises(LLMConfigurationError):
                self.rag.answer(
                    "What are the library timings?",
                    k=3,
                    min_score=0.30,
                    llm_config=LLMConfig(provider="Groq", model="openai/gpt-oss-20b", api_key=""),
                )


class TestStreamlitAppSmoke(unittest.TestCase):
    def test_streamlit_apptest_boots_and_runs_retrieval_and_gate(self):
        from streamlit.testing.v1 import AppTest

        at = AppTest.from_file("app.py", default_timeout=60)
        at.run()
        self.assertFalse(at.exception, f"App raised exception on boot: {at.exception}")

        # Trigger offline retrieval benchmark button in Evaluation tab
        eval_btns = [b for b in at.button if "Run Retrieval Benchmark" in b.label]
        self.assertTrue(eval_btns, "Retrieval Benchmark button not found")
        eval_btns[0].click().run()
        self.assertFalse(at.exception, f"App raised exception on benchmark: {at.exception}")
        self.assertIn("ret_eval", at.session_state)

        # Trigger off-topic sample prompt button (blocked cleanly by Layer 1 without LLM key)
        off_topic_btns = [b for b in at.button if "Off-Topic Refusal" in b.label]
        self.assertTrue(off_topic_btns, "Off-Topic sample button not found")
        off_topic_btns[0].click().run()
        self.assertFalse(at.exception, f"App raised exception on sample prompt: {at.exception}")
        msgs = at.session_state["messages"]
        self.assertEqual(len(msgs), 2)
        self.assertEqual(msgs[1]["content"], REFUSAL)
        self.assertEqual(msgs[1]["status"], "refused")

        # Submit an in-dataset question via chat_input with mocked LLM response
        with patch("rag.generate_with_llm", return_value="The annual tuition fee for B.Tech is Rs 85,000 [1]."):
            at.chat_input[0].set_value("What is the B.Tech tuition fee?").run()
        self.assertFalse(at.exception, f"App raised exception on grounded chat input: {at.exception}")
        msgs = at.session_state["messages"]
        self.assertEqual(len(msgs), 4)
        self.assertEqual(msgs[3]["status"], "grounded")
        self.assertIn("85,000", msgs[3]["content"])

        # Switch dataset in sidebar to sample_courses.json and verify index rebuilds cleanly
        dataset_radio = at.sidebar.radio[0]
        dataset_radio.set_value("Courses Catalog (sample_courses.json)").run()
        self.assertFalse(at.exception, f"App raised exception switching dataset: {at.exception}")


if __name__ == "__main__":
    unittest.main()
