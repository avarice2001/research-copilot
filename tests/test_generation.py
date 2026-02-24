"""
tests/test_generation.py
------------------------
Unit tests for src/generation.py and prompts/
"""

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from src.generation import _parse_answer, build_history, ConversationMessage
from src.retrieval import RetrievedChunk, _format_apa_citation


def make_chunk(paper_id="test_2023", title="Test Paper", year=2023):
    return RetrievedChunk(
        chunk_id=f"{paper_id}_chunk_0001",
        text="Relevant text about the topic.",
        paper_id=paper_id,
        title=title,
        authors_str="Author, Test",
        year=year,
        journal="Test Journal",
        doi="",
        chunk_index=0,
        distance=0.1,
        apa_citation=f"Author, Test ({year}). {title}. Test Journal.",
    )


class TestParseAnswer:
    def test_strategy1_returns_text(self):
        answer, raw = _parse_answer("This is the answer.", strategy=1)
        assert answer == "This is the answer."
        assert raw is None

    def test_strategy2_valid_json(self):
        json_str = '{"answer": "The answer.", "citations": [], "confidence": 0.9, "key_concepts": [], "limitations": "None"}'
        answer, raw = _parse_answer(json_str, strategy=2)
        assert answer == "The answer."
        assert raw is not None
        assert raw["confidence"] == 0.9

    def test_strategy2_json_with_code_fence(self):
        content = '```json\n{"answer": "Fenced answer.", "citations": []}\n```'
        answer, raw = _parse_answer(content, strategy=2)
        assert answer == "Fenced answer."

    def test_strategy2_invalid_json_fallback(self):
        answer, raw = _parse_answer("Not valid JSON", strategy=2)
        assert answer == "Not valid JSON"
        assert raw is None

    def test_strategy3_returns_text(self):
        answer, raw = _parse_answer("Few-shot answer.", strategy=3)
        assert answer == "Few-shot answer."

    def test_strategy4_returns_text(self):
        answer, raw = _parse_answer("**Reasoning:**\nStep 1.\n\n**Answer:**\nFinal answer.", strategy=4)
        assert "Final answer" in answer


class TestBuildHistory:
    def test_build_from_dicts(self):
        messages = [
            {"role": "user", "content": "Question 1"},
            {"role": "assistant", "content": "Answer 1"},
        ]
        history = build_history(messages)
        assert len(history) == 2
        assert history[0].role == "user"
        assert history[0].content == "Question 1"
        assert history[1].role == "assistant"

    def test_empty_messages(self):
        history = build_history([])
        assert history == []


class TestPromptStrategies:
    """Test that all 4 strategies produce valid message lists."""

    def _make_history(self):
        return [
            ConversationMessage(role="user", content="Previous question"),
            ConversationMessage(role="assistant", content="Previous answer"),
        ]

    def test_strategy1_structure(self):
        from prompts import strategy1_clear_instructions as s1
        messages = s1.build_prompt("Query?", "Context text", self._make_history())
        assert isinstance(messages, list)
        assert messages[0]["role"] == "system"
        assert any(m["role"] == "user" for m in messages)
        assert "Context text" in messages[-1]["content"]
        assert "Query?" in messages[-1]["content"]

    def test_strategy2_structure(self):
        from prompts import strategy2_json_output as s2
        messages = s2.build_prompt("Query?", "Context text", [])
        assert messages[0]["role"] == "system"
        assert "JSON" in messages[0]["content"]

    def test_strategy3_has_examples(self):
        from prompts import strategy3_few_shot as s3
        messages = s3.build_prompt("Query?", "Context", [])
        # Should have system + example pairs + user question
        assert len(messages) >= 7  # system + 3 examples (6 msgs) + user
        # Check examples are alternating user/assistant
        user_msgs = [m for m in messages if m["role"] == "user"]
        assert len(user_msgs) >= 4  # 3 examples + 1 real question

    def test_strategy4_has_cot_instructions(self):
        from prompts import strategy4_chain_of_thought as s4
        messages = s4.build_prompt("Query?", "Context", [])
        system_content = messages[0]["content"]
        assert "Step" in system_content or "step" in system_content

    def test_all_strategies_have_metadata(self):
        from prompts import strategy1_clear_instructions as s1
        from prompts import strategy2_json_output as s2
        from prompts import strategy3_few_shot as s3
        from prompts import strategy4_chain_of_thought as s4

        for module in [s1, s2, s3, s4]:
            assert hasattr(module, "STRATEGY_NAME")
            assert hasattr(module, "STRATEGY_DESCRIPTION")
            assert isinstance(module.STRATEGY_NAME, str)
            assert len(module.STRATEGY_NAME) > 0
