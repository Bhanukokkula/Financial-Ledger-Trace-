import pytest

from src.reasoning.generator import ProgramGenerator, extract_code


def test_extracts_fenced_python_block():
    text = "Here is the program:\n```python\nanswer = cells['a'] + cells['b']\n```\nDone."
    assert extract_code(text) == "answer = cells['a'] + cells['b']"


def test_extracts_fenced_block_without_language_tag():
    text = "```\nanswer = 1\n```"
    assert extract_code(text) == "answer = 1"


def test_falls_back_to_raw_text_when_unfenced():
    text = "answer = cells['a']"
    assert extract_code(text) == "answer = cells['a']"


def test_extracts_code_block_after_reasoning_prose():
    """CoT mode's output has a Reasoning: section before the code block —
    extraction must still find just the code, not the reasoning prose."""
    text = (
        "Reasoning: revenue is the denominator here since it's a percentage of revenue.\n"
        "Program:\n```python\nanswer = (cells['a'] - cells['b']) / cells['a'] * 100\n```"
    )
    assert extract_code(text) == "answer = (cells['a'] - cells['b']) / cells['a'] * 100"


def test_program_generator_rejects_unknown_mode():
    with pytest.raises(ValueError):
        ProgramGenerator(provider=None, mode="not-a-real-mode")


def test_program_generator_defaults_to_bare_mode():
    generator = ProgramGenerator(provider=None)
    assert generator.mode == "bare"
