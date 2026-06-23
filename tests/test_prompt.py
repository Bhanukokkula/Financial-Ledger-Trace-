from src.reasoning.prompt import build_cot_pot_prompt, build_pot_prompt


def test_bare_prompt_has_no_reasoning_instruction():
    prompt = build_pot_prompt("What was revenue?", [])
    assert "Reasoning:" not in prompt


def test_cot_prompt_includes_few_shot_exemplars_and_reasoning_instruction():
    prompt = build_cot_pot_prompt("What was revenue?", [])
    assert "Reasoning:" in prompt
    assert "Program:" in prompt
    assert "### Example 1" in prompt
    assert "### Example 2" in prompt
    assert "numerator" in prompt.lower() or "denominator" in prompt.lower()


def test_cot_prompt_includes_the_actual_question():
    prompt = build_cot_pot_prompt("What was Apple's net sales?", [])
    assert "What was Apple's net sales?" in prompt
