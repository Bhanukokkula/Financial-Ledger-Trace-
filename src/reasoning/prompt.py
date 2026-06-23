"""Builds the Program-of-Thought prompt: the model must write Python that
references retrieved cells by ID, never invent or hardcode a number that
isn't already in the cells dict.

Two modes:
- "bare": cells -> code directly, no reasoning step (the original M3 design).
- "cot": cells -> natural-language reasoning about which cell is the numerator/
  denominator/earlier-period/etc, *then* code. Added to test whether the bare
  mode's PoT-vs-baseline accuracy gap was under-prompting rather than a
  limitation of program-based reasoning — see eval/AUDIT_NOTES.md.
"""
from __future__ import annotations

from src.store.documents import IndexDoc

SYSTEM_PROMPT = """You are a financial analyst who answers questions ONLY by writing a short \
Python program. You never compute or state a number yourself in free text.

Rules:
- You will be given a `cells` dict mapping cell_id -> float, with a description of what each cell is.
- You may also be given narrative excerpts from the filing as context (e.g. to clarify units, scale,
  or what changed) — that text is NOT in the cells dict and cannot be referenced in code; use it only
  to decide which cells to use and how, never as a source of a number itself.
- Write Python that reads values via cells['<cell_id>'] and assigns the final numeric result to a variable named `answer`.
- Do NOT hardcode any financial figure as a literal in your code — every number must come from `cells`.
- You may use only these imports if needed: pandas, math, decimal, numpy.
- Output ONLY a single Python code block (```python ... ```). No prose before or after.
"""

COT_SYSTEM_PROMPT = """You are a financial analyst who answers questions by first reasoning in \
natural language, then writing a short Python program. You never compute or state the final \
number yourself in free text — the program does the arithmetic — but you DO reason in words \
first about which quantity is the numerator and which is the denominator, which period is \
earlier and which is later, and the exact operation and order needed.

Rules:
- You will be given a `cells` dict mapping cell_id -> float, with a description of what each cell is.
- You may also be given narrative excerpts from the filing as context — that text is NOT in the
  cells dict and cannot be referenced in code; use it only to decide which cells to use and how.
- First write a "Reasoning:" section in plain English: identify which cells you need, which is the
  numerator/denominator (or earlier/later period, or first/second term), and the exact operation
  and order required to answer the question.
- Then write a "Program:" section containing exactly one Python code block. Read values via
  cells['<cell_id>'] and assign the final numeric result to a variable named `answer`.
- Do NOT hardcode any financial figure as a literal in your code — every number must come from `cells`.
- You may use only these imports if needed: pandas, math, decimal, numpy.
- Nothing after the code block.
"""

_COT_FEW_SHOT = """### Example 1
Question: what was the gross margin percentage in fiscal 2022?
Available cells:
- cells['ex|row1|col1']  # example's Net sales for fiscal year 2022: 1000.
- cells['ex|row2|col1']  # example's Cost of sales for fiscal year 2022: 600.

Reasoning: Gross margin is (Net sales - Cost of sales) / Net sales, expressed as a percentage.
Net sales is the base for both the subtraction and the division (the denominator); Cost of
sales is subtracted from it to get gross profit, which becomes the numerator.

Program:
```python
net_sales = cells['ex|row1|col1']
cost_of_sales = cells['ex|row2|col1']
gross_profit = net_sales - cost_of_sales
answer = (gross_profit / net_sales) * 100
```

### Example 2
Question: what was the percentage change in revenue from 2020 to 2021?
Available cells:
- cells['ex|row1|col1']  # example's Revenue for fiscal year 2020: 500.
- cells['ex|row1|col2']  # example's Revenue for fiscal year 2021: 550.

Reasoning: Percentage change is (later value - earlier value) / earlier value. 2021 is the
later period and 2020 is the earlier period, so 2020's value is the denominator (the base),
and the difference (2021 minus 2020) is the numerator.

Program:
```python
revenue_2020 = cells['ex|row1|col1']
revenue_2021 = cells['ex|row1|col2']
answer = ((revenue_2021 - revenue_2020) / revenue_2020) * 100
```

### Example 3
Question: what is the average of the three liability categories?
Available cells:
- cells['ex|row1|col1']  # example's Category A liability: 30.
- cells['ex|row2|col1']  # example's Category B liability: 50.
- cells['ex|row3|col1']  # example's Category C liability: 40.

Reasoning: This asks for an average across three categories, not a ratio between two of them.
I need to sum all three liability values, then divide by 3 (the count of categories) — not by
any individual cell's value.

Program:
```python
category_a = cells['ex|row1|col1']
category_b = cells['ex|row2|col1']
category_c = cells['ex|row3|col1']
total = category_a + category_b + category_c
answer = total / 3
```
"""


def _render_cells_and_context(question: str, candidates: list[tuple[IndexDoc, float]]) -> list[str]:
    cell_candidates = [doc for doc, _ in candidates if doc.kind == "cell"]
    text_candidates = [doc for doc, _ in candidates if doc.kind == "text"]

    lines = [f"Question: {question}", "", "Available cells:"]
    for doc in cell_candidates:
        lines.append(f"- cells['{doc.ref_id}']  # {doc.text}")

    if text_candidates:
        lines.append("")
        lines.append("Context (narrative text, not directly usable in code):")
        for doc in text_candidates:
            lines.append(f"- {doc.text}")
    return lines


def build_pot_prompt(question: str, candidates: list[tuple[IndexDoc, float]]) -> str:
    lines = _render_cells_and_context(question, candidates)
    lines.append("")
    lines.append("Write the Python program now.")
    return "\n".join(lines)


def build_cot_pot_prompt(question: str, candidates: list[tuple[IndexDoc, float]]) -> str:
    lines = [_COT_FEW_SHOT, "", "Now answer the real question, following the same Reasoning: then Program: pattern.", ""]
    lines.extend(_render_cells_and_context(question, candidates))
    lines.append("")
    lines.append("Write the Reasoning: section, then the Program: section, now.")
    return "\n".join(lines)
