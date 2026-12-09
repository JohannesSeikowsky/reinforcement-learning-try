"""Countdown puzzle environment: puzzle generator, answer checker and GRPO reward functions."""
import random
import re
from fractions import Fraction

from datasets import Dataset

OPERATIONS = {
    "+": lambda a, b: a + b,
    "-": lambda a, b: a - b,
    "*": lambda a, b: a * b,
    "/": lambda a, b: a / b,
}
ALLOWED_CHARACTERS = re.compile(r"^[\d+\-*/() .]+$")

PROMPT_TEMPLATE = (
    "Using the numbers {numbers}, create an equation that equals {target}. "
    "You can use +, -, *, / and parentheses, and each number must be used exactly once. "
    "Think step by step, then give only the final expression inside <answer></answer> tags, "
    "for example <answer>(1 + 2) * 3</answer>."
)


def make_puzzle(rng: random.Random, number_count: int, max_number: int = 50) -> tuple[list[int], int]:
    """Pick random numbers and combine them with random operations into a solvable integer target."""
    while True:
        numbers = [rng.randint(1, max_number) for _ in range(number_count)]
        shuffled = rng.sample(numbers, len(numbers))
        result = Fraction(shuffled[0])
        for number in shuffled[1:]:
            result = OPERATIONS[rng.choice(list(OPERATIONS))](result, Fraction(number))
        if result.denominator == 1 and 1 <= result <= 999:
            return numbers, int(result)


def make_dataset(size: int, number_count: int, seed: int) -> Dataset:
    """Build a dataset of chat-formatted Countdown puzzles; different seeds give different puzzles."""
    rng = random.Random(seed)
    rows = []
    for _ in range(size):
        numbers, target = make_puzzle(rng, number_count)
        prompt = PROMPT_TEMPLATE.format(numbers=numbers, target=target)
        rows.append({"prompt": [{"role": "user", "content": prompt}], "numbers": numbers, "target": target})
    return Dataset.from_list(rows)


def extract_answer(text: str) -> str | None:
    """Return the content of the last <answer>...</answer> tag, or None if there is none."""
    matches = re.findall(r"<answer>(.*?)</answer>", text, re.DOTALL)
    return matches[-1].strip() if matches else None


def is_correct(expression: str | None, numbers: list[int], target: int) -> bool:
    """True if the expression uses exactly the given numbers once each and evaluates to the target."""
    if not expression or not ALLOWED_CHARACTERS.match(expression):
        return False
    if sorted(int(n) for n in re.findall(r"\d+", expression)) != sorted(numbers):
        return False
    try:
        return abs(eval(expression, {"__builtins__": {}}) - target) < 1e-6
    except (SyntaxError, ZeroDivisionError, TypeError):
        return False


def completion_text(completion) -> str:
    """Get the generated text from a chat-formatted or plain completion."""
    return completion[0]["content"] if isinstance(completion, list) else completion


def format_reward(completions, **kwargs) -> list[float]:
    """Small bonus for giving an answer inside <answer> tags, so the model learns the format early."""
    return [0.1 if extract_answer(completion_text(c)) is not None else 0.0 for c in completions]


def correctness_reward(completions, numbers, target, **kwargs) -> list[float]:
    """Main signal: 1.0 if the answer solves the puzzle, otherwise 0.0."""
    return [
        1.0 if is_correct(extract_answer(completion_text(c)), nums, tgt) else 0.0
        for c, nums, tgt in zip(completions, numbers, target)
    ]
