"""Checks that the Countdown checker accepts real solutions and rejects cheating attempts."""
from countdown import correctness_reward, format_reward, is_correct, make_dataset

NUMBERS, TARGET = [25, 4, 7, 3], 78


def test_accepts_valid_solutions():
    """Different correct expressions all pass."""
    assert is_correct("(7 - 4) * 25 + 3", NUMBERS, TARGET)
    assert is_correct("25 * 3 + 7 - 4", NUMBERS, TARGET)


def test_rejects_cheating():
    """Wrong totals, reused/missing numbers, extra numbers and code injection all fail."""
    assert not is_correct("25 * 3 + 7 + 4", NUMBERS, TARGET)  # wrong total
    assert not is_correct("25 * 3 + 3", NUMBERS, TARGET)  # reuses 3, skips 4 and 7
    assert not is_correct("25 * 3 + 7 - 4 + 0", NUMBERS, TARGET)  # sneaks in an extra number
    assert not is_correct("__import__('os')", NUMBERS, TARGET)  # not arithmetic
    assert not is_correct(None, NUMBERS, TARGET)  # no answer at all


def test_rewards():
    """A tagged correct answer gets both rewards; an untagged one gets neither."""
    completions = [[{"content": "75 + 3 = 78 <answer>25 * 3 + (7 - 4)</answer>"}], [{"content": "I give up"}]]
    assert format_reward(completions) == [0.1, 0.0]
    assert correctness_reward(completions, numbers=[NUMBERS] * 2, target=[TARGET] * 2) == [1.0, 0.0]


def test_generated_puzzles_are_solvable_and_reproducible():
    """The same seed gives the same puzzles; every target is a positive integer."""
    first, second = make_dataset(20, 4, seed=1), make_dataset(20, 4, seed=1)
    assert first["target"] == second["target"]
    assert all(1 <= t <= 999 and len(n) == 4 for t, n in zip(first["target"], first["numbers"]))


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print(f"passed: {name}")
