# RL on a small LLM: learning Countdown with GRPO

An educational project: teach a small language model (Qwen3.5-0.8B) to solve **Countdown** number puzzles with reinforcement learning. The model is never shown solutions. It only gets a score for each attempt.

> Using the numbers [25, 4, 7, 3], make 78 with + − × ÷, using each number exactly once.
> → `(7 - 4) * 25 + 3`

## How it works

1. **Environment** (`countdown.py`) generates random solvable puzzles, checks answers strictly, and turns the verdict into rewards: 1.0 for a correct answer, plus 0.1 for using the `<answer>` tag.
2. **Training** (`train.py`) uses GRPO from Hugging Face TRL. For each puzzle the model writes 8 attempts. Each attempt is compared to its group's average score, and the model is nudged toward the better-than-average ones. Only a small LoRA adapter is trained.
3. **Evaluation** (`evaluate.py`) measures accuracy on held-out puzzles before and after training.

## Setup

```bash
python -m venv myenv && source myenv/bin/activate
pip install -r requirements.txt
python test_countdown.py   # check the answer checker
```

## Usage

```bash
# baseline: how good is the untrained model? (difficulty = numbers per puzzle)
python evaluate.py --number-count 4 --num-puzzles 100

# train (needs a GPU; resumes automatically from the latest checkpoint)
python train.py --number-count 4 --steps 300 --output-dir outputs/run

# evaluate the trained adapter
python evaluate.py --number-count 4 --num-puzzles 100 --adapter outputs/run/final
```

Use `--model Qwen/Qwen3.5-2B` to try the larger model.

## Running on Kaggle

In a new Kaggle notebook, choose **File → Import Notebook** and paste the link to `kaggle_notebook.ipynb` in this repo. Then set *Accelerator → GPU T4 x2* and *Internet → On*, and run the cells from top to bottom.

## Hardware

Training needs a GPU. A free Kaggle or Colab T4 (16 GB) is enough. CPUs are fine for tests and small evaluations, but too slow for training.

## Results so far

A rough baseline for the untrained Qwen3.5-0.8B (20 puzzles each, 512-token limit; on Kaggle with 100 puzzles: 4 numbers 21% at 512 tokens, 43% at 2048):

| Puzzle size | Solved |
|---|---|
| 3 numbers | 50% |
| 4 numbers | 20% |

Most failures come from running out of tokens before giving an answer.
