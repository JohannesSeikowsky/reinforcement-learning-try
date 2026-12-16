# CLAUDE.md

Educational project: RL (GRPO) on a small LLM, learning the Countdown number puzzle. The user is learning RL, so explain each step simply and work step by step.

## Decisions (and why)
- **Model:** `Qwen/Qwen3.5-0.8B`, the default in train.py and evaluate.py. Chosen over the 2B for speed; switch with `--model`.
  - Qwen3.5 is multimodal. Load it text-only with `AutoModelForCausalLM` and pass a plain `AutoTokenizer` as `processing_class`. Otherwise TRL loads the vision tower and image processor, which needs torchvision.
  - Non-thinking mode is the default, which keeps answers short.
- **Stack:** plain TRL `GRPOTrainer` with 16-bit LoRA (r=16, all-linear), not Unsloth.
  - No 4-bit: Unsloth says QLoRA hurts Qwen3.5 quality.
  - No vLLM: it doesn't support Qwen3.5.
  - `bf16=False`, plus `fp16` on GPU: T4s have no bf16, and TRL defaults bf16 to on.
- **Task:** 4-number Countdown for training (baseline about 20%). 3-number puzzles (about 50%) serve as a secondary check.
- **Rewards:** `format_reward` (0.1) + `correctness_reward` (1.0). The checker is strict; test_countdown.py covers cheating cases.
- **Seeds:** training uses TRAIN_SEED=0 and evaluation uses EVAL_SEED=12345, so the eval puzzles are never trained on.

## Hardware
- Laptop: Quadro T1000 (4 GB) on the nouveau driver, so there is no CUDA and local runs are CPU-only. Fine for smoke tests (use tiny settings); far too slow for training.
- Training happens on a free Kaggle T4. Fast linear-attention kernels do not work on T4 (see status 5).

## Workflow notes
- venv: `myenv`. In the sandbox, use `UV_CACHE_DIR=$TMPDIR/uv-cache` and `HF_HOME=$TMPDIR/hf`.
- Smoke test: `python train.py --output-dir $TMPDIR/smoke --number-count 3 --steps 2 --puzzles-per-step 1 --group-size 2 --max-completion-length 48 --save-steps 1`
- Commits: concise, with no Co-Authored-By or other self-attribution (user rule). The repo's git email is the GitHub noreply address.
- `outputs/` (baselines, checkpoints) is gitignored.

## Status / next steps
1. Done: environment, evaluate.py, train.py (all smoke-tested on CPU); local baseline in outputs/baseline_0.8B.txt.
2. Repo is public at github.com/JohannesSeikowsky/reinforcement-learning-try (push via SSH; gh CLI login is expired). kaggle_notebook.ipynb: clone → install → baseline (100 puzzles) → 5-step speed test → train → evaluate. Kaggle imports it via File → Import Notebook with the GitHub link to the .ipynb file, not the repo URL.
3. Optional, not yet decided: a GSM8K transfer test before and after training.
4. Kaggle baseline (100 puzzles, greedy, fp16 T4): at 512 tokens, 3-num 49% and 4-num 21%; at 2048 tokens, 4-num 43%. So most failures were truncation, not lack of ability. Remaining failures are mostly repetition loops. Chosen: 1024 tokens (default in train.py and evaluate.py); before and after evals must use the same limit, baseline at 1024: 3-num 64%, 4-num 38%.
5. No fast kernels on Kaggle: flash-linear-attention (and its fla-core package) crashes in the backward pass on T4 (Triton needs 69KB shared memory, T4 has 64KB), so it was removed from the notebook. causal-conv1d compiles from source (very slow). Training uses the PyTorch fallback.
6. Speed test on T4 (no fast kernels, 1024 tokens, 2 puzzles x 8 attempts): ~109 s/step, so 200 steps is about 6 h (notebook default now 200). Sampling at temperature 1 truncates 75-100% of completions early on. grad_norm was nan on some early steps (fp16 loss-scaler warm-up skipping steps); check that it goes away. The checker rejects a markdown-escaped `\*` inside <answer>; kept strict on purpose (the model should learn clean output).
