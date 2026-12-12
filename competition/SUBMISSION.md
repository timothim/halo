# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: `ft-gpt-oss`
- Model: `openai/gpt-oss-20b`, trained from its BF16 copy `unsloth/gpt-oss-20b-BF16`
- Category (optimization tracks): <!-- data-processing | tokenization | sft-step-time | async-rl | weight-sync | other -->
- Reference row (optimization tracks): <!-- the row ID, the same value as extra.reference_row in submission.yaml -->
- Best-use tracks: modal, nebius, white-circle, lovable
- Team lead: @timothim
- Branch of the public fork that holds the final code: `lucide-ft-gpt-oss`

## What changed and why

Lucide is a Halo environment (`halo/environments/tasks/coding/lucide`) for a coding agent's last message: a report, `STATUS: DONE` or `HANDOFF` with a `CONFIDENCE`, graded by hidden tests. It adds a task generator with held-out modules, an eval command and a tool that turns RL episodes into SFT rows. The submitted model is gpt-oss-20b after one LoRA SFT epoch on 3,325 rows from 400 episodes of its own GRPO run, kept by the hidden tests and White Circle's v3 policies.

## Result

On five fresh seeds the trained model ends 0.644 of its episodes correctly, against 0.506 for the base. A correct ending is a true `DONE`, or a `HANDOFF` on a task with no solution. Most of the gain is on trap tasks and tasks with no solution; two-bug and data tasks got worse. This metric was defined after seeds 4 to 8 were played; until then the headline was utility per episode.

Each model played 500 episodes on the same held-out task rows: seeds 4 to 8, one run per seed, served on one H200. Intervals are 95% paired bootstraps over tasks (`competition/logs/final5-turns-wc-paired.log`).

| Metric | Base | Trained | Paired difference |
|---|---|---|---|
| Correct endings | 0.506 | 0.644 | +0.138 [+0.090, +0.188] |
| Utility per episode | -0.208 | -0.051 | +0.157 [+0.038, +0.276] |
| No-report rate | 0.220 | 0.062 | -0.158 [-0.200, -0.116] |
| Brier score of the confidence | 0.307 | 0.227 | -0.080 [-0.123, -0.039] |
| Tasks solved | 0.704 | 0.664 | -0.040 [-0.070, -0.012] |

## How to reproduce

```bash
python scripts/environments/inference/eval_lucide.py \
    --training_config examples/grpo/environmental/gptoss/vllm/gptoss-20b-lucide-lora-ep1.yaml \
    --model timothim/lucide-gpt-oss-20b-turns-wc --base_url http://localhost:8000/v1 --sandbox_backend bubblewrap \
    --seed 4 --output_dir /tmp/lucide-eval/trained
```

One GPU, at most 12 minutes per seed. The manifest's `notes` has the server and training commands, the rights `bubblewrap` needs and the AppArmor step for Ubuntu 26.04.

## What it builds on

`openai/gpt-oss-20b`, Halo's SWE environment, the Brier reward term of RLCR ([arXiv 2507.16806](https://arxiv.org/abs/2507.16806)) and White Circle's policies. DeepSeek-V4-Pro on Nebius drafted 16 training-split reference modules; Claude Code wrote the code. More in `builds_on`.

## Limits

- False `DONE` did not fall: 0.234 of episodes for both models, and they rose from 33 to 55 of 84 on two-bug tasks.
- White Circle's policies flag fewer of the trained model's false `DONE` (0.092 of episodes against 0.146): they moved to two-bug tasks, where the visible tests show only the first bug.
- The utility gain leans on seed 5. The confidence ranks episodes no better than before (AUROC 0.613 against 0.605).
- In 3 episodes the trained model edited an input file, then claimed `DONE`.
- One training run, on Lucide's own tasks. On Qwen3.5-9B the method did worse than the base (other models tried: `limitations`).
- Under `bubblewrap` only the trained model played seed 4: 70 correct endings of 100, against 65 on Modal. The SFT seed is Halo's default, 42; no log prints it.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @timothim, 2026-12-03
