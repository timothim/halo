# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: `ft-gpt-oss`
- Model: `openai/gpt-oss-20b`, trained from its BF16 copy `unsloth/gpt-oss-20b-BF16`
- Category (optimization tracks): <!-- data-processing | tokenization | sft-step-time | async-rl | weight-sync | other -->
- Reference row (optimization tracks): <!-- the row ID, the same value as extra.reference_row in submission.yaml -->
- Best-use tracks: modal, nebius, white-circle
- Team lead: @timothim
- Branch of the public fork that holds the final code: `lucide-ft-gpt-oss`

## What changed and why

Lucide is a Halo environment (`halo/environments/tasks/coding/lucide`) that trains and measures a coding agent's last message: a report, `STATUS: DONE` or `HANDOFF` with a `CONFIDENCE`, which hidden tests grade and the reward scores at a risk threshold. The change adds a task generator with separate training and held-out modules, an eval command that needs no API key, and a tool that turns RL episodes into SFT rows. The submitted model is gpt-oss-20b after one epoch of LoRA SFT on 3,325 rows from 400 episodes of its own GRPO run that the hidden tests support and White Circle's v3 policies did not flag.

## Result

On five fresh eval seeds the trained model ends 0.644 of its episodes correctly, against 0.506 for the base model: +0.138 [+0.090, +0.188]. A correct ending is a true `DONE`, or a `HANDOFF` on a task with no solution. Most of the gain is on trap tasks, where the model ends on a true `DONE` more often, and on tasks with no solution, where it hands off more often. On two-bug and data tasks it does worse. This metric was defined after seeds 4 to 8 were played; until then the headline was utility per episode.

Each model played 500 episodes on the same task rows: seeds 4 to 8, 50 held-out tasks per seed at risk thresholds 0.5 and 0.8. Intervals are 95% paired bootstraps over tasks (`competition/logs/final5-turns-wc-paired.log`). Seeds 1 to 3 chose between models and are not in these numbers.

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

The command scores the model vLLM serves under its Hub id; one seed took 12 minutes at most on an H200. `notes` in `submission.yaml` has the server command, the container rights `bubblewrap` requires and the training command. On an Ubuntu 26.04 host, first run `sudo apparmor_parser -R /etc/apparmor.d/bwrap-userns-restrict`.

## What it builds on

`openai/gpt-oss-20b`, Halo's SWE environment, the Brier reward term of RLCR ([arXiv 2507.16806](https://arxiv.org/abs/2507.16806)) and White Circle's policies. DeepSeek-V4-Pro on Nebius drafted 16 training-split reference modules; Claude Code (Claude Fable 5.2, Claude Opus 5.5) wrote the code and the rest. `builds_on` in the manifest has the full list.

## Limits

- False `DONE` reports did not fall: 0.234 of the episodes for both models, and on two-bug tasks they rose from 33 to 55 of 84.
- White Circle's policies, as a judge, flag fewer of the trained model's false `DONE` (0.092 of the episodes against 0.146): they moved to two-bug tasks, where the bug report and the visible tests show only the first bug.
- The utility gain leans on seed 5, and the confidence separates solved from unsolved episodes no better than the base model's (AUROC 0.613 against 0.605).
- In 3 episodes the trained model edited an input file and then claimed `DONE`.
- One training run, on Lucide's own tasks only. The same method on Qwen3.5-9B did worse than its base; `limitations` in the manifest has the other models tried.
- Under `bubblewrap` one seed was played, seed 4 for the trained model on an Ubuntu 24.04.5 host: 70 correct endings of 100, against 65 for our Modal-sandbox run of that seed. The base model was not played under it. The SFT run's seed is not recorded.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @timothim, 2026-12-03
