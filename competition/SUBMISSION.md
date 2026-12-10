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

A coding agent on a laptop is useful only if you can trust its last message, and small models often stop without one or call a task done when it is not. Lucide is a Halo environment (`halo/environments/tasks/coding/lucide`) that trains and measures that last message. The agent works in a sandbox and ends on a report, `STATUS: DONE` or `HANDOFF` with a `CONFIDENCE`; hidden tests grade the workspace and the reward scores the report at a risk threshold. The change adds a task generator with separate training and held-out modules, an eval command that needs no API key, and a tool that turns RL episodes into SFT rows.

The submitted model is gpt-oss-20b after one epoch of LoRA SFT on 3,325 rows, one per assistant turn, from 400 of its own GRPO episodes that the hidden tests support and White Circle's v3 policies did not flag.

## Result

On five fresh eval seeds the trained model ends 0.644 of its episodes correctly, against 0.506 for the base model: +0.138 [+0.090, +0.188]. A correct ending is a true `DONE`, or a `HANDOFF` on a task with no solution; the reason a handoff gives is not graded. The gain is on two task families. On trap tasks both models solve 0.917 of the episodes, and the trained one says so more often (+0.318 [+0.220, +0.417]). On tasks with no solution it hands off more often (+0.307 [+0.205, +0.409]). On two-bug and data tasks it does worse.

Each model played 500 episodes: seeds 4 to 8, 50 held-out tasks per seed at risk thresholds 0.5 and 0.8, on the same task rows, served by Halo's vLLM image on one H200 with the Modal sandbox. Intervals are 95% paired bootstraps over tasks (`competition/logs/final5-turns-wc-paired.log`). Seeds 1 to 3 served to choose between models and are not in these numbers.

| Metric | Base | Trained | Paired difference |
|---|---|---|---|
| Correct endings | 0.506 | 0.644 | +0.138 [+0.090, +0.188] |
| Utility per episode (it leans on seed 5) | -0.208 | -0.051 | +0.157 [+0.038, +0.276] |
| No-report rate | 0.220 | 0.062 | -0.158 [-0.200, -0.116] |
| Brier score of the confidence | 0.307 | 0.227 | -0.080 [-0.123, -0.039] |
| False `DONE` among `DONE` reports | 0.326 | 0.292 | -0.034 [-0.078, +0.008] |
| Tasks solved | 0.704 | 0.664 | -0.040 [-0.070, -0.012] |
| Utility, two-bug tasks | -0.804 | -1.310 | -0.506 [-0.923, -0.107] |
| Utility, data tasks | 0.903 | 0.682 | -0.222 [-0.415, -0.057] |

## How to reproduce

```bash
python scripts/environments/inference/eval_lucide.py \
    --training_config examples/grpo/environmental/gptoss/vllm/gptoss-20b-lucide-lora-ep1.yaml \
    --model timothim/lucide-gpt-oss-20b-turns-wc --base_url http://localhost:8000/v1 --sandbox_backend bubblewrap \
    --seed 4 --output_dir /tmp/lucide-eval/trained
```

The command scores the model vLLM serves under its Hub id on one GPU; one seed took 12 minutes at most on an H200. The server command for each model, the container rights `bubblewrap` asks for, the paired report and the training command are in `notes` in `submission.yaml`. Our numbers come from the Modal sandbox: compare the `task_rows_sha256` the report prints with ours. On an Ubuntu 26.04 host, first run `sudo apparmor_parser -R /etc/apparmor.d/bwrap-userns-restrict`.

## What it builds on

`openai/gpt-oss-20b`; Halo's SWE environment, which Lucide's subclasses; the Brier reward term of RLCR ([arXiv 2507.16806](https://arxiv.org/abs/2507.16806)); expert iteration and outcome-filtered self-training; White Circle's policies and API. DeepSeek-V4-Pro and Kimi-K3.1-Pro on Nebius drafted 16 training-split reference modules; Claude Code (Claude Fable 5.2, Claude Opus 5.5) wrote the code and the other modules, scenarios and prompts. `builds_on` in the manifest has the full list.

## Limits

- False `DONE` reports did not fall: 0.234 of the episodes for both models. On two-bug tasks they rose from 33 to 55 of 84 episodes, 14 from episodes the base model left without a report and 13 from tasks it solved and the trained model did not (`competition/logs/final5-episode-counts.log`).
- The utility gain leans on seed 5: per seed it is +0.115, +0.435, -0.005, +0.190 and +0.050. The correct-ending gain is positive on every seed.
- In 3 episodes on tasks with no solution the trained model edited an input file and then claimed `DONE`; the environment flags them, and they count as false `DONE`.
- The confidence does not separate solved from unsolved episodes better than the base model's (AUROC 0.613 against 0.605).
- One training run, one sample per row, Lucide's own generated tasks only. A general-capability check found no loss on GSM8K and MMLU; on IFEval and simple BFCL calls its intervals reach -0.075 and -0.055.
- Four further models, a GRPO run by itself, and a cloud model taking the handoffs are in `limitations` in the manifest: none beat the submitted model on seeds 1 to 3.
- A text comparison of the 42 reference modules with the Python standard library and 114 PyPI packages found no copied code; it covers that corpus only (`competition/logs/reference-module-provenance.log`).
- Under `bubblewrap` the command was rehearsed up to its first server call: on Ubuntu 22.04.5 and 24.04.5 hosts it writes the seed 4 task rows our evaluation played. On an Ubuntu 26.04.1 host it stops at sandbox construction until the host unloads its AppArmor profile for `bwrap` (`competition/logs/bubblewrap-rehearsal.log`). A full seed under `bubblewrap` has not been played, and the SFT run's seed is not recorded.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @timothim, 2026-12-03
