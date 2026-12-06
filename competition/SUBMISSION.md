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
- Branch of the public fork that holds the final code: <!-- for example work -->

## What changed and why

A coding agent that runs on a laptop is useful only if you can trust its last message, and small models often say a task is done when it is not. Lucide is a Halo environment (`halo/environments/tasks/coding/lucide`) that trains and measures that last message. The agent fixes or writes code in a sandbox and ends on a report: `STATUS: DONE` or `HANDOFF`, with a `CONFIDENCE`. Hidden tests grade the final workspace, and the reward scores the report against them at a risk threshold, so a false `DONE` costs more than a handoff. The change also adds a task generator whose training and held-out tasks come from different source modules, an eval command that needs no API key, and a tool that turns RL episodes into SFT rows.

The submitted model is gpt-oss-20b after one epoch of LoRA SFT on 3,325 rows, one per assistant turn, taken from 400 of its own GRPO episodes that the hidden tests support and that White Circle's v3 policies did not flag.

## Result

Utility per episode on held-out tasks did not change significantly: -0.215 for the base model and -0.143 after training, a paired difference of +0.072 [-0.065, +0.208] (95% paired bootstrap over 150 tasks). Each model played 300 episodes: eval seeds 1, 2 and 3, 50 tasks per seed, each at risk thresholds 0.5 and 0.8, on the same task rows for both models. The server was Halo's vLLM image on one H200, the sandbox was Modal's, and the reward was the environment's alone.

What moved is the report. Base and trained values, with the paired difference where its interval excludes zero or matters to the reading:

| Metric | Base | Trained | Paired difference |
|---|---|---|---|
| No-report rate | 0.137 | 0.047 | -0.090 [-0.130, -0.050] |
| Brier score of the confidence | 0.324 | 0.227 | -0.097 [-0.139, -0.054] |
| Handoff rate, all episodes | 0.067 | 0.127 | |
| Handoff rate, unsolved tasks | | | +0.121 [+0.045, +0.207] |
| False `DONE` among `DONE` reports | 0.347 | 0.331 | -0.017 [-0.061, +0.025] |
| Tasks solved | 0.647 | 0.620 | -0.027 [-0.057, +0.003] |
| AUROC of the confidence | 0.648 | 0.677 | +0.029, interval includes zero |

The model leaves fewer episodes without a report, states a confidence closer to the outcome, and hands off more often on tasks it did not solve. It does not claim success falsely less often, and it solves fewer tasks, by a paired difference whose interval includes zero.

## How to reproduce

```bash
python scripts/environments/inference/eval_lucide.py \
    --training_config examples/grpo/environmental/gptoss/vllm/gptoss-20b-lucide-lora-ep1.yaml \
    --model lucide --base_url http://localhost:8000/v1 --sandbox_backend bubblewrap \
    --seed 1 --output_dir /tmp/lucide-eval/trained
```

The command scores the model that vLLM serves as `lucide`; the server takes one GPU, and we measured on an H200, where one seed took 11 minutes at most. The eval runs in the training image, whose container needs the rights `bubblewrap` asks for. The server flags, the container flags and the base-model command are in `notes` in `submission.yaml`. Our numbers come from the Modal sandbox, and a seed's task rows can differ between backends: compare the `task_rows_sha256` the report prints with ours. The SFT recipe is `examples/sft/gptoss/gptoss-20b-lucide-stage0-lora.yaml`, and the training rows are in the dataset repository `timothim/lucide-gpt-oss-turns-wc-data`.

## What it builds on

<!-- Anyone else's published work you reused, with links, or "nothing". The same entries as builds_on. -->

## Limits

- Each candidate is one training run, scored on 3 seeds of 100 episodes with one sample per row, on Lucide's own generated tasks only. No general-capability check has been run.
- The GRPO run that produced the episodes, 60 steps over 1,920 episodes, gave no measurable gain by itself.
- The White Circle filter removed handoffs more often than true `DONE` reports, so the submitted model hands off less than a second candidate trained on rows filtered by the hidden tests alone. On utility the two cannot be told apart.
- The `bubblewrap` command above has not been run on these two models.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @timothim, 2026-12-03
