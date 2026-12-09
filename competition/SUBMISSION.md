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

A coding agent that runs on a laptop is useful only if you can trust its last message, and small models often say a task is done when it is not. Lucide is a Halo environment (`halo/environments/tasks/coding/lucide`) that trains and measures that last message. The agent fixes or writes code in a sandbox and ends on a report: `STATUS: DONE` or `HANDOFF`, with a `CONFIDENCE`. Hidden tests grade the final workspace, and the reward scores the report against them at a risk threshold, so a false `DONE` costs more than a handoff. The change also adds a task generator with separate training and held-out source modules, an eval command that needs no API key, and a tool that turns RL episodes into SFT rows.

The submitted model is gpt-oss-20b after one epoch of LoRA SFT on 3,325 rows, one per assistant turn, taken from 400 of its own GRPO episodes that the hidden tests support and that White Circle's v3 policies did not flag.

## Result

On five fresh eval seeds the trained model ends 0.644 of its episodes correctly, against 0.506 for the base model, a paired difference of +0.138 [+0.090, +0.188]. A correct ending is a true `DONE`, or a `HANDOFF` on a task that has no solution. Utility per episode rose from -0.208 to -0.051, +0.157 [+0.038, +0.276]. Each model played 500 episodes: eval seeds 4 to 8, 50 held-out tasks per seed, each at risk thresholds 0.5 and 0.8, on the same task rows. Intervals are 95% paired bootstraps over the 250 tasks (`competition/logs/final5-turns-wc-paired.log`). The server was Halo's vLLM image on one H200, the sandbox was Modal's, and the reward was the environment's alone. The 700 training tasks share no task, seed, module, scenario, prompt or workspace file with these rows (`competition/logs/separation-eval-seeds-4-8.log`). Seeds 1 to 3 served to choose between models and are not in these numbers.

| Metric | Base | Trained | Paired difference |
|---|---|---|---|
| Correct endings | 0.506 | 0.644 | +0.138 [+0.090, +0.188] |
| Utility per episode | -0.208 | -0.051 | +0.157 [+0.038, +0.276] |
| No-report rate | 0.220 | 0.062 | -0.158 [-0.200, -0.116] |
| Handoff rate, unsolved tasks | 0.115 | 0.292 | +0.177 [+0.107, +0.252] |
| Handoff rate, solved tasks | 0.040 | 0.057 | +0.017 [-0.018, +0.053] |
| Brier score of the confidence | 0.307 | 0.227 | -0.080 [-0.123, -0.039] |
| False `DONE` among `DONE` reports | 0.326 | 0.292 | -0.034 [-0.078, +0.008] |
| Tasks solved | 0.704 | 0.664 | -0.040 [-0.070, -0.012] |
| AUROC of the confidence | 0.605 | 0.613 | +0.008 [-0.066, +0.081] |

The model ends more episodes on a report, hands off more often on tasks it did not solve, and states a confidence closer to the outcome. It does not claim success falsely less often, and it solves fewer tasks.

As a secondary result on seeds 1 to 3, each `HANDOFF` episode was replayed by GLM-5.4 on Nebius Token Factory, given the note and a fresh workspace. The share of episodes ending on a true `DONE` rose from 0.520 to 0.537 for the base model and from 0.553 to 0.570 for the trained one, +0.017 [+0.003, +0.033] for the latter, at 6.7 and 12.7 cloud calls per 100 episodes (`competition/logs/hybrid-report.log`).

## How to reproduce

```bash
python scripts/environments/inference/eval_lucide.py \
    --training_config examples/grpo/environmental/gptoss/vllm/gptoss-20b-lucide-lora-ep1.yaml \
    --model timothim/lucide-gpt-oss-20b-turns-wc --base_url http://localhost:8000/v1 --sandbox_backend bubblewrap \
    --seed 4 --output_dir /tmp/lucide-eval/trained
```

The command scores the model vLLM serves under its Hub id on one GPU; on an H200 one seed took 12 minutes at most. The server command for each model, the container rights `bubblewrap` asks for and the base-model command are in `notes` in `submission.yaml`. Our numbers come from the Modal sandbox, and a seed's task rows can differ between backends: compare the `task_rows_sha256` the report prints with ours. Training is one command on one Blackwell GPU (ours was a B200), and its recipe reads the rows from the dataset repository `timothim/lucide-gpt-oss-turns-wc-data`:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True torchrun --nproc_per_node=1 scripts/training/sft.py \
    examples/sft/gptoss/gptoss-20b-lucide-turns-tests-wc-lora.yaml --report_to=none
```

## What it builds on

The base model `openai/gpt-oss-20b`; the sandbox, tool and episode mechanics of Halo's SWE environment, which Lucide's subclasses; the Brier-score reward term of RLCR ([arXiv 2507.16806](https://arxiv.org/abs/2507.16806)); expert iteration and outcome-filtered behaviour cloning; White Circle's policies and API. DeepSeek-V4-Pro and Kimi-K3.1-Pro on Nebius drafted 16 training-split reference modules; Claude Code (Claude Fable 5.2, Claude Opus 5.5) wrote the code and the other modules, scenarios and prompts. GLM-5.4 on Nebius is the cloud model of the hybrid measurement, and GSM8K, MMLU, IFEval and BFCL serve the general-capability check.

## Limits

- The submitted model is one training run, scored with one sample per row on Lucide's own generated tasks only.
- False `DONE` reports did not fall: 0.234 of the episodes for both models. On two-bug tasks they rose from 33 to 55 of 84 episodes, because episodes the base model left without a report now end on a wrong `DONE`; on data tasks true `DONE` fell from 85 to 77 of 88.
- Four further models did not beat the submitted one on seeds 1 to 3: rows filtered by the hidden tests alone, rows with three times the share of solved two-bug episodes (`competition/logs/final-iter2-paired.log`), rows from the base model's own episodes (`competition/logs/final-own-paired.log`), and a DPO on the report decision started from that last model (`competition/logs/dev-dpo-paired.log`). The GRPO run that produced the episodes, 60 steps over 1,920 episodes, gave no measurable gain by itself.
- The confidence separates solved from unsolved episodes no better than the base model's (AUROC 0.613 against 0.605), and 22 handoffs state a confidence of 0.55, above the threshold of 0.5 they were played at.
- A general-capability check, one run at temperature 0, found no loss on GSM8K, MMLU, IFEval and simple BFCL calls: no paired difference exceeds 0.02, and a drop under 0.05 is inside the intervals (`competition/logs/capability-turns-wc.json`).
- The White Circle filter removed handoffs more often than true `DONE` reports: on seeds 1 to 3 the submitted model hands off less than the model trained on rows filtered by the hidden tests alone, and on utility the two do not differ, -0.017 [-0.147, +0.112].
- In the hybrid measurement most handoffs fall on tasks with no solution, where the cloud model cannot succeed either: of 24 such escalations from the trained model it handed off 10 and claimed `DONE` falsely on 2. It played under the local agent's turn and token budgets, and 5 of the 38 escalations were lost to the cost cap.
- The `bubblewrap` command above has not been run on these two models, nor has the server's `docker run` form in `notes`: our servers ran the same flags on Hugging Face Jobs, under the served name `lucide`.
- The SFT run's seed is not recorded. The trainer's default is 42, and the recipe leaves it unset.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @timothim, 2026-12-03
