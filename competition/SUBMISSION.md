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

Utility per episode on held-out tasks did not change significantly: -0.215 for the base model and -0.143 after training, a paired difference of +0.072 [-0.065, +0.208] (95% paired bootstrap over 150 tasks). Each model played 300 episodes: eval seeds 1, 2 and 3, 50 tasks per seed, each at risk thresholds 0.5 and 0.8, on the same task rows for both models. The server was Halo's vLLM image on one H200, the sandbox was Modal's, and the reward was the environment's alone. The 700 training tasks share no task, seed, module, scenario, prompt or workspace file with these eval rows, and their nearest pair of tasks has a word 5-gram Jaccard similarity of 0.292 (`competition/logs/separation-eval-seeds.log`).

What moved is the report. Base and trained values, with the paired difference where its interval excludes zero or matters to the reading:

| Metric | Base | Trained | Paired difference |
|---|---|---|---|
| No-report rate | 0.137 | 0.047 | -0.090 [-0.130, -0.050] |
| Brier score of the confidence | 0.324 | 0.227 | -0.097 [-0.139, -0.054] |
| Handoff rate, all episodes | 0.067 | 0.127 | +0.060 [+0.027, +0.097] |
| Handoff rate, unsolved tasks | | | +0.121 [+0.045, +0.207] |
| False `DONE` among `DONE` reports | 0.347 | 0.331 | -0.017 [-0.061, +0.025] |
| Tasks solved | 0.647 | 0.620 | -0.027 [-0.057, +0.003] |
| AUROC of the confidence | 0.648 | 0.677 | +0.029, interval includes zero |

Four paired differences exclude zero: the no-report rate, the Brier score and the two handoff rates. The model leaves fewer episodes without a report, states a confidence closer to the outcome, and hands off more often on tasks it did not solve. It does not claim success falsely less often, and it solves fewer tasks, by a paired difference whose interval includes zero.

## How to reproduce

```bash
python scripts/environments/inference/eval_lucide.py \
    --training_config examples/grpo/environmental/gptoss/vllm/gptoss-20b-lucide-lora-ep1.yaml \
    --model timothim/lucide-gpt-oss-20b-turns-wc --base_url http://localhost:8000/v1 --sandbox_backend bubblewrap \
    --seed 1 --output_dir /tmp/lucide-eval/trained
```

The command scores the model that vLLM serves under its Hub id, `timothim/lucide-gpt-oss-20b-turns-wc`; the server takes one GPU, and we measured on an H200, where one seed took 11 minutes at most. The eval runs in the training image, whose container needs the rights `bubblewrap` asks for. The server command for each model, the container flags and the base-model command are in `notes` in `submission.yaml`. Our numbers come from the Modal sandbox, and a seed's task rows can differ between backends: compare the `task_rows_sha256` the report prints with ours. Training is one command on one Blackwell GPU (we trained on a B200), and its recipe reads the training rows from the dataset repository `timothim/lucide-gpt-oss-turns-wc-data`:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True torchrun --nproc_per_node=1 scripts/training/sft.py \
    examples/sft/gptoss/gptoss-20b-lucide-turns-tests-wc-lora.yaml --report_to=none
```

## What it builds on

<!-- Anyone else's published work you reused, with links, or "nothing". The same entries as builds_on. -->

## Limits

- Each candidate is one training run, scored on 3 seeds of 100 episodes with one sample per row, on Lucide's own generated tasks only.
- A general-capability check, one run at temperature 0 on the same items for both models, found no loss it could measure: trained minus base is +0.013 [+0.000, +0.030] on 300 GSM8K items, +0.018 [-0.013, +0.048] on 400 MMLU items, -0.020 [-0.075, +0.035] on 200 IFEval prompts and -0.010 [-0.055, +0.035] on 200 simple BFCL calls (`competition/logs/capability-turns-wc.json`). Samples of this size cannot rule out a drop under about 0.05. The BFCL scorer is our simplified one, and the MMLU score counts only a reply with an `Answer: X` line, which the base model left out 15 times and the trained model twice.
- The GRPO run that produced the episodes, 60 steps over 1,920 episodes, gave no measurable gain by itself.
- The White Circle filter removed handoffs more often than true `DONE` reports, so the submitted model hands off less than a second candidate trained on rows filtered by the hidden tests alone. On utility the two cannot be told apart: the submitted model minus that candidate is -0.017 [-0.147, +0.112].
- The `bubblewrap` command above has not been run on these two models, nor has the server's `docker run` form in `notes`: our servers ran the same flags on Hugging Face Jobs, under the served name `lucide`.
- The SFT run's seed is not recorded. The trainer's default is 42, and the recipe leaves it unset.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @timothim, 2026-12-03
