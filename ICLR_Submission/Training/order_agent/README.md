# TrustMed ordering agent

The doctor supplies its current diagnostic reasoning and the workup released so far. The ordering agent chooses one named hospital test, one physical examination, or hands the turn back to the doctor. The doctor retains responsibility for interpreting evidence, consulting a specialist, and deciding when to diagnose. The one-order limit lets the doctor reconsider after each result.

## Run the pilot

Run these commands from the TrustMed workspace root.

```powershell
python ICLR_Submission/Training/order_agent/train.py --out analysis/order_agent_20261203
python ICLR_Submission/Training/order_agent/order_agent.py analysis/order_agent_20261203/order_agent.pt state.json
python ICLR_Submission/Training/order_agent/replay_first_test.py analysis/order_agent_20261203/order_agent.pt --out analysis/order_agent_20261203/first_order_replay.json
```

A caller can also load `OrderAgent(checkpoint)` once and call `choose(state)` at each workup decision. Pass a returned `order_tests` or `physical_examination` verb and its payload to the simulator. Route `return_to_doctor` back to the doctor. In the category-only simulator, use `choose(state, category_only=True)` or the CLI flag `--category-only`. The active hospital menu supplies the permissible names. [Hospital catalogue](../../Eval/code/hospital_catalog.json)

For example, the following input requests the single catalog entry `Physiologic/Cardiac rhythm testing: 12-lead electrocardiogram`.

```json
{
  "reasoning": "The rhythm during symptoms is unresolved. I will obtain a 12-lead ECG to characterize the rhythm.",
  "history": "The patient describes intermittent palpitations.",
  "workup": []
}
```

Each workup entry can carry previous `requested` items, a public `result` string, and lists of canonical actions in `pending`, `completed`, or `unavailable`. The canonical action includes the verb, for example `order_tests: Physiologic/Cardiac rhythm testing: 12-lead electrocardiogram` or `physical_examination: neurologic`. Keep the ledger in time order. A pending order suppresses a duplicate. A completed order becomes eligible again when the doctor supplies a current indication for repeating that action, either in a single explicit repeat instruction with a reason or in `repeat_indications`, a mapping from canonical action to rationale. A prior unavailable response closes that particular simulator order and supplies no finding. Use the structured ledger when duplicate suppression matters.

## Training signal

The CPU model learns three decisions from text features of the reasoning, its closing plan, the interview, and earlier workup results. It estimates whether to acquire more evidence, which kind of action to take, and how to rank the named alternatives within that kind. A shared feature captures mentions of each candidate in the closing reasoning. During fitting, some examples have the reference names removed from the reasoning. Once the acquisition decision passes, a clear final instruction naming one unique catalog item can resolve directly. An underspecified family such as a CBC can be issued at category level or sent back for clarification at named-test level.

The source is the clean subset of the SFT episode archive. A weak named-test target requires agreement between a test named in the reasoning and an unambiguous study title returned on that turn. A physical-exam target requires agreement with the teacher's requested exam. Several alternatives can receive credit at one decision. Additional training examples come from explicit single requests, including requests the doctor failed to execute. Ambiguous logged acquisition turns supervise only the distinction between a test and an exam. A specialist consultation, voluntary diagnosis or voluntary deferral supplies a handback example. The trainer skips budget-forced terminal decisions. [Source episodes and split](../../split/sft_v1/README.md)

Current results and executed actions are available to the label builder. The predictor receives them only on later turns. The split groups all decisions from the same source article. A tenth of the original training articles, selected by hash, supplies calibration. Calibration balances named-test matches, exam matches and correct handbacks, with ties going to fewer orders. The trainer checks every source article against the frozen test manifest. `metrics.json` reports the number of articles that actually contributed decisions.

## Improving relevance and reducing total orders

For each decision, have a reviewer use the same public prefix as the ordering agent. Record the smallest next action that addresses the outstanding question, acceptable alternatives, and any specifically rejected action. Include cases where an earlier result has answered the question, a report is pending, a change justifies repeating a study, or a cheaper or less invasive option answers the same question. An unreported test can be a valid choice. A study appearing in the eventual case report is weak evidence of clinical necessity.

The trainer accepts JSONL reviews with `pmcid`, `turn`, `preferred` and optional `rejected` or `repeat_indications`. Use the canonical strings above or `return_to_doctor`. Multiple preferred actions are acceptable alternatives. A review overrides the automatic target for that decision. Explicit rejections add a pairwise preference loss. The same article split governs the review. For example, train into a new output directory with `python ICLR_Submission/Training/order_agent/train.py --reviewed reviewed.jsonl --out analysis/order_agent_reviewed`.

The [review packet](../../../analysis/order_agent_20261203/review_queue.jsonl) contains public decision prefixes from 24 different training articles, with empty preference fields. Label a copy and pass it to `--reviewed`. Rows with both preference lists empty are skipped. Use `--export-review PATH` during training to reproduce the packet at a new path.

The current validation measures agreement with these transcript-derived choices. The first-order replay compares decisions at the same point in a recorded encounter. To measure whether overordering improves, run the original doctor and the doctor with the selector on the same held-out cases, let the doctor update its reasoning after every actual result, and compare total orders per episode at matched critical-test coverage and diagnostic accuracy. Also report premature handbacks, unjustified repeats and delays to critical evidence.

For an example of defining clinical utility separately from recorded orders, ExOSITO trained an ICU blood-test policy with a reward derived from clinician-approved rules. [Ji et al., 2025](https://proceedings.mlr.press/v287/ji25a.html)
