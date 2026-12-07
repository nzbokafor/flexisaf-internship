# AI-Use Reflection

**AI tool used:** Claude (Anthropic), as a coding and writing assistant.

## What AI helped with
- Writing the code: the synthetic data generator, the cleaning steps, feature engineering, model training, evaluation, charts and automated tests.
- Drafting the first version of the presentation slides and formatting the README.

## What I did myself
- **Defined the problem:** selected the At-Risk Learner Prediction Study from the FIP capstone list and defined "at risk" as a learner who fails or drops out of the term.
- **Decided what matters most:** missing a struggling learner is worse than a false alarm, because a false alarm only leads to an extra check-in, while a missed learner gets no support. I therefore prioritised recall (catching at least 80% of at-risk learners) while keeping false positives as low as possible.
- **Chose the threshold:** after reviewing the precision–recall trade-off chart, I kept the decision threshold at 0.55 because it catches most struggling learners (about 84%) while keeping false alarms lower than the simple attendance-and-quiz rule; a few extra check-ins are an acceptable cost.
- **Interpreted the fairness results:** learners without a home device were both missed and wrongly flagged more often than others. I think a school should have a teacher manually review every flag for learners without a home device, and re-check the fairness results every term as more real data comes in.
- **Designed the interventions:** reviewed the High / Medium / Low tiers and agreed that a flag should start a conversation with a teacher, never lead to a penalty. I would also add peer mentoring for Medium-risk learners, as a light-touch support before problems grow.
- **Ran and checked the work:** ran the notebook from top to bottom and confirmed the numbers in the README and slides match its outputs.
- **Edited the slides:** reviewed and edited the presentation slides before submission.

- **Presented it:** recorded the demo narration in my own voice, explaining the model, results and limitations.

## What I verified
- The dataset is synthetic and contains no real learner data or personal identifiers.
- The test set is used only once, and imputation, scaling and the threshold are fitted on training data only.
- All automated data and pipeline tests pass.

## Limitations of the AI assistance
- AI-written code can contain mistakes that still run, so I checked the results against the notebook outputs rather than taking them on trust.
- The data was generated, not collected, so the model's accuracy here does not prove it would work in a real school.
