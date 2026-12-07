# AI-Use Reflection

**AI tool used:** Claude (Anthropic), as a coding and writing assistant.

## What AI helped with
- Writing the synthetic data generator, including the deliberate data-quality problems used to practise cleaning.
- Writing the first version of the notebook: cleaning steps, feature engineering, model training, evaluation, fairness checks, the explainable risk report and the automated tests.
- Drafting the presentation slides and this README.

## What I verified myself
- [ ] I ran the notebook from top to bottom and confirmed the numbers in the README and slides match the outputs.
- [ ] I checked that the dataset is synthetic and contains no real learner data or personal identifiers.
- [ ] I confirmed the test set is only used once, and that imputation, scaling and the threshold are fitted on training data only.
- [ ] I reviewed the fairness results and the limitations, and agree they are stated honestly.

## What I did myself
- Chose the project and the at-risk learner problem from the FIP capstone list.
- *[Edit this: e.g. reviewed and approved the 80% recall target and the 0.55 threshold; decided the intervention tiers and next steps; recorded the demo video and explained the results in my own words.]*

## Limitations of the AI assistance
- AI-written code can contain mistakes that still run, so every result was checked against the notebook outputs rather than taken on trust.
- The data was generated, not collected, so the model's accuracy here does not prove it would work in a real school.
