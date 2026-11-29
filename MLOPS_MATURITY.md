# MLOps maturity check: Churn Predictor

Date: <!-- TODO 3: today's date -->  ·  Checked by: <!-- TODO 3: your name -->

For each question, write **Yes**, **Partly** or **No**, and the *evidence*: the file, command or
habit that proves it. Leave "Fixed in" as it is: it shows which session of the course closes the gap.

| # | Principle | Question | Answer | Evidence | Fixed in |
|---|---|---|---|---|---|
| 1 | Versioning | Is all code in version control? | <!-- TODO 4 --> | | Session 1 |
| 2 | Collaboration | Is every change reviewed through a pull request? | <!-- TODO 4 --> | | Session 1 |
| 3 | Reproducibility | Are library versions pinned? | <!-- TODO 4 --> | | Session 1 |
| 4 | Automation | Does one command run the whole training process? | <!-- TODO 4 --> | | Session 4 |
| 5 | Versioning | Is each trained model saved and versioned? | <!-- TODO 4 --> | | Sessions 4, 7 |
| 6 | Reproducibility | Are experiment settings and results recorded? | <!-- TODO 4 --> | | Session 7 |
| 7 | Testing | Do automated tests run on every change? | <!-- TODO 4 --> | | Session 5 |
| 8 | Automation | Can users get predictions from the model? | <!-- TODO 4 --> | | Sessions 6, 8, 9 |
| 9 | Monitoring | Is model performance watched after release? | <!-- TODO 4 --> | | Session 10 |
| 10 | Automation | Does the model retrain automatically when data changes? | <!-- TODO 4 --> | | Sessions 5, 10 |

## Verdict
**Our level:** <!-- TODO 5: L0, L1 or L2 -->

**Why (2-3 sentences):** <!-- TODO 5 -->

**What `simulate_decay.py` showed us:** <!-- TODO 5: accuracy at month 0 and month 6 -->

### How to decide the level
- **L0 Manual:** training and releasing a model are done by hand; no automatic retraining.
- **L1 Pipeline automation:** a pipeline retrains the model automatically (on a schedule or when data
  changes), with data/model checks and recorded runs. Changes to the pipeline itself are still released by hand.
- **L2 CI/CD automation:** on top of L1, every change to the pipeline code is automatically tested,
  built and deployed.
