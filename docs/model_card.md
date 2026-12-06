# Model card: flowtrace account-week detector

Written in the shape a bank's model risk function expects for a new model (SR 11-7 /
PRA SS1/23 style: purpose, data, design, performance, limitations, monitoring). Figures
are from the first held-out simulated bank (seed 100, `results/model_card.json`) unless
stated; benchmark figures are from all eight held-out banks (`results/summary.md`).

## Purpose and use

| | |
|---|---|
| **Intended use** | Rank customer accounts each week for review by financial-crime investigators, as a complement to the scenario rules. Each alert carries reason codes and is grouped with linked alerts into a case. |
| **Decision supported** | Which accounts an investigator reviews this week. The model does not file reports, block payments or exit customers; a person makes every decision. |
| **Not intended for** | Real-time payment screening, sanctions screening, credit or onboarding decisions, or any use where the score is read as a probability of guilt. |
| **Users** | Transaction-monitoring analysts and investigators; the monitoring model owner. |

## Data

* Unit: one *account-week* with any cash, transfer or wire activity. Features use only
  data up to the end of that week.
* Training weeks 9-22, validation weeks 23-26 (early stopping), test weeks 27-34 of a
  35-week ledger. Splits are in time only.
* Seed 100: 117,274 training rows (0.46% positive), 71,139 test rows (0.30% positive).
* Label: the account moved laundered money in that week. In a real deployment this
  would come from closed investigations and SARs. See *label bias* below: this is the
  most important limitation.

## Design

Two LightGBM stages (`flowtrace/model/detector.py`):

1. 50 behavioural and network features (`docs/method.md` §4).
2. The same plus the flow-weighted mean and maximum stage-1 score of the account's
   internal counterparties over four weeks. Stage-1 scores used to train stage 2 are
   out-of-fold, grouped by account.

Hyperparameters: 31 leaves, learning rate 0.08, up to 600 rounds with early stopping on
validation average precision (seed 100: 592 and 597 rounds), feature and row
subsampling 0.8, L2 = 1. Deterministic training.

## What the model relies on

![feature importance](figures/feature_importance.png)

Mean |SHAP| over test rows. The model leans on whether the account has new
counterparties, how its volume compares with its own history, its declared profile and
its peers, whether it withdraws cash, whether money passes straight through, and how
risky its counterparties are. No single feature dominates. Every alert lists its own top
three contributions in plain language (`flowtrace/model/explain.py`), and the
contributions add up exactly to the score's log-odds.

## Performance

At 30 alerts a week, against the scenario rules at the same volume, over eight held-out
banks: see the README and `results/summary.md`. Headline points for a validator:

* Performance is reported at **fixed alert capacity** with a 4-week hibernation, which is
  how the model would be operated, and per typology.
* The rule set run without a cap produces about 9 times more alerts than the team can
  work, at about 3% precision.
* A typology absent from the training labels is detected much less often, and
  **cash commingling not at all** (E2). The model is not a substitute for scenario
  coverage of known typologies.

## Stability

Population stability index (PSI) between training and test weeks, seed 100:

| quantity | PSI |
|---|---|
| model score | 0.002 |
| largest among the top 15 features (`new_cp_share_7`) | 0.034 |
| `in_vs_history` | 0.020 |
| all others in the top 15 | < 0.01 |

All values are well below the usual 0.1 "investigate" and 0.25 "act" levels. The
simulated customer base does not drift, so this checks the measurement rather than the
model. In production the same report (`experiments/case_study.py`) should run monthly.

## Calibration

Scores are **ranks, not probabilities.** On the test weeks, accounts scored 0.2-0.5 were
laundering 62% of the time and those scored 0.01-0.05 15% of the time: the model is
under-confident in the middle of the range, as boosted trees trained on rare positives
often are. The queue only uses the ordering. If a probability is needed (for example to
set a capacity from expected yield), recalibrate with isotonic regression on recent
closed alerts.

| score band | test rows | mean score | observed rate |
|---|---|---|---|
| 0.00-0.01 | 70,844 | 0.00002 | 0.0002 |
| 0.01-0.05 | 62 | 0.024 | 0.145 |
| 0.05-0.20 | 32 | 0.106 | 0.188 |
| 0.20-0.50 | 24 | 0.338 | 0.625 |
| 0.50-0.80 | 17 | 0.664 | 0.882 |
| 0.80-1.00 | 160 | 0.978 | 0.963 |

## Limitations and risks

1. **Simulated data.** All results come from a simulator written for this project.
   Laundering in it separates from honest activity more cleanly than in real banks,
   so absolute detection rates are optimistic. The comparisons (equal capacity, same
   banks, paired) and the failure modes (E2, E3) are what carry over.
2. **Label bias.** Real labels come from investigations of rule alerts. Training on them
   teaches the model what the rules already find (E3). Mitigations: keep the rules
   running alongside the model; label whole networks, not only the alerted account;
   reserve part of the capacity for below-the-line sampling, so that cases the rules
   would never raise get investigated and labelled.
3. **Novel typologies.** See E2. Unsupervised and rule coverage remain necessary.
4. **Feedback loop.** Once alerts come from the model, future labels come from the
   model. Below-the-line sampling and periodic retraining on investigator outcomes are
   needed to keep it from narrowing.
5. **Fairness.** Segment, account age and KYC risk are model inputs. Students and new
   accounts are over-represented among mules, so the model ranks them higher on
   average. Before deployment the bank should test alert rates by segment and by any
   protected attribute it holds, and review features that act as proxies.
6. **Adversarial adaptation.** Launderers who learn that new counterparties and volume
   spikes are flagged will spread activity out. The scenario rules and network
   features are harder to evade together than either alone.

## Monitoring plan

| check | frequency | trigger |
|---|---|---|
| Score and feature PSI against the training window | monthly | PSI > 0.1 on the score or a top-10 feature |
| Alert-to-case and case-to-SAR conversion by segment | monthly | drop of a third against the trailing quarter |
| Below-the-line sample (accounts just under the queue cut-off) | quarterly | any confirmed laundering |
| Typology coverage review against new FATF and FIU publications | semi-annual | new typology without a scenario or features |
| Retrain on recent closed investigations | semi-annual | or on any trigger above |
