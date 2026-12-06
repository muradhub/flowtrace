# Method

This document explains how flowtrace works and why it is built this way. The README has
the results; this file has the reasoning behind them.

## 1. The problem as a bank sees it

Banks must monitor customer transactions and report suspicious activity to the financial
intelligence unit (EU AMLD, the US Bank Secrecy Act and their equivalents elsewhere).
In practice this is a pipeline:

```
ledger ─► detection (rules and/or models) ─► alert queue ─► investigator ─► case ─► SAR / closed
```

Three facts about that pipeline shape every design decision here:

1. **Capacity is fixed.** A team works a roughly constant number of alerts per week. A
   detector is not run at a threshold; it fills a queue. The useful question is "with the
   alerts my team can work, what do we catch?", so every comparison in this project
   is made at equal alert volume.
2. **Rules produce most alerts, and most alerts are false.** Industry surveys routinely
   put false-positive rates of rule-based monitoring above 90%. The rules are not
   wrong; honest customers do the same things on paper: payroll fans out, landlords
   collect many rents, wholesalers forward money within days.
3. **Labels come from the rules.** The only confirmed laundering a bank knows about is
   what its investigators found, and they found it in alerts the rules raised. That has
   consequences for training any model (section 6.3).

## 2. The simulated bank

Real transaction data with confirmed laundering labels is not public. Public synthetic
sets (AMLSim, IBM AMLworld) are useful, but they do not include the parts this project
is about: customer segments and KYC profiles, cash at a branch counter, card spending as
cover traffic, and scheme-level ground truth with roles. So the bank is simulated
(`flowtrace/sim`), with the realism put where it matters for monitoring.

**Customers** (default 10,000, about 12,000 accounts, 35 weeks, about 2.5 million
transactions):

| segment | what drives their money |
|---|---|
| retail (61%) | salary, rent, utilities, card spending, cash withdrawals, P2P with friends, savings, crypto purchases (9%), property sales and inheritances (8%), car purchases |
| freelancer (5%) | many different clients paying different amounts: honest fan-in |
| student (8%) | a parent's monthly transfer, part-time pay |
| remitter (7%) | salary, then a monthly wire home; 35% of the corridors are high-risk jurisdictions |
| landlord (3%) | rents from several tenants, a mortgage |
| cash business (6%) | daily takings, card settlements, cash deposits that grow until banked, sometimes just below the reporting threshold |
| trading business (4%) | invoices in, suppliers paid 1-10 days later (honest pass-through), imports wired abroad, some from high-risk jurisdictions |
| service business (4.5%) | invoices, payroll, rent, tax |
| corporate (1.5%) | hundreds of payments in and out each month, payroll, foreign trade |

Employees, tenants, suppliers and business owners are often customers of the same bank,
so the internal transaction network has the structure of a real one: payroll stars,
supplier chains, friendship clusters. About 6% of accounts are opened during the
horizon (new businesses arrive with their start-up capital and spend it within weeks).

Jurisdictions use the ISO 3166 user-assigned codes `XA`-`XZ`; six of them are configured
as high-risk. No real country is labelled.

**Laundering schemes** (about 10 per 1,000 customers over the horizon, eight typologies
from FATF and Egmont Group typology reports, `flowtrace/sim/typologies.py`):

| typology | what happens |
|---|---|
| structuring | 2-5 "smurfs" pay in cash below the reporting threshold (some just below it, most well below), forward it to a collector who wires it abroad |
| mule fan-in | fraud victims pay 2-6 mule accounts; the mules keep 5-30% and forward the rest within days to a collector, a crypto exchange or the cash machine |
| fan-out | a foreign wire into a shell or mule is dispersed in 1,000-7,000 amounts to many recipients |
| round-tripping | money circulates through 3-5 companies (sometimes via a foreign one) and comes back, each hop keeping a small fee |
| scatter-gather | one source splits money over 4-10 mules who all pass it to the same destination |
| layering chain | 4-7 hops through shells and mules, split and recombined, then out |
| shell trade | a newly opened company receives round-amount "invoice" payments from abroad and pays them on |
| cash commingling | a restaurant or shop pays in illicit cash on top of its own takings and moves the surplus out weekly |

The simulator is deliberately not generous to the detector:

* two thirds of mules are **recruited existing customers**, who keep their salary, rent
  and card spending; one third are new accounts;
* mules keep a random cut, forward with random delays, and sometimes split payments;
* shell companies declare a plausible turnover at onboarding and run some cover
  activity (a payroll for 0-3 people, rent, small invoices);
* scheme sizes are drawn from a wide distribution (median about 30,000, from a few
  thousand to several hundred thousand);
* every legitimate segment above contains customers who trip one or more of the rules.

An earlier version of the simulator (bigger, faster schemes; fewer legitimate edge
cases) let the model reach 0.92 average precision and catch every scheme. The current
calibration was set on development seed 0 before any held-out bank was generated.

## 3. Monitoring calendar

Monitoring runs weekly. Features for week *w* use only transactions up to the last day of
week *w*. The 35 weeks are split in time, never at random:

| weeks | use |
|---|---|
| 0-8 | burn-in: history for the trailing windows only |
| 9-22 | training |
| 23-26 | validation (early stopping) |
| 27-34 | test: every number in the README |

A row is an *account-week* with any cash, transfer or wire activity (about 220,000 rows
per bank). Its label is 1 if the account moved laundered money that week (0.3-0.5% of
rows).

## 4. Features

All trailing-window quantities come from a dense `accounts × days` panel
(`flowtrace/features/panel.py`). A window sum is a difference of cumulative sums, so any
window at any week costs one subtraction.

**Behaviour** (`features/behaviour.py`), each answering an investigator's question:

* *More than usual?* Volume this week against the previous eight weeks (`in_vs_history`).
* *More than declared?* 28-day turnover against the KYC-declared monthly turnover.
* *More than peers?* Robust z-score (median/MAD) of volume within segment and week.
* *Does money stay?* Flow-through (min(in, out) / max(in, out)) and **quick-out**: the
  share of inflow that leaves within three days. Quick-out matches each day's outflow
  against a FIFO buffer of the last three days' inflow, which measures pass-through
  without tracing individual transactions.
* *Is there a life behind the account?* The share of card spending in outflow.
* *Cash?* Deposits just below the reporting threshold, cash share of inflow and its
  change against the previous two months (commingling shows up as a rising share).
* *Where?* Wire volume involving high-risk jurisdictions, round amounts, transfers to
  crypto-asset exchanges.
* *Who?* Distinct counterparties per week and per 28 days, counterparties never seen
  before, inflow from accounts opened in the last 90 days.

**Network** (`features/network.py`), on transfers and wires of 1,000 or more:

* **Temporal cycles.** A cycle `u → v → … → u` counts if every hop happens no earlier
  than the previous one and at most 7 days later, and carries 75-102% of the previous
  hop's amount. Because hops are time-ordered, a depth-first search from each edge finds
  each cycle instance exactly once, from its first edge. This rejects most of the
  2-cycles that friends' loans and repayments create.
* **Scatter-gather.** Two-hop relays `s → i → k` where `i` passes 80-102% of the amount
  on within 4 days. The self-join is done on `(intermediate, day)` keys with a lag offset,
  so high-volume accounts do not blow up the join. For each `(s, k)` the number of
  distinct relaying intermediates is counted; each account gets the largest count it
  takes part in as source, destination or intermediate.
* **Neighbourhood.** Flow-weighted mean and maximum, over the account's internal
  counterparties in the last four weeks, of their quick-out ratio and of whether they are
  new accounts.

## 5. Detectors

**Scenario rules** (`flowtrace/rules`). Ten threshold scenarios of the kind found in
commercial monitoring systems (structuring, rapid movement, high-risk geography,
fan-in/out, activity against profile, large cash, round amounts, new account high value,
crypto), with separate personal and business thresholds. Thresholds use common
industry values and were **not tuned** on the simulated data: the rule set plays the
role of the system already in production. The queue is ordered by the number of
scenarios hit, then by volume, as alert queues commonly are.

**Isolation forest.** Unsupervised anomaly detection on the same features: what a bank
gets without labels.

**Supervised model** (`flowtrace/model/detector.py`). LightGBM, early-stopped on the
validation weeks.

* *Stage 1* uses the behavioural and network features.
* *Stage 2* (network propagation) adds the flow-weighted mean and maximum of the stage-1
  score over the account's internal counterparties. The stage-1 scores used to build
  stage-2 *training* features are out-of-fold, with folds grouped by account, so stage 2
  never learns from a score that saw its own label.

**Reason codes** (`flowtrace/model/explain.py`). Every alert carries its three strongest
positive TreeSHAP contributions, rendered as sentences that quote the account's own
numbers ("inflow this week is 51x its usual weekly level"). The contributions add up
exactly to the model's log-odds (tested).

## 6. Evaluation

### 6.1 The queue

Every detector fills the same queue: at most 30 alerts a week (about 1% of customers a
month), highest score first. An alerted account is not alerted again for 4 weeks
(*hibernation*: its case is already with an investigator). Rules only alert on rows with
at least one scenario hit. Alerts in the same week whose accounts exchanged money in the
last four weeks are grouped into one case (`triage/queue.py`).

### 6.2 Metrics

* **Schemes detected**: a scheme active in the test weeks counts as detected if any of its
  accounts is alerted between the start of its laundering and 14 days after its last
  laundering transaction. An alert before the account starts laundering does not count.
* **Value detected**: the share of laundered money in detected schemes.
* **Account recall**: the share of a scheme's accounts that are alerted. This matters
  because each missed mule is an account left open.
* **Alert precision**: the share of alerts on an account that was laundering at the time.
  At a fixed volume this is capped by how many laundering accounts there are.
* **Delay**: days from the start of a scheme to its first alert.
* **Average precision** over test account-weeks, for completeness.

Results are pooled over eight simulated banks (seeds 100-107). Development and
calibration used seed 0 only; seeds 100-107 were first generated after the experiment code
was finished. Confidence intervals on pooled rates are Wilson intervals; curves show the
mean over banks ± 1.96 standard errors.

### 6.3 Experiments

* **E1 Benchmark.** All detectors at capacity, plus capacity curves from 10 to 120
  alerts a week, plus the rule set with every hit alerted.
* **E2 Leave one typology out.** For each typology, its training positives are relabelled
  as negatives (an unknown scheme *is* a negative in a bank's data) and the stage-1 model is
  retrained, then scored on that typology in the test weeks.
* **E3 Label bias.** The stage-1 model is trained on (a) every laundering account-week,
  (b) only the schemes the capped rule queue detected during the training and
  validation weeks, with all their accounts labelled (an investigation uncovers the
  network), and (c) the same number of schemes, picked at random. (b) against (c)
  separates the cost of biased labels from the cost of fewer labels.
* **E4 Ablation.** Each feature family is removed in turn from the stage-1 model.

E2-E4 use the stage-1 model so that the 8 × 8 retrainings of E2 fit in a laptop run.

## 7. Design decisions

* **Account-weeks, not transactions.** Investigators review accounts, and laundering is
  a pattern over many transactions. Scoring transactions one by one gives each mule
  payment the same evidence as a single salary.
* **Weekly batches.** Daily scoring would shorten delays by a few days but changes none of
  the comparisons. Weekly windows keep the panel and the experiments fast.
* **Gradient boosting rather than a graph neural network.** With hand-built network
  features and one propagation step, boosting is fast, works at this label rate, and
  gives exact per-feature attributions that can go into an alert narrative. A GNN is a
  reasonable next step but is harder to explain to an investigator or a model validator.
* **Equal capacity everywhere.** Comparing a detector at its "best F1 threshold" against
  rules at theirs says nothing a bank can act on.
* **Hibernation.** Without it the same obvious account is alerted every week, and a
  detector looks better the more it repeats itself.
