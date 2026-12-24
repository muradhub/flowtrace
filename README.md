# flowtrace

**Transaction monitoring for anti-money laundering.** A bank's investigators can review a
fixed number of alerts each week. flowtrace compares the scenario rules banks run today
with a network-aware machine-learning detector *at that capacity*: same alert volume,
same weeks, same simulated banks. It also tests the two ways such a model fails in
practice: laundering schemes it has never seen, and labels that come from the rules
themselves.

![CI](https://github.com/muradhub/flowtrace/actions/workflows/ci.yml/badge.svg)

<p align="center">
  <img src="docs/figures/example_case.png" width="640" alt="Money-flow graph of a case raised by the model: fraud victims pay five mule accounts, which forward the money to one collector, which sends it to crypto-asset exchanges abroad">
</p>
<p align="center"><sub>A case the model raised in the first held-out bank, as the investigator receives it
(<a href="docs/example_case/">full case file</a>). About 25 fraud victims (left) pay five mule accounts, which keep a cut and
forward the rest to a collector, which sends it on to crypto-asset exchanges abroad. All six alerted accounts belong to
the same mule network; the queue grouped them into one case because they exchanged money.</sub></p>

## Why this problem

Banks are required to monitor transactions and report suspicious activity. Most do it
with threshold rules ("cash deposits just under the reporting limit", "money in and out
within a week"), and most of those alerts are false: honest customers do the same
things on paper. Payroll fans out, landlords collect many rents, wholesalers forward
money to suppliers within days, migrants wire money to high-risk countries. Meanwhile
money mules recruited from ordinary customers keep their salary, rent and card spending
and move laundered money between them.

Three facts decide whether a better detector matters to a bank:

- **Capacity is fixed.** Detectors fill a weekly queue; they are not run at a threshold.
  Every comparison here is at the same number of alerts.
- **Laundering is a network.** A mule looks like a student who received and forwarded
  some money. Eight students who received money from the same company on the same day
  and all forwarded it to the same new account do not.
- **Labels come from the rules.** The laundering a bank knows about is what its
  investigators found in rule alerts. A model trained on that learns what the rules
  already see.

## What is in here

| | |
|---|---|
| **Simulated bank** | 10,000 customers (≈12,000 accounts) in nine segments over 35 weeks, ≈2.5 M transactions: salaries, rent, card spending, cash, P2P, savings, crypto, remittances, cash businesses, wholesalers, corporates. Honest customers include the patterns rules flag. ([method §2](docs/method.md#2-the-simulated-bank)) |
| **Laundering** | Eight typologies from FATF/Egmont reports (structuring, mule fan-in, fan-out, round-tripping, scatter-gather, layering chains, shell-company trade, cash commingling), with scheme-level ground truth. Two thirds of mules are recruited existing customers. |
| **Scenario rules** | Ten production-style rules with personal and business thresholds, not tuned on the data: the system a bank already has. |
| **Features** | 50 per account-week: activity against own history, KYC profile and peers; pass-through ("quick-out"); cash near the threshold; high-risk jurisdictions; new counterparties; **temporal cycles**, **scatter-gather relays** and neighbourhood features from the transaction graph. |
| **Detector** | Two-stage LightGBM: stage 2 adds the risk of each account's counterparties, from out-of-fold stage-1 scores. Isolation forest as the no-label baseline. |
| **Investigator output** | A weekly queue with capacity and hibernation, alerts grouped into cases, three plain-language reason codes per alert from exact TreeSHAP contributions, Markdown case files with money-flow graphs. |
| **Evaluation** | Schemes detected, money detected, mule accounts alerted, alert precision and delay at fixed capacity; eight held-out banks; leave-one-typology-out; label bias; feature ablations; a [model card](docs/model_card.md) in model-risk format. 24 tests in CI. |

## Results

All numbers come from eight simulated banks (seeds 100-107) generated after the code was
frozen; development used seed 0 only. Each bank is trained on weeks 9-22, early-stopped
on weeks 23-26 and tested on weeks 27-34, with 232 laundering schemes active in the test
weeks in total. Every detector fills the same queue of **30 alerts a week** with a 4-week
hibernation. Full tables: [`results/summary.md`](results/summary.md).

### E1: the same investigators, 2.6 times the schemes

| detector | alerts/week | schemes detected (95% CI) | laundered value in detected schemes | laundering accounts alerted | alerts on laundering accounts | median delay |
|---|---|---|---|---|---|---|
| Scenario rules, every hit alerted | 278 | 87% (82-90) | 96% | 51% | 3% | 5 days |
| Scenario rules | 30 | 38% (32-45) | 70% | 13% | 7% | 10 days |
| Isolation forest | 30 | 34% (28-40) | 37% | 13% | 6% | 10 days |
| GBM | 30 | **99%** (96-100) | 100% | 86% | 44% | 4 days |
| GBM + network propagation | 30 | 97% (94-99) | 98% | **88%** | **45%** | 5 days |

<p align="center"><img src="docs/figures/capacity_curve.png" width="900" alt="Share of schemes detected and share of alerts on laundering accounts against alerts per week, for each detector"></p>

- **The rules need nine times the team to work their output.** Alerting every rule hit
  takes 278 alerts a week, of which 3% are on laundering accounts. That is in line
  with the false-positive rates banks report. Capped at what the team can work, the
  rules find 38% of schemes. They do find the big ones: those schemes carry 70% of the
  laundered money.
- **At the same 30 alerts the model finds 99% of schemes and 86% of the mule accounts
  in them,** usually within the week the scheme starts. Its lead over the rules holds
  in every bank (+61 points, Wilcoxon p = 0.008 over 8 banks), and with 10 alerts a week
  it still finds 87%.
- **Anomaly detection is not a shortcut.** Without labels, the isolation forest does no
  better than the rules at capacity. It does overtake them from 50 alerts a week, where it
  can afford to show everything unusual.
- **Network propagation finds more of each network, not more networks.** Adding the
  counterparties' risk raises average precision (0.85 → 0.89) and the share of mule
  accounts alerted, but spends capacity on accounts in networks already found. Scheme
  detection does not improve (−1.1 points, not significant). Which one a bank wants
  depends on whether it measures cases found or accounts closed.

<p align="center"><img src="docs/figures/typology_detection.png" width="900" alt="Share of schemes detected at capacity, by typology and detector"></p>

The rules are strong where a threshold describes the typology: shell-company trade
(88%: round wires with high-risk jurisdictions) and structuring (59%). They are blind
where the pattern only shows against the customer's own history or network:
commingled cash (0%), mule fan-in (20%), fan-out (23%) and scatter-gather (26%).

### E2: a scheme the model has never seen

Criminals change methods, and a supervised model only knows the cases it was trained
on. For each typology, the model was retrained with that typology's training positives
relabelled as negatives (which is what an unknown scheme is in a bank's data):

<p align="center"><img src="docs/figures/unseen_typologies.png" width="900" alt="Share of schemes detected per typology: rules, isolation forest, the model trained with all labels and the model that never saw the typology"></p>

- Over all typologies, detection falls from 99% to **72%**, still far above the rules
  (38%). The behavioural and network features carry over to schemes that move money
  in similar ways: fan-out, layering and scatter-gather stay above 90%.
- **Cash commingling falls to 0%.** A restaurant paying in more cash than it takes looks
  like a good month unless the model has been taught otherwise, and the rules catch
  none either. Mule fan-in (63%), shell trade (74%) and structuring (75%) also lose
  most of their margin; for shell trade the unlabelled model is worse than the rules.
- So the model complements the rules and typology reviews; it does not replace them.

### E3: training on what the rules found

A bank's labels are its closed investigations, which come from rule alerts. Over the
training and validation weeks the capped rules found 27 of 67 schemes. The model was
trained three ways:

<p align="center"><img src="docs/figures/label_bias.png" width="900" alt="Schemes detected, accounts alerted and cash commingling schemes detected, for models trained on all laundering, on a random subset of schemes and on the schemes the rules found"></p>

- Most of the loss comes from **having fewer labels**: 99% → 90% of schemes with a
  random 27 of the 67 schemes.
- Labels from the rules lose a little more overall (87%, 70% of mule accounts against
  75%; not significant over 8 banks). The loss sits in the rules' blind spot:
  **cash commingling drops to 30%, against 67% with the same number of random labels.**
  The model inherits the rules' blind spot, because the rules never produce a
  commingling case to learn from.
- The practical answer is in the [model card](docs/model_card.md): keep investigating a
  sample of accounts *below* the queue cut-off, and label whole networks rather than
  the alerted account.

### E4: what the model relies on

Removing one feature family at a time (stage-1 model, average precision 0.851 with
everything):

| removed | average precision | schemes detected |
|---|---|---|
| counterparty novelty (new counterparties, money from new accounts) | 0.817 (−0.035) | 98% |
| network structure (cycles, scatter-gather, neighbours) | 0.828 (−0.023) | 98% |
| own history (volume and cash share against the last two months) | 0.833 (−0.018) | 98% |
| KYC profile, flow shape, cash, peer groups | 0.843-0.847 (each < −0.01) | 98-99% |

No single family is indispensable: the signals overlap, which is what makes the model
hard to evade by changing one behaviour. *Who* an account deals with matters most, and
*how* money moves around it next. Per-alert explanations come from TreeSHAP; global
importance is in the [model card](docs/model_card.md).

### Weekly case grouping performance

FlowTrace groups links by week once before matching them to alerted accounts. In a local run
with 1.05 million synthetic links and 2,800 alerts across 35 weeks, median case grouping time
over five runs fell from 2.12 s to 249 ms (8.5× faster). Case assignments and IDs matched the
previous implementation. The measurement covers case grouping after alerts have been selected.

## Quick start

```bash
pip install -e ".[dev]"

flowtrace simulate --seed 0 --out data/bank          # ≈30 s, 2.5 M transactions
flowtrace monitor --bank data/bank --out out         # train, alert on the test weeks, write case files
pytest -q
```

`flowtrace monitor` prints the model against the rules at the same capacity and writes
`out/alerts.csv` (one row per alert, with case id and reason codes) and the largest
cases to `out/cases/`.

To reproduce every number and figure:

```bash
python -m experiments.run_all          # E1-E4 on seeds 100-107, ≈6 min per bank
python -m experiments.case_study       # model card statistics and the example case
python -m experiments.figures          # docs/figures/
python -m experiments.summarise        # results/summary.md
```

Banks are simulated once and cached in `.cache/`. `run_all --seeds 103` runs one bank and
merges it into the existing CSV files, which keeps memory to one bank at a time.

## Repository layout

```
flowtrace/
  sim/          population, legitimate behaviour, laundering typologies, ledger assembly
  features/     daily panel and trailing windows, behavioural features, network features
  rules/        scenario rules
  model/        two-stage detector, isolation forest baseline, reason codes
  triage/       weekly alert queue, case grouping
  evaluation/   capacity-constrained metrics
  report/       case files and money-flow graphs
  pipeline.py   one study: bank, features, calendar
  cli.py
experiments/    E1-E4, figures, summary tables, case study
results/        CSV results, logs, summary.md, model_card.json
docs/           method.md, model_card.md, figures/, example_case/
tests/
```

## Limitations

- **The data is simulated.** No public dataset has confirmed laundering, customer
  segments, KYC profiles and scheme-level truth together, so the bank is simulated.
  Laundering in the simulator separates from honest activity more cleanly than in a real
  bank, so the model's absolute numbers are optimistic. An earlier calibration let it
  catch everything; the current one was fixed on a development seed before the held-out
  banks were generated, and it still mostly does at 30 alerts a week. The parts that
  should carry over are the comparisons at equal capacity, the per-typology picture, and
  the two failure modes in E2 and E3.
- **Weekly batch scoring** in a 35-week window. Daily scoring would shorten delays by a
  few days.
- **Rules are generic.** A bank's own rules are tuned to its customers and would do
  better than these at the same volume, though they would not change the label-bias
  argument.
- **No graph neural network.** Hand-built network features plus one propagation step
  keep the model fast and every alert explainable. A GNN is the natural next comparison.
- **Fairness is not evaluated.** Segment, account age and KYC rating are inputs; the
  [model card](docs/model_card.md) lists what a bank would need to test before use.

## References

- FATF, *Money Laundering and Terrorist Financing Typologies* reports; Egmont Group, *FIU typology cases*.
- FATF (2021), *Opportunities and Challenges of New Technologies for AML/CFT*.
- Altman et al. (2023), *Realistic Synthetic Financial Transactions for Anti-Money Laundering Models*, NeurIPS Datasets and Benchmarks.
- Weber et al. (2019), *Anti-Money Laundering in Bitcoin: Experimenting with Graph Convolutional Networks for Financial Forensics*, KDD Workshop on Anomaly Detection in Finance.
- Lundberg et al. (2020), *From local explanations to global understanding with explainable AI for trees*, Nature Machine Intelligence.
- Board of Governors of the Federal Reserve System, *SR 11-7: Guidance on Model Risk Management* (2011).

## License

MIT
