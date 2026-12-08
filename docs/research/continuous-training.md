# Continuously trained admission policies: research design

Working title: *Static Gates, Moving Loads: Continuously Trained Admission Control for LLM Serving* (paper P1).

Status: **design, not results.** Nothing in this document is a measured result. Every result cell
below is empty until a result bundle fills it. Status of each step lives on the GitHub issue
board, not here (see `.claude/skills/admitperf-spec`).

---

## 0. TL;DR

- **Question.** Does retraining the admission *decision maker* on a regular schedule, from the
  outcomes of its own past decisions, give better admission decisions than the same decision maker
  frozen, or a hard-coded rule?
- **Two kinds of learned decision maker.** Traditional ML models (logistic regression, gradient-boosted
  trees) and typed decision models (Laya, pplx-decider, Liquid d1, Jev style). Each is tested frozen and
  continuously trained.
- **Five policy families.** F1 hard-coded, F2 ML trained once, F3 typed decision model frozen,
  F4 ML continuously trained, F5 typed decision model continuously trained.
- **Tested across** data kinds (one-shot, multi-turn, agent sessions), load profiles, and architecture
  profiles, with hard and soft SLOs, and scored on goodput (primary) plus precision, recall, F1 and others.
- **Everything is built in AdmitPerf**, so the result is a reusable admission-gate library, not
  one-off paper code.
- **"No gain" is an acceptable answer.** If F4 matches F2 and F5 matches F3 under drift, that is the finding.

---

## 1. Background

### 1.1 Signals versus decisions

Admission control has two layers. They are kept apart throughout this design.

1. **Signal layer.** The serving stack produces signals: KV-cache use, queue depth, running requests,
   prefix-cache hits. Predictors can turn those into more signals, such as predicted TTFT and TPOT.
2. **Decision layer.** A decision maker reads the signals plus the request (tier, prompt length, SLO)
   and returns admit, defer or reject.

This research is about the **decision layer**. Signals, including learned latency predictors, are inputs
shared by every arm.

### 1.2 What llm-d does (checked against `llm-d/llm-d-router` main, 2026-12-08)

- An XGBoost latency predictor is retrained online on completed requests
  (`LATENCY_RETRAINING_INTERVAL_SEC`, default 10 s, per the
  [predicted-latency guide](https://llm-d.ai/docs/well-lit-paths/foundations/predicted-latency)). It predicts
  TTFT and TPOT per endpoint. It is a **signal**, used mainly for routing.
- The admission decision, `latency-slo-admitter` (beta, opt-in,
  `pkg/epp/framework/plugins/requesthandling/admitter/latencyslo`), is a **fixed hand-written rule**:
  a sheddable request (priority < 0) is rejected only if no endpoint has a prediction within SLO, no
  endpoint is idle, and no endpoint is below 2% KV use. Priority >= 0 is never rejected.
- So llm-d is continuously trained signals feeding a static decision. It is **not** a continuously
  trained admission policy. In this design its predictor is an optional input signal, and its admitter
  is one of the F1 hard-coded baselines.

### 1.3 What AdmitDM does (Parv17k/admitdm, Preprint v1, 2026-12-01)

- A typed decision model evaluates an operator's plain-English admission policy against a typed request
  state, behind a deterministic Tier-0 guard and a timeout fallback.
- Ground truth is **what the policy says** (two executable oracles), not whether the request met its SLO.
- Models are never trained on outcomes. The distilled mode trains a gradient-boosted tree on decision-model
  labels, and is retrained only when the policy text changes.
- Serving results come from a one-replica simulator. Laya was excluded for its ~512-token input limit.

P1 builds on AdmitDM rather than overlapping with it: AdmitDM's frozen typed decision model is the F3
arm, and P1 adds the outcome-driven training loop (F5). See open decision O2.

### 1.4 Prior art that shapes the design

| Work | What it shows | Why it matters here |
|---|---|---|
| llm-d latency predictor + admitter | online-trained signal, fixed decision rule | F1 baseline and optional input signal |
| AdmitDM | typed decision model as policy evaluator, frozen | F3 arm; P1 adds the loop |
| Puffer / Fugu, Memento ([2405.10290](https://arxiv.org/abs/2405.10290)) | ~900 days of daily retraining: +0.17% image quality, -4.17% stall time vs never retrained | retraining can give little; "no gain" is plausible |
| When to Retrain ([2608.19488](https://arxiv.org/abs/2608.19488)) | with per-sample updates no schedule mattered; without them periodic beat drift-triggered | cadence is an empirical variable |
| Sayer, Harvesting Randomness | logging propensities makes refused-request outcomes learnable | probes with logged `p_admit` |
| DIO, trusted floors, Lodestar | calibrated / guarded learned admission and routing | promotion gate and guard design |

Gaps found in the scan (not proof that none exists): no study we found compares hard-coded vs frozen vs
continuously trained *decision makers* for LLM admission, for either traditional ML or typed decision models.

---

## 2. Problem statement

### 2.1 Research questions

- **RQ1.** For traditional ML decision makers, does continuous training beat the same model trained once
  (F4 vs F2), and beat the best hard-coded rule (F4 vs F1)?
- **RQ2.** The same for typed decision models (F5 vs F3, F5 vs F1).
- **RQ3.** Under which load profiles and architecture profiles does any gain appear, and how often must the
  model be retrained to get it?
- **RQ4.** How much does learning only from admitted requests hurt, and how much do probes fix it?
- **RQ5.** What does each family cost to run (decision latency, training cost, GPU need)?

### 2.2 Hypotheses (fixed before the runs)

- **H1.** Under steady load, continuous training gives no gain over trained-once.
- **H2.** Under drift that changes the state-to-outcome link (output length 4x, tier-mix shift), continuous
  training gains, and the needed cadence tracks how fast the drift happens.
- **H3.** Under drift into states never seen (replica loss, agent surge), retraining on admitted-only logs
  does not help; probes do.
- **H4.** Typed decision models and traditional ML differ in the size of the gain, not only its sign. No
  direction is assumed.

### 2.3 Non-claims

- Not "learning beats static" in general.
- Not that llm-d's predictor or AdmitDM are wrong; they are inputs and baselines.
- No result from the simulator is reported as a GPU result, and no number appears without a bundle.

---

## 3. Decisions log

Agreed with Harshul in the P1 session (2026-12-08) unless marked otherwise.

| # | Decision |
|---|---|
| D1 | Study the **decision maker**, not the signal producer. Learned predictors (llm-d XGBoost) are inputs. |
| D2 | Five policy families F1-F5 (section 5). |
| D3 | Must not overlap the decision-model scan / AdmitDM work; build on top of it. |
| D4 | All library code goes into AdmitPerf, so it becomes a reusable admission-gate library. |
| D5 | Data covers one-shot requests, multi-turn conversations and agent sessions (section 6). |
| D6 | Several load profiles (section 7) and several architecture profiles (section 8). |
| D7 | Every analysis is repeated per architecture profile. |
| D8 | Hard and soft SLOs per tier (section 9). |
| D9 | Scores include goodput plus precision, recall, F1/F-beta and others, per load x family x architecture x tier (section 10). Goodput is primary. |
| D10 | Simulator, replay and real-GPU evidence are kept strictly separate. |
| D11 | CPU first; any paid Lambda run needs explicit approval of a cost quote; $50 hard cap with an auto-teardown watchdog. |
| D12 | Kill rule: if continuous training never beats trained-once under drift, that is the finding. |
| D13 | Learning lives in a control plane that emits versioned artifacts; the request path only runs the installed artifact. |
| D14 | Titles are statements, never questions. |
| D15 | No merge without Harshul's instruction. |

---

## 4. Solution: architecture

The diagrams follow C4 levels (context, container, component, dynamic). They render on GitHub.

### 4.1 System context

```mermaid
flowchart LR
  op["Operator<br/>(person)<br/>sets policy text, tiers, SLOs"]
  cl["Clients<br/>(people / agents)<br/>send requests"]
  ap["AdmitPerf admission gate<br/>[system]<br/>decides admit / defer / reject,<br/>learns from outcomes"]
  eng["Serving stack<br/>[external: vLLM, llm-d, Dodona]<br/>runs admitted requests, emits signals"]
  dm["Typed decision model runtime<br/>[external: Laya / pplx-decider-flash]<br/>scores typed options"]
  op --> ap
  cl --> ap
  ap -->|admitted requests| eng
  eng -->|signals, TTFT/TPOT outcomes| ap
  ap -->|typed state + policy| dm
  dm -->|option probabilities| ap
```

### 4.2 Containers

```mermaid
flowchart LR
  subgraph AP["AdmitPerf"]
    gate["Gate / request path<br/>[admitperf.core + policies]<br/>reads signals, runs installed artifact,<br/>logs decision + p_admit + artifact version"]
    log["Decision + outcome log<br/>[JSONL bundles]"]
    cp["Control plane<br/>[admitperf.learn]<br/>builds datasets, trains, evaluates, promotes"]
    store["Artifact store<br/>[versioned, immutable]"]
    sim["Simulator + matrix runner<br/>[admitperf.sim]<br/>workloads, architecture profiles, scoring"]
  end
  eng["Serving stack / simulated engine"]
  gate -->|admitted requests| eng
  gate -->|decisions| log
  eng -->|outcomes| log
  log --> cp
  cp -->|new artifact| store
  store -->|install| gate
  sim --> gate
  sim --> eng
```

### 4.3 Components of the control plane

```mermaid
flowchart LR
  sch["Scheduler<br/>retrain cadence: never / once / hour / 5 min / 30 s"]
  ds["Dataset builder<br/>admitted rows + probe rows,<br/>inverse-propensity weights"]
  tr_ml["ML trainer<br/>logistic, gradient-boosted tree"]
  tr_dm["Typed DM fine-tuner<br/>(F5 only)"]
  ev["Evaluator<br/>held-out window, calibration, support check"]
  pg["Promotion gate<br/>beat incumbent's lower bound,<br/>not admit-all / reject-all"]
  pr["Probe setting<br/>share of refusals admitted anyway"]
  st["Artifact store"]
  sch --> ds --> tr_ml --> ev
  ds --> tr_dm --> ev
  ev --> pg --> st
  pr -.-> ds
```

### 4.4 One decision and one retrain (dynamic)

```mermaid
sequenceDiagram
  participant R as Request
  participant G as Gate (installed artifact)
  participant E as Engine
  participant L as Log
  participant C as Control plane
  R->>G: arrive (tier, prompt, SLO)
  G->>G: read signals, run artifact (guard first)
  G->>L: decision, p_admit, artifact version
  G->>E: admitted request (or probe)
  E->>L: TTFT, TPOT, hard/soft SLO met
  C->>L: read window (on schedule)
  C->>C: build data, train, evaluate, promote
  C->>G: install new artifact version
```

### 4.5 Fixed rules of the architecture

- The request path never trains. It runs one installed, versioned artifact
  (`admitperf.core.artifact`, branch `feat/learned-risk`).
- `admitperf.core` stays standard-library only; `core` and `policies` import no network client
  (`tests/test_layering.py`). A typed decision model therefore cannot be called over HTTP from a policy;
  see open decision O4.
- Hard policy rules (security, residency, AdmitDM's Tier-0 guard) stay deterministic and run before any
  learned decision maker, so learning cannot override them.
- Every decision logs its propensity (`p_admit`), so refused-request outcomes can be estimated from probes.

---

## 5. Policy families

| Family | Members | Exists today | To build |
|---|---|---|---|
| F1 Hard-coded | `kv_threshold`, `queue_depth`, `dual_gate` (main); AIMD/Vegas one-limit controller; llm-d `latency-slo-admitter` port | first three on `main` | AIMD port, llm-d admitter port |
| F2 ML trained once | logistic `learned_risk`; gradient-boosted tree | `learned_risk` on `feat/learned-risk` | tree model |
| F3 Typed DM, frozen | AdmitDM-style guard + typed DM + fallback, open-weight model | in AdmitDM, not AdmitPerf | port (O2, O4) |
| F4 ML, continuously trained | F2 models under the retrain scheduler | trainer, probes, promotion on `feat/learned-risk`; no mid-run hook | mid-run retrain hook, scheduler |
| F5 Typed DM, continuously trained | F3 under the scheduler, fine-tuned on logged outcomes | none | fine-tuner, labels (O5) |

Retrain cadences for F4 and F5: never (= F2/F3), once, hourly, every 5 minutes, every 30 seconds
(simulated time). F4 and F5 each run with and without a 5% probe share.

All families read the same signals: KV committed, prompt share, KV pressure, queue depth, running
requests, and optionally a predicted TTFT/TPOT signal (llm-d style).

Additional reference bar (analysis only, not deployable): hindsight-best static threshold per cell.

Ports of published policies follow the fidelity rule in `CONTRIBUTING.md`: a class is named after a
published system only if the port can be defended line by line, and ships the mechanism, not its tuned
thresholds.

---

## 6. Data

| Kind | Source | License | Status in AdmitPerf |
|---|---|---|---|
| One-shot | Azure LLM Inference Trace 2024 (1 week, conv + code) | CC-BY 4.0 | JSONL reader exists (`sim/trace.py`); loader new |
| One-shot | BurstGPT v2.0 | CC-BY 4.0 | loader new |
| Multi-turn | Mooncake FAST'25 conversation trace (prefix hash blocks) | Apache-2.0 repo; confirm data terms | loader + session model new |
| Agent sessions | GitHub Copilot coding-agent traces 2026 | CC-BY 4.0 | loader + session model new |
| Daily load curve | Azure 2024 per-minute arrival rate | CC-BY 4.0 | new |
| Output-length shift (real) | Alibaba ServeGen (named in the original P1 brief) | to check | not yet located or checked; loader new |
| Real outcomes | our L40S replay logs (vLLM 0.32.0 + Qwen3-8B, `AdmitPerf/admission-control-replay`) | ours | on Modal; to pull |

Source descriptions and licenses are taken from AdmitDM `docs/data_sources.md` and must be re-checked
when the loaders are written. Tier, tenant and SLO class are not in any public trace and are assigned
synthetically; their distribution is stated in each manifest.

---

## 7. Load profiles

All loads are stated relative to measured capacity for that architecture profile (see section 11).

| Profile | Shape | Exists in `admitperf.sim.scenario` (`feat/learned-risk`) |
|---|---|---|
| Steady | 0.5x, 0.8x, 1.0x, 1.2x, 1.5x capacity | `steady` |
| Daily cycle | Azure week, compressed | new |
| Burst | short 2-3x spikes | `burst` |
| Output-length shift | outputs 4x longer (synthetic), and the ServeGen shift (real) | `length_shift` (synthetic only) |
| Drift speed / size sweep | the same shifts applied over 1 min, 10 min, 1 h, and at 2x / 4x size | new |
| Tier-mix shift | interactive share changes | `tier_mix` |
| Agent-session surge | long-context agent sessions arrive | new |
| Multi-turn conversations | sessions with shared prefixes | new |
| Replica loss / add | capacity drops, then returns | `replica_loss`, `replica_add` |

---

## 8. Architecture profiles

| Profile | Simulator | Real GPU |
|---|---|---|
| A1 one replica | exists | L40S replay setup |
| A2 N replicas pooled | exists (fluid pool, no routing) | Dodona `main`: 2 data-parallel replicas |
| A3 N replicas with a router | new: per-replica routing | Dodona gateway |
| A4 prefix-cache aware | new: prefix cache (not modelled today, see `sim/engine.py`) | vLLM prefix caching |
| A5 tensor parallel | A1 with a different cost model | Dodona `runpod-tp-cluster` branch |

Prefill/decode disaggregation is out of scope unless added later (O6). Within the $50 budget, the GPU
check covers about two profiles (A1, A2); other profiles are marked "simulator only" in GPU tables.

---

## 9. SLOs

Each tier has a soft target and a hard deadline. Values are **starting values, to be checked against
MLPerf before they are locked** (O7).

| Tier | Soft target | Hard deadline |
|---|---|---|
| Interactive | TTFT 450 ms, TPOT 40 ms | about 2x the target, or client abandonment |
| Standard | TTFT 2 s, TPOT 200 ms | client abandonment (AdmitPerf `abandon_s`, default 30 s) |
| Batch | completion deadline (minutes) | the same deadline |

- Hard SLO: pass/fail; a miss is wasted work and earns no goodput.
- Soft SLO: partial credit, falling linearly from 1 at the target to 0 at the hard deadline.
- Policies receive each request's tier and SLO targets as input.
- AdmitPerf scores a single `hold_limit_s` today; per-tier hard and soft scoring is new (step 1).

---

## 10. Scoring

### 10.1 Primary score

Per-tier **hard goodput** relative to the best F1 policy in the same cell. Fixed before the runs.

### 10.2 Secondary scores

- Soft goodput (sum of partial credit).
- Per-decision classification, label = "would meet the hard SLO if admitted":

| | Would meet SLO | Would miss SLO |
|---|---|---|
| Admitted | TP (goodput) | FP (wasted work) |
| Refused | FN (lost goodput) | TN (correct refusal) |

  Precision, recall, F1 and F-beta (operator-weighted). A second copy uses the soft target as the label.
- AUROC and PR-AUC (families with a score, F2-F5).
- Calibration: Brier score, expected calibration error; error inside vs outside training support.
- Refusal rate, wasted work, TTFT/TPOT percentiles, recovery time after a change.
- Policy agreement with the operator policy (typed decision models, AdmitDM's metric).
- Bad promotions, rollbacks, probe cost.

### 10.3 The refused-request counterfactual

- **Simulator:** fork the run at a refusal and admit that request in the copy. A random sample of
  refusals is forked (rate fixed before the runs, O8), giving exact FN/TN estimates for the sample.
- **Real GPU:** only the probe share gives FN/TN, reweighted by inverse propensity. GPU precision is
  exact; GPU recall and F1 are estimates and are marked as such.
- Admitting one request changes later load, so per-decision labels are not independent. This is why
  goodput is primary and classification scores are secondary.

### 10.4 Long table

One row per load profile x family (and cadence, probe setting) x architecture x tier x seed, with every
score as a column. Stored in each bundle. Every table in section 12 is a view of it.

---

## 11. Experiment protocol

Follows `.claude/skills/admitperf-run`.

1. Measure capacity for each architecture profile before any comparison; state loads relative to it.
2. Confirm the engine queue is internal (the gate is not the bottleneck by accident).
3. **Did the signal move?** For every cell, check that each policy's signal reached its threshold. A cell
   where it did not is greyed out, not compared.
4. Five seeds per cell; report mean and 95% CI.
5. Each run writes a bundle: manifest (commit, config, data hashes), summary, decisions, outcomes.
6. Defer and reject are outcomes, not losses; they are scored, not dropped.
7. Simulator, replay and GPU bundles live in separate directories and separate tables.
8. Primary score, SLO values, cadences, probe share and fork rate are fixed before the runs and recorded
   in the manifest.

---

## 12. Result matrix (templates)

### Table 1: which family wins under which load (one copy per architecture profile)

Cell: per-tier hard goodput relative to best F1, mean +/- 95% CI.

| Family | Steady 0.8x | Steady 1.2x | Steady 1.5x | Daily cycle | Burst | Output 4x | Tier-mix | Agent surge | Multi-turn | Replica loss/add |
|---|---|---|---|---|---|---|---|---|---|---|
| F1 best hard-coded | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| F2 ML trained once | | | | | | | | | | |
| F3 typed DM frozen | | | | | | | | | | |
| F4 ML continuous | | | | | | | | | | |
| F5 typed DM continuous | | | | | | | | | | |

### Table 2: gain from continuous training across architectures (drift profiles only)

| Gain | A1 | A2 | A3 | A4 | A5 |
|---|---|---|---|---|---|
| ML (F4 - F2) | | | | | |
| Typed DM (F5 - F3) | | | | | |

### Table 3: retrain cadence vs drift kind (one copy each for ML and typed DM, per architecture)

Cell: gain over trained-once, recovery time, and prediction error (Brier) in the window after the change.
A second copy sweeps drift speed and size (section 7) to show how the needed cadence moves with them.

| Retrain every | Daily cycle | Output 4x | Replica loss | Agent surge |
|---|---|---|---|---|
| Never | 0 | 0 | 0 | 0 |
| Hour | | | | |
| 5 min | | | | |
| 30 s | | | | |

### Table 4: probe ablation (per architecture)

| Arm | Goodput | Error at unseen loads | Bad promotions | Probe cost |
|---|---|---|---|---|
| F4 no probes | | | | |
| F4 5% probes | | | | |
| F5 no probes | | | | |
| F5 5% probes | | | | |

### Table 5: classification scores (per load x family x architecture x tier)

| Family | Precision | Recall | F1 | F-beta | AUROC | Brier | Soft-label F1 |
|---|---|---|---|---|---|---|---|

### Table 6: cost to run (per architecture)

| Family | Decision latency p50/p99 | Training cost per retrain | GPU needed | Policy violations | Wasted work |
|---|---|---|---|---|---|

### Table 7: evidence ledger

| Claim | Simulator bundle | Replay bundle | GPU bundle | Signal moved |
|---|---|---|---|---|

A claim is written in the paper only if its row points to bundles.

---

## 13. Research plan

Each step is one or more AdmitPerf PRs (or, for runs, a bundle set), and gets a GitHub issue with a
"done when".

| Step | Work | Done when | Gate |
|---|---|---|---|
| 0 | This design doc | merged | Harshul approves |
| 1 | Per-tier hard/soft SLO scoring in `sim/result.py`; trace loaders (Azure, BurstGPT); daily-curve profile | tests show a known trace scored by hand matches | - |
| 2 | Simulator: sessions, prefix cache, per-replica routing; Mooncake and Copilot loaders; agent and multi-turn profiles | A3/A4 runs reproduce a hand-computed small case | - |
| 3 | Calibrate simulator against L40S replay logs; capacity table per architecture profile | replay vs sim error reported with its bundle | replay logs pulled from Modal |
| 4 | F1 ports: AIMD/Vegas and llm-d `latency-slo-admitter` | each refuses something under pressure in a test, and its signal crosses its threshold in a sim run | `admitperf-policy` skill |
| 5 | F2/F4: gradient-boosted tree; mid-run retrain hook; scheduler; counterfactual forking | a scheduled retrain installs a new artifact mid-run, logged by version | `feat/learned-risk` merged first |
| 6 | F3/F5: typed DM policy (open-weight, local); fine-tuner; label definition | F3 reproduces AdmitDM agreement on its benchmark subset; F5 retrains mid-run | O2, O4, O5 settled |
| 7 | Matrix runner, long table, liveness check per cell | one full cell end to end with a bundle | - |
| 8 | CPU matrix on A1 and A2, then A3-A5 | all cells have bundles; greyed cells listed | results note sent to Harshul |
| 9 | Real-GPU check on Lambda (A1, A2 subset) | GPU bundles written; watchdog log shows teardown | explicit approval of a cost quote; $50 cap |
| 10 | Paper draft from bundles only | every claim has an evidence-ledger row | Harshul review |

---

## 14. Compute and budget

- All simulator work runs on CPU. Matrix size at full scope is roughly 5 families (plus cadences and probe
  settings) x 10 load profiles x 5 architecture profiles x 5 seeds; cheap on CPU, run A1/A2 first.
- Fine-tuning a typed decision model (F5) probably needs a GPU; cost to be quoted before step 6 runs.
- Real-GPU check: Lambda, $50 hard cap, enforced in code with an auto-teardown watchdog. No paid run
  without explicit approval of a quote.

---

## 15. Kill rules

- F4 approximately equals F2 and F5 approximately equals F3 on every drift column: report
  "continuous training does not help admission here".
- A cell where the signal never moved is excluded from comparison, not reported as "no difference".
- If the simulator cannot be calibrated to the replay logs within a stated error, simulator-only claims
  are reported as such, and the GPU check carries the headline.

---

## 16. Risks and threats to validity

- **Typed DM latency.** About 355 ms per decision through a hosted gateway (AdmitDM's measurement).
  Admission needs milliseconds, so F3/F5 must run locally or be distilled; this is measured in Table 6.
- **Typed DM labels.** AdmitDM labels are "what the policy says"; F5 also needs "did it meet the SLO". The
  guard keeps hard policy rules fixed so outcome learning cannot violate policy (O5).
- **Censored feedback.** Refused requests have no outcome; handled by probes with logged propensities,
  and by forking in the simulator.
- **Simulator fidelity.** Fluid replica pool, no KV blocks, no CPU offload today. Calibrated in step 3.
- **Synthetic attributes.** Tiers, tenants and SLO classes are synthetic.
- **Fast-moving model class.** Typed decision models change quickly; pin open-weight versions.
- **Metric shopping.** Primary score and parameters are fixed before runs (section 11, item 8).

---

## 17. Open decisions

| # | Question | Default if not decided |
|---|---|---|
| O1 | Where paper text, paper-only scripts and cited bundles live. AdmitPerf ignores `experiments/` entirely (`.gitignore`), so committed bundles need either a `.gitignore` change or a separate `AdmitPerf/self-improving-admission` repo | library in AdmitPerf; paper repo created only on approval |
| O2 | Permission to build on and cite the private AdmitDM code; coordination with paper P2 (typed decision models) so F3 does not duplicate it | ask Harshul and the AdmitDM author |
| O3 | Which open-weight typed decision model: Laya (Apache-2.0, ModernBERT 421M) or pplx-decider-flash (Apache-2.0) | check input-length limits and local latency first |
| O4 | How a typed DM runs inside AdmitPerf, given `core`/`policies` may not open sockets: in-process model behind an optional extra, or the host supplies the DM output as a signal | decided in step 6 design |
| O5 | F5 training label: policy agreement, SLO outcome, or both | both, with hard rules kept in the guard |
| O6 | Include prefill/decode disaggregation as an architecture profile | out of scope |
| O7 | Final SLO values per tier, checked against MLPerf | section 9 starting values |
| O8 | Counterfactual fork sampling rate | fixed before step 8 |
| O9 | GPU provider: the P1 budget is on Lambda, while Dodona `main` targets RunPod | port the Dodona bring-up to Lambda, or quote RunPod instead |
| O10 | Overlap with paper P3 (AdmitPerf benchmark of published policies): F1 ports (AIMD, llm-d admitter) are shared work | build once in AdmitPerf, both papers cite it |

---

## 18. What exists today

| Item | Where | State |
|---|---|---|
| Policy interface, `kv_threshold`, `queue_depth`, `dual_gate`, simulator core | AdmitPerf `main` | merged |
| Knobs, versioned artifacts, logged `p_admit`, `learned_risk`, `admitperf.learn` (dataset, logistic model, OPE, promotion), drifting scenarios | AdmitPerf `feat/learned-risk` | pushed, not a PR yet |
| Gateway hook for `learned_risk` + outcome callback | Dodona `feat/learned-risk-gate` | pushed |
| Real L40S replay drivers and logs | `AdmitPerf/admission-control-replay`, Modal volume | logs not local |
| Pilot E0a (replay, real L40S logs): an admitted-only risk model predicted P(good) ~1.00 where actual was 0.075 at committed KV >= 1.0; 5% probes, emulated from other stock runs, fixed most of it | `sia/results/e0a/blindness.json` (pilot tarball, not in git) | pilot only; not a P1 result |
| Pilot E0b (simulator, 5 seeds): the naive admitted-only loop made 9 bad promotions; guarded + probes gained ~10% before an output-length drift, then adapted too slowly | `sia/results/e0b/seed0-4.json`, `run.log` (pilot tarball, not in git) | pilot only; not a P1 result |
