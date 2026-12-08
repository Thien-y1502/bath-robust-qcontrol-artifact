# Programme: learning families of quantum processes with physical guarantees
(working title: Amortized Quantum Process Learning, AQPL) — plan of 2026-10-25, adopted by the user.

## 1. Central object and question
Object: a learned family (theta, u) -> Lambda_{theta,u}(t) (or a finite-memory embedding generating it) over physical
parameters theta (bath, Hamiltonian, geometry) and controls u, with every member linear and completely positive in the
initial state by construction.
Central question: what can such families represent, what data identify them, what do they certify, and which downstream
tasks (prediction at new parameters, unseen inputs, control, symmetry transfer, evaluation) become reliable because of
that structure?

## 2. Programme-level novelty boundary (round 1, notes in programme/novelty/; to be expanded before submission)
Closest lines and their limits:
* per-system Markovian-embedding learning — Luchnikov et al., PRL 124, 140502 (2020): one system, no parameter amortisation;
* transfer tensors / dynamical-map extraction — Cerrillo-Cao PRL 2014; JCP 161, 154105 (2024): per system, exact short-time maps needed;
* amortized neural predictors of spin-boson dynamics — Ullah & Dral (AIQD, su(n) trace-exact 2025): not CP, not linear in rho0;
* learning to predict arbitrary processes — Huang, Chen, Preskill, PRX Quantum 4, 040337 (2023): average-input guarantees for one unknown process, not parameter families or CP surrogates;
* error bounds under spectral-density variation — Mascherpa et al. PRL 118, 100401 (2017); Liu & Lu, Quantum (2025); Huang-Lin-Park-Zhu (2024): physics bounds, no learning;
* pseudomode / quasi-Lindblad embeddings — Tamascelli et al. PRL 2018/2019; Park et al. PRB 110, 195148 (2024): constructive, not learned, quasi-Lindblad not CP.
No work found (documented search boundary) that learns parameter-amortized CP map families with input certificates,
capacity analysis against constructive embeddings, symmetry transfer and verified downstream control.

## 3. Verified theory pillars (programme/theory/01_core_theory_status.md)
| Pillar | Status | Evidence |
|---|---|---|
| Pi-1 unseen-input certificate (linear surrogates) | PROVEN lemma, VERIFIED | 0 / 38,400 violations for CPTP-ME; 8-17% for nonlinear baselines (Paper 2 data) |
| Pi-2 single-input non-identifiability | PROVEN lemma | Paper 2 R1 vs R2 |
| Pi-3 non-expansive error accumulation | PROVEN lemma, NOT discriminating on dissipative tasks | Paper 2 growth ratios |
| Pi-4 capacity: learned vs constructive CP embeddings | CANDIDATE theorem + OBSERVED obstruction | slow bath: learned d_M = 2 beats physical pseudomodes up to d_M = 81 (0.006 vs 0.033); fast bath: pseudomodes converge (0.004 at d_M = 64); Drude Im C(0+) obstruction |
| Pi-5 symmetry-covariant families | lemma (prior art credited) | Paper 3, equivariance 5e-15 |
| Pi-6 metric validity | PROVEN | Paper 6 red-team |

## 4. Paper map (re-organised)
| # | Paper (new framing) | Source | Evidence state | Remaining work |
|---|---|---|---|---|
| A1 flagship | Parameter-amortized CP map families for non-Markovian dynamics: certified generalisation to unseen inputs, parameters and horizons | P2 + Pi-1, Pi-2, Pi-3 | CONDITIONALLY_READY | off-grid confirmation set; add Pi-1 certificate section; kNN/TTM boundaries already measured |
| A2 theory | How much memory does a CP surrogate need? Learned compression vs physical pseudomodes, obstructions from spectral tails | NEW (replaces old P5 digital twin) | Pi-4 constructive evidence on 6 sets | widen to a grid of (lambda, gamma, beta), memory-dimension sweep of learned models (d_M = 1, 2, 4), lower bounds via dimension witnesses (Zambon 2026) |
| A3 | Gauge-covariant CP families on spin networks | P3 | CONDITIONALLY_READY | none blocking; position as symmetry pillar |
| A4 | Verified bath-robust control through CP surrogate families | P4 | strong RQ1/RQ2 results; CMA-ES challenger running | forensics, claim ledger, certified fidelity bound via Pi-1 |
| A5 | Instrument-routed CP collision fields (local many-body primitive) | P1 | NOT_RUN (user's Colab) | run with efficient PTM form + mean-field baseline; honest product-closure limit |
| A6 | Physical-consistency benchmark for surrogates of open quantum dynamics | P6 | contract frozen | needs A1-A5 frozen artefacts |
Follow-on papers (after the six): many-body tensor-network CP families (removes the product-closure floor); inverse
problems (bath identification) through learned families; information-optimal experiment design; chemistry
applications (FMO, exciton transfer); hardware noise families (needs user token; old P5 rescope A).

## 5. Order of execution (user rule: finish each paper's experiments completely; strong but compact)
1. A4 (P4): CMA-ES DEV1 -> forensics -> claim ledger.
2. A1 (P2): off-grid HEOM confirmation; certificate section; re-validate ledgers.
3. A2 (new): capacity study (constructive + learned d_M sweep).
4. A5 (P1): efficient run.
5. A6 (P6): benchmark evaluation over frozen artefacts.
6. Writing of all papers after every experiment is frozen.
