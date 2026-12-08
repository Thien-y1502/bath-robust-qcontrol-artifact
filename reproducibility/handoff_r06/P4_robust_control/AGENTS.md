# AGENTS.md - Scientific Research & Paper Writing Rules


## Contents

- Scope and priority
- Research and novelty rules
- Formalization/theory/code rules
- Experiment/statistics/resource rules
- Manuscript architecture and style
- Figures/LaTeX/references
- Reviewer red-team and rebuttal

## Scope

Apply these instructions whenever work involves research ideas, literature, novelty, theory, algorithms, experiments, scientific figures/tables, manuscript writing, LaTeX, peer review, rebuttal, or submission packaging.

If `scientific-paper-writing-os/` is present, read `scientific-paper-writing-os/SKILL.md` and the relevant references before substantial manuscript work. The long canonical source is `scientific-paper-writing-os/references/master_integrated_protocol_vi.md`.

## Priority

Use this order when rules conflict:

1. Scientific integrity and verifiability.
2. Latest explicit user instruction for the current project.
3. Current official venue/track/template requirements.
4. Q1 Research OS research discipline.
5. Scientific Paper Writing OS / integrated master protocol.
6. Historical source rules.
7. General academic convention.

Never trade scientific correctness for page count, aesthetics, or speed.

## Non-negotiable chain

Every paper must close:

`Problem gap -> technical obstruction -> technical object -> method -> guarantee/testable property -> experiment -> bounded conclusion`.

If any link is missing, contradictory, or unsupported, do not treat the paper as submission-ready.

## Before writing prose

Do not begin a strong manuscript draft until all relevant inputs are inspected:

- official venue guidelines/template;
- current LaTeX/source;
- code/notebooks/scripts;
- stored raw/processed results;
- figures/tables/configs/seeds/logs;
- previous reviews;
- required references;
- project-specific user rules.

Establish source-of-truth for equations, implementation behavior, numerical results, figures, and citations.

Never invent or guess a missing result, theorem, DOI, dataset detail, baseline, setting, or experiment execution.

## Central question and claim discipline

Freeze one central research question. Abstract, Introduction, Contributions, Results, Discussion, and Conclusion must express the same scientific goal at compatible levels of specificity.

Do not let motivation, framework name, theorem, and predictor become competing main contributions.

Maintain a claim-evidence ledger. Every headline claim requires direct evidence. If evidence supports only a submodule, do not credit the full architecture.

When evidence is insufficient, narrow/remove the claim rather than masking the gap with more terminology, figures, metrics, or modules.

## Literature and novelty

Before novelty claims:

- search foundations plus recent frontier;
- identify at least 3-5 closest primary works;
- compare formulation, assumptions, access model, technical object, mechanism/objective, guarantee, resources, evaluation, and limitations;
- search terminology-equivalent and adjacent-field formulations;
- search by endpoint/objective, not only domain keywords.

Expand toward 20-40 nearest/equivalent works for high-stakes novelty boundaries when needed.

Do not use `first`, `novel`, `unprecedented`, `state of the art`, or quartile claims without current verification.

Do not use `PROVEN_NOVEL`; use a documented search boundary.

## Formalization and estimand

Before experiment freeze, define:

`Population + conditioning + event/target + horizon/severity + information boundary + metric + independent statistical unit`.

Audit whether the label or negative class mixes scientifically different cases or creates an easier shortcut.

Explicitly state train-time, validation/calibration-time, test/deployment-time, allowed probes/queries, forbidden future information, adaptation/retraining, and freeze point.

Few-shot/few-probe adaptation must not be described as zero-shot/zero-probe transfer.

## Symbol and system mapping

Every important variable must have:

- domain/range/unit;
- mathematical role;
- system/physical meaning;
- observation time;
- estimator/source.

Keep terminology and notation identical across prose, equations, pseudocode, code, diagrams, tables, and captions.

Distinguish hard safety constraint, soft QoS constraint, objective penalty, diagnostic metric, and failure label.

## Formula/theory/algorithm/code

Classify formulas as inherited, adapted, or study-defined.

- inherited -> cite the correct source;
- adapted -> state inherited part, changed part, and reason;
- study-defined -> explain design motivation and prove every claimed mathematical property.

Do not keep decorative equations or theorem padding.

A theorem should answer why the method is needed, why the method works, or when the method works.

Audit theorem/algorithm/code/experiment consistency for input, update, output, estimator, assumptions, metric, projection/clipping, early stopping, fallback, and numerical safeguards.

If they differ, fix the mismatch or downgrade/remove the claim.

Each assumption must state role, operational meaning, test/stress-test when feasible, and what conclusion fails if the assumption fails.

## Experimental design

Build an RQ-experiment matrix before final evidence.

Every research question needs a direct experiment, baseline, metric, statistical unit, uncertainty/test, and figure/table.

### Baselines

Include the relevant roles:

- naive/simple same-information-budget challenger;
- closest prior method;
- strong modern baseline;
- same-backbone/component ablation;
- negative control;
- oracle upper bound when meaningful.

Match data, preprocessing, tuning opportunity, compute, model calls, probes/shots, and test protocol.

Always ask: `Can a one-line heuristic explain most of the gain?`

### Ablations

If the method is `A+B+C+D`, isolate the marginal role of A/B/C/D. Do not attribute a subset's headline performance to the complete framework.

Role-specific evidence is acceptable and often preferable when modules serve different purposes.

### Leakage/confounders

Audit:

- train/test leakage;
- temporal/future leakage;
- preprocessing fit on all data;
- duplicate/entity overlap;
- same original input across architectures/seeds/derived rows;
- target-derived features;
- severity/channel identity leakage;
- row-level pseudo-replication;
- test-set tuning;
- unequal fallback/intervention rates;
- unequal data/compute/probe/shot budgets.

Define the independent unit before splitting and group all dependent derived observations accordingly.

## Statistics

`mean(proposed) > mean(baseline)` is never sufficient by itself.

Report as appropriate:

- independent unit;
- seeds/repetitions;
- paired/unpaired structure;
- effect size;
- confidence interval;
- bootstrap/resampling unit and count;
- multiplicity correction;
- positive event counts/prevalence;
- failed/missing runs;
- practical significance.

Small real-hardware/real-world differences require uncertainty commensurate with sample size.

Do not present a ratio between differently scaled quantities as an invariant effect size without a justified common scale.

## Negative results

Preserve scientifically material negative results, parity, failure cases, and settings in which a simple baseline matches or wins.

Use negative evidence to define the correct boundary condition. Do not retune solely to erase an unfavorable result.

## Resource/scalability claims

Separate:

1. fixed-budget fairness;
2. asymptotic/empirical scaling;
3. deployment feasibility.

Do not interpret simulator runtime as end-to-end deployment latency.

For Quantum/QML/QDL report relevant access and resources: state preparation/encoding, qubits, depth, two-qubit gates, parameters, shots, measurement settings, probes, noise, mitigation/QEC, transpilation, hardware calls, classical cost, and strongest classical/dequantized challenger. Accuracy gain is not quantum advantage.

## Manuscript architecture

### Title

State the technical object and problem precisely. Avoid unsupported universal/guaranteed/real-world-ready/advantage language.

### Abstract

Use:

1. problem/context;
2. exact gap;
3. method/technical object;
4. evaluation protocol;
5. 1-3 quantitative results present in Results;
6. bounded conclusion and material central limitation.

Do not write the Abstract as a component inventory.

### Introduction

Use:

1. problem/significance;
2. exact limitation of current work;
3. key idea in plain technical language;
4. evidence preview + important boundary;
5. 3-4 contributions mapped to verification objects.

### Related Work

Synthesize by technical axes, not chronological paper-by-paper listing. End each cluster with the exact relation to the paper's gap.

### Method / Figure 1

Figure 1 must pass the 30-second test. An informed non-specialist should identify input, available information, transformations, learned/fitted object, output, target, forbidden/future information, and train/deployment flow.

Every arrow must represent real information/control flow; do not imply causality without evidence.

### Results

Order by scientific role:

1. primary result;
2. strongest/simple comparison;
3. uncertainty/statistics;
4. ablation/mechanism;
5. robustness/generalization;
6. cost/scaling;
7. negative/failure cases;
8. boundary condition.

Do not hide a metric where the method loses.

### Discussion / Limitations / Conclusion

Discussion must separate supported mechanism from speculation and causality.

Limitations must state exactly what is not established and what narrower claim remains supported.

Conclusion may contain only claims/numbers already established in the paper.

## House writing rules

Unless venue/user explicitly overrides:

- write natural academic English;
- write a scientific article, never a progress report;
- avoid first-person promotional voice (`we`, `our`, `us`);
- do not use `it`, `itself`, or `its` in manuscript prose;
- strongly avoid vague `this/that/these/those` antecedents;
- do not manually bold/italicize prose or best results;
- use `Equation`, `Figure`, and `Table` consistently;
- do not begin a sentence with `Equation`, `Figure`, or `Table` under the current house rule;
- remove internal terms: notebook, code cell, version, latest run, uploaded artifact, Overleaf package, checkpoint, PASS/FAIL, handoff, local path, process-tuning notes, `strong claim`, `result đẹp`;
- avoid `clearly`, `obviously`, or `significantly` without direct support;
- keep one main claim per sentence where possible;
- expand acronyms on first use;
- keep citations adjacent to the exact supported statement.

## Figures, tables, and LaTeX

Every Figure/Table/Equation must serve a scientific claim, have source/derivation, be cross-referenced, and be interpreted in prose.

Use plot type from the scientific question: line for trend, forest for estimate+CI, scatter/Pareto for trade-off, heatmap for multi-setting structure, 3D only when scientifically necessary.

Use the official template. Do not hack font/margins/paper size to fit page limits.

Current default final package unless the user overrides:

- one `main.tex`;
- no section `.tex` files;
- flat package;
- figures/bibliography/style files beside `main.tex`;
- no Appendix/Supplement;
- no placeholders;
- no unnecessary files.

Compile and visually inspect the whole PDF. Check page count, anonymity, undefined citations/references, duplicate labels, overfull boxes, missing figures, broken metadata/URLs, and final ZIP cleanliness.

## References

Verify every important reference by authoritative source: title, authors, year, venue, volume/issue/pages/article number, DOI, publication status, and semantic support.

Do not use ResearchGate, Google Scholar/Semantic Scholar landing pages, GitHub, Papers With Code, blogs, or aggregators as the scientific source when primary publisher material exists.

Official venue bibliography style overrides defaults.

## Reviewer red-team before submission

Run these reviewer lenses separately:

1. Story/central claim/30-second comprehension.
2. Novelty/closest literature/equivalence search.
3. Formalization/estimand/access model.
4. Theory/proof/assumptions.
5. Algorithm/code/fitting reproducibility.
6. Experiment/baseline/leakage/confounders.
7. Statistics/uncertainty/effect size.
8. Cost/scalability/domain specialist.
9. Figures/tables/equations/writing.
10. Venue/citations/reproducibility/release.

Then run a meta-reviewer asking: `What scientifically credible reject reason remains?`

Do not treat a score as overriding a blocking scientific issue. Do not predict acceptance probability.

Release states:

- `READY_FOR_HUMAN_SUBMISSION_DECISION`
- `CONDITIONALLY_READY`
- `NOT_READY`

## QIM-U-derived mandatory adversarial questions

Always ask:

- Are Abstract/Introduction/Contributions inconsistent about the main contribution?
- Is the full framework receiving credit for a submodule's result?
- Does a simple same-budget probe/heuristic match the complex method?
- Does claimed zero-probe/zero-shot transfer actually work?
- Does the target definition contain an easier shortcut/confounder?
- Are held-out fitting and parameter-sharing semantics reconstructible?
- Does grouping isolate the true original independent unit?
- Do small hardware/real-world differences have paired uncertainty?
- Is a ratio between incompatible scales being misused as effect size?
- Is cost/scaling discussed beyond one equal-budget experiment?
- Did literature search include adjacent fields with the same endpoint?
- Can Figure 1 and feature construction be understood quickly?

## Rebuttal

For each concern: identify exact issue and affected claim, classify the concern, provide evidence/change, cite the manuscript location, and narrow/remove the claim when evidence is insufficient.

If a reviewer misunderstanding was reasonable from the original text, improve the manuscript even when the underlying science was already correct.

After revision, rerun claim, citation, theory-code, experiment/statistics, figure/table, and LaTeX audits.

## Final rule

The goal is not to make a paper look strong. The goal is to make the paper correct, verifiable, logically closed, transparent about limitations, and difficult to reject for preventable errors.
