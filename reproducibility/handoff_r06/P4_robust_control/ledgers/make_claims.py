"""Paper 4 claim ledger, DEV1 iteration entry and data-audit provenance (after the frozen run, 2026-10-25)."""
import json
import os

os.chdir(os.path.dirname(os.path.abspath(__file__)))
P = "QIN-P4-CONTROL"
SRC = "results/run/"


def claim(i, text, typ, status, scope, ev, contra, unc, sections, prohibited, allowed=True, assumptions=()):
    return {"id": i, "text": text, "type": typ, "status": status, "scope": scope, "assumptions": list(assumptions),
            "evidence": [{"type": "experiment", "ref": r, "strength": "DIRECT"} for r in ev], "contradicting_evidence": contra,
            "uncertainty": unc, "manuscript_allowed": allowed, "allowed_sections": sections, "stronger_prohibited_wording": prohibited}


claims = [
    claim("C1", "Robust (CVaR over the bath box) optimisation through the control-conditioned CPTP surrogate yields X-gate pulses with HEOM-verified mean fidelity 0.922 and worst-case 0.865 over 25 held-out bath parameters (3 seeds, sd 0.003), lowering the mean infidelity by 35-58% relative to every challenger: HEOM-in-the-loop CMA-ES with 10x the HEOM budget (0.880 / 0.820), the same with equal budget (0.812), the frozen (1+4)-ES (0.848), robust optimisation on the Markovian white-noise model (0.861), the best training pulse (0.830) and the closed-system pulse (0.834); all Holm p < 0.001. Confirmed on a fresh draw of 25 bath parameters (mean fidelity 0.929 vs 0.883 for 10x-budget CMA-ES; infidelity -39%, Holm p < 0.001).",
          "comparative", "SUPPORTED", "single qubit, sigma_x/sigma_y control, T = 4, Drude-Lorentz bath lambda in [0.01, 0.05], gamma in [1, 4], beta = 0.5; CMA-ES comparison is post-hoc (DEV1)",
          [SRC + "stats_paired.csv", SRC + "cma_stats.csv", SRC + "verification_with_cma.csv", SRC + "confirm_fresh_stats.csv"], [], "95% paired bootstrap over 25 held-out theta; seed sd",
          ["abstract", "results", "conclusion"], ["optimal control", "globally optimal pulse", "beats all optimisers"], assumptions=("A2", "A3")),
    claim("C2", "The unconstrained GRU surrogate is exploited by the optimiser: at its optimum it predicts infeasible fidelities up to 1.032 and overestimates the verified fidelity by 0.094 on average, whereas the CPTP surrogate's gap is -0.005 (mean |G| 0.011); paired |G| difference 0.083 (95% CI 0.079-0.087).",
          "mechanism", "SUPPORTED", "same data, steps and optimiser for both surrogates", [SRC + "gap.csv"], [], "95% paired bootstrap over theta",
          ["abstract", "results", "discussion"], ["CP eliminates exploitation in general"]),
    claim("C3", "The robust objective improves verified performance over nominal centre-theta optimisation through the same surrogate, but modestly: mean infidelity -5.9% (Holm p < 0.001), worst-case fidelity 0.865 vs 0.860.",
          "comparative", "SUPPORTED", "bath box of this study; small box-width effect", [SRC + "stats_paired.csv"], [], "95% CI",
          ["results", "discussion"], ["robustness is essential"]),
    claim("C4", "Cost: the surrogate pipeline uses 880 HEOM trajectories (training data) plus about 17 CPU-minutes of training and optimisation per pulse family; the 10x-budget CMA-ES uses 5,952 HEOM trajectories (about 10 min wall-clock on 4 cores) and remains less accurate. Single-qubit HEOM is cheap (0.25 s per trajectory), so the cost advantage is in HEOM calls, not wall-clock.",
          "deployment_practicality", "PARTIALLY_SUPPORTED", "single-qubit HEOM; cost ratios will differ for expensive solvers (not measured)", [SRC + "report.md", SRC + "cma_pulses.json"],
          ["wall-clock of the surrogate pipeline exceeds that of CMA-ES here"], "single runs", ["results", "discussion"], ["faster than HEOM optimisation", "scalable to many qubits"]),
    claim("C5", "The surrogate predicts held-out random-pulse dynamics with mean trace distance 0.0087 (CPTP, all states valid) vs 0.037 for the GRU (6.3% invalid states).",
          "descriptive", "SUPPORTED", "40 held-out (theta, pulse) samples", [SRC + "surrogate_test.csv"], [], "3 seeds", ["results"], ["accurate for arbitrary pulses"]),
    claim("C6", "Pulses optimised through the surrogate are certified by HEOM verification only on the finite verification set; a certified worst-case bound over the continuous bath box was not established.",
          "theoretical", "SUPPORTED", "limitation", [SRC + "verification.csv"], [], "NOT_APPLICABLE", ["limitations"], ["certified robust control"]),
]
json.dump({"project_id": P, "claims": claims}, open("claim_ledger.json", "w"), indent=1)

it = json.load(open("iteration_log.json"))
it["iterations"] = [x for x in it["iterations"] if x["id"] != "DEV1"] + [{
    "id": "DEV1", "date": "2026-10-25",
    "trigger": "Result forensics: the frozen (1+4)-ES reference became worse with 10x budget (0.829 vs 0.848 mean fidelity), so it is not a credible strong derivative-free challenger.",
    "evidence_examined": ["results/run/report.md", "verification.csv", "state.json (ES histories)"], "final_test_examined": True,
    "diagnosis": "Baseline weakness (simple ES in 16 dimensions), not a defect of the proposed method or the data.",
    "change": "Post-hoc code/cma_check.py: CMA-ES (pycma 4.5.0, default population, sigma0 0.5, closed-system start) on the same 4-corner HEOM CVaR objective with equal (144 gate evaluations, seeds 0-2) and 10x (1488, seeds 0-1) budgets; final pulses verified once on the 25 held-out theta. No change to frozen surrogates, pulses, data or metrics.",
    "scientific_justification": "Adds the standard strong derivative-free optimiser; it can only weaken the claim C1, which survives.",
    "seeds_removed": [], "metrics_removed": [], "previous_test_demoted_to_development": True,
    "independent_confirmation_plan": "DONE: fresh verification draw (25 theta, seed 777), all frozen pulses verified once (code/confirm_fresh.py, results/run/confirm_fresh_stats.csv); ranking and significance unchanged.",
    "decision": "CONTINUE", "decision_detail": "C1 restated against CMA-ES; ES kept as reported negative reference."}]
json.dump(it, open("iteration_log.json", "w"), indent=1)

a = json.load(open("data_audit.json"))
m = json.load(open("../results/run/data_meta.json"))
d = a["datasets"][0]
d["version"] = "data.npz sha256 " + m["sha256"]
d["split"]["split_hash"] = m["sha256"][:16]
d["provenance_verified"] = True
json.dump(a, open("data_audit.json", "w"), indent=1)
print("written")
