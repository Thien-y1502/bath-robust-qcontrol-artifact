"""One-off patch: make make_ledgers.py use contract v2 and write the iteration log (keeps v1 backup)."""
import os
import shutil

os.chdir(os.path.dirname(os.path.abspath(__file__)))
if not os.path.exists("make_ledgers_v1_backup.py"):
    shutil.copy("make_ledgers.py", "make_ledgers_v1_backup.py")
s = open("make_ledgers.py", encoding="utf-8").read()
if "contract_v2" not in s:
    a, b = s.index("contract = {"), s.index("metric = {")
    s = s[:a] + "from contract_v2 import AM1, contract  # v2\n" + s[b:]
    s = s.replace('"population_or_system": "qubit, Drude-Lorentz bath, Theta box"', '"population_or_system": "qubit, Drude-Lorentz bath, Theta = [0.01,0.05] x [1,4], beta 0.5"')
    s = s.replace('"counts": {"total": 175, "train": 150, "validation": 0, "test": 25, "positive_by_split": {}}', '"counts": {"total": 245, "train": 150, "validation": 30, "test": 65, "positive_by_split": {}}')
    s = s.replace("code/p4ctrl.py:ControlCPTP (planned)", "code/p4ctrl.py:CPTPCtrl").replace("code/p4ctrl.py:robust_opt (planned)", "code/p4ctrl.py:optimise")
    s = s.replace('for name, obj in (("novelty_ledger"', 'itlog = {"project_id": P, "iterations": [AM1]}\nfor name, obj in (("iteration_log", itlog), ("novelty_ledger"')
    open("make_ledgers.py", "w", encoding="utf-8").write(s)
print("patched")
