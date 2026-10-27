"""Quick kernel-less runner: exec the template's code cells in one namespace, with HP overrides,
stopping BEFORE the FINAL TEST EVALUATION cell (the test split is never built).
Usage: python run_cells.py template.ipynb '{"N_ITERS": 2000, "EVAL_EVERY": 1000}' [workdir]
"""
import json, os, sys, time
import matplotlib
matplotlib.use("Agg")

nb = json.load(open(sys.argv[1], encoding="utf-8"))
hp = json.loads(sys.argv[2]) if len(sys.argv) > 2 else {}
if len(sys.argv) > 3:
    os.chdir(sys.argv[3])
ns = {}
for c in nb["cells"]:
    if c["cell_type"] != "code":
        continue
    src = "".join(c["source"])
    if "FINAL TEST EVALUATION" in src:
        break
    src = "\n".join(l for l in src.split("\n") if not l.lstrip().startswith("!"))
    if "# --- sweep overrides ---" in src:
        src = src.replace("# --- sweep overrides ---",
                          "# --- sweep overrides ---\n" + "".join(f"{k} = {v!r}\n" for k, v in hp.items()))
    t0 = time.time()
    exec(compile(src, "cell", "exec"), ns)
    print(f"[cell done in {time.time() - t0:.1f}s] {src.splitlines()[0][:70]}", flush=True)
