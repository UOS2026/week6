"""Validation-only hyperparameter sweep for AILAB_w6.

Runs the notebook template up to (but NOT including) the FINAL TEST EVALUATION cell for each
config, so the held-out Test split is never built or evaluated. A config is a dict of variable
overrides inserted at the '# --- sweep overrides ---' marker of the STEP 7 cell.
Configs run in parallel worker processes (one kernel each) inside a single Slurm job.
Usage: python sweep.py <configs.json> [num_parallel]
"""
import copy, json, os, sys, time
from concurrent.futures import ProcessPoolExecutor, as_completed

import nbformat
from nbclient import NotebookClient

MARKER = '# --- sweep overrides ---'


def build(tmpl, name, hp, out_json):
    nb = copy.deepcopy(tmpl)
    cells = []
    for c in nb.cells:
        if c.cell_type == 'code' and 'FINAL TEST EVALUATION — DO NOT MODIFY' in c.source:
            break                                   # never reach the Test evaluation
        if c.cell_type == 'code' and MARKER in c.source:
            c.source = c.source.replace(MARKER, MARKER + '\n' + ''.join(f'{k} = {v!r}\n' for k, v in hp.items()))
        cells.append(c)
    assert not any('final_test_pairs' in c.source or '_final_test_evaluated' in c.source for c in cells)
    assert sum(MARKER in c.source for c in cells) == 1
    cells.append(nbformat.v4.new_code_cell(
        'import json\n'
        f'json.dump(dict(name={name!r}, hp={hp!r}, best_val_bleu=best_val_bleu, best_step=best_step, '
        'validation_history=validation_history, training_loss_history=training_loss_history), '
        f'open({out_json!r}, "w"))'))
    nb.cells = cells
    return nb


ORIG_CUDA = os.environ.get('CUDA_VISIBLE_DEVICES')


def run_one(name, hp):
    out_json = f'results/{name}.json'
    if os.path.exists(out_json):
        return name, 'skipped (exists)'
    hp = dict(hp)
    if hp.pop('_cpu', False):                   # '_cpu': true -> hide the GPU from this kernel
        os.environ['CUDA_VISIBLE_DEVICES'] = ''
    elif ORIG_CUDA is None:
        os.environ.pop('CUDA_VISIBLE_DEVICES', None)
    else:
        os.environ['CUDA_VISIBLE_DEVICES'] = ORIG_CUDA
    nb = build(nbformat.read('template.ipynb', as_version=4), name, hp, out_json)
    t0 = time.time()
    err = None
    try:
        NotebookClient(nb, timeout=int(os.environ.get('CELL_TIMEOUT', 24 * 3600)), kernel_name='python3').execute()
    except Exception as e:
        err = str(e)[-2000:]
    nbformat.write(nb, f'runs/{name}.ipynb')
    if err or not os.path.exists(out_json):
        return name, f'FAILED ({time.time() - t0:.0f}s): {err}'
    r = json.load(open(out_json))
    r['wall_s'] = round(time.time() - t0)
    json.dump(r, open(out_json, 'w'))
    curve = [round(b, 1) for _, b in r['validation_history']]
    return name, f'best_val_bleu={r["best_val_bleu"]:.2f} @ {r["best_step"]} ({r["wall_s"]}s) curve={curve}'


if __name__ == '__main__':
    configs = json.load(open(sys.argv[1]))
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else len(configs)
    if sys.platform == 'win32':                 # PC runs: no idle sleep while this process lives
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)  # ES_CONTINUOUS | ES_SYSTEM_REQUIRED
    os.makedirs('results', exist_ok=True)
    os.makedirs('runs', exist_ok=True)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(run_one, name, hp) for name, hp in configs.items()]
        for f in as_completed(futs):
            name, msg = f.result()
            print(f'[{name}] {msg}', flush=True)
