"""Builds telezk_guard_kaggle.ipynb: the package is embedded via %%writefile cells so
the notebook is self-contained on Kaggle (attach khyeh0719/ptb-xl-dataset and
ashery/chexpert; accelerator GPU T4 x2)."""
import json
import os
import sys

# variant "a" = main queue (TeleZK-Guard notebook); "b" = parallel notebook for the reduced Fig. 2 sweep and
# sensitivity plans (run as a separate notebook)
VARIANT = sys.argv[1] if len(sys.argv) > 1 else "a"

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.join(HERE, "telezk_guard")
MODULES = ["__init__.py", "data.py", "models.py", "quant.py", "attacks.py", "aggregators.py", "crypto.py",
           "inversion.py", "inversion2.py", "fl.py", "grid.py"]

cells = []


def md(src):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": src})


def code(src):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": src})


md("""# TeleZK-Guard — experimental pipeline (Objective 3)

Federated simulation on **PTB-XL** and **CheXpert** with K=20 non-IID (Dirichlet α=0.5) clients, INT8 PTQ updates,
five Byzantine attacks and eight aggregators including **Q-MKCM**; lattice primitives (Module-SIS commitment via NTT,
pairwise masking with bucket unmasking, RLWE-term correctness) timed on the Kaggle CPU; server-side gradient inversion.

**Inputs:** `khyeh0719/ptb-xl-dataset`, `ashery/chexpert` · **Accelerator:** GPU T4 ×2 (one grid shard per GPU).

*Not measured here:* Halo2 proving time, Raspberry Pi 4 latency/energy, Polygon zkEVM gas — these need the
Rust prover / device / rollup node and are benchmarked separately.

`RUN_MODE` below selects the plan: `pilot` (1 seed, 10 rounds — validates every component) or `main` / `byzsweep` /
`ablation` / `sensitivity` (paper grids, 50 rounds, resumable across sessions).""")

code("""import os, sys, json, time, subprocess, torch
os.makedirs('/kaggle/working/telezk_guard', exist_ok=True)
os.makedirs('/kaggle/working/logs', exist_ok=True); os.makedirs('/kaggle/working/results', exist_ok=True)
print('torch', torch.__version__, '| GPUs:', [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
r = subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'kyber-py'], capture_output=True, text=True)
print('kyber-py install:', 'ok' if r.returncode == 0 else 'unavailable (pair seeds will be simulated)')
print(os.listdir('/kaggle/input'))""")

for m in MODULES:
    src = open(os.path.join(PKG, m)).read()
    code(f"%%writefile /kaggle/working/telezk_guard/{m}\n" + src)

code("""# ---------------- configuration ----------------
# Main experiment grids. A Kaggle session is capped at 12 h, so the queue stops before
# SESSION_HOURS and the next version resumes: attach the previous version's output as an input
# (Add Input -> Your Work -> TeleZK-Guard) and Save & Run All again until the summary shows every plan complete.
SESSION_HOURS = 11.0
CX_KW  = dict(n_train=10000, n_test=2000, size=128)
QUEUE  = __QUEUE__              # (plan, dataset, data_kw, est. minutes per job)
DATASETS = sorted({q[1] for q in QUEUE})
RUN_CRYPTO = False          # measured in Version 1 (crypto code unchanged)
RUN_INV    = False          # measured in Version 1; re-run later with more attack iterations
INV_KW     = dict(n_targets=25, iters=4000)
NGPU = max(torch.cuda.device_count(), 1)
T_START = time.time(); DEADLINE = T_START + SESSION_HOURS * 3600
os.chdir('/kaggle/working'); sys.path.insert(0, '/kaggle/working')

# carry forward finished paper-grid results from attached earlier versions (pilot results are skipped)
import glob, shutil
for fn in glob.glob('/kaggle/input/**/results/*.jsonl', recursive=True):
    base = os.path.basename(fn)
    if base.startswith('pilot'):
        continue
    dst = os.path.join('/kaggle/working/results', base)
    if not os.path.exists(dst):
        shutil.copy(fn, dst); print('resumed from input:', base, sum(1 for _ in open(dst)), 'runs')""")

code("""# ---------------- build dataset caches once (subprocess keeps kernel RAM free) ----------------
for ds in DATASETS:
    kw = next((q[2] for q in QUEUE if q[1] == ds and q[2]), None) or {}
    t = time.time()
    cmd = f"from telezk_guard.data import load_dataset; d=load_dataset('{ds}', **{kw!r}); " \\
          "print(d.name, tuple(d.x_train.shape), tuple(d.x_test.shape), d.y_train.mean(0).numpy().round(3))"
    out = subprocess.run([sys.executable, '-c', cmd], capture_output=True, text=True)
    print(out.stdout[-2000:], out.stderr[-2000:], f'({time.time()-t:.0f}s)')""")

code("""# ---------------- federated grid: one shard per GPU ----------------
def launch(plan, dataset, data_kw=None, est_minutes=20, extra=None, poll=120):
    procs = []
    for s in range(NGPU):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(s))
        log = open(f'/kaggle/working/logs/{plan}_{dataset}_shard{s}.log', 'a')
        procs.append(subprocess.Popen([sys.executable, '-m', 'telezk_guard.grid', '--plan', plan, '--dataset', dataset,
                                       '--shard', str(s), '--nshards', str(NGPU), '--data_kw', json.dumps(data_kw or {}),
                                       '--extra', json.dumps(extra or {}), '--deadline', str(DEADLINE),
                                       '--est_minutes', str(est_minutes)],
                                      cwd='/kaggle/working', env=env, stdout=log, stderr=subprocess.STDOUT))
    t0 = time.time()
    while any(p.poll() is None for p in procs):
        time.sleep(poll)
        tails = []
        for s in range(NGPU):
            lines = open(f'/kaggle/working/logs/{plan}_{dataset}_shard{s}.log').read().strip().splitlines()
            tails.append(f'  gpu{s}: ' + (lines[-1][:150] if lines else ''))
        print(f'[{(time.time()-t0)/60:.0f} min]', *tails, sep='\\n', flush=True)
    print('done', plan, dataset, [p.returncode for p in procs])

for plan, ds, kw, est in QUEUE:
    if time.time() + est * 60 * 1.15 > DEADLINE:
        print('session deadline reached before', plan, ds, '- resume in the next version'); break
    launch(plan, ds, kw, est)""")

code("""# ---------------- lattice primitives on the Kaggle CPU ----------------
if RUN_CRYPTO:
    from telezk_guard import crypto
    from telezk_guard.models import build_model
    dims = {ds: sum(p.numel() for p in build_model(ds, 5, pretrained=False).parameters()) for ds in DATASETS}
    print('model sizes:', dims)
    bench = crypto.benchmark(d_list=tuple(dims.values()), K=20, bucket=4)
    bench['model_dims'] = dims
    json.dump(bench, open('/kaggle/working/results/crypto_bench.json', 'w'), indent=1, default=str)""")

code("""# ---------------- server-side gradient inversion ----------------
if RUN_INV:
    for ds in DATASETS:
        kw = CX_KW if ds == 'chexpert' else {}
        cmd = (f"import json; from telezk_guard.data import load_dataset; from telezk_guard.inversion import run_inversion; "
               f"d=load_dataset('{ds}', **{kw!r}); rows=run_inversion(d, '{ds}', **{INV_KW!r}); "
               f"json.dump(rows, open('/kaggle/working/results/inversion_{ds}.json','w'))")
        env = dict(os.environ, CUDA_VISIBLE_DEVICES='0')
        out = subprocess.run([sys.executable, '-c', cmd], capture_output=True, text=True, cwd='/kaggle/working', env=env)
        print(out.stdout[-3000:], out.stderr[-1500:])""")

code("""# ---------------- summary tables ----------------
import glob, pandas as pd
rows = []
for fn in glob.glob('/kaggle/working/results/*.jsonl'):
    for line in open(fn):
        r = json.loads(line); c = r['config']
        rows.append(dict(key=r.get('key'), file=os.path.basename(fn).rsplit('_', 2)[0], dataset=c['dataset'], method=c['method'], attack=c['attack'], byz=c['byz_frac'],
                         alpha=c['alpha'], seed=c['seed'], rounds=c['rounds'], auroc=r['final']['auroc'],
                         f1=r['final']['macro_f1'], asr=r['final'].get('asr'),
                         byz_acc=r['detection']['byz_accepted'], hon_rej=r['detection']['honest_rejected'], coverage=r['detection'].get('data_coverage'),
                         local_steps=r['config'].get('local_steps'),
                         minutes=r['seconds'] / 60, pretrained=r.get('pretrained')))
df = pd.DataFrame(rows)
# keep only results whose key belongs to the current plan definitions (drops superseded runs,
# e.g. Q-MKCM results from before the capped norm gate)
from telezk_guard.grid import jobs
current = {k for plan, ds, kw, est in QUEUE for k, _ in jobs(plan, ds, {})}
if len(df):
    print(f'superseded results ignored: {int((~df.key.isin(current)).sum())}')
    df = df[df.key.isin(current)]
os.makedirs('/kaggle/working/summary', exist_ok=True)
df.to_csv('/kaggle/working/summary/all_runs.csv', index=False)
from telezk_guard.grid import jobs
for plan, ds, kw, est in QUEUE:
    total = sum(1 for _ in jobs(plan, ds, {})); have = int((df.file == plan).sum()) if len(df) else 0
    print(f'{plan:9s} {ds:9s}: {have}/{total} runs complete')
ms = lambda v: f"{v.mean():.3f}±{v.std(ddof=1):.3f}" if len(v) > 1 else f"{v.mean():.3f}"
for (plan, ds), g in (df.groupby(['file', 'dataset']) if len(df) else []):
    print(f'\\n===== {plan} / {ds}: macro AUROC, mean±sd over seeds (n={g.seed.nunique()}) =====')
    print(g.pivot_table(index='method', columns='attack', values='auroc', aggfunc=ms).to_string())
    print('\\nbackdoor success % (none = trigger false-positive baseline):')
    print(g.pivot_table(index='method', columns='attack', values='asr', aggfunc='mean').round(1).to_string())
    sel = g.dropna(subset=['coverage'])
    if len(sel):
        print('\\nByzantine accepted / honest rejected / honest-data coverage (selection-based rules):')
        print(sel.groupby(['method', 'attack'])[['byz_acc', 'hon_rej', 'coverage']].mean().round(2).to_string())
for fn in glob.glob('/kaggle/working/results/inversion_*.json'):
    inv = pd.DataFrame(json.load(open(fn)))
    print('\\n=====', os.path.basename(fn), '====='); print(inv.groupby('condition').mean(numeric_only=True).round(3).to_string())
if os.path.exists('/kaggle/working/results/crypto_bench.json'):
    print(json.dumps(json.load(open('/kaggle/working/results/crypto_bench.json')), indent=1)[:4000])""")

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 5}
QUEUES = {
    "a": "[('main', 'ptbxl', None, 20), ('adaptive', 'ptbxl', None, 20), ('ablation', 'ptbxl', None, 20),\n"
         "          ('main_cx', 'chexpert', CX_KW, 20)]",
    "b": "[('sens_lite', 'ptbxl', None, 20), ('alpha_lite', 'ptbxl', None, 20), ('sweep_lite', 'ptbxl', None, 20)]",
    "c": "[]",
    # revision 2: masked-compatible training (PTB-XL), missing DOS alpha cells, missing CheXpert baselines
    # option B (2026-11-19): CheXpert baselines (cx_fill) dropped to submit sooner
    "d": "[('masked', 'ptbxl', None, 16), ('alpha_dos', 'ptbxl', None, 16)]",
    "e": "[]",
}
INVC_CELL = """# ---------------- revision 2: gradient inversion on the clinical ResNets (Table 4), one dataset per GPU ----------------
jobs = [('chexpert', dict(n_train=10000, n_test=2000, size=128)), ('ptbxl', {})]
procs = []
for gpu, (ds, kw) in enumerate(jobs):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu % NGPU))
    log = open(f'/kaggle/working/logs/invc_{ds}.log', 'w')
    procs.append(subprocess.Popen([sys.executable, '-m', 'telezk_guard.inversion2', ds, json.dumps(kw),
                                   f'/kaggle/working/results/inv2_{ds}', 'clinical_full'], cwd='/kaggle/working', env=env,
                                  stdout=log, stderr=subprocess.STDOUT))
t0 = time.time()
while any(p.poll() is None for p in procs):
    time.sleep(120)
    tails = [open(f'/kaggle/working/logs/invc_{ds}.log').read().strip().splitlines()[-1:] for ds, _ in jobs]
    print(f'[{(time.time()-t0)/60:.0f} min]', *[t[0][:140] if t else '' for t in tails], sep='\\n  ', flush=True)
print('done', [p.returncode for p in procs])
import glob, pandas as pd
for fn in sorted(glob.glob('/kaggle/working/results/inv2_*_clinical_full.json')):
    r = json.load(open(fn)); df = pd.DataFrame(r['rows'])
    print(f'\\n===== {os.path.basename(fn)}  (d={r[\"d\"]:,}, chosen={r[\"chosen\"]}) =====')
    print(df.groupby('condition').agg(['mean', 'std']).drop(columns=['target', 'seconds'], level=0).round(3).to_string())"""
INV2_CELL = """# ---------------- gradient inversion v2 (Table 7): one dataset per GPU ----------------
jobs = [('chexpert', dict(n_train=10000, n_test=2000, size=128)), ('ptbxl', {})]
procs = []
for gpu, (ds, kw) in enumerate(jobs):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu % NGPU))
    log = open(f'/kaggle/working/logs/inv2_{ds}.log', 'w')
    procs.append(subprocess.Popen([sys.executable, '-m', 'telezk_guard.inversion2', ds, json.dumps(kw),
                                   f'/kaggle/working/results/inv2_{ds}'], cwd='/kaggle/working', env=env,
                                  stdout=log, stderr=subprocess.STDOUT))
t0 = time.time()
while any(p.poll() is None for p in procs):
    time.sleep(120)
    tails = [open(f'/kaggle/working/logs/inv2_{ds}.log').read().strip().splitlines()[-1:] for ds, _ in jobs]
    print(f'[{(time.time()-t0)/60:.0f} min]', *[t[0][:140] if t else '' for t in tails], sep='\\n  ', flush=True)
print('done', [p.returncode for p in procs])
import glob, pandas as pd
for fn in sorted(glob.glob('/kaggle/working/results/inv2_*.json')):
    r = json.load(open(fn)); df = pd.DataFrame(r['rows'])
    print(f'\\n===== {os.path.basename(fn)}  (probe={r[\"probe\"]}, d={r[\"d\"]:,}, chosen={r[\"chosen\"]}) =====')
    print(df.groupby('condition').agg(['mean', 'std']).drop(columns=['target', 'seconds'], level=0).round(3).to_string())"""
if VARIANT == "e":
    for c in cells:
        if c["cell_type"] == "code" and "# ---------------- server-side gradient inversion" in c["source"]:
            c["source"] = INVC_CELL
if VARIANT == "c":
    for c in cells:
        if c["cell_type"] == "code" and "# ---------------- server-side gradient inversion" in c["source"]:
            c["source"] = INV2_CELL
for c in cells:
    if c["cell_type"] == "code" and "__QUEUE__" in c["source"]:
        c["source"] = c["source"].replace("__QUEUE__", QUEUES[VARIANT])
out = os.path.join(HERE, {"a": "telezk_guard_kaggle.ipynb", "b": "telezk_guard_kaggle_b.ipynb",
                          "c": "telezk_guard_kaggle_inv.ipynb", "d": "telezk_guard_kaggle_rev2_grid.ipynb",
                          "e": "telezk_guard_kaggle_rev2_inv.ipynb"}[VARIANT])
json.dump(nb, open(out, "w"), indent=1)
print("wrote", out, len(cells), "cells")
