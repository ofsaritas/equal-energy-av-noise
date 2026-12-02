"""Resume the locked Tier 1 matrix after other GPU jobs, then publish its analysis."""

import argparse
from datetime import datetime
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time


ROOT = Path(__file__).resolve().parents[2]
STATE = ROOT / 'result' / 'saeen_unattended'
REVISION = ROOT / 'tex' / 'energy_dc_revision'
DATASETS = {'avmnist': 'AV-MNIST', 'ave': 'AVE', 'cremad': 'CREMA-D'}
VARIANTS = {'saeen_static': 'Static', 'saeen_dynamic': 'Dynamic'}
CONTROLS = {'ex_rand': 'White', 'ex_rsn': 'Random spectrum', 'ex_spec': 'Signal power'}
METHODS = (*CONTROLS, 'ex_low', *VARIANTS, 'saeen_shuffle')


def matrix():
    for seed in range(200, 210):
        for method in METHODS:
            for ds in DATASETS:
                yield ds, method, seed


def result_path(ds, method, seed):
    return Path('result') / f'v2_{ds}' / f'{method}_s{seed}.json'


def missing():
    pending = []
    for ds, method, seed in matrix():
        path = ROOT / result_path(ds, method, seed)
        try:
            r = json.loads(path.read_text(encoding='utf-8'))
            args = r['args']
            if (r['seed'], r['method'], r['status'], args['dataset'], len(r['log'])) != (
                seed, method, 'CONFIRMATORY', ds, 30 if ds == 'avmnist' else 50
            ) or not math.isfinite(r['test_clean']['fused']):
                raise ValueError('unexpected run metadata')
        except (OSError, ValueError, KeyError, TypeError):
            pending.append((ds, method, seed))
    return pending


def gpu_idle():
    completed = subprocess.run(
        ['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader,nounits'],
        text=True, capture_output=True, timeout=15, check=True,
    )
    return not completed.stdout.strip()


def other_queue_recent():
    cutoff = time.time() - 180
    for ds in DATASETS:
        for lock in (ROOT / 'result' / f'v2_{ds}').glob('.lock_*'):
            log = lock.with_name(lock.name.removeprefix('.lock_') + '.log')
            try:
                if max(log.stat().st_mtime, lock.stat().st_mtime) >= cutoff:
                    return True
            except FileNotFoundError:
                continue
    return False


def train_one(job, attempts):
    ds, method, seed = job
    output = ROOT / result_path(*job)
    # Leave an existing malformed or incomplete file for its owner to inspect.
    if output.exists() or output.with_name(f'.lock_{output.stem}').exists():
        return False
    bash = Path(r'C:\Program Files\Git\bin\bash.exe')
    logs = STATE / 'training'
    logs.mkdir(exist_ok=True)
    env = os.environ.copy()
    env['PATH'] = str(Path(sys.executable).parent) + os.pathsep + env['PATH']
    env.pop('GPU_FRAC', None)
    key = f'{ds}_{output.stem}'
    attempts[key] = attempts.get(key, 0) + 1
    (STATE / 'attempts.json').write_text(json.dumps(attempts, indent=2), encoding='utf-8')
    previous_log = output.with_suffix('.log')
    if previous_log.exists():
        shutil.copy2(previous_log, logs / f'{key}_before_attempt{attempts[key]}.log')
    with (logs / f'{key}_attempt{attempts[key]}.log').open('w', encoding='utf-8') as log:
        print(f'Starting {key}', flush=True)
        subprocess.run([str(bash), 'kod/sipn/run_one_v2.sh', ds, method, str(seed)],
                       cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    return True


def publish():
    with tempfile.TemporaryDirectory(dir=STATE) as tmp:
        stage = Path(tmp)
        for job in matrix():
            relative = result_path(*job)
            target = stage / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / relative, target)
        subprocess.run([sys.executable, '-I', str(ROOT / 'kod/sipn/confirm_v2_stats.py')],
                       cwd=stage, stdout=subprocess.DEVNULL, check=True)
        report = stage / 'result'
        summary = json.loads((report / 'confirm_v2_ozet.json').read_text(encoding='utf-8'))
        latex = stage / 'latex'
        latex.mkdir()
        for item in REVISION.iterdir():
            if item.is_file() and (item.suffix in ('.tex', '.bib') or item.name.startswith('fig_')):
                shutil.copy2(item, latex / item.name)
        paper = latex / 'main.tex'
        paper.write_text(revise(paper.read_text(encoding='utf-8'), summary), encoding='utf-8')
        with (STATE / 'latex-build.log').open('w', encoding='utf-8') as log:
            latexmk = r'C:\Program Files\MiKTeX\miktex\bin\x64\latexmk.exe'
            subprocess.run([latexmk, '-pdf', '-interaction=nonstopmode', '-halt-on-error', 'main.tex'],
                           cwd=latex, stdout=log, stderr=subprocess.STDOUT, check=True)
        build_log = (latex / 'main.log').read_text(encoding='utf-8', errors='replace')
        if 'undefined references' in build_log or 'undefined citations' in build_log:
            raise ValueError('Unresolved LaTeX references or citations')
        for name in ('confirm_v2_sonuc.md', 'confirm_v2_ozet.json'):
            (report / name).replace(STATE / name)
        (latex / 'main.pdf').replace(REVISION / 'main.pdf')
        paper.replace(REVISION / 'main.tex')
        (STATE / 'completed.txt').write_text(datetime.now().isoformat(), encoding='utf-8')


def revise(source, summary):
    rows = []
    passed = {method: [] for method in VARIANTS}
    for ds, name in DATASETS.items():
        for method, variant in VARIANTS.items():
            qualifies = []
            for control, label in CONTROLS.items():
                pair = summary[ds][f'{method}-{control}']
                corr, clean, adjusted = pair['corr'], pair['clean'], pair['holm']
                if corr['n'] != 10 or not all(math.isfinite(v) for v in
                    (corr['mean'], corr['lo'], corr['hi'], clean['mean'], adjusted)):
                    raise ValueError(f'Invalid primary comparison: {ds} {method} {control}')
                rows.append(f"{name} & {variant} & {label} & {corr['mean']:+.2f} & "
                            f"[{corr['lo']:+.2f}, {corr['hi']:+.2f}] & {adjusted:.4f} & "
                            f"{clean['mean']:+.2f} " + r'\\')
                if control != 'ex_spec':
                    qualifies.append(corr['mean'] > 0 and adjusted < .05 and clean['mean'] >= -1)
            if all(qualifies):
                passed[method].append(name)
    winners = [f"{VARIANTS[m].lower()} SAEEN ({', '.join(ds)})"
               for m, ds in passed.items() if len(ds) >= 2]
    verdict = ('The prespecified benchmark superiority criterion was met by ' + ' and '.join(winners) + '.'
               if winners else 'Neither SAEEN variant met the prespecified benchmark superiority criterion.')
    block = r'''\subsection{SAEEN under matched real-space energy}
Table~\ref{tab:saeen-matched} gives ten-seed paired differences for the mean accuracy over 12 corruption conditions. Each dataset has a six-test Holm family. The prespecified criterion required a positive Holm-adjusted result ($p<0.05$) against both random controls on at least two datasets, with a mean clean-accuracy loss no greater than one percentage point for each comparison.
''' + verdict + r'''
These results use previously examined benchmarks, and CREMA-D shares speakers across splits.

\begin{table}[p]
\centering\small
\resizebox{\textwidth}{!}{\begin{tabular}{lllrrrr}
\toprule
Dataset & SAEEN & Control & Difference & 95\% CI & Holm $p$ & Clean difference \\
\midrule
''' + '\n'.join(rows) + r'''
\bottomrule
\end{tabular}}
\caption{Paired differences in percentage points (SAEEN minus control). Confidence intervals are unadjusted.}
\label{tab:saeen-matched}
\end{table}

'''
    replacements = {
        'Whether sensitivity-aware equal-energy noise (SAEEN) improves on matched random controls remains open.':
            'We also compare sensitivity-aware equal-energy noise (SAEEN) with matched random controls. ' + verdict,
        'Comparisons with exact-energy white and random-spectrum controls are ongoing.':
            r'Exact-energy comparisons are reported in Table~\ref{tab:saeen-matched}.',
        r'\section{Discussion and limitations}': block + r'\section{Discussion and limitations}',
        'Whether SAEEN outperforms energy-matched random controls remains open pending the main experiments.': verdict,
    }
    for old, new in replacements.items():
        if source.count(old) != 1:
            raise ValueError(f'Revision anchor missing or ambiguous: {old}')
        source = source.replace(old, new, 1)
    return source


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--status', action='store_true')
    status = parser.parse_args().status
    pending = missing()
    print(f'{datetime.now().isoformat(timespec="seconds")} Tier 1: {210 - len(pending)}/210', flush=True)
    if status or (STATE / 'completed.txt').exists():
        return
    STATE.mkdir(parents=True, exist_ok=True)
    with (STATE / 'scheduler.log').open('a', encoding='utf-8', buffering=1) as log:
        from contextlib import redirect_stdout, redirect_stderr
        with redirect_stdout(log), redirect_stderr(log):
            print(f'{datetime.now().isoformat(timespec="seconds")} Tier 1: {210 - len(pending)}/210')
            if not pending:
                publish()
                print('Analysis and compiled revision published.')
                return
            if other_queue_recent() or not gpu_idle():
                print('Deferred: another training job or GPU process is active.')
                return
            path = STATE / 'attempts.json'
            attempts = json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}
            for ds, method, seed in pending:
                if attempts.get(f'{ds}_{method}_s{seed}', 0) < 3 and train_one((ds, method, seed), attempts):
                    return
            print('Blocked: missing runs have existing output/locks or exhausted attempts.')


if __name__ == '__main__':
    main()
