"""Locked follow-up: three-seed P0/candidate fine-tuning and test evaluation."""
import json
import msvcrt
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from runtime_local import sha, write_json

REPORT = ROOT/'reports/fidelity_v3'
DATASETS = ('UIEB', 'LSUI', 'UFO', 'EUVP-s', 'EUVP-d')
SEEDS = (42, 123, 2026)
PILOT = ('UIEB', 'LSUI', 'EUVP-d')


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def status(phase, **detail):
    write_json(REPORT/'final_status.json', {'phase': phase, 'detail': detail, 'pid': os.getpid(),
                                            'updated': datetime.now().astimezone().isoformat()})
    print(f'[{datetime.now():%Y-%m-%d %H:%M:%S}] {phase}: {detail}', flush=True)


def child(args, log):
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open('a', encoding='utf-8') as stream:
        command = [sys.executable, '-u', *map(str, args)]
        stream.write('\n'+subprocess.list2cmdline(command)+'\n')
        stream.flush()
        process = subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace')
        for line in process.stdout:
            print(line, end='', flush=True)
            stream.write(line); stream.flush()
        code = process.wait()
    if code:
        raise RuntimeError(f'Exit {code}; inspect {log}')


def train(dataset, seed, variant, structure, init):
    folder = ROOT/'runs_fidelity_v3'/dataset/(variant if seed == 42 and dataset in PILOT else f'{variant}_s{seed}')
    summary = folder/'summary.json'
    if summary.exists():
        value = read(summary)
        if value['smoke'] or value['last_step'] != 8000 or value['config']['init_sha256'] != sha(init):
            raise ValueError(f'Invalid existing run: {folder}')
        if value['best_deploy_sha256'] != sha(folder/'best_deploy.pt'):
            raise ValueError(f'Changed deployment checkpoint: {folder}')
        return folder
    status('training', dataset=dataset, seed=seed, variant=variant, total_steps=8000,
           run=str(folder.relative_to(ROOT)))
    child(['train_fidelity_v3.py', '--dataset', dataset, '--variant', variant,
           '--structure', structure, '--init', init, '--run', folder,
           '--steps', 8000, '--val-every', 500, '--seed', seed], folder/'train.log')
    return folder


def score(dataset, variant, seed, checkpoint, niqe=False):
    output = ROOT/'tests_fidelity_v3'/dataset/f'{variant}_s{seed}'
    summary = output/'summary.json'
    if summary.exists():
        value = read(summary)
        if value['checkpoint_sha256'] != sha(checkpoint) or value['niqe'] != niqe:
            raise ValueError(f'Invalid existing score: {output}')
        return value
    status('testing', dataset=dataset, seed=seed, variant=variant,
           checkpoint=str(checkpoint.relative_to(ROOT)))
    args = ['evaluate_fidelity_v3.py', '--checkpoint', checkpoint,
            '--dataset', dataset, '--output', output]
    if niqe:
        args.append('--niqe')
    child(args, output/'score.log')
    return read(summary)


def main():
    os.chdir(ROOT)
    REPORT.mkdir(parents=True, exist_ok=True)
    with (REPORT/'final_queue.lock').open('a+b') as lock:
        lock.seek(0)
        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            raise SystemExit('Final V3 queue is already running')
        try:
            pilot = read(REPORT/'pilot_selection.json')
            candidate, structure = pilot['candidate'], pilot['structure_for_P4']
            matched = read(ROOT/'reports/matched/results.json')
            initial = {(row['dataset'], row['seed']): ROOT/row['baseline_checkpoint']
                       for row in matched if row['dataset'] in DATASETS}
            if len(initial) != 15:
                raise ValueError('Matched A0 checkpoint catalog incomplete')
            plan = {'candidate': candidate, 'structure_for_P4': structure,
                    'seeds': list(SEEDS), 'datasets': list(DATASETS),
                    'paired_initial_sha256': {f'{d}:{s}': sha(initial[d,s])
                                              for d in DATASETS for s in SEEDS},
                    'selection_sha256': sha(REPORT/'pilot_selection.json'),
                    'protocol': 'P0 and selected candidate, both 8000 steps from same per-dataset/per-seed archived A0'}
            write_json(REPORT/'final_plan.json', plan)
            runs = {}
            for dataset in DATASETS:
                for seed in SEEDS:
                    for variant in ('P0', candidate):
                        folder = train(dataset, seed, variant, structure, initial[dataset,seed])
                        runs[f'{dataset}:{seed}:{variant}'] = str(folder.relative_to(ROOT))
                        write_json(REPORT/'final_runs.json', runs)
            status('all_training_completed', runs=len(runs))
            scores = []
            for dataset in DATASETS:
                for seed in SEEDS:
                    for variant in ('P0', candidate):
                        folder = ROOT/runs[f'{dataset}:{seed}:{variant}']
                        value = score(dataset, variant, seed, folder/'best_deploy.pt')
                        scores.append({'dataset': dataset, 'seed': seed,
                                       'variant': variant, 'summary': value})
                        write_json(REPORT/'final_scores.json', scores)
            for dataset in ('U45', 'C60'):
                for variant in ('P0', candidate):
                    folder = ROOT/runs[f'UIEB:42:{variant}']
                    value = score(dataset, variant, 42, folder/'best_deploy.pt', niqe=True)
                    scores.append({'dataset': dataset, 'seed': 42,
                                   'variant': variant, 'summary': value})
                    write_json(REPORT/'final_scores.json', scores)
            status('completed', train_runs=len(runs), test_runs=len(scores), candidate=candidate)
        except Exception as error:
            status('failed', error=str(error))
            raise


if __name__ == '__main__':
    main()

