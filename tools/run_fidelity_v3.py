"""Run the predeclared P0-P4 sequence with validation-only model selection."""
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
PILOT = ('UIEB', 'LSUI', 'EUVP-d')
ORIGINAL = {
    'UIEB': ROOT/'runs/UIEB/A0_real_s42/initial/best.pt',
    'LSUI': ROOT/'runs_matched/LSUI/A0_s42/extend_96/best.pt',
    'EUVP-d': ROOT/'runs/EUVP-d/A0_real_s42/initial/best.pt',
}


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def status(phase, **detail):
    value = {'phase': phase, 'detail': detail, 'updated': datetime.now().astimezone().isoformat(),
             'pid': os.getpid()}
    write_json(REPORT/'status.json', value)
    print(f'[{datetime.now():%Y-%m-%d %H:%M:%S}] {phase}: {detail}', flush=True)


def child(args, log):
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open('a', encoding='utf-8') as stream:
        command = [sys.executable, '-u', *map(str, args)]
        stream.write('\n'+subprocess.list2cmdline(command)+'\n')
        stream.flush()
        process = subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, text=True,
                                   encoding='utf-8', errors='replace')
        for line in process.stdout:
            print(line, end='', flush=True)
            stream.write(line)
            stream.flush()
        exitcode = process.wait()
    if exitcode:
        raise RuntimeError(f'Exit {exitcode}, see {log}')


def run(dataset, variant, structure='P2'):
    folder = ROOT/'runs_fidelity_v3'/dataset/variant
    summary = folder/'summary.json'
    if summary.exists():
        value = read(summary)
        if value['smoke'] or value['last_step'] != 8000 or value['best_checkpoint_sha256'] != sha(folder/'best.pt'):
            raise ValueError(f'Invalid finished run: {folder}')
        return value
    status('training', dataset=dataset, variant=variant, structure=structure, step_goal=8000,
           run=str(folder.relative_to(ROOT)))
    args = ['train_fidelity_v3.py', '--dataset', dataset, '--variant', variant,
            '--structure', structure, '--init', ORIGINAL[dataset], '--run', folder,
            '--steps', 8000, '--val-every', 500, '--seed', 42]
    child(args, folder/'train.log')
    return read(summary)


def pilot():
    result = {}
    for dataset in PILOT:
        result[dataset] = {}
        for variant in ('P0', 'P1', 'P2', 'P3'):
            result[dataset][variant] = run(dataset, variant)['best']
            write_json(REPORT/'pilot_quality.json', result)
    # Same candidate on both primary development sets. Select by improvement
    # over each dataset's P0, so LSUI's absolute PSNR cannot dominate UIEB.
    scores = {variant: sum(result[d][variant]['psnr']-result[d]['P0']['psnr']
                           for d in ('UIEB', 'LSUI'))/2
              for variant in ('P0', 'P1', 'P2', 'P3')}
    # Freshly migrated heads differ from P0 by a few micro-dB in FP32. Treat
    # such numerical ties as no validated structural advantage.
    structure = max(scores, key=scores.get) if max(scores.values()) >= .01 else 'P0'
    selection = {'selected_structure': structure, 'primary_sets': ['UIEB', 'LSUI'],
                 'score_mean_delta_psnr_vs_P0': scores,
                 'rule': 'maximum mean validation PSNR delta vs P0 if >=0.01 dB; otherwise P0'}
    write_json(REPORT/'structure_selection.json', selection)
    status('structure_selected', **selection)
    for dataset in PILOT:
        result[dataset]['P4'] = run(dataset, 'P4', structure)['best']
        write_json(REPORT/'pilot_quality.json', result)
    scores = {variant: sum(result[d][variant]['psnr']-result[d]['P0']['psnr']
                           for d in ('UIEB', 'LSUI', 'EUVP-d'))/3
              for variant in ('P1', 'P2', 'P3', 'P4')}
    candidate = max(scores, key=scores.get) if max(scores.values()) >= .01 else 'P4'
    final = {'candidate': candidate, 'structure_for_P4': structure,
             'score_mean_delta_psnr_vs_P0': scores,
             'pilot_val': result,
             'rule': 'candidate among P1-P4 by mean validation PSNR delta vs P0 on 3 pilot sets if >=0.01 dB; otherwise P4 diagnostic fallback'}
    write_json(REPORT/'pilot_selection.json', final)
    status('pilot_completed', candidate=candidate, structure_for_P4=structure,
           mean_delta_psnr=scores[candidate])
    return final


def main():
    os.chdir(ROOT)
    REPORT.mkdir(parents=True, exist_ok=True)
    with (REPORT/'queue.lock').open('a+b') as lock:
        lock.seek(0)
        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            raise SystemExit('V3 queue is already running')
        try:
            pilot()
        except Exception as error:
            status('failed', error=str(error))
            raise


if __name__ == '__main__':
    main()

