"""Match A0 seeds and optimization budgets to the frozen A1 experiment."""
import csv
import json
import msvcrt
import os
import statistics
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from runtime_local import sha, write_json

PAIRED = ('UIEB', 'LSUI', 'UFO', 'EUVP-s', 'EUVP-d')
SEEDS = (42, 123, 2026)
REPORTS = ROOT / 'reports/matched'


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def status(phase, **detail):
    value = dict(phase=phase, detail=detail, pid=os.getpid(), updated=datetime.now().astimezone().isoformat())
    write_json(REPORTS / 'status.json', value)
    print(f'[{datetime.now():%H:%M:%S}] {phase} {detail}', flush=True)


def run_child(log, arguments):
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open('a', encoding='utf-8') as stream:
        stream.write('\n' + subprocess.list2cmdline([sys.executable, '-u', *map(str, arguments)]) + '\n')
        stream.flush()
        process = subprocess.Popen([sys.executable, '-u', *map(str, arguments)], stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace')
        for line in process.stdout:
            print(line, end='', flush=True)
            stream.write(line)
            stream.flush()
        code = process.wait()
    if code:
        raise RuntimeError(f'Task exited {code}; see {log}')


def train(dataset, seed, epochs, directory, total, initialization=None):
    summary = directory / 'summary.json'
    if summary.exists():
        value = read(summary)
        if value['epochs'] != epochs or value['smoke'] or value['checkpoint_sha256'] != sha(directory/'best.pt'):
            raise ValueError(f'Invalid completed stage {directory}')
        return directory
    status('training', dataset=dataset, variant='A0', seed=seed, run=str(directory),
           epochs=epochs, cumulative_start=total-epochs, total=total)
    args = ['train_local.py', '--dataset', dataset, '--variant', 'A0', '--mode', 'real',
            '--seed', seed, '--epochs', epochs, '--run', directory]
    if initialization:
        args += ['--init', initialization, '--lr', '0.00008']
    run_child(directory/'train.log', args)
    return directory


def score(dataset, checkpoint, directory):
    summary = directory/'summary.json'
    if summary.exists():
        value = read(summary)
        if value['checkpoint_sha256'] != sha(checkpoint):
            raise ValueError(f'Existing evaluation has a different checkpoint: {directory}')
        return directory
    status('testing', dataset=dataset, checkpoint=str(checkpoint), output=str(directory))
    run_child(directory/'score.log', ['evaluate_local.py', '--checkpoint', checkpoint,
                                   '--dataset', dataset, '--output', directory, '--niqe'])
    return directory


def summarize(records):
    write_json(REPORTS/'results.json', records)
    lines = ['# ORM-UIE V2 同种子同预算对照', '',
             '每组比较使用相同数据清单、种子和优化更新预算。A1 的权重与评价结果冻结复用。', '',
             '| 数据集 | 种子 | 轮数 | A0 PSNR | A1 PSNR | A1−A0 | A0 SSIM | A1 SSIM |',
             '|---|---:|---:|---:|---:|---:|---:|---:|']
    grouped = {}
    for item in records:
        if item['dataset'] not in PAIRED:
            continue
        before, after = item['baseline']['mean'], item['candidate']['mean']
        difference = after['psnr']-before['psnr']
        lines.append(f'| {item["dataset"]} | {item["seed"]} | {item["epochs"]} | {before["psnr"]:.4f} | '
                     f'{after["psnr"]:.4f} | {difference:+.4f} | {before["ssim"]:.4f} | {after["ssim"]:.4f} |')
        grouped.setdefault(item['dataset'], []).append(difference)
    lines += ['', '| 数据集 | 已完成种子 | PSNR 差值均值 ± 种子标准差 |', '|---|---:|---:|']
    for dataset, values in grouped.items():
        deviation = f' ± {statistics.stdev(values):.4f}' if len(values)>1 else ''
        lines.append(f'| {dataset} | {len(values)}/3 | {statistics.mean(values):+.4f}{deviation} |')
    lines += ['', '研究机制的有效性应结合结构和统计监督对照判断。三种子波动不等于总体显著性检验。']
    (REPORTS/'REPORT.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')


def main():
    os.chdir(ROOT)
    REPORTS.mkdir(parents=True, exist_ok=True)
    with (REPORTS/'queue.lock').open('a+b') as lock:
        lock.seek(0)
        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            raise SystemExit('The matched-budget queue is already running.')
        records = []
        plan = []
        for dataset in PAIRED:
            for seed in SEEDS:
                candidate = read(Path('runs')/dataset/f'A1_real_s{seed}'/'selection.json')
                budget = candidate['cumulative_epochs']
                if budget not in (64, 96, 128, 160, 192):
                    raise ValueError(f'Unsupported saved training budget {budget}')
                plan.append(dict(dataset=dataset, seed=seed, epochs=budget,
                                 candidate_checkpoint=candidate['selected'],
                                 candidate_sha256=sha(candidate['selected'])))
        write_json(REPORTS/'plan.json', plan)
        summarize(records)
        try:
            for item in plan:
                dataset, seed, budget = item['dataset'], item['seed'], item['epochs']
                base = Path('runs')/dataset/'A0_real_s42'/'initial' if seed == 42 else Path('runs_matched')/dataset/f'A0_s{seed}'/'initial'
                stages = [train(dataset, seed, 64, base, 64)]
                for end in range(96, budget+1, 32):
                    directory = Path('runs_matched')/dataset/f'A0_s{seed}'/f'extend_{end}'
                    stages.append(train(dataset, seed, 32, directory, end, stages[-1]/'last.pt'))
                selected = max(stages, key=lambda folder: read(folder/'summary.json')['best_psnr'])/'best.pt'
                output = Path('tests_matched')/dataset/f'A0_s{seed}'
                baseline_score = score(dataset, selected, output)
                candidate_score = read(Path('tests_output')/dataset/f'final_seed{seed}'/'summary.json')
                if candidate_score['checkpoint_sha256'] != item['candidate_sha256']:
                    raise ValueError('Frozen candidate has changed')
                records.append(dict(dataset=dataset, seed=seed, epochs=budget, baseline=read(baseline_score/'summary.json'),
                                    candidate=candidate_score, baseline_checkpoint=str(selected)))
                if dataset == 'UIEB':
                    for target in ('U45', 'C60'):
                        target_output = score(target, selected, Path('tests_matched')/target/f'UIEB_A0_s{seed}')
                        target_candidate = read(Path('tests_output')/target/f'UIEB_seed{seed}'/'summary.json')
                        if target_candidate['checkpoint_sha256'] != item['candidate_sha256']:
                            raise ValueError('Unpaired candidate differs from UIEB checkpoint')
                        records.append(dict(dataset=target, seed=seed, epochs=budget,
                                            baseline=read(target_output/'summary.json'), candidate=target_candidate,
                                            baseline_checkpoint=str(selected)))
                summarize(records)
            status('completed', paired=15, unpaired=6)
        except Exception as error:
            status('failed', error=str(error))
            raise


if __name__ == '__main__':
    main()

