"""Sequential stage gates, frozen model selection, and independent dataset training."""
import csv
import json
import msvcrt
import os
import statistics
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

from data_local import prepare, PAIRED
from runtime_local import sha, write_json

ROOT = Path(__file__).resolve().parent


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def status(phase, detail):
    write_json('reports/status.json', {'phase': phase, 'detail': detail, 'pid': os.getpid(),
                                      'updated': datetime.now().astimezone().isoformat()})
    print(datetime.now().strftime('%Y-%m-%d %H:%M:%S'), phase, detail, flush=True)


def launch(log, arguments):
    log = Path(log)
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open('a', encoding='utf-8') as file:
        file.write('\n' + subprocess.list2cmdline([sys.executable, '-u', *map(str, arguments)]) + '\n')
        file.flush()
        process = subprocess.Popen([sys.executable, '-u', *map(str, arguments)], stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace', bufsize=1)
        for line in process.stdout:
            file.write(line)
            file.flush()
            print(line, end='', flush=True)
        code = process.wait()
    if code:
        raise RuntimeError(f'Experiment exited {code}; inspect {log}')


def train(dataset, variant, mode='real', seed=42, extension=0, init=None):
    name = f'{variant}_{mode}_s{seed}'
    directory = Path('runs')/dataset/name/('initial' if extension == 0 else f'extend_{extension}')
    marker = directory/'summary.json'
    epochs = 64 if extension == 0 else 32
    if marker.exists():
        result = read(marker)
        if result['epochs'] != epochs or result['smoke'] or result['checkpoint_sha256'] != sha(directory/'best.pt'):
            raise ValueError(f'Incomplete or corrupt completed run {directory}')
        return directory
    status('training', {'dataset': dataset, 'variant': variant, 'mode': mode, 'seed': seed,
                        'run': str(directory), 'epoch_budget': epochs, 'extension': extension})
    arguments = ['train_local.py', '--dataset', dataset, '--variant', variant, '--mode', mode,
                 '--seed', seed, '--run', directory, '--epochs', epochs]
    if init:
        arguments += ['--init', init, '--lr', '0.00008']
    launch(directory/'train.log', arguments)
    update_report()
    return directory


def score(dataset, checkpoint, output):
    summary = Path(output)/'summary.json'
    if summary.exists():
        if read(summary)['checkpoint_sha256'] != sha(checkpoint):
            raise ValueError('Cannot overwrite evaluation for a different checkpoint')
        return
    status('testing', {'dataset': dataset, 'checkpoint': str(checkpoint), 'output': str(output)})
    launch(Path(output)/'score.log', ['evaluate_local.py', '--checkpoint', checkpoint, '--dataset', dataset,
                                    '--output', output, '--niqe'])
    update_report()


def final_training(dataset, variant, mode, seed):
    directory = train(dataset, variant, mode, seed)
    phases = [directory]
    extension = 0
    decisions = []
    while True:
        with (directory/'history.csv').open(encoding='utf-8') as file:
            history = list(csv.DictReader(file))
        prior, latest = history[-16:-8], history[-8:]
        loss_prior = statistics.median(float(row['train_loss']) for row in prior)
        loss_latest = statistics.median(float(row['train_loss']) for row in latest)
        loss_change = (loss_prior-loss_latest)/max(abs(loss_prior), 1e-8)
        val_change = max(float(row['val_psnr']) for row in latest)-max(float(row['val_psnr']) for row in prior)
        decision = {'loss_relative_decrease': loss_change, 'validation_recent_improvement_db': val_change,
                    'loss_plateau': loss_change < 0.005, 'validation_improving': val_change >= 0.02,
                    'cumulative_epochs': 64+extension*32}
        decisions.append(decision)
        if loss_change < 0.005 or val_change < 0.02 or extension >= 4:
            break
        extension += 1
        directory = train(dataset, variant, mode, seed, extension, directory/'last.pt')
        phases.append(directory)
    selected = max(phases, key=lambda folder: read(folder/'summary.json')['best_psnr'])
    write_json(directory.parent/'selection.json', {'phases': list(map(str, phases)), 'decisions': decisions,
                                                  'selected': str(selected/'best.pt'),
                                                  'cumulative_epochs': 64+extension*32})
    return selected/'best.pt'


def update_report():
    lines = ['# ORM-UIE V2 本机实验实时报告', '',
             '此文件随各项训练和正式测试完成更新，当前状态见 status.json。', '',
             '## 已完成训练', '', '| 数据集 | 运行 | 轮数 | 最佳验证 PSNR | 最佳轮次 |',
             '|---|---|---:|---:|---:|']
    for path in sorted(Path('runs').glob('*/*/*/summary.json')):
        value = read(path)
        if 'best_psnr' in value:
            lines.append(f'| {path.parts[1]} | {path.parent.parent.name}/{path.parent.name} | '
                         f'{value["epochs"]} | {value["best_psnr"]:.4f} | {value["best_epoch"]} |')
    lines += ['', '## 已完成的独立测试', '', '| 数据集 / 配置 | 数量 | PSNR | SSIM | ΔE00 | UIQM | UCIQE | NIQE |',
              '|---|---:|---:|---:|---:|---:|---:|---:|']
    results = []
    for path in sorted(Path('tests_output').glob('*/*/summary.json')):
        value = read(path)
        means = value['mean']
        cells = [f'{means[key]:.4f}' if key in means else '—' for key in
                 ('psnr','ssim','deltae00','uiqm_block10_v1','uciqe_lab_unit_v1','niqe_pyiqa')]
        lines.append(f'| {path.parent.parent.name}/{path.parent.name} | {value["count"]} | '+ ' | '.join(cells)+' |')
        results.append(value)
    grouped = {}
    for path in sorted(Path('tests_output').glob('*/final_seed*/summary.json')):
        result = read(path)
        grouped.setdefault(result['dataset'], []).append(result)
    lines += ['', '## 最终配置的多种子均值和标准差', '',
              '| 数据集 | 已完成种子 | PSNR | SSIM | ΔE00 |', '|---|---:|---:|---:|---:|']
    for dataset, group in grouped.items():
        cells = []
        for metric in ('psnr','ssim','deltae00'):
            values = [result['mean'][metric] for result in group]
            cells.append(f'{statistics.mean(values):.4f} ± {statistics.stdev(values):.4f}' if len(values)>1 else f'{values[0]:.4f}')
        lines.append(f'| {dataset} | {len(group)}/3 | '+ ' | '.join(cells)+' |')
    lines += ['', '所有正式测试在配置锁定后执行。有参考与无参考主表均为 256×256、FP32、浮点评分。',
              '研究假设的效果需由 A0 及结构、统计监督对照支持，合成统计标签只用于训练。',
              '划分清洗与 UFO 的几何处理见 manifests，各原始数据仍存放于 D:/DataSet。',
              'UIQM 采用本地 Block10 实现，依据 Deep-SESR 的 RGB 口径。',
              '实现依据见 https://github.com/xahidbuffon/Deep_SESR/blob/master/utils/uiqm_utils.py 。',
              'UCIQE 使用归一化 Lab 口径。NIQE 使用 PyIQA，协议差异应在跨工作比较时核对。']
    Path('reports/EXPERIMENT_REPORT.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    write_json('reports/test_results.json', results)


def run():
    update_report()
    for name in (*PAIRED, 'U45', 'C60'):
        status('data_audit', name)
        prepare(name)
    # Main structure exploration, with a baseline under the same full-batch protocol.
    runs = {}
    for dataset in ('UIEB', 'LSUI', 'EUVP-d'):
        for variant in ('A0', 'A1', 'A2', 'A3', 'A4'):
            runs[dataset, variant] = train(dataset, variant)
        if dataset == 'UIEB':
            train(dataset, 'A1_raw')
    def mean_gain(variant):
        return statistics.mean(read(runs[d,variant]/'summary.json')['best_psnr']-
                               read(runs[d,'A0']/'summary.json')['best_psnr'] for d in ('UIEB','LSUI','EUVP-d'))
    stat_variant = max(('A3','A4'), key=mean_gain)
    write_json('reports/structure_selection.json', {'selected_stat_structure': stat_variant,
                                                  'mean_validation_gain_db': {v:mean_gain(v) for v in ('A1','A2','A3','A4')}})
    candidates = [(variant, 'real', runs['UIEB',variant]) for variant in ('A1','A2','A3','A4')]
    for mode in ('no_stat','stat','simplified'):
        candidates.append((stat_variant, mode, train('UIEB', stat_variant, mode)))
    selected = max(candidates, key=lambda row: read(row[2]/'summary.json')['best_psnr'])
    variant, mode, _ = selected
    lock = Path('reports/final_configuration.json')
    chosen = {'variant':variant, 'mode':mode, 'selection':'highest UIEB validation mean PSNR',
              'candidates':[{'variant':v,'mode':m,'psnr':read(p/'summary.json')['best_psnr']} for v,m,p in candidates]}
    if lock.exists() and read(lock) != chosen:
        raise ValueError('Frozen model selection changed')
    write_json(lock, chosen)
    for dataset in PAIRED:
        baseline = train(dataset, 'A0')
        score(dataset, baseline/'best.pt', Path('tests_output')/dataset/'A0_seed42')
        for seed in (42,123,2026):
            checkpoint = final_training(dataset, variant, mode, seed)
            score(dataset, checkpoint, Path('tests_output')/dataset/f'final_seed{seed}')
            if dataset == 'UIEB':
                for target in ('U45','C60'):
                    score(target, checkpoint, Path('tests_output')/target/f'UIEB_seed{seed}')
                if seed == 42:
                    for target in ('U45','C60'):
                        score(target, baseline/'best.pt', Path('tests_output')/target/'A0_seed42')
    update_report()
    status('completed', 'Five paired datasets and U45/C60, three final-model seeds.')


def main():
    os.chdir(ROOT)
    Path('reports').mkdir(exist_ok=True)
    with Path('reports/suite.lock').open('a+b') as lock:
        lock.seek(0)
        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            raise SystemExit('An ORM experiment suite is already running.')
        try:
            run()
        except Exception as error:
            status('failed', str(error))
            raise


if __name__ == '__main__':
    main()

