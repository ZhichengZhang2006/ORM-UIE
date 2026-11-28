"""Continue the approved evaluation and DUO experiments after matched training."""
import msvcrt
import os
import subprocess
import sys
import time
import statistics
from pathlib import Path

import psutil
from followup_common import ROOT, read, sha, status, write_json


def child(name, args):
    directory=ROOT/'reports/followup'
    marker=directory/(name+'_complete.json')
    dependencies=[ROOT/path for path in args if isinstance(path,str) and path.endswith('.py')]
    dependencies.extend([ROOT/'tools/followup_common.py',ROOT/'orm_model.py',ROOT/'metrics_local.py'])
    sources={str(path.relative_to(ROOT)):sha(path) for path in dependencies}
    if marker.exists() and read(marker)['sources']==sources:
        return
    status('starting_task',task=name)
    with (directory/(name+'.log')).open('a',encoding='utf-8') as stream:
        process=subprocess.Popen([sys.executable,'-u',*args],stdout=stream,stderr=subprocess.STDOUT,cwd=ROOT)
        code=process.wait()
    if code:
        raise RuntimeError(f'{name} failed with exit {code}; see reports/followup/{name}.log')
    write_json(marker,dict(sources=sources,exit_code=code))


def final_report():
    lines=['# ORM-UIE V2 补充实验报告', '',
           '原首轮结果保存在 reports/EXPERIMENT_REPORT.md。本报告汇总同种子同预算对照和冻结模型的下游评价。', '',
           '## 有参考测试的公平预算对照', '',
           '| 数据集 | 种子数 | A0 PSNR | A1 PSNR | A1−A0（dB） |', '|---|---:|---:|---:|---:|']
    matched=read(ROOT/'reports/matched/results.json')
    for dataset in ('UIEB','LSUI','UFO','EUVP-s','EUVP-d'):
        group=[row for row in matched if row['dataset']==dataset]
        if len(group)!=3:
            raise ValueError('Final matched-budget report needs three seeds per dataset')
        before=statistics.mean(row['baseline']['mean']['psnr'] for row in group)
        after=statistics.mean(row['candidate']['mean']['psnr'] for row in group)
        lines.append(f'| {dataset} | 3 | {before:.4f} | {after:.4f} | {after-before:+.4f} |')
    lines+=['', '各数据集每个种子与冻结 A1 使用相同训练预算，按验证选权重。完整逐图指标和三种子差值见 matched/REPORT.md。', '',
            '## 部署效率', '', '| 尺寸 | 模型 | 参数 | P50（ms） | P95（ms） | 额外峰值显存（MiB） |',
            '|---|---|---:|---:|---:|---:|']
    profile=read(ROOT/'reports/followup/efficiency.json')
    for side,methods in profile['sizes'].items():
        for method,result in methods.items():
            lines.append(f'| {side} | {method} | {result["parameters"]} | {result["p50_ms"]:.3f} | '
                         f'{result["p95_ms"]:.3f} | {result["extra_peak_mib"]:.1f} |')
    lines+=['', '测量覆盖完整 FP32 前向、变换和重建，采用交替模型执行。磁盘读写与 CPU 解码未计入。GPU 共享状态保存在 efficiency.json，显存为共享驻留模型和输入之外的增量。', '',
            '## 原尺寸无参考测试', '', '| 数据集 | 输入 | UIQM | UCIQE | NIQE |', '|---|---|---:|---:|---:|']
    for dataset in ('U45','C60'):
        for method in ('raw','A0','A1'):
            score=read(ROOT/'tests_native'/dataset/method/'summary.json')['mean']
            lines.append(f'| {dataset} | {method} | {score["uiqm_block10_v1"]:.4f} | '
                         f'{score["uciqe_lab_unit_v1"]:.4f} | {score["niqe_pyiqa"]:.4f} |')
    lines+=['', '原尺寸评价与首轮 256×256 主表单列。A0、A1 采用种子 42 的 UIEB 验证权重。', '',
            '## 几何关键点评价', '', '| 数据集 / 变换 / 输入 | 重复率 | 正确匹配率 | RANSAC 内点率 | 正确匹配数 |',
            '|---|---:|---:|---:|---:|']
    for key,score in read(ROOT/'reports/followup/keypoints.json')['mean'].items():
        lines.append(f'| {key} | {score["repeatability"]:.4f} | {score["correct_match_rate"]:.4f} | '
                     f'{score["ransac_inlier_rate"]:.4f} | {score["correct_matches"]:.2f} |')
    lines+=['', 'SIFT 每图最大预算为 512，实际检出数量记录在 keypoints.csv。已知单应变换用于正确性评价，重复率以半径 3 像素内的一对一最大匹配计算。结果属于合成几何扰动评价。', '',
            '## 检测与研究结论范围', '',
            'DUO 固定检测器、各增强视图重训及 YOLOv8s 迁移结果见 DETECTION_REPORT.md。YOLOv8s 与 YOLOv8n 属于同一系列的不同容量，这组结果检验容量迁移。所有检测器均使用相同划分和 100 轮训练预算，增强器冻结。', '',
            'A1 是保留下来的轻量候选。M2、M3 的有效性应依据首轮结构和统计标签对照，本轮下游结果不会自动证实未被保留的模块。合成噪声监督并未验证真实传感器噪声标定。检测器每种配置仅使用一个种子，近重复场景的独立性仍受数据元信息限制。']
    (ROOT/'reports/followup/FOLLOWUP_REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def main():
    os.chdir(ROOT)
    directory=ROOT/'reports/followup'
    directory.mkdir(parents=True,exist_ok=True)
    os.environ['ORM_SUPERVISOR_PID']=str(os.getpid())
    os.environ['WANDB_MODE']='disabled'
    os.environ['COMET_MODE']='DISABLED'
    os.environ['YOLO_CONFIG_DIR']=str(ROOT/'cache/ultralytics')
    os.environ['YOLO_AUTOINSTALL']='false'
    with (directory/'queue.lock').open('a+b') as lock:
        lock.seek(0)
        try:
            msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        except OSError:
            raise SystemExit('The follow-up queue is already running.')
        try:
            status('waiting_matched_training',message='Waiting for the running matched-budget queue')
            while True:
                state=read(ROOT/'reports/matched/status.json')
                if state['phase']=='completed':
                    break
                if state['phase']=='failed' or not psutil.pid_exists(state['pid']):
                    raise RuntimeError('Matched-budget queue failed or exited before completion')
                time.sleep(10)
            child('efficiency',['tools/assess_followup.py','profile'])
            child('native_quality',['tools/assess_followup.py','native'])
            child('keypoints',['tools/assess_followup.py','keypoints'])
            child('duo_export',['tools/duo_local.py'])
            child('detection',['tools/detection_local.py'])
            final_report()
            status('completed',message='Matched baselines, efficiency, native NR quality, keypoints and DUO detection completed')
        except Exception as error:
            status('failed',error=str(error))
            raise


if __name__=='__main__':
    main()

