"""Compile the completed V3 protocol, locked selection, and test comparisons."""
import csv
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from runtime_local import sha, write_json

REPORT = ROOT/'reports/fidelity_v3'
DATASETS = ('UIEB', 'LSUI', 'UFO', 'EUVP-s', 'EUVP-d')
SEEDS = (42, 123, 2026)


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def per_image(dataset, variant, seed):
    path = ROOT/'tests_fidelity_v3'/dataset/f'{variant}_s{seed}'/'per_image.csv'
    with path.open(encoding='utf-8', newline='') as stream:
        return {row['id']: row for row in csv.DictReader(stream)}


def mean_sd(values, digits=4):
    return f'{statistics.mean(values):.{digits}f} ± {statistics.stdev(values):.{digits}f}'


def main():
    if read(REPORT/'final_status.json')['phase'] != 'completed':
        raise ValueError('Final test queue has not completed')
    pilot = read(REPORT/'pilot_selection.json')
    structure = read(REPORT/'structure_selection.json')
    plan = read(REPORT/'final_plan.json')
    scores = read(REPORT/'final_scores.json')
    candidate = pilot['candidate']
    if len(scores) != 34 or plan['candidate'] != candidate:
        raise ValueError('Incomplete or inconsistent scored runs')
    scored = {(r['dataset'], r['seed'], r['variant']): r['summary'] for r in scores}
    if len(scored) != 34:
        raise ValueError('Duplicate scored run')
    rows = []
    paired_rows = []
    for dataset in DATASETS:
        sample = {'dataset': dataset}
        diffs, gains, worst = [], [], []
        for seed in SEEDS:
            before = scored[dataset, seed, 'P0']
            after = scored[dataset, seed, candidate]
            if before['count'] != after['count'] or before['manifest_sha256'] != after['manifest_sha256']:
                raise ValueError(f'Mismatched test set: {dataset}/{seed}')
            old = per_image(dataset, 'P0', seed)
            new = per_image(dataset, candidate, seed)
            if old.keys() != new.keys() or len(old) != before['count']:
                raise ValueError(f'Mismatched image IDs: {dataset}/{seed}')
            for key in old:
                paired_rows.append({'dataset': dataset, 'seed': seed, 'id': key,
                                    'delta_psnr': float(new[key]['psnr'])-float(old[key]['psnr']),
                                    'delta_ssim': float(new[key]['ssim'])-float(old[key]['ssim']),
                                    'deltae00_change': float(new[key]['deltae00'])-float(old[key]['deltae00'])})
            image_diffs = sorted(float(new[k]['psnr'])-float(old[k]['psnr']) for k in old)
            diffs.append(after['mean']['psnr']-before['mean']['psnr'])
            gains.append(sum(x>0 for x in image_diffs)/len(image_diffs))
            worst.append(statistics.mean(image_diffs[:max(1, len(image_diffs)//10)]))
        sample.update({'count': scored[dataset, 42, 'P0']['count'],
                       'P0_psnr_mean': statistics.mean(scored[dataset,s,'P0']['mean']['psnr'] for s in SEEDS),
                       'candidate_psnr_mean': statistics.mean(scored[dataset,s,candidate]['mean']['psnr'] for s in SEEDS),
                       'delta_psnr_mean': statistics.mean(diffs), 'delta_psnr_sd': statistics.stdev(diffs),
                       'P0_ssim_mean': statistics.mean(scored[dataset,s,'P0']['mean']['ssim'] for s in SEEDS),
                       'candidate_ssim_mean': statistics.mean(scored[dataset,s,candidate]['mean']['ssim'] for s in SEEDS),
                       'P0_deltae00_mean': statistics.mean(scored[dataset,s,'P0']['mean']['deltae00'] for s in SEEDS),
                       'candidate_deltae00_mean': statistics.mean(scored[dataset,s,candidate]['mean']['deltae00'] for s in SEEDS),
                       'fraction_images_psnr_gain_mean': statistics.mean(gains),
                       'worst_decile_delta_psnr_mean': statistics.mean(worst)})
        rows.append(sample)
    with (REPORT/'quality_three_seed.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    with (REPORT/'paired_per_image.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(paired_rows[0]))
        writer.writeheader(); writer.writerows(paired_rows)
    compact = [{k: r[k] for k in ('dataset', 'seed', 'variant', 'summary')} for r in scores]
    write_json(REPORT/'score_index.json', compact)
    lines = [f'# ORM-UIE v3.0 保真优先实验报告', '',
             '模型与结果版本：v3.0。原型 ZIP SHA256 `e45e1c6ee1ca2088ab4f0448615f785e887113190336fd99f1b1f8cccad7d8d2`。',
             f'方案文件 SHA256 `{sha(ROOT/"docs/Multiband_PSNR_SSIM_轻量化修改方案_2026-11-27.md")}`。', '',
             '## 核心结论', '',
             'P1–P3 新结构在开发集上未达到 0.01 dB 的预设选择门槛，最终选择原主干上的 P4 精简损失。',
             'P4 相对同预算 P0 的三种子测试 PSNR 在 UIEB、LSUI、EUVP-d 分别为 +0.0743、+0.0353、+0.0013 dB，UFO 与 EUVP-s 的验证最佳权重未变化。',
             'UIEB/LSUI 最差十分位图像的 PSNR 差值为负，整体未达到 +0.3 dB 且 SSIM 未跨五库一致改善。',
             '冻结检测器上的 P4 高于 P0，但仍明显低于原图。当前结果支持有限的损失配方改进，不支持新结构或自适应权重机制已获证实。', '',
             '## 实验协议', '',
             'P0 为原 Multiband 续训，P1 增加子像素残差，P2 再增加仿射 RGB 增益，P3 进一步加入训练期可折叠深度卷积分支。',
             f'P4 在验证选出的 {structure["selected_structure"]} 结构上使用逐图 log-MSE 与自适应 SSIM。',
             'UIEB、LSUI、EUVP-d 用于结构与损失开发；五个有参考数据集用于锁定配置后的三种子测试。',
             'P0 与每个候选从相同数据集、相同种子的既有 A0 检查点出发，均重置 AdamW，训练 8,000 步。',
             '每步 batch 8，RGB 256×256，BF16 主干及 FP32 输出/损失。学习率 500 步热身后从 2e-4 余弦降至 1e-6，weight decay 1e-3，梯度裁剪 5。',
             '所有对照使用相同随机顺序与同步翻转、90° 旋转、反射边界 0–3 像素平移。每 500 步验证，按逐图平均 PSNR 选权重。',
             'P0–P3 保留旧 loss.py 的逐图 log-MSE、L1、5×5 局部 SSIM 与可信边缘项。P4 仅用逐图 log-MSE 与同一 5×5 局部 SSIM，权重由共享特征梯度范数 EMA 控制，SSIM 最大系数 1。',
             '最终 PSNR、Gaussian11 SSIM 和 ΔE00 在裁剪至 [0,1] 的浮点预测上逐图计算。训练期 SSIM 与最终评价 SSIM 的定义不同，所有候选的评价实现相同。',
             '本轮三种子为来自既有 A0 种子 42、123、2026 检查点的配对继续训练，不是三个全新从零训练。', '',
             '这 15 份 A0 起点权重的训练/验证清单哈希已逐一核对，全部与本轮清单相同。附件原包的权重未提供可核对的训练划分，故未用它们替代这些已审计的起点。', '',
             '## 验证选择', '',
             '| 数据集 | P0 | P1 | P2 | P3 | P4 |', '|---|---:|---:|---:|---:|---:|']
    for dataset in ('UIEB', 'LSUI', 'EUVP-d'):
        vals = pilot['pilot_val'][dataset]
        lines.append('| '+dataset+' | '+' | '.join(f'{vals[p]["psnr"]:.4f} @{vals[p]["step"]}'
                                                 for p in ('P0','P1','P2','P3','P4'))+' |')
    lines += ['', f'结构选择为 {structure["selected_structure"]}，最终候选为 {candidate}。'
              '结构按 UIEB 与 LSUI 的相对 P0 验证 PSNR 均值选取，至少增加 0.01 dB 才选择新结构；'
              '最终候选按三套开发集的同一差值选取。若均不足 0.01 dB，P4 是诊断性对照。'
              '没有使用本轮测试指标做选择。', '',
              '## 有参考测试，三种子', '',
              '| 数据集 | 张数 | P0 PSNR | 候选 PSNR | ΔPSNR dB | P0→候选 SSIM | P0→候选 ΔE00 | 改善图像比例 | 最差十分位 ΔPSNR |',
              '|---|---:|---:|---:|---:|---|---|---:|---:|']
    cap_notes=[]
    for dataset in ('UIEB','LSUI','EUVP-d'):
        with (ROOT/'runs_fidelity_v3'/dataset/'P4'/'history.csv').open(encoding='utf-8',newline='') as stream:
            values=[float(row['ssim_weight']) for row in csv.DictReader(stream) if row['ssim_weight']]
        cap_notes.append(f'{dataset} {sum(x>=.999999 for x in values)}/{len(values)} 次验证区间触及权重上限')
    lines.insert(lines.index('## 有参考测试，三种子'),
                 'P4 的实际 SSIM 权重记录为 '+ '；'.join(cap_notes)+
                 '。三个开发集的全部区间均触及上限，实际等价于固定 SSIM 系数 1，不能把改善归因于自适应权重。\n')
    for row in rows:
        lines.append(f'| {row["dataset"]} | {row["count"]} | {row["P0_psnr_mean"]:.4f} | '
                     f'{row["candidate_psnr_mean"]:.4f} | {row["delta_psnr_mean"]:+.4f} ± {row["delta_psnr_sd"]:.4f} | '
                     f'{row["P0_ssim_mean"]:.5f}→{row["candidate_ssim_mean"]:.5f} | '
                     f'{row["P0_deltae00_mean"]:.4f}→{row["candidate_deltae00_mean"]:.4f} | '
                     f'{row["fraction_images_psnr_gain_mean"]:.1%} | {row["worst_decile_delta_psnr_mean"]:+.4f} |')
    lines += ['', '± 表示三个配对种子 PSNR 差值的样本标准差。最差十分位基于每图候选减 P0 的 PSNR 差值，并逐种子汇总。', '',
              '## U45/C60 无参考测试', '',
              '使用同一 UIEB 种子 42 的验证最佳部署权重，对原清单 256×256 输入评分。UIQM、UCIQE 为本项目本地实现，NIQE 为 PyIQA。', '',
              '| 数据集 | 方法 | UIQM ↑ | UCIQE ↑ | NIQE ↓ |', '|---|---|---:|---:|---:|']
    for dataset in ('U45','C60'):
        for variant in ('P0', candidate):
            result = scored[dataset,42,variant]['mean']
            lines.append(f'| {dataset} | {variant} | {result["uiqm_block10_v1"]:.4f} | '
                         f'{result["uciqe_lab_unit_v1"]:.4f} | {result["niqe_pyiqa"]:.4f} |')
    native_file = REPORT/'native_quality.json'
    if native_file.exists():
        native = read(native_file)
        lines += ['', '### 原尺寸无参考复核', '',
                  '按原图尺寸前向，右下复制填充至 4 的倍数后裁剪，使用相同的 UIQM/UCIQE/NIQE 实现。', '',
                  '| 数据集 | 方法 | UIQM ↑ | UCIQE ↑ | NIQE ↓ |', '|---|---|---:|---:|---:|']
        for dataset in ('U45','C60'):
            for variant in ('P0',candidate):
                value = native[f'{dataset}:{variant}']['mean']
                lines.append(f'| {dataset} | {variant} | {value["uiqm_block10_v1"]:.4f} | '
                             f'{value["uciqe_lab_unit_v1"]:.4f} | {value["niqe_pyiqa"]:.4f} |')
    efficiency_file = REPORT/'efficiency.json'
    if efficiency_file.exists():
        efficiency = read(efficiency_file)
        lines += ['', '## 部署复杂度与时延', '',
                  '时延为本机 RTX 5070 Laptop GPU、FP32、batch 1、20 次热身与 100 次交替测量的 CUDA 事件结果，不含数据读取。仅在相同输入尺寸内比较相对时延；本次 512 输入的绝对中位数低于 256，说明时钟或系统负载仍影响跨尺寸绝对值。', '',
                  '| 输入 | 变体 | 部署参数 | p50 ms | p95 ms | 相对 P0 p50 |',
                  '|---:|---|---:|---:|---:|---:|']
        for side in (256,512):
            base = next(x['median_ms'] for x in efficiency['rows'] if x['side']==side and x['variant']=='P0')
            for item in efficiency['rows']:
                if item['side']==side:
                    lines.append(f'| {side} | {item["variant"]} | {item["parameters"]:,} | '
                                 f'{item["median_ms"]:.3f} | {item["p95_ms"]:.3f} | '
                                 f'{item["median_ms"]/base:.3f}× |')
    detection_file = REPORT/'detection.json'
    if detection_file.exists():
        detection = read(detection_file)
        lines += ['', '## DUO 冻结检测器', '',
                  '复用 v2.0 的原图训练 YOLOv8n 与 YOLOv8s 检测器，测试图按原尺寸统一导出 JPEG quality 95、subsampling 0，标注和图像 ID 固定。',
                  '此处不重新训练检测器，因而衡量直接接入效果与同系列容量迁移。', '',
                  '| 检测器 / 视图 | mAP50 % | mAP50:95 % | COCO APsmall % |',
                  '|---|---:|---:|---:|']
        for protocol in ('fixed_n','transfer_s'):
            for view in ('raw','P0',candidate):
                item = detection[f'{protocol}_{view}']
                small = item['coco_APsmall']
                small_text = f'{100*small:.2f}' if small is not None else '无有效小目标'
                lines.append(f'| {protocol} / {view} | {100*item["mAP50"]:.2f} | '
                             f'{100*item["mAP5095"]:.2f} | {small_text} |')
    keypoint_file = REPORT/'keypoint_summary.json'
    if keypoint_file.exists():
        keypoints = read(keypoint_file)['mean']
        lines += ['', '## SIFT 几何扰动', '',
                  '256×256 图像执行已知 1 像素平移以及 7° 旋转、0.95 缩放；最多检测 512 个特征，报告实际点数、3 像素几何重复率与正确匹配。它不是实际视频或双目匹配验证。', '',
                  '| 数据集 | 扰动 | 视图 | 重复率 | 正确匹配数 | 实际特征数 |',
                  '|---|---|---|---:|---:|---:|']
        for dataset in ('UIEB','U45','C60'):
            for transform in ('shift_1px','rotate_scale'):
                for view in ('raw','P0',candidate):
                    item=keypoints[f'{dataset}/{transform}/{view}']
                    lines.append(f'| {dataset} | {transform} | {view} | {item["repeatability"]:.4f} | '
                                 f'{item["correct_matches"]:.2f} | {item["keypoints_a"]:.2f} |')
    lines += ['', '## 结果解释与边界', '',
              '本轮新结构与目标函数是否有效，以同预算 P0 差值为准。参数和折叠数值检查只证明实现正确，不能证明指标改善。',
              '若验证最佳出现在第 0 步，表示当前继续训练预算内没有超越出发权重；训练损失继续下降不等于验证 PSNR 改善。',
              '旧 A0 检查点已使用相同训练与验证划分。本轮测试在当前模型选择后运行，但旧项目已有测试报告，故不能称为对完全未观察测试集的首次盲测。',
              '场景级和视频近重复尚未完整核验，且所用预训练权重并非独立公开基线的从零复现。',
              '下游检测与关键点均使用验证锁定的同一份 UIEB 权重，不能倒选保真模型。DUO 本轮只做冻结检测器，未做同预算重新训练；视觉失败案例未作人工盲评。', '']
    (REPORT/'REPORT.md').write_text('\n'.join(lines), encoding='utf-8')
    print(REPORT/'REPORT.md')


if __name__ == '__main__':
    main()

