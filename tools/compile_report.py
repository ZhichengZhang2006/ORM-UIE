"""Compile verified ORM-UIE results into a dated report and analysis tables."""
import csv
import hashlib
import json
import statistics
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'reports/compiled_2026-11-28'
PAIRED = ('UIEB','LSUI','UFO','EUVP-s','EUVP-d')


def read(path):
    return json.loads((ROOT/path).read_text(encoding='utf-8'))


def sha(path):
    value = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024),b''):
            value.update(block)
    return value.hexdigest()


def export(name, rows):
    with (OUT/name).open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def table(columns, rows):
    return '\n'.join(['| '+' | '.join(columns)+' |','|'+'|'.join('---' for _ in columns)+'|',
                      *['| '+' | '.join(map(str,row))+' |' for row in rows]])


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    state=read(Path('reports/followup/status.json'))
    assert state['phase']=='completed'
    matched=read(Path('reports/matched/results.json'))
    detector=read(Path('reports/followup/detection.json'))
    audit={'completion':state,'checks':[]}
    # Verify evaluated weights, manifests, CSV counts and exported image counts.
    summaries=list((ROOT/'tests_output').glob('*/*/summary.json'))+list((ROOT/'tests_matched').glob('*/*/summary.json'))
    for path in summaries:
        score=json.loads(path.read_text(encoding='utf-8'))
        weight=ROOT/score['config']['run']/'best.pt'
        assert sha(weight)==score['checkpoint_sha256'],str(path)
        assert sha(ROOT/'manifests'/score['dataset']/'test.csv')==score['manifest_sha256']
        with (path.parent/'per_image.csv').open(encoding='utf-8',newline='') as stream:
            count=sum(1 for _ in csv.DictReader(stream))
        assert count==score['count']==len(list((path.parent/'images').glob('*.png')))
        audit['checks'].append({'summary':str(path.relative_to(ROOT)),'count':count,'checkpoint_sha256':score['checkpoint_sha256']})
    for model in ('v8n_raw','v8n_A0','v8n_A1','v8s_raw'):
        folder=ROOT/'detection_runs'/model
        complete=json.loads((folder/'summary.json').read_text(encoding='utf-8'))
        assert complete['epochs']==100 and complete['best_sha256']==sha(folder/'weights/best.pt')
        with (folder/'results.csv').open(encoding='utf-8-sig',newline='') as stream:
            assert len(list(csv.DictReader(stream)))==100
    for key,value in detector.items():
        model='v8s_raw' if key.startswith('transfer') else ('v8n_'+key.split('_')[-1] if key.startswith('retrained') else 'v8n_raw')
        assert value['checkpoint_sha256']==sha(ROOT/'detection_runs'/model/'weights/best.pt')
        assert value['dataset_sha256']==sha(ROOT/'detection_data'/value['method']/'dataset.yaml')
        assert value['count']==1111
    for seed in (42,123,2026):
        source=next(row for row in matched if row['dataset']=='UIEB' and row['seed']==seed)
        for name in ('U45','C60'):
            target=next(row for row in matched if row['dataset']==name and row['seed']==seed)
            for kind in ('baseline','candidate'):
                assert source[kind]['checkpoint_sha256']==target[kind]['checkpoint_sha256']
    audit.update(score_runs=len(summaries),detector_trainings=4,detector_test_views=8,
                 detector_table_rows=9,raw_retrained_reuses_fixed_raw=True)
    (OUT/'verification.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
    paired_rows=[]
    for item in matched:
        for role in ('baseline','candidate'):
            score=item[role]
            paired_rows.append(dict(dataset=item['dataset'],seed=item['seed'],role=role,epochs=item['epochs'],
                                    count=score['count'],checkpoint_sha256=score['checkpoint_sha256'],**score['mean']))
    allkeys=list(dict.fromkeys(key for row in paired_rows for key in row))
    export('quality_by_seed.csv',[{key:row.get(key,'') for key in allkeys} for row in paired_rows])
    summary_rows=[]
    for name in PAIRED:
        group=[row for row in matched if row['dataset']==name]
        assert len(group)==3
        for metric in ('psnr','ssim','deltae00'):
            before=[row['baseline']['mean'][metric] for row in group]
            after=[row['candidate']['mean'][metric] for row in group]
            delta=[b-a for a,b in zip(before,after)]
            summary_rows.append(dict(dataset=name,metric=metric,A0_mean=statistics.mean(before),A0_sd=statistics.stdev(before),
                                     A1_mean=statistics.mean(after),A1_sd=statistics.stdev(after),
                                     delta_mean=statistics.mean(delta),delta_sd=statistics.stdev(delta)))
    export('quality_three_seed_summary.csv',summary_rows)
    export('detection.csv',[dict(experiment=key,**{k:v for k,v in value.items() if not isinstance(v,list)}) for key,value in detector.items()])
    native=[]
    for name in ('U45','C60'):
        for method in ('raw','A0','A1'):
            score=read(Path('tests_native')/name/method/'summary.json')
            native.append(dict(dataset=name,method=method,count=score['count'],**score['mean']))
    export('native_quality.csv',native)
    keys=read(Path('reports/followup/keypoints.json'))['mean']
    export('keypoint_summary.csv',[dict(dataset=key.split('/')[0],transform=key.split('/')[1],method=key.split('/')[2],**score) for key,score in keys.items()])
    efficiency=read(Path('reports/followup/efficiency.json'))
    export('efficiency.csv',[dict(size=side,method=method,**score) for side,methods in efficiency['sizes'].items() for method,score in methods.items()])
    quality_table=[]
    for name in PAIRED:
        by={row['metric']:row for row in summary_rows if row['dataset']==name}
        p,s,d=by['psnr'],by['ssim'],by['deltae00']
        quality_table.append([name,f'{p["A0_mean"]:.4f} ± {p["A0_sd"]:.4f}',f'{p["A1_mean"]:.4f} ± {p["A1_sd"]:.4f}',
                              f'{p["delta_mean"]:+.4f}',f'{s["A0_mean"]:.4f} → {s["A1_mean"]:.4f}',f'{d["A0_mean"]:.4f} → {d["A1_mean"]:.4f}'])
    now=datetime.now().astimezone().isoformat()
    sections=[f'''# ORM-UIE V2 当前实验报告

报告日期为 2026 年 11 月 28 日，数据核验时间为 {now}。实验队列于北京时间 17:27:23 完成。数据、脚本、权重和日志全部保存在桌面 ORM-UIE。

## 1. 结论与完成范围

本轮完成五个有参考数据集的独立训练与测试、三种子的 A0/A1 同预算对照、UIEB 权重的 U45/C60 测试、原尺寸无参考评价、SIFT 几何扰动评价、完整前向效率测试，以及四套各 100 轮的 DUO 检测器训练与八套独立测试视图评价。检测表中的原图重训行复用原图固定检测器评分。

A1 保持轻量化，原尺寸无参考指标有局部改善，EUVP-d 的 PSNR 也有一致的小幅提升。五库的同预算对照未显示整体性能优势。M2 结构化统计恢复和 M3 统计监督的有效性尚未得到本轮结果支持。增强图直接接入原图训练的检测器时明显降低检测精度，分别重训检测器后整体精度恢复到原图基线附近。当前证据不足以支持通用增强和下游检测同时提升的完整框架贡献。

## 2. 模型与训练协议

A0 为原 Multiband，115,230 参数。A1 为光学启发的 RGB 增益和偏置补偿、对校正图进行池化差分分解、自由跨通道细节矩阵，115,425 参数。A3/A4 为池化/Haar 的结构化 Wiener 型恢复。A5 使用双轴合成数据与输入域子带方差标签，A6 使用 MSE、自适应 SSIM 和统计监督。原始颜色偏置代码直接预测 O，乘性增益限定至 [0.25,4]。

运行环境为 RTX 5070 Laptop GPU 8 GB、mmcv 环境、PyTorch 2.7.0+cu128。增强器输入和有参考测试均为 RGB 256×256，完整 batch 8，BF16 主干、FP32 重建与损失。AdamW lr=0.001、weight decay=0.001，64 轮余弦降至 0.00004，梯度裁剪 5。按验证集逐图 PSNR 平均选权重，独立测试不参与选模。延长阶段每段 32 轮、lr 从 0.00008 降至 0.00004，继承末轮模型并重置优化器。暂停后的检测训练恢复检查点中的优化器状态。

探索使用种子 42。冻结的 A1 与补充 A0 使用 42、123、2026，逐种子具有相同累计预算。UIEB 预算为 96/64/64，LSUI 为 96/96/96，UFO 为 64/64/64，EUVP-s 为 64/96/96，EUVP-d 为 64/64/64。部分运行因验证改善不足而结束，完成预算不能直接等同于训练损失已到平台。A1 在 A1–A6 候选内按 UIEB 验证 PSNR 选出，A0 是独立保留的基线。

### 数据与评价

| 数据集 | 训练 | 验证 | 测试 |
|---|---:|---:|---:|
| UIEB | 711 | 89 | 89 |
| LSUI | 3390 | 425 | 428 |
| UFO | 1196 | 298 | 120 |
| EUVP-s | 1744 | 218 | 219 |
| EUVP-d | 4415 | 550 | 555 |

沿用本机既有划分，去除跨划分完全相同的解码 RGB 输入、参考或相同 ID，优先保留测试与验证。场景与连续视频近重复未获得完整验证。EUVP-d 的 555 个测试记录包含 554 张不重复输入，均按原清单汇总。UFO 输入 320×240、参考 640×480，均分别用 Pillow 双线性缩放至 256×256。

PSNR、Gaussian11 SSIM、CIEDE2000 在截断至 [0,1] 的浮点预测上逐图计算再平均。增强 PNG 用于查看。UCIQE 使用归一化 Lab 口径，UIQM 使用本地 Block10 口径，NIQE 使用 PyIQA。256×256 主表与原尺寸评分分列。

## 3. 有参考数据的三种子同预算结果

± 表示三个种子的样本标准差。SSIM 与 ΔE00 为三种子均值。
''',table(['数据集','A0 PSNR','A1 PSNR','PSNR 差值 dB','SSIM A0 → A1','ΔE00 A0 → A1'],quality_table),'''
EUVP-d 的三个种子 PSNR 差值为 +0.0230、+0.0949、+0.1114 dB。LSUI 的三个差值均为负。UIEB 的均值差为 −0.0430 dB，种子间差值标准差为 0.1337 dB。UFO 和 EUVP-s 的 PSNR 均值接近基线。单纯比较最高单次结果会遗漏这些波动，当前三种子结果以描述性统计报告。

## 4. 结构与统计监督对照

UIEB 满 64 轮的验证最佳 PSNR 如下，全部使用相同首轮更新预算。

| 配置 | 验证 PSNR dB |
|---|---:|
| A0 | 24.0972 |
| A1_raw | 24.0871 |
| A1 | 24.0411 |
| A2 | 23.8118 |
| A3 | 23.9447 |
| A4 | 24.0250 |
| A3 + 双轴合成，无统计标签 | 24.0265 |
| A5，A3 + 统计标签 | 23.6596 |
| A6，A3 + 简化自适应损失 | 23.1738 |

A5 相对同合成观测无标签组下降 0.3669 dB，A6 下降 0.8527 dB。这组结果未显示统计监督带来性能收益。原配方与合成配方每步分别用 8 个真实样本、6 个真实加 2 个合成样本，真实样本暴露量存在差异。有无统计标签的两个合成组则获得相同输入和更新数，可用于单独考察标签监督。尚未通过实验分辨合成域差距、梯度权重与统计模型偏差各自造成的影响。

## 5. 无参考泛化

以下原尺寸评分使用种子 42 的同一 UIEB 权重，每个方法覆盖 U45 45 张、C60 60 张。
''',table(['数据集','输入','UIQM ↑','UCIQE ↑','NIQE ↓'],[[r['dataset'],r['method'],f'{r["uiqm_block10_v1"]:.4f}',f'{r["uciqe_lab_unit_v1"]:.4f}',f'{r["niqe_pyiqa"]:.4f}'] for r in native]),'''
A1 相比 A0 在两套数据的 UCIQE 和 NIQE 方向上改善。U45 的 UIQM 接近，C60 的 UIQM 小幅增加。无参考分数与视觉自然度和检测收益的关系仍需结合失败案例判断。本组数值不能自动与采用其他实现的历史表直接排名。

## 6. DUO 目标检测

DUO 使用官方训练部分划出的 5,670 训练、1,001 验证图及官方 1,111 测试图，四类。三种图像视图按原尺寸统一 JPEG quality=95、subsampling=0 导出。核查中裁剪 952 个越界框、剔除 1 个退化框，各视图共用同一标注处理。没有检出训练与测试完全重复的解码输入。近重复帧风险仍受场景元数据限制。

YOLOv8n 分别在 raw、A0、A1 训练 100 轮，YOLOv8s 仅在 raw 训练 100 轮。均从固定官方 COCO 权重开始，imgsz=640、batch=nbs=4、seed=42、SGD、AMP、patience=0，Ultralytics 8.3.237，验证选最佳。固定检测器与 v8s 迁移都使用冻结的原图检测器，不更新增强器。v8s 与 v8n 属于同系列不同容量，结果只覆盖这种容量迁移。

下表以百分数报告。mAP50:95 来自 Ultralytics max_det=300，APsmall 来自 COCOeval 标准 maxDets=[1,10,100]，两类实现单独保存于 JSON。
''',table(['协议','输入','mAP50 %','mAP50:95 %','COCO APsmall %'],[[key.rsplit('_',1)[0],v['method'],f'{v["mAP50"]*100:.2f}',f'{v["mAP5095"]*100:.2f}',f'{v["coco_APsmall"]*100:.2f}'] for key,v in detector.items()]),'''
固定 YOLOv8n 使用 A1 后，mAP50:95 从 62.65% 降至 52.90%，下降 9.74 个百分点。A1 比 A0 的 51.29% 高 1.62 个百分点，但仍低于原图。分别重训后 A1 为 62.61%，原图为 62.65%，差值 −0.04 个百分点，单次运行支持恢复到接近原图的水平。A1 的重训 APsmall 为 45.11%，低于 A0 的 48.87%，说明总体指标相近仍可能隐藏小目标差异。

YOLOv8s 在 A1 上的 mAP50:95 为 58.77%，原图为 67.62%，下降 8.86 个百分点。增强视图产生的检测域偏移是与结果一致的解释，因果来源仍需控制颜色和局部细节分别验证。当前实验未支持直接增强可改善固定检测器的假设。

## 7. SIFT、几何稳定性与效率

UIEB、U45、C60 分别执行 1 像素平移及 7 度旋转加 0.95 缩放。SIFT 每图最大 512 特征，实际数量单列。使用双向 Lowe 0.75、一对一 3 像素重复率、已知变换的正确匹配率和 RANSAC 内点率。
''',table(['数据集/变换','方法','重复率','正确匹配率','正确匹配数'],[[key.rsplit('/',1)[0],key.split('/')[-1],f'{v["repeatability"]:.4f}',f'{v["correct_match_rate"]:.4f}',f'{v["correct_matches"]:.2f}'] for key,v in keys.items()]),'''
两种增强相对原图普遍增加正确匹配数，但 A1 相对 A0 的收益很小。1 像素平移时，UIEB 重复率 raw/A0/A1 为 0.9587/0.8815/0.8757，U45 为 0.9704/0.8763/0.8644。增加可检测特征并未同时提高重复率，平移稳定性仍是待解决问题。特征预算统一，实际可用特征数未强制完全相等，因此匹配数量需结合实际检出数解释。本组几何真值来自合成变换，真实双目、视频与遮挡未验证。

FP32 完整前向包含系数预测、子带变换、逐元素算子和重建。256×256 的 A0/A1 中位延迟为 4.276/4.528 ms，A1 增加约 5.9%。512×512 为 4.141/4.360 ms。参数增加 195 个。当前实现满足 0.25M 参数和相对时延 1.25 倍的研发预算。

该效率测量采用 10 次预热、100 次交替计时，排除磁盘与解码。512 延迟低于 256 的测量现象提示设备状态和固定开销的影响，不能据此推断分辨率扩大没有成本。应保留原始数值，并在固定功耗、相同负载下补充多次独立测量。峰值显存为共享驻留模型之外的增量，256 的 A0/A1 为 13.8/18.5 MiB，512 为 56.1/74.1 MiB。

## 8. 创新点证据与当前判断

| 模块 | 本轮实现 | 效果证据 | 当前判断 |
|---|---|---|---|
| M1 光学启发颜色补偿 | A1 及 A1_raw，三种子五库评价 | EUVP-d 小幅增益，其他库无一致 PSNR 优势，部分无参考量改善 | 局部支持，通用性能增益未建立 |
| M2 结构化跨通道恢复 | A3/A4 满预算探索 | UIEB 未优于 A0，三库平均验证增益为负 | 有效性未被当前结果支持 |
| M3 双轴数据与统计监督 | 相同合成观测有无独立标签对照 | A5/A6 在 UIEB 低于无标签组 | 当前配置未验证成功 |

当前版本可以作为完成复现和否证性分析的实验原型。若以性能增强为主要贡献，尚需建立强于 A0 的稳定方法。单种子检测结果和合成几何结果不能替代跨种子、跨任务或跨架构系列结论。

## 9. 数据交付与后续问题

本报告配套目录包含 quality_by_seed.csv、quality_three_seed_summary.csv、detection.csv、native_quality.csv、keypoint_summary.csv、efficiency.csv 和 verification.json。原始逐图评分、训练日志和权重继续在原目录保留。seed=42 的 A0 有些预算跑至 96 轮但验证仍选中早期权重，公平预算指优化预算匹配，选中轮次允许不同。

后续优先检查固定检测器输入的颜色分布变化和小目标特征变化，采用单因素对照判断检测域偏移。对 M2/M3 应先用真实验证集诊断统计量、辅助损失权重与合成域差距。鉴于现有测试集已多次查看，下一轮若据本报告调整方法，应预先冻结新的验证方案，并保留独立外部测试集。

已完成文件数量、评分条数、检查点和清单哈希的复核见 verification.json。此次整理未新增训练或改变已完成的评分。
''']
    report=OUT/'ORM-UIE_V2_实验报告_2026-11-28.md'
    report.write_text('\n\n'.join(sections)+'\n',encoding='utf-8')
    print('REPORT',report)
    print('VERIFIED',len(summaries),'enhancement scoring runs, 4 full detector trainings, 8 detector test views')


if __name__=='__main__':
    main()

