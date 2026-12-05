// Rebuild in Node.js: import this module from the ORM_next working directory.
import fs from 'node:fs/promises';
import path from 'node:path';
import crypto from 'node:crypto';
export async function build(base) {
 const raw=path.join(base,'reports/status_20261204/raw'),out=path.join(base,'reports/experiment_20261205');
 await fs.mkdir(out,{recursive:true});
 const read=async p=>JSON.parse(await fs.readFile(p,'utf8'));
 const names=['J0','J1','J2','J3'],ds=['UIEB','LSUI','UFO','EUVP-s','EUVP-d'];
 const mean=a=>a.reduce((s,x)=>s+x,0)/a.length;
 const quant=(v,p)=>{const a=[...v].sort((a,b)=>a-b),x=(a.length-1)*p,i=Math.floor(x);return a[i]+(a[Math.ceil(x)]-a[i])*(x-i);};
 const macro=o=>(o.UIEB+o.LSUI+o.UFO+(o['EUVP-s']+o['EUVP-d'])/2)/4;
 const fmt=(x,n=4)=>Number(x).toFixed(n),pct=x=>fmt(x*100,1)+'%';
 const esc=s=>String(s).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;');
 const table=(head,rows)=>'<div class="scroll"><table><thead><tr>'+head.map(s=>'<th>'+esc(s)+'</th>').join('')+'</tr></thead><tbody>'+rows.map(r=>'<tr>'+r.map(s=>'<td>'+esc(s)+'</td>').join('')+'</tr>').join('')+'</tbody></table></div>';
 const csv=async(name,rows)=>{const keys=Object.keys(rows[0]);await fs.writeFile(path.join(out,name),[keys.join(','),...rows.map(r=>keys.map(k=>r[k]).join(','))].join('\n')+'\n');};
 const adv=await read(path.join(raw,'results/advancement.json')),metrics={},complete={},curves={},per={},stats={},quality=[],paired=[];
 for(const n of names){
  metrics[n]=await read(path.join(raw,'results',n+'_s42','quality.json'));
  complete[n]=await read(path.join(raw,'checkpoints',n+'_s42','complete.json'));
  if(complete[n].step!==60000||complete[n].smoke||metrics[n].checkpoint_sha256!==complete[n].checkpoint_sha256)throw Error('Completion/hash mismatch');
  curves[n]=(await fs.readFile(path.join(raw,'checkpoints',n+'_s42','training.jsonl'),'utf8')).trim().split(/\r?\n/).map(JSON.parse);
  const lines=(await fs.readFile(path.join(raw,'results',n+'_s42','quality_per_image.csv'),'utf8')).trim().split(/\r?\n/),header=lines.shift().split(',');
  // These frozen CSVs contain unquoted simple IDs. Fail instead of silently misparsing a new CSV dialect.
  per[n]=lines.map(l=>{const a=l.split(',');if(a.length!==header.length||l.includes('"'))throw Error('Unsupported CSV dialect');return Object.fromEntries(header.map((k,i)=>[k,a[i]]));});
  for(const d of ds){const rows=per[n].filter(r=>r.dataset===d),m=metrics[n].mean[d];for(const k of ['psnr','ssim','deltae00'])if(Math.abs(mean(rows.map(r=>Number(r[k])))-m[k])>1e-9)throw Error('Metric aggregate mismatch');quality.push({variant:n,dataset:d,n:rows.length,psnr:m.psnr,ssim:m.ssim,deltae00:m.deltae00});}
  const c=curves[n];stats[n]={test_psnr:macro(Object.fromEntries(ds.map(d=>[d,metrics[n].mean[d].psnr]))),test_ssim:macro(Object.fromEntries(ds.map(d=>[d,metrics[n].mean[d].ssim]))),loss_45k_50k:mean(c.filter(r=>r.step>=45000&&r.step<=50000).map(r=>r.log_mse_ssim)),loss_55k_60k:mean(c.filter(r=>r.step>=55000).map(r=>r.log_mse_ssim)),negative_cosine_fraction:mean(c.filter(r=>r.step>=15000).map(r=>Number(r.grad_cosine<0))),last:c.at(-1)};
 }
 for(const n of names.slice(1)){const control=n==='J1'?'J0':'J1';for(const d of ds){const a=per[n].filter(r=>r.dataset===d),b=new Map(per[control].filter(r=>r.dataset===d).map(r=>[r.id,r]));if(b.size!==a.length||new Set(a.map(r=>r.id)).size!==a.length)throw Error('Image identity mismatch');const delta=a.map(r=>Number(r.psnr)-Number(b.get(r.id).psnr));paired.push({variant:n,control,dataset:d,n:a.length,mean:mean(delta),median:quant(delta,.5),improved002:mean(delta.map(x=>Number(x>.02))),degraded:mean(delta.map(x=>Number(x<0))),q10:quant(delta,.1),worst10:mean([...delta].sort((a,b)=>a-b).slice(0,Math.ceil(delta.length*.1)))});}}
 await csv('quality_by_dataset.csv',quality);await csv('paired_test_differences.csv',paired);
 const detector=await read(path.join(raw,'results/detection_components_weights/summary.json'));
 const audit=await read(path.join(base,'manifests/audit.json'));
 const evidence={};
 const sourceFiles=['configs/protocol.json','decisions.md','joint/train.py','joint/test.py','reports/status_20261204/advancement.json',...names.map(n=>'reports/status_20261204/'+n+'_quality.json')];
 for(const f of sourceFiles)evidence[f]=crypto.createHash('sha256').update(await fs.readFile(path.join(base,f))).digest('hex');
 await fs.writeFile(path.join(out,'analysis.json'),JSON.stringify({date:'2026-12-05',macro_definition:'(UIEB+LSUI+UFO+(EUVP-s+EUVP-d)/2)/4',stats,complete,paired_test:paired,validation_selection:adv,evidence_sha256:evidence},null,2));
 const main=table(['配置','验证最佳步','验证宏PSNR','测试宏PSNR','测试宏SSIM','测试PSNR相对匹配控制'],names.map(n=>[n,complete[n].best_step,fmt(complete[n].best),fmt(stats[n].test_psnr),fmt(stats[n].test_ssim,6),n==='J0'?'—':fmt(stats[n].test_psnr-stats[n==='J1'?'J0':'J1'].test_psnr)]));
 const psnr=table(['测试集 / n',...names],ds.map(d=>[d+' / '+per.J0.filter(r=>r.dataset===d).length,...names.map(n=>fmt(metrics[n].mean[d].psnr))]));
 const ssim=table(['测试集',...names],ds.map(d=>[d,...names.map(n=>fmt(metrics[n].mean[d].ssim,6))]));
 const color=table(['测试集',...names],ds.map(d=>[d,...names.map(n=>fmt(metrics[n].mean[d].deltae00))]));
 const tail=table(['候选/控制','测试库','平均ΔPSNR','中位Δ','Δ>0.02占比','退化占比','10%分位Δ','最差10%均值Δ'],paired.map(r=>[r.variant+'/'+r.control,r.dataset,fmt(r.mean),fmt(r.median),pct(r.improved002),pct(r.degraded),fmt(r.q10),fmt(r.worst10)]));
 const mechanism=table(['候选/控制','验证库','输出误差下降/16边界','细节RMS比','输出边缘能量比'],['J2','J3'].flatMap(n=>ds.map(d=>{const r=adv.validation_reviews[n].stability_ratios[d];return[n+'/J1',d,pct(1-r.output_mae_border16),fmt(r.detail_rms,3),fmt(r.output_edge_energy,3)];})));
 const nr=table(['256×256测试','方法','UIQM↑','UCIQE↑','熵'],['U45','C60'].flatMap(d=>names.map(n=>[d,n,fmt(metrics[n].mean[d].uiqm_block10_v1),fmt(metrics[n].mean[d].uciqe_lab_unit_v1),fmt(metrics[n].mean[d].entropy)])));
 const det=table(['DUO验证输入','COCO mAP50:95','COCO mAP50'],Object.entries(detector.mean).map(([n,r])=>[n,fmt(r.coco_map5095,6),fmt(r.coco_map50,6)]));
 const training=table(['配置','45k–50k保真损失均值','55k–60k保真损失均值','末步λeq','15k后梯度余弦<0记录占比'],names.map(n=>[n,fmt(stats[n].loss_45k_50k),fmt(stats[n].loss_55k_60k),fmt(stats[n].last.eq_weight,3),n==='J0'||n==='J1'?'不适用':pct(stats[n].negative_cosine_fraction)]));
 const data=table(['数据集','隔离后训练图','验证图','测试图'],ds.map(d=>[d,audit.train_indices[d].length,complete.J0.best_metrics[d]?(d==='UIEB'?89:d==='LSUI'?425:d==='UFO'?298:d==='EUVP-s'?218:550):'—',per.J0.filter(r=>r.dataset===d).length]));
 const html=`<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>ORM v4.0 第一阶段实验报告</title><style>body{font:16px/1.8 system-ui,"Microsoft YaHei",sans-serif;color:#172b3a;background:#f3f6f8;margin:0}main{max-width:1120px;margin:30px auto;background:white;padding:40px 48px}h1{font-size:30px}h2{margin-top:40px;border-bottom:2px solid #167e8b;padding-bottom:8px}h3{margin-top:25px}.meta{color:#567}.lead{border-left:5px solid #167e8b;padding:12px 18px;background:#eef7f7}.scroll{overflow:auto}table{border-collapse:collapse;width:100%;font-size:14px;margin:18px 0}th,td{padding:8px 10px;border-bottom:1px solid #d9e1e5;text-align:right;white-space:nowrap}th{background:#eaf2f4}th:first-child,td:first-child{text-align:left}code{overflow-wrap:anywhere;background:#f2f4f6}li{margin:6px 0}.small{font-size:14px;color:#456}@media print{body{background:white}main{margin:0;padding:10px}table{font-size:11px}h2{break-after:avoid}.scroll{overflow:visible}}</style><main>
 <h1>ORM v4.0 第一阶段实验报告</h1><p class="meta">报告日期：2026-12-05（北京时间）｜数据范围：2026-12-04完成核验的冻结快照｜探索种子：42</p>
 <p class="lead"><b>结论：</b>J0–J3均完成60,000步和规定测试，未出现因早期成绩而中止的情况。J0在本轮综合比较中最好；Gaussian11对齐、输出平移一致性、颜色/细节分量一致性均未达到预设晋级门槛。J2/J3虽降低平移误差，却伴随细节残差幅值和保真质量下降。本轮没有得到可晋级的新增强模块。</p>
 <h2>1. 研究目标与对照设计</h2><p>本轮从五库分别训练调整为一份共享权重的来源均衡联合训练。保持原ORM：PixelUnshuffle(4)、宽度64、2/4/8三频带、每频带逐位置3×3 RGB矩阵、原分辨率残差重建，部署参数115,230。输出为Y=I+C(I)+D(I)，D为三频带重建残差之和。辅助损失仅训练期使用，不增加部署分支。</p>
 ${table(['组别','保真目标','新增约束','检验问题'],[['J0','逐图log-MSE + 原Box5 SSIM','无','统一联合训练控制'],['J1','逐图log-MSE + Gaussian11 SSIM','无','训练/评价结构项对齐的效用'],['J2','同J1','未裁剪输出平移一致性','一般输出稳定性是否改善保真'],['J3','同J1','C与合成D分别平移一致性','分量约束是否优于一般输出约束']])}
 <p>J1相对J0，J2/J3相对J1；J3还需要优于J2才能支持分量约束的额外价值。旧五份专用P4权重仅用于历史诊断，不能与一份联合模型混作同条件对照。没有设置非均衡联合抽样组，因此本轮不能单独证明“来源均衡”本身的收益。</p>
 <h2>2. 数据、训练与选模协议</h2>${data}
 <p>U45/C60分别45/60张，只做无参考测试。训练索引在联合前进行跨库隔离：383张内容相同图像，以及涉及1,123张训练图的1,248对感知候选。后者经12页缩略图复核，按同场景风险保守排除，不称全部为逐像素重复。原始数据未删除。缺少完整视频/场景ID，不能保证所有近重复已排除，也不能声称验证/测试之间已完成全面的跨库场景独立性审核。</p>
 <p>每次更新一张UIEB、LSUI、UFO、EUVP，EUVP-s/d交替。抽样概率为0.25/0.25/0.25/0.125/0.125；4张源图各两视图，8个监督视图，各组数据顺序和增广配方相同。输入256×256，随机初始化、seed42、AdamW，峰值lr=10⁻³，weight decay=10⁻³，warmup1,000步、cosine至4×10⁻⁵，BF16主干、FP32重建/损失，梯度裁剪5。每组60,000步，即240,000次源图抽样、480,000监督视图暴露，均含重复抽样；四组共240,000更新。</p>
 <p>像素项为逐图log(MSE+10⁻⁴)，监督未裁剪输出；SSIM项使用裁剪至[0,1]的输出，系数固定1。Gaussian11可微实现已与skimage既有评价定义核对，最大误差约2.23×10⁻⁷。配对整数位移取(1,0)/(0,1)/(1,1)/(2,0)/(0,2)/(3,0)/(0,3)，轮换符号，有效重叠区另排除16像素边界，非循环移位。</p>
 <p>J2使用输出L1一致性；J3使用C一致性与合成D一致性之和，不硬匹配各矩阵。前5,000步ρ=0，到15,000步升至0.10。每100步在head[0]估计保真/辅助梯度范数，EMA=0.95，λeq=ρ·EMA‖gfid‖/(EMA‖geq‖+10⁻¹²)，停止梯度；无效/近零辅助梯度不靠巨大系数补偿。</p>
 <p>step0及每1,000步验证，采用来源家族宏平均：S=(PUIEB+PLSUI+PUFO+(PEUVP-s+PEUVP-d)/2)/4。每组只按此分数选一个共同检查点，冻结后用于全部测试库。测试均为256×256浮点RGB，配对PSNR、Gaussian11 SSIM、ΔE00；不将原尺寸评价混入。</p>
 <p>预设晋级要求包括宏PSNR至少+0.10dB、至少3/4家族为正、任一库下降不超过0.05dB、SSIM下降不超过0.0005、色差相对退步不超过1%。另登记保守工程保护：各库退化比例≤50%、细节RMS≥控制的50%、边缘能量≥80%；J2/J3在16/32边界下的输出误差均下降≥20%。这些是筛选阈值，不是感知质量定理。</p>
 <h2>3. 正式有参考结果</h2><h3>3.1 来源宏平均：验证与测试严格区分</h3>${main}<p>J0相对本轮其他组表现最稳妥。验证初筛已使所有候选失败，测试结果仅用于评价冻结模型，没有用于事后改变门槛。这里只报告单种子点估计，不报告种子标准差或显著性结论。</p>
 <h3>3.2 各测试库PSNR / dB（高为好）</h3>${psnr}<h3>3.3 各测试库SSIM（高为好）</h3>${ssim}<h3>3.4 各测试库ΔE00（低为好）</h3>${color}
 <p>J1并非所有库都下降：UFO、EUVP-s/d测试PSNR略升，但UIEB和LSUI下降，使来源宏平均比J0低0.1462dB。J2、J3相对J1的测试宏PSNR分别低0.2910、0.5476dB；J3也低于J2。Gaussian11训练项和一致性项在本轮配方中没有形成综合收益。</p>
 <h2>4. 逐图覆盖与尾部退化</h2><p>按同一dataset/id配对，Δ=候选PSNR−匹配控制PSNR；10%分位采用线性插值，最差10%均值取ceil(0.1N)个最小Δ。“退化”指Δ&lt;0，“改善”指Δ&gt;0.02dB。以下是测试集描述统计，未参与晋级。完整精度见配套CSV。</p>${tail}
 <p>例如EUVP-s上J3相对J1的退化图像比例为82.6%，中位差约−0.664dB；这不只是少数离群图拉低均值。J1在UIEB的尾部也较差。不能只展示个别提升样本或单个无参考指标来替代逐图风险。</p>
 <h2>5. 平移稳定性与细节能量</h2><p>采用各库固定32张验证图，seed42，1–3像素两轴正位移统计；输出误差在裁剪前、有效重叠且16像素裁边计算。比例相对J1，细节RMS/边缘能量均为各图指标均值之比，而非全像素一次性汇总。32像素边界复核也通过误差下降条件，详见analysis.json。</p>${mechanism}
 <p><b>已测得：</b>J2输出误差降低65.0%–87.0%，J3降低55.6%–84.9%；两者均达到稳定性门槛。但J3细节RMS只剩J1的12.2%–53.0%，UIEB/LSUI/UFO/EUVP-s的输出边缘能量也明显降低。J2在UFO也触发细节/边缘保护条件。</p>
 <p><b>解释范围：</b>这些证据支持“当前正则可能通过削弱细节修正换取稳定”的风险解释，不能只凭能量断言发生了视觉模糊或彻底塌缩，也不能据此确认某一个采样算子是根因。训练后新模型的等点数SIFT尚未补做，不能把输出误差改善写成几何任务改善。</p>
 <h2>6. 训练执行与收敛边界</h2>${training}<p>各组都有600条每100步记录，末步60,000，末学习率4×10⁻⁵；完成标记及冻结测试权重哈希一致。没有按早期成绩中止。不同SSIM定义下的损失数值不适合跨J0/J1直接比较；同组后段损失仍继续下降，J1–J3最佳验证点均在59,000步，因此本轮不能证明已经充分收敛，也不能声称延长训练一定会逆转排序。需要预算匹配延长对照才能回答。</p>
 <p>J2/J3在15,000步后的记录中，保真与一致性梯度余弦为负的占比分别为52.8%和60.3%。EMA范数预算没有消除方向冲突。末步λ分别约217.1和149.1，因为辅助梯度范数小；“EMA加权比例≈0.10”由更新公式决定，并不证明每一步实际总梯度只受10%影响。原始梯度范数日志是裁剪前的数值，不能与裁剪阈值混淆。</p>
 <h2>7. 无参考与下游诊断</h2><h3>7.1 U45/C60：256×256共享联合权重结果</h3>${nr}<p>UIQM/UCIQE使用项目既有block10_v1及lab_unit_v1定义，需和同实现、同尺寸比较。未完成本轮原尺寸无参考、NIQE或主观盲评；无参考指标个别升高不足以推翻保真和逐图退化结果。</p>
 <h3>7.2 历史P4的等点数SIFT</h3><p>固定32张验证图/来源，raw与旧P4及两视图共同K=min(256,可用点数)，响应排序，16像素边界，双向Lowe0.75、已知变换3像素真值，保留K&lt;16的图并标记。旧P4相对raw的一像素平移重复率下降：UIEB −9.26、LSUI −9.32、UFO −11.97、EUVP-s −12.30、EUVP-d −7.55个百分点。数量相同后下降仍存在，但点的难度仍可能不同。这是旧P4的诊断，不是J0–J3的SIFT结果；旋转/缩放和max512追踪数据见启动报告JSON。没有真实序列/双目真值评价。</p>
 <h3>7.3 历史UIEB P4的DUO验证组件诊断</h3>${det}<p>1001张DUO验证图，冻结既有原图训练YOLOv8n，原尺寸ORM FP32；颜色/细节屏蔽只用于定位，非重训结构消融。encoded组统一RGB取整、JPEG95/subsampling0；相同640 letterbox、conf0.001、NMS IoU0.7、预测maxDet300，COCO评价maxDets=[1,10,100]。direct跳过JPEG重编码。原图direct/encoded的mAP50:95仅差0.0174个百分点，完整旧P4较encoded下降11.5863个百分点；仅颜色下降14.4602个百分点，仅细节下降4.7512个百分点。此路径下颜色修正是优先诊断对象，但不能对非线性检测器把组件差值简单相加。未使用DUO测试集调a/b。这不是新联合模型的检测成绩。</p>
 <h2>8. 研究主张、缺项与下一步建议</h2>${table(['问题','本轮证据','可写的结论'],[['Gaussian11对齐能否改善综合保真','J1宏验证/测试均低于J0','本轮配方未支持，不推广为所有条件无效'],['输出/分量一致性能否提高稳定性','两组有效降低位移误差','稳定性数值改善得到支持'],['分量一致性能否形成更好的增强模块','J3保真、细节能量及覆盖退化','未支持；不可宣称优于一般输出约束'],['多频带与全RGB矩阵是否是有效创新','本轮结构未变，未重训机制对照','尚未完成有效性/新颖性证明']])}
 <p>多种子123/2026、四来源留域、12,000步多分辨率、T0/T1任务微调和机制重训消融均未运行：所有候选未通过原定晋级条件，queue_complete.json记录selected=null，属于按协议结束。未取得新增联合检测、独立检测器家族迁移、原尺寸NR及统一硬件延迟/显存实测；参数不变不能替代速度测量。</p>
 <ol><li><b>保留J0作为当前联合控制。</b>优先回答预算充分性：若延长预算，应同时延长匹配控制与候选，并固定调度、同等数据暴露与验证规则；不能单独延长落后组后与60k控制比较。</li><li><b>回到原保真目标修复正则强度。</b>Gaussian11未获综合收益，后续稳定性研究先用统一Box5控制。预登记少量较低梯度预算（如0.01/0.03）或方向冲突抑制之一，分别对照，不同时叠加多项修改。需要同时守住细节能量、逐图尾部和保真，而非只优化位移误差。</li><li><b>检测支线先定位颜色映射。</b>对联合控制补相同DUO验证C/D诊断；若确认仍有系统性损害，再考虑方案中的冻结检测器任务微调。旧P4结果不能替代这一步，也不应直接全量展开任务损失搜索。</li><li><b>有效候选出现后再做机制与泛化证明。</b>按同预算重训对角RGB、单宽频带对照，再扩多种子、留来源和原尺寸评价。目前不保留“分量约束已有效”的贡献表述。</li></ol>
 <p>以上属于后续建议，本次报告编写未启动新的训练或修改已完成实验。单种子、保守场景隔离、有限合成几何诊断及缺少多项下游结果是结论的主要限制。</p>
 <h2>9. 文件、环境与可复查性</h2><p>训练服务器school-gpu2 GPU0 A100 20GB，CDF_FFT：Python3.8、torch2.1、CUDA11.8。服务器目录<code>/home/user/orm_joint_v4_20261203</code>；训练核心提交<code>d7792aa</code>，结果核验提交<code>5df26fc</code>，Git分支<code>codex/orm-v4-joint</code>。2026-12-04已将陈旧running标记修正为首阶段complete，检查点与优化器状态保留。</p>
 <ul><li>主指标：<code>reports/status_20261204/J0_quality.json</code>至<code>J3_quality.json</code>。</li><li>原始逐图/曲线：<code>reports/status_20261204/raw/results/*/quality_per_image.csv</code>及<code>raw/checkpoints/*/training.jsonl</code>。</li><li>选模与机制：<code>advancement.json</code>、<code>correction_energy_*.json</code>和<code>equivariance_components_*.json</code>。</li><li>本报告附件：<a href="quality_by_dataset.csv">逐库测试CSV</a>、<a href="paired_test_differences.csv">逐图差值统计CSV</a>、<a href="analysis.json">完整分析与证据SHA-256</a>。构建脚本<code>research_tools/build_report_20261205.mjs</code>逐图复算均值并检查ID配对、完成步数和记录中的权重哈希一致性。报告编写阶段未重新读取远程权重；其二进制哈希核验来自2026-12-04检查记录。</li></ul>
 <p class="small">本报告保留负结果，不把未执行项目写成已完成实验，不把单种子描述统计当成模型间显著性证明，也不使用测试分数改变原定晋级判定。</p></main></html>`;
 await fs.writeFile(path.join(out,'ORM_v4_第一阶段实验报告.html'),html,'utf8');
 return {out,qualityRows:quality.length,pairedRows:paired.length,stats};
}
