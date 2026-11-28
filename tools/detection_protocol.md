# DUO 目标检测协议

用户已确认 YOLOv8n 的固定检测器与重训对照，以及 YOLOv8s 的独立迁移评价。

YOLOv8s 与 YOLOv8n 属于同一架构系列，本组检验不同模型容量下的迁移。检测训练采用 nbs=4，使有效 batch 与物理 batch 都为 4。

- 固定增强器为相同种子和预算的 UIEB A0 与原来冻结的 UIEB A1，均采用种子 42 的验证选权重。检测器梯度不会更新增强器。
- 使用本地 DUO 官方训练 6,671 张与测试 1,111 张，四类为 holothurian、echinus、scallop、starfish。先核对原图宽高与 COCO 标注，按解码 RGB 哈希排除训练与测试完全重复的图像。只从官方训练集按哈希组、种子 42 留出约 15% 的验证集。场景或连续视频帧的近重复尚无可靠元数据。
- 原图、A0、A1 均保存为原尺寸 JPEG，统一 quality=95、subsampling=0。每个文件仍对应同一张原图和同一套边框。原图也经过相同编码过程，隔离不同导出编码的影响。
- 固定检测器协议 F 使用仅在原图训练的 YOLOv8n，分别测试原图、A0、A1。重训协议 R 分别在原图、A0、A1 上训练 YOLOv8n，再在对应测试视图评价。迁移协议使用仅在原图训练的 YOLOv8s，对三种测试视图评价。YOLOv8s 不参与增强器训练和选模。
- 所有检测器从对应的官方 COCO 预训练权重出发。训练 100 轮，imgsz=640，batch=4，workers=0，seed=42，单卡，启用 AMP，optimizer=SGD、lr0=0.01、momentum=0.937、weight_decay=0.0005，余弦学习率，patience=0。按验证指标保存最佳模型。数据增强使用所固定 Ultralytics 8.3.237 的默认配置并保存 args.yaml。
- 验证与测试使用 conf=0.001、NMS IoU=0.7、max_det=300。报告 Ultralytics mAP50、mAP50:95 和每类 AP。COCOeval 的复核指标使用标准 maxDets=[1,10,100]，单列 COCO AP 和 APsmall。所有模型使用相同测试标注和原尺寸坐标系。
- 原 COCO annotation 的 ignore/crowd 标记用于统一过滤，越界框裁剪、退化框剔除均记录在清单审计中。COCOeval 使用同一套过滤后的测试标注，所有协议一致。

官方接口依据为 https://docs.ultralytics.com/modes/train/ 和 https://docs.ultralytics.com/modes/val/ 。本次固定使用可在 mmcv 环境运行的 8.3.237，具体依赖和预训练权重 SHA-256 记录于项目文件。

