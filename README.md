<img src="assets/icon.svg" width="64" height="64" alt="">

# yolo视频模型关于牙齿疾病识别的训练

本项目研究如何从口内视频中识别牙位和病灶，按牙面汇总发现，并保留可供复核的证据帧。已完成 V1 公开图片基线、M2 视频流水线、M3 纯 CPU 单测、牙面视角数据准备和视频质量标定。牙面正式训练与新版方向自检的实片验收待 Colab 运行。

- **2D 定量评估**沿用 Revised 2.0 的跟踪与牙面聚合方法，结合 YOLO 牙位检测和病灶实例分割。后续将对照临床参考标准计算敏感度和特异度。
- **3D 可选展示**将 2D 结果反投影到牙弓。当前重建只得到缺少真实尺度的局部片段，不参与咬合测量或定量评估。

## V1 公开数据基线

| 任务与模型 | 留出测试集 | 结果 |
| --- | --- | --- |
| 恒牙牙位检测 · `yolo26s`，960 | IOP-Compass v4，95 人、475 张 | Box mAP50 **0.946**，mAP50–95 0.906 |
| 病灶实例分割阶段 A · `yolo26s-seg`，1280 | AlphaDent，27 人、108 张 | Mask mAP50 **0.517**，龋病 0.354，修复体 0.680 |

[下载牙位检测权重 v0.1-teeth](https://github.com/riwshss/dental-video-yolo/releases/tag/v0.1-teeth)。以上为静态图片指标，不能推算儿童乳牙视频的临床表现。阶段 A 尚未训练菌斑和牙结石。

## 仓库结构与文档

| 路径 | 用途 |
| --- | --- |
| [训练与工程规划](docs/training-plan.md) | v0.5 决策、M1–M3 交付范围、视频输出契约和评估方法 |
| [训练过程记录](docs/training-process.md) | 数据划分、训练命令、实验结果与复现注意事项 |
| [数据采集方案](docs/data-collection-plan.md) | 拍摄、标注和采集检查项 |
| [牙位契约](configs/teeth.yaml) | 52 个 FDI 类别及乳牙 48 个目标牙面 |
| [病灶契约](configs/lesions.yaml) | 四类病灶的固定编号与来源映射 |
| [源文件](src/) | AlphaDent 与 IOP-Compass 数据准备脚本 |
| [牙面裁剪](src/prepare_surface_iop.py) · [共享契约](src/surface.py) | 复用 IOP 患者切分、视角映射、裁剪边距和验证变换 |
| [牙面训练](src/train_surface_cls.py) · [Colab 训练](notebooks/colab_train_surface_cls.ipynb) | EfficientNet-B0 三分类、患者级评估、权重回传 |
| [整图异常分类](src/oral_cls.py) · [清洗打包](src/prepare_oral_cls.py) · [训练](src/train_oral_cls.py) · [Colab 训练](notebooks/colab_train_oral_cls.ipynb) | 可选路线 C：9 类整图辅助初筛，三重防泄漏切分与权重回传 |
| [视频盘点](src/inventory_videos.py) | 只读扫描、SHA-256 去重、脱敏清单与可选私有映射，需要 ffprobe |
| [Colab 打包](src/pack_colab_batch.py) | 用 FFmpeg 在 CPU 上去重、去音轨、清除封装标签并校验归档 |
| [Colab 一键模板](notebooks/colab_video_pipeline.ipynb) | 私有 Drive 输入，逐段推理、CVAT 导出、断点续跑与汇总 |
| [预处理](src/video_preprocess.py) | 在 CPU 上逐帧计算质量并按全局外观切镜 |
| [视频推理](src/video_infer.py) · [BoT-SORT 配置](configs/botsort_oral.yaml) | 逐镜头四朝向自检、轨迹投票、病灶归属和证据汇总 |
| [预标注导出](src/export_prelabel.py) | 按镜头抽取原图，生成两套 CVAT / Ultralytics YOLO 数据 |
| [单元测试](tests/) | 合成视频与模拟模型，覆盖过滤、镜像、跟踪、掩码、预览及导出 |

## 牙面视角分类

先准备好 IOP-Compass 牙位数据。在 CPU 上执行第一条命令可直接生成单个 tar 和同目录的 `SHA256SUMS.txt`。省略 `--output-tar` 时，裁剪图和 `crops_manifest.csv` 默认写入 `data/processed/surface_iop/`。

```bash
python src/prepare_surface_iop.py --data-dir data/processed/teeth_iop --output-tar data/colab_upload_surface/surface_iop_crops.tar
python src/train_surface_cls.py --data-dir data/processed/surface_iop --out-dir runs/surface_smoke --device cpu --no-pretrained --epochs 1 --max-per-split 16 --workers 0
```

第二条命令只用于离线冒烟测试，需先解包到 `data/processed/` 或直接生成散图。每个框四边各外扩对应边长的 10%，裁到图内，长边缩放为 256，JPEG 质量 88。只使用清单中 `ok` 的图像。三组患者两两交集必须为空。

| 切分 | 患者 | 咬合视角 0 | 唇颊视角 1 | 合计 |
| --- | ---: | ---: | ---: | ---: |
| train | 682 | 18,529 | 41,884 | 60,413 |
| val | 216 | 5,840 | 13,267 | 19,107 |
| test | 95 | 2,574 | 5,862 | 8,436 |

`Upper/Down` 对应 `occlusal`，`Center/Left/Right` 对应 `buccal`。这些是整图视角提供的近似标签。`lingual` 固定为 2，当前无样本、损失权重为零，待阶段 B 补标后才能评价舌腭面。按验证集有样本类别的 Macro-F1 早停并选最佳轮次，最后在测试集评估一次。混淆矩阵行是真值，列是预测。患者平均准确率按人等权。

在有数据使用授权的私有 Drive 中，把 tar 放入下文的 `inputs/`，将配套校验清单以 `SHA256SUMS_surface.txt` 上传，保留视频批次原清单。使用 `authuser=2` 对应账号，选择 L4 高 RAM，运行牙面训练 Notebook 全部单元。默认训练 20 轮，耐心值 5。结果写入 `runs/surface_cls_v1/`，纯 state_dict 另存为 `weights/surface_cls_v1.pt`。视频 Notebook 自动使用该权重，文件缺失或 `SURFACE_WEIGHTS = None` 时跳过。更换权重后须改视频运行名，避免复用旧结果。

## 整图 9 类口腔异常辅助分类器（可选模块）

路线 C 为独立解耦的可选模块，基于 OralGPT-RGB-Classification-Dataset 训练整图级 9 类口腔异常辅助初筛模型（类别契约见 [configs/oral_cls.yaml](configs/oral_cls.yaml)，顺序固定为字母序：`braces`、`calculus`、`cancer`、`caries`、`defect_of_dentition`、`gingivitis`、`healthy`、`tooth_discoloration`、`ulcer`）。**仅用于整图级口腔异常辅助初筛，不替代主线 FDI 牙位检测与病灶实例分割**，也不改动 `surface_cls` 与 `video_*.py` 契约。

在纯 CPU 环境执行清洗去重与打包，自动过滤 macOS 垃圾文件（`._*`、`.DS_Store`）、`.docx` 与损坏图；按文件 `sha256`、`pixel_sha256` 和 64-bit `dhash64`（Hamming 距离 ≤ 4）分组并剔除跨类冲突样本，再按 `group_id` 分层切分（70/15/15），长边缩至 320、JPEG 质量 90 后流式打包为 tar：

```bash
python src/prepare_oral_cls.py --output-tar data/colab_upload_oral_cls/oral_cls_dataset.tar
python src/train_oral_cls.py --data-dir data/processed/oral_cls --out-dir runs/oral_cls_smoke --device cpu --no-pretrained --epochs 1 --max-per-split 18 --workers 0
```

在私有 Drive 的 `inputs/` 中上传 `oral_cls_dataset.tar` 与 `SHA256SUMS_oral_cls.txt`，使用 [notebooks/colab_train_oral_cls.ipynb](notebooks/colab_train_oral_cls.ipynb)（`authuser=2`，L4 高 RAM，默认 25 轮、`batch_size=64`）完成训练，结果原子回传至 `runs/oral_cls_v1/` 与 `weights/oral_cls_v1.pt`。

## 视频流水线

在仓库根目录按锁文件安装依赖，跟踪需要 `lap`。本地只做 CPU 盘点、预处理和单测。输入目录只读，输出放在源目录以外，示例均使用研究编号。

```bash
python src/inventory_videos.py data/raw/videos --output data/raw/video_inventory.csv
python src/video_preprocess.py --video data/raw/videos/V01.mp4 --output runs/V01-quality.jsonl
python -m unittest discover -s tests -v
```

推理默认使用 `cpu`。以下推理命令仅在已获授权的 Colab 环境运行，使用新的输出目录。

```bash
python src/video_infer.py --video data/raw/videos/V01.mp4 --teeth-weights weights/teeth.pt --lesion-weights weights/lesions.pt --device cuda:0 --mirror-mode auto --overlay --out-dir runs/video/V01
python src/export_prelabel.py --video data/raw/videos/V01.mp4 --run-dir runs/video/V01 --target-frames 40 --out-dir runs/video/V01/prelabel
```

- `frames.jsonl` 每个解码帧一行，`valid` 表示质量通过，`inferred` 表示实际推理。默认处理所有有效帧，`--sample-fps` 可降低推理频率。轨迹以镜头为界，原始帧号从 0 起。逐镜头 `auto` 比较原向、水平翻转、垂直翻转和旋转 180°。候选须至少两帧几何合法且合法票多于镜像票，按合法帧的牙框置信度之和选择，原向加 3% 平局保护。证据不足或最高分并列时保持原向并标记 `mirror_review_needed`。`force_flip` 强制水平翻转，`off` 保持原向。
- `masks.npz` 按 `s{shot_id}_f{frame_idx}_i{实例序号}` 存储原图大小的二值掩码，无实例时 `mask_keys=[]`。框、掩码、预览和导出原图都使用原视频坐标，`orientation` 为 `none/hflip/vflip/rot180`，`flipped` 等于 `orientation != "none"`。未推理帧记录 `none`，读取时无需再翻转。
- `report.json` 保存权重摘要、运行配置和证据帧。可选 `--surface-weights` 接受 torchvision EfficientNet-B0 三分类 state_dict，顺序为 occlusal、buccal、lingual。缺少牙面或可评估性时保留 `unknown`。病灶置信度只对有检出的观察按质量加权，空值不能解释为阴性。
- 预标注从有效且已推理的帧中均匀选取 30–50 帧，缺口见 `export_report.json`。两个 ZIP 分别按 CVAT 的 Ultralytics YOLO Detection、Segmentation 格式导入。每个非退化外轮廓导出一个多边形，数量可能与实例数不同。人工修正后再按患者划分训练与验证集。

### 质量标定

保留基础分门槛 0.35。对平均饱和度低于 120 的画面，结合原图与 256 缩略图的 Laplacian 方差、绿蓝通道差、饱和度和亮度降低弱纹理、弱色彩帧的分数。高饱和荧光沿用基础分。连续通过不足 0.15 秒的片段不参与切镜。参数见 `video_preprocess.DEFAULTS`。

9 段视频共 9,119 个解码帧，按帧加权。低质量组通过率从 50.27% 降至 28.28%，正常白光从 75.80% 降至 73.49%，正常荧光保持 97.89%。这是同一批素材的工程标定，缺少逐帧人工真值，不能据此推算误杀率或临床表现。

## Colab 方案 A

本地使用 Python 3.11+、ffmpeg 和 ffprobe。输入可为多个视频或目录，私有映射必须放在上传目录之外。

```bash
python src/pack_colab_batch.py --inputs data/raw/videos --output-tar data/colab_upload/dental_batch_pilot.tar --private-map data/private/pilot_id_map.csv --lesion-weights weights/lesions.pt
```

清单中的 SHA-256 和编号源自原文件，上传文件用 `SHA256SUMS.txt` 校验。打包保留画面，上传前须复核画面中的身份信息并确认云端处理授权。私有映射仅留本地。

在私有 Drive 的 `MyDrive/dental_yolo_work/` 下，将 tar 与 `SHA256SUMS.txt` 放入 `inputs/`，将 `lesion_seg_stageA_s1280.pt` 放入 `weights/`。在 Colab 选择 GPU 后运行全部单元。结果与汇总表保存在 `runs/<RUN_NAME>/`，同名续跑会跳过已完成的视频。换模型、参数或代码时更换运行名。正常结束默认释放运行时，出错中断时请手动释放。

## 协作约定

`riwshss` 与 `taohanbo0423-svg` 共同遵守以下约定。

1. 开工前先执行 `git pull`，阅读下方最新记录，确认另一位共创人已完成的工作和待办事项。
2. **每次 commit 或 push 前，必须在「协作变更日志」顶部登记日期、作者、改动摘要和当前状态。** 日志与改动一起提交。推送前核对待推送内容，已有记录覆盖同一批改动时无需重复登记。
3. 原始视频、数据集、模型权重及 `.env` 不入库。提交前用 `git diff --cached` 检查暂存内容。

## 协作变更日志

| 日期 | 作者 | 改动摘要 | 当前状态 |
| --- | --- | --- | --- |
| 2026-12-24 | riwshss · Gemini | 新增路线 C「整图 9 类口腔异常辅助分类器」：`configs/oral_cls.yaml`、`src/oral_cls.py`、`src/prepare_oral_cls.py`、`src/train_oral_cls.py`、`notebooks/colab_train_oral_cls.ipynb` 与 `tests/test_oral_cls.py` | 已在纯 CPU 完成真实数据清洗打包与全量单测，待上传 Colab 正式训练 |
| 2026-12-21 | riwshss · Codex | 新增牙面裁剪、训练与 Colab 回传，接入可选牙面权重，升级四朝向自检、坐标还原和质量过滤 | 87,956 张裁剪已核验，9 段视频完成 CPU 标定，24 项 CPU 测试通过。待 Colab 正式训练与实片方向复验 |
| 2026-12-21 | riwshss · Codex | 新增方案 A 的 CPU 打包工具、私有 Drive 一键 Notebook 和续跑测试 | 17 项 CPU 单测通过，首批 6 段已在本地打包校验，待画面复核与 Colab 实跑 |
| 2026-12-21 | riwshss · Codex | 实现 M2 视频预处理、逐镜头推理与预标注导出，补充 M3 合成视频测试。只读盘点 50 个文件，去重后 36 段，14 个重复组 | 14 项纯 CPU 单测通过。已停止本机 GPU 任务，真实视频整批推理待 Colab 渠道就绪后执行，未开展新训练 |
| 2026-12-21 | riwshss | 定稿 `docs/training-plan.md` v0.5，明确双轨解耦、视频预处理与分段、逐镜头镜像、2D→3D 接口及含预标注导出的 M1–M3 规划。补交 `docs/data-collection-plan.md`，更新 README 并建立协作日志 | 仅定稿文档，暂未开始 M2 编码与新训练 |
| 2026-12-21 | taohanbo0423-svg · `5ba8326` | 清理 README 默认模板行 | 已合入 master |
| 2026-12-06 | riwshss | 新增 V1 公开数据训练过程记录 `docs/training-process.md` | 已记录两项基线与复现步骤 |
| 2026-12-06 | riwshss · `04e98bf` | 初始化 AlphaDent / IOP-Compass 数据准备脚本、类别契约与训练规划 v0.4 | 已发布 `v0.1-teeth` |
