# 儿童机会性口内视频 AI 龋病评估 — 工程与训练规划

> 版本：**v0.4（2026-12-05）**：v0.3 按研究计划书重写；v0.4 加入用户对 5 个问题的回答（第 0 节），**第 0 节与计划书冲突时以第 0 节为准**
> 依据（冲突时以前者为准）：
> 1. `Revised2.0 Research Proposal Hanbo Tao 20261119.docx`（**最高优先级**）
> 2. `1111-protocol-RP-中文.docx`（方法细节、文献依据）
> 3. `RPSupplementary Material Hanbo Tao20260830.pptx`（设备、标注演示；其 VLM 方案已被 1 取代）

---

## 0. 第一版（V1）范围：用户 2026-12-05 的决定

| 问题 | 用户回答 | 对工程的影响 |
| :-- | :-- | :-- |
| 拍摄设备 | USB 口内窥镜，拍视频识别 | 与计划书一致 |
| 识别内容 | 牙位、牙面、龋病、菌斑、牙结石、视频信息整合 | **牙结石**和**分割**超出 Revised 2.0（它只有龋洞/菌斑/修复体，且已删去分割）；工程照做，论文中需作为探索性内容或同步修改计划书 |
| 输出形式 | 牙位用矩形框；龋病、菌斑用轮廓（分割）；**牙面 = 判断这一帧看到的是哪一面（分类），不做牙面逐像素分割**（2026-12-05 确认） | 两个 YOLO 模型：牙位检测 + 病灶实例分割 |
| 自有数据 | 10–15 位**青少年**口内视频，**已取得使用同意**，未标注；放在 `data/raw/videos/`（不进 git），文件名只用编号 `P01_V01.mp4` | 恒牙列（FDI 11–48），与目标人群（3–6 岁乳牙）不同；用于 V1 域微调和视频级测试，不能代表儿童结果 |
| 训练数据 | 先用公开数据 | 见下表 |
| 项目性质/部署 | 未回答 → **默认**：博士学术研究，PC GPU 离线分析 | 可直接用 YOLO26（AGPL-3.0 对学术研究无障碍） |

### 0.1 公开数据盘点（2026-12-05 联网检索，下载前再核对许可）

| 任务 | 数据集 | 内容 | 可用性 | 结论 |
| :-- | :-- | :-- | :-- | :-- |
| 牙位 FDI | **IOP-Compass**（MICCAI 2026，ditto.ing.unimore.it/iop-compass） | 1,000 名患者 5,000 张标准口内照，5 个视角，专家核对的 FDI 牙齿实例掩码，已按患者固定切分 | 公开，需注册账号下载，使用须引用 | **牙位检测主数据**；视角标签可作牙面视角的近似监督（咬合视角→咬合面，正面/侧面→唇颊面） |
| 龋病分割 | **AlphaDent**（arXiv 2507.22512） | 295 名患者约 1,200–1,450 张单反口内照，实例分割 9 类：caries 1–6、filling、crown、abrasion | 开放许可，格式兼容 YOLO-seg | **龋病分割主数据**：caries 1–6 → `caries`，filling + crown → `restoration`，abrasion 丢弃 |
| 龋病检测 | Zenodo 14827784（Scientific Data 2025） | 6,313 张，龋病**框**标注，排除 10 岁以下 | 公开 | 只有框，不能训练分割；暂不用 |
| 菌斑分割 | 未找到公开口内照数据集（PlaqueSAM、SDPSeg 均未公开数据） | — | — | **只能自己标注** |
| 牙结石分割 | MouthCare（Hugging Face）有 tartar 多边形，但需申请，数据归公司所有，公开部分仅 480 张评估样本；Liu 2024 BMC Oral Health 数据是否公开未知 | — | 受限 | **先自己标注**；可另行申请 MouthCare 访问权 |
| 乳牙 FDI | 未找到公开的乳牙口内照牙位数据集 | — | — | 等 Phase 1/2 自有儿童数据 |

### 0.2 V1 模型与训练顺序

| 模型 | 类别 | 训练顺序 |
| :-- | :-- | :-- |
| `teeth_det`（`yolo26s`，检测） | 恒牙 FDI 11–48 共 32 类（`configs/teeth.yaml` 预留乳牙 51–85，共 52 类） | IOP-Compass 掩码转框训练 → 自有青少年视频帧微调；`fliplr=0`、`flipud=0` |
| `lesion_seg`（`yolo26s-seg`，实例分割） | `caries`、`plaque`、`calculus`、`restoration` | **阶段 A**：只用 AlphaDent 训 `caries`、`restoration` 两类；**阶段 B**：用自有视频帧（四类全标）微调成四类 |
| `surface_cls`（EfficientNet-B0） | 牙面视角：咬合 / 唇颊 / 舌腭 | IOP-Compass 视角标签近似预训练 → 自有数据修正 |

> **为什么病灶模型要分两阶段**：AlphaDent 没有标菌斑和牙结石。若一开始就混成四类训练，这些图里存在的菌斑、牙结石会被当成背景，模型学到的是“不要报菌斑/牙结石”。所以只在四类全标的自有数据上引入这两类。

自有视频的切分：按**患者**留出 3–4 人的全部视频作测试，其余做训练/验证；不按帧随机切分。

视频推理流程沿用第 2 节；病灶掩码按与牙齿框的重叠归到某颗牙，再结合 `surface_cls` 归到牙面，最后按牙面做跨帧质量加权汇总。

---

## 0.3 现在要做的事（按顺序）

1. ✅ 建环境：`uv sync`（Python 3.12.9、torch 2.11.0+cu128、ultralytics 8.4.227），缓存与权重都在 D 盘。
2. ✅ AlphaDent 已下载（Zenodo 16582489，CC-BY-4.0，MD5 校验通过）并转换：`python src/prepare_alphadent.py`
   → `data/processed/lesions_alphadent/`：train 1129 张 / 244 人，val 83 张 / 22 人（官方 valid），test 108 张 / 27 人（官方 test 无标签，从 train 按患者留出 10%）。
   注意：AlphaDent 患者 8–66 岁（中位 34），是成人恒牙为主。
   ✅ IOP-Compass v4 全量（47.25 GB，SHA-256 校验通过）已转换：`python src/prepare_iop_compass.py data/raw/iop_compass/IOP-Compass-v4.zip`
   → `data/processed/teeth_iop/`：993 名患者 4,965 张，train 3410 / val 1080 / test 475（按患者哈希固定分组）；左右颊侧镜像图已翻回直视。
   ✅ 冒烟测试：`yolo26n-seg` 1 个 epoch 跑通（训练+验证+存权重）。
3. 训 `lesion_seg` 阶段 A（约 2–4 小时，`patience` 早停）；`teeth_det` 等 IOP-Compass：
   ```bash
   yolo segment train model=yolo26s-seg.pt data=data/processed/lesions_alphadent/data.yaml         imgsz=640 epochs=100 patience=20 batch=0.70 workers=4 project=lesions name=stageA_s640
   yolo segment val model=runs/segment/lesions/stageA_s640/weights/best.pt split=test
   ```
   （`project` 写相对名即可，Ultralytics 会放进 `runs/segment/`。）
4. 自有视频按 2 fps 抽关键帧，导入 CVAT，用第 3 步模型预标注 + SAM 2 辅助，人工修正：FDI 牙齿框，龋病/菌斑/牙结石/修复体多边形，牙面视角。
5. 微调（阶段 B），跑视频流水线，在留出的患者视频上评估。

### 0.4 实验记录

| 实验 | 设置 | 测试集（27 名留出患者，108 张）Mask mAP50 | 备注 |
| :-- | :-- | :-- | :-- |
| stageA_s640（2026-12-05） | `yolo26s-seg`，imgsz 640，100 epochs，AutoDL RTX 5090，数据缩至长边 1600px | 全部 0.456；**caries 0.330**；restoration 0.581（mAP50-95：0.095 / 0.322） | 约 15 分钟。第 91 轮因 `workers=8 + cache=ram` 崩溃（Bus error），残留进程占住显存；清掉后 `resume` 补完最后 10 轮，最佳权重仍出自前 90 轮。权重在 `runs/segment/lesions/stageA_s640/weights/best.pt` |

| stageA_s960 | `yolo26s-seg`，960 | 全部 0.466；caries 0.315；restoration 0.616（mAP50-95 全部 0.221） | 第 35 轮最佳，55 轮早停 |
| stageA_m960 | `yolo26m-seg`，960 | 全部 0.485；caries 0.327；restoration 0.644（0.236） | 第 72 轮最佳，92 轮早停 |
| **stageA_s1280** | `yolo26s-seg`，1280 | **全部 0.517；caries 0.354；restoration 0.680（0.250）** | 第 54 轮最佳，74 轮早停；**当前最佳** |

结论（2026-12-06）：分辨率和模型容量主要提升修复体（0.58→0.68）；龋病只从 0.33 到 0.35，瓶颈不在分辨率，更可能是标注定义（AlphaDent 的龋病包含隐匿龋迹象，6 类合并后边界不一）和测试集小（310 个实例）。龋病的进一步提升应放在阶段 B 的自有数据上，而不是继续在 AlphaDent 上调参。

| 牙位实验 | 设置 | 测试集（95 名留出患者，475 张，8,436 颗牙）Box mAP50 | 备注 |
| :-- | :-- | :-- | :-- |
| **teeth iop_s960**（2026-12-06） | `yolo26s` 检测，imgsz 960，`fliplr=0 flipud=0`，AutoDL 西北B区 RTX 5090 | **全部 0.946**（mAP50-95 0.906，P 0.919 / R 0.925）；中切牙约 0.99，第三磨牙最差（18: 0.92，28: 0.90，38: 0.77，48: 0.65，样本仅 15–34 颗） | 第 43 轮最佳，63 轮早停，约 25 分钟；推理 2 ms/张。权重 `runs/detect/teeth/iop_s960/weights/best.pt`。IOP-Compass 是成人恒牙，乳牙 51–85 尚无数据 |

旧注：龋病病灶在 640 下太小 → 试 `imgsz=960/1280` 与 `yolo26m-seg`（AlphaDent 论文用 YOLOv8x）。云端训练一律 `workers≤4`、不用 `cache=ram`。

---

## 以下为长期方案（与研究计划书对齐）

## 1. 任务定义（来自计划书，不再自行设定）

| 项 | 规定 |
| :-- | :-- |
| 人群 | 3–6 岁乳牙列儿童；Phase 2 配合儿童，Phase 3 无法完成口镜检查的特殊需要儿童 |
| 输入 | 机会性口内视频：从儿童右侧向左侧移动，上下牙列之间不规定顺序，不重拍；另有结构化视频（四象限固定顺序）作对照 |
| 评估单位 | 儿童 × 视频 × FDI 牙位 × 目标牙面 |
| 目标牙面 | **48 个**：乳磨牙（x4、x5，共 8 颗）× 咬合/颊/舌 3 面 = 24；乳前牙（x1–x3，共 12 颗）× 唇/舌(腭) 2 面 = 24 |
| 发现 | 主要：龋洞 **ICDAS 5–6**；次要：菌斑 **DI-S ≥1**；仅记录：充填/修复体 |
| 每个牙面的输出 | 阳性 / 阴性 / **无法判定**（没有任何可评估帧） |
| 参考标准 | Phase 2：校准牙医临床 ICDAS + DI-S（对视频设盲）；Phase 3：全麻下完整检查（约 30–40 人子集） |
| 运行方式 | **离线分析**，锁定模型对每段视频只跑一次 → 不需要实时 FPS、TensorRT、导出部署 |

---

## 2. 模型流水线（计划书 Materials and Methods → Model training）

```text
视频 (30 fps)
  │ ① 帧质量过滤：去掉模糊 / 过暗 / 口外帧
  ▼
YOLO 牙齿检测器：20 类 = 乳牙 FDI 编号（51–55, 61–65, 71–75, 81–85）
  │ ② BoT-SORT 跨帧跟踪同一颗牙（GMC 补偿手持镜头运动）
  ▼
每条轨迹：置信度加权投票定 FDI → 用“右→左”解剖顺序校验
  │ ③ 牙齿裁剪图送入两个分类器（ImageNet 预训练骨干）
  ▼
分类器 A：可评估性（+ 牙面视角，见 §6 缺口 1）
分类器 B：牙面发现，多标签 {龋洞, 菌斑, 修复体}
  │ ④ 质量加权平均：每个 (FDI, 牙面) 一个结果
  ▼
48 牙面 × {阳性, 阴性, 无法判定} + 证据帧 → JSON 报告
```

各环节的具体做法：

| 环节 | 做法 | 依据 / 理由 |
| :-- | :-- | :-- |
| ① 质量过滤 | 先用规则：Laplacian 方差（模糊）、平均亮度（过暗）；“口外帧”交给分类器 A 的不可评估类，不单独训练模型 | 计划书 [17]；规则不用标注数据，先上 |
| 牙齿检测 | Ultralytics YOLO（`yolo11s` 或 `yolo26s`，COCO 预训练），`imgsz=640` | 计划书 [8][15]；Moufti 2025 用 YOLOv7x，Michelin 2026 用 YOLOv8s |
| ② 跟踪 | Ultralytics 内置 BoT-SORT，`gmc_method: sparseOptFlow`，ReID 关闭 | 计划书 [18]（protocol 写 ByteTrack，以 Revised 2.0 为准；两者都是内置配置，消融成本很低） |
| 投票 + 顺序校验 | 每条轨迹按置信度加总各 FDI 类得分取最大；同一牙弓内，轨迹按出现时间排序后，牙位应从右到左单调变化（右 x5→x1，左 x1→x5）；违反的轨迹改用与顺序一致的次高候选，仍冲突则标记 | 计划书原文：“confidence-weighted vote checked against the right-to-left order” |
| ③ 分类器 | `torchvision` 的 EfficientNet-B0（ImageNet 权重），两个独立模型；损失加类别权重（`BCEWithLogitsLoss(pos_weight=...)`） | 计划书 [19][20]；torchvision 随 PyTorch 自带，不引入 timm |
| ④ 聚合 | 每帧权重 `w = 质量分 × P(可评估)`；只取 `P(可评估) ≥ t_a` 的帧；牙面得分 = Σ w·P(发现) / Σ w；没有可评估帧 → 无法判定 | 计划书原文：“quality-weighted average across frames” |

**不做**：时序 EMA 平滑（跟踪器已有卡尔曼滤波）、病灶分割（Revised 2.0 已删去 SAM/U-Net 分割）、VLM / Qwen2.5-VL + LoRA（pptx 方案，Revised 2.0 已改为 YOLO + 分类器；7B VLM 也训不进本机 8GB 显存）。

---

## 3. 训练与验证规则（防止结果被高估）

| 规则 | 实现 |
| :-- | :-- |
| 按**儿童**划分，不按帧或视频划分 | `manifest.csv` 以 `child_id` 为分组键；所有切分用 `sklearn.model_selection.GroupKFold`；脚本里断言训练折和验证折的 `child_id` 没有交集 |
| 开发集约 100 人：儿童级 5 折交叉验证，**只用于调参** | 早停、阈值 `t_a` / `t_f` 按预先写好的规则在交叉验证结果中确定（如：龋洞阈值取使交叉验证敏感度 ≥ 预设值的最大阈值） |
| 独立测试集约 90 人 | 锁定模型后对每个儿童的两段视频**各跑一次** |
| 先结构化后机会性 | 先用结构化视频帧训练，再用机会性视频帧微调（学习率降为 1/10） |
| 模型锁定 | Phase 2 结束时写模型卡：权重 SHA256、git commit、全部阈值、数据版本；存档并登记到统计分析计划（SAP），可选 OSF 公开登记 |
| 数据增强 | 检测器：**`fliplr=0`、`flipud=0`**（翻转会把左右/上下牙位对调，FDI 标签就错了）；`degrees≤15`、`hsv_h=0.008`、`hsv_s=0.25`、`hsv_v=0.35`；运动模糊、亮度变化。分类器（单牙裁剪图）可以水平翻转 |

> 原 v0.2 中 `fliplr/flipud=0.5` 的建议**作废**：现在必须做牙位编号。

---

## 4. 评估指标（全部按计划书定义）

| 指标 | 定义 | 实现 |
| :-- | :-- | :-- |
| **主要**：牙面级龋洞敏感度 / 特异度（ICDAS 5–6） | TP/(TP+FN)，TN/(TN+FP)，只在可评估牙面上计算；无法判定的牙面单独报告（STARD） | 以儿童为单位做 bootstrap（2000 次重抽样）求 95% CI |
| 结构化 vs 机会性准确率差异 | 同一儿童配对 | 同上 bootstrap，求差值的 CI |
| 视频覆盖率 | 可评估目标牙面数 ÷ 48 | 每段视频一个值 |
| 牙位识别准确率 | 编号正确的牙 ÷ 检出的牙 | 以轨迹为单位，对照人工审阅结果 |
| 菌斑检测 | 敏感度 / 特异度（DI-S ≥1） | 同主要指标 |
| Phase 1：可用视频率、覆盖率–时间曲线平台期、评估者一致性 | kappa 目标 ≥0.61 | `sklearn.metrics.cohen_kappa_score` |
| Phase 3：新增可评估牙面数 / 儿童、新增可疑发现 | 视频可评估 − 视频与临床都可评估 | 均值 ± 95% CI |
| 检测器内部指标 | mAP@0.5、FDI 混淆矩阵 | `yolo val` 自带 |

---

## 5. 时间线与工程任务

今天是 2026-12，处于**第一年**。真实训练数据要到第二年才有，所以现在的工程目标是：**用试拍视频把整条流水线跑通，并做好 Phase 1 需要的分析工具**。

| 阶段 | 时间 | 工程任务 | 交付物 |
| :-- | :-- | :-- | :-- |
| E0 流水线打通 | 现在 | 用 pptx 中的试拍视频（1 段结构化视频、97 帧 CVAT 标注）：CVAT 导出 → YOLO 格式 → 训练小模型 → 跟踪 → 投票 → 牙面报告。**只验证数据流，不看性能** | 可运行的端到端脚本 + 示例 JSON 报告 |
| E1 Phase 1 工具 | 第一年 12 月–5 月（预实验） | 质量过滤阈值标定；覆盖率–时间曲线；两名评估者 kappa；记录每段视频的标注时间（估算 Phase 2 工作量） | 预实验分析报告中的图表 |
| E2 模型开发 | 第二至三年 | 开发集 100 人：检测器 + 两个分类器 + 5 折交叉验证；消融：跟踪开/关、顺序校验开/关、质量加权开/关、BoT-SORT vs ByteTrack、`mosaic` 开/关 | 冻结的模型 + 模型卡 |
| E3 测试 | 第三年 | 测试集 90 人各跑一次；Phase 3 的 100 人跑一次 | 统计结果表 |

---

## 6. 计划书里尚未讲清、需要你决定的地方

| # | 缺口 | 我的建议（默认采用） |
| :-- | :-- | :-- |
| 1 | **推理时谁来判断“这一帧看到的是哪个牙面”？** 标注里有 surface view，但 Revised 2.0 的两个分类器只判可评估性和发现 | 在分类器 A 上加一个牙面视角输出头（咬合/颊/舌腭/唇），共用骨干，不增加模型数量 |
| 2 | 分类器训练标签从哪来？龋洞、修复体是框，菌斑是 DI-S 分数 | 牙齿框与龋洞/修复体框重叠 → 该帧该牙面为阳性；菌斑直接用牙面属性。龋洞框同时用来在报告中标出证据位置 |
| 3 | 三份文件的数字不一致 | 以 Revised 2.0 为准：Phase 2 招募 240 人（开发 100 + 测试 90）；Phase 3 招募 125 人；年龄 3–6 岁；跟踪器 BoT-SORT |
| 4 | 公开儿童口内数据集用于预训练（protocol 5.3 提到） | 交给 Phase 1 的 scoping review 盘点；在此之前只用 COCO / ImageNet 预训练权重 |
| 5 | 半监督学习（protocol / pptx 提到，Revised 2.0 没有） | 先不做；标注量不够时再作为优化手段，按消融单独验证 |
| 6 | 拍摄设备（pptx：JZVet-DK Plus 1000×1000@30fps；protocol 推荐 MouthWatch Plus+ 1080p@60fps） | 由 Phase 1 设备测试决定；流水线对分辨率无硬性要求 |

---

## 7. 仓库结构（只建 E0 需要的部分）

```text
D:\项目\yolo\
├── docs/
├── configs/
│   ├── teeth.yaml            # FDI 类别（恒牙 32 + 乳牙 20）+ 乳牙 48 个目标牙面
│   ├── lesions.yaml          # 病灶类别 + 各公开数据集到本项目类别的映射
│   └── botsort_oral.yaml     # 基于 Ultralytics botsort.yaml 修改
├── src/
│   ├── prepare_data.py       # CVAT XML → YOLO 标签 + 分类器裁剪图 CSV + manifest（按 child_id）
│   ├── train_cls.py          # 分类器 A / B（EfficientNet-B0）
│   ├── video_infer.py        # 质量过滤 → track → 投票 + 顺序校验 → 分类 → 聚合 → JSON
│   └── evaluate.py           # 牙面级敏感度/特异度 + 儿童级 bootstrap、覆盖率、kappa
├── data/   runs/   .cache/   # 不进 git
└── pyproject.toml            # uv，Python 3.12
```

检测器训练直接用 `yolo detect train data=... model=yolo11s.pt fliplr=0 flipud=0`，不另写训练脚本。

---

## 8. 本机环境（沿用 v0.2 实测）

- GPU：RTX 4060 Ti 8GB。YOLO s 级 + EfficientNet-B0 足够；用 `batch=0.70` 让 Ultralytics 按显存自动选 batch。
- 所有缓存放 D 盘：`UV_CACHE_DIR`、`TORCH_HOME`、`YOLO_CONFIG_DIR`、`TEMP/TMP` 指向 `D:\项目\yolo\.cache\`。
- Windows：调用 `model.train()` 的脚本必须有 `if __name__ == "__main__":` 保护。

---

## 9. 合规

- 儿童口内视频属于敏感健康数据：按伦理批件和数据管理计划处理；原始视频不进 git；文件只用研究编号命名。
- Ultralytics 是 AGPL-3.0：学术研究使用没问题；若将来公开代码，需以 AGPL 兼容许可发布。
