# YOLO 视频模型牙齿疾病识别 — 联网技术调研报告

> 调研日期：2026-12-05  
> 适用项目：`D:\项目\yolo`（牙齿疾病视频识别模型训练）  
> ⚠️ 2026-12-05：项目范围已按研究计划书改为“儿童乳牙 FDI 牙位 + 牙面级龋洞/菌斑/修复体评估”，本文中关于牙结石/牙龈炎、实时部署的内容不再适用，以 training-plan.md v0.3 为准。
> 说明：本文档基于公开论文、框架官方文档与开源数据集资料整理；外部链接与具体数据许可请在下载入库前二次核验。

---

## 1. 核心认知：什么是“YOLO 视频识别模型”？

原生 YOLO 是**单帧（2D 图像）目标检测/分割模型**，并不直接把整段 `.mp4` 当作 3D 张量端到端输入训练。工业界与医学影像落地中，“YOLO 视频识别”按复杂度分为三个层级：

| 方案层级 | 核心思路 | 优点 | 缺点 | 适用阶段 |
| :--- | :--- | :--- | :--- | :--- |
| **L1：逐帧检测 + 多目标跟踪 + 时序后处理**（主流推荐） | YOLO 帧级训练；推理时接 **BoT-SORT / ByteTrack**，再做 EMA 框平滑、N-of-M 防抖投票、病灶去重计数 | 生态最成熟、训练成本低、RTX 4060 Ti 8GB 可直接训练与实时推理、静态图+视频抽帧可联合训练 | 单帧严重运动模糊/反光遮挡时依赖跟踪器补救 | **MVP 与绝大多数生产场景首选** |
| **L2：半自动视频标注闭环（SAM 2 + CVAT）** | 人工仅标关键帧，用 **CVAT + SAM 2** 在视频序列上自动传播掩码/框，人工复核后喂给 L1 模型训练 | 标注效率提升数倍，特别适合不规则病灶（牙龈炎、牙菌斑、牙结石）的多帧覆盖 | 仅优化数据生产链路，不改变推理端模型结构 | **自有口内视频扩充阶段强烈推荐** |
| **L3：原生时序特征聚合视频检测（如 YOLOV / YOLOV++）** | 在特征层对齐并融合相邻多帧特征（Temporal Feature Aggregation, TFA），用清晰邻帧修复当前模糊帧 | 对剧烈运动模糊、瞬时遮挡更鲁棒 | 需要连续帧密集标注、显存/算力开销高、生态与导出链路（ONNX/TensorRT）远不如 Ultralytics 成熟 | **进阶优化（仅在 L1 无法满足模糊帧召回时考虑）** |

> **结论**：本项目应以 **L1（YOLO 检测/分割 + BoT-SORT 跟踪 + 时序平滑与投票）** 作为主架构落地，并结合 **L2（CVAT + SAM 2 辅助标注）** 低成本生产自有视频训练数据；保留升级到 L3 的扩展空间，避免一开始陷入高成本的时序端到端训练泥潭。

---

## 2. 2026 年主流模型选型与对比

### 2.1 Ultralytics YOLO 系列演进

| 模型 | 发布时间 | 架构特点 | 牙齿疾病场景适配度 | 推荐度 |
| :--- | :--- | :--- | :--- | :--- |
| **YOLO26** | 2026-01 | 双头设计支持 **NMS-Free 端到端推理**；移除 **DFL**（导出 ONNX/TensorRT 更轻更快）；引入 **STAL（小目标感知标签分配）**、**ProgLoss（渐进损失）**、**MuSGD 混合优化器**；统一支持 `detect` / `-seg` / `-pose` / `-cls` / `-obb` | **极高**：STAL 专门缓解早期龋齿/微小窝沟等小目标漏检，无 NMS 延迟更稳定，适合视频流实时推理 | **首选基线** |
| **YOLO11** | 2024 末 | 成熟 CNN+轻量化注意力结构，社区案例、第三方教程和部署工具最丰富 | **高**：作为对照组或稳定回退方案（若特定部署环境对 YOLO26 导出有兼容问题） | **备选/对照** |
| **YOLO12** | 2025 初 | 社区/研究向，以 Area Attention + FlashAttention 为核心 | **中**：注意力模块显存占用更高、训练稳定性与 CPU 推理速度偏弱，Ultralytics 官方生产建议优先 YOLO26 / YOLO11 | 不作为首选 |

#### YOLO26 官方检测规格参考（COCO val2017 @ 640px）

| 规格 | 参数量 (M) | FLOPs (B) | mAP<sup>50-95</sup> (w/ NMS) | mAP<sup>50-95</sup> (E2E) | CPU ONNX 延迟 | T4 TensorRT 延迟 | RTX 4060 Ti 8GB 训练适配 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `yolo26n` | 2.4 | 5.4 | 40.9 | 40.1 | 38.9 ms | 1.7 ms | 极轻松（快速跑通/端侧部署） |
| `yolo26s` | 9.5 | 20.7 | 48.6 | 47.8 | 87.2 ms | 2.5 ms | **最佳甜点（支持 640–960px）** |
| `yolo26m` | 20.4 | 68.2 | 53.1 | 52.5 | 220.0 ms | 4.7 ms | 可行（640px 降 batch+梯度累积） |
| `yolo26l` | 24.8 | 86.4 | 55.0 | 54.4 | 286.2 ms | 6.2 ms | 显存偏紧（需小 batch / 云端） |
| `yolo26x` | 55.7 | 193.9 | 57.5 | 56.9 | 525.8 ms | 11.8 ms | 不建议本机 8GB 训练 |

> 同系列实例分割模型仅需加 `-seg` 后缀（如 `yolo26s-seg.pt`、`yolo26m-seg.pt`）。

### 2.2 开源协议与商用合规警告（非常重要）

| 模型家族 | 核心开源协议 | 闭源商用是否免费 | SaaS / 云端 API 是否触发开源义务 |
| :--- | :--- | :---: | :---: |
| **Ultralytics YOLO** (v8 / 11 / 26) | **AGPL-3.0** | **否**（需购买 Ultralytics Enterprise License，或将整个产品按 AGPL-3.0 开源） | **是**（网络交互即触发 copyleft） |
| **RF-DETR**（标准规格 N / S / M / L） | **Apache-2.0** | **是**（注意 `rfdetr[plus]` 的 Atto/Femto/Pico/XL/2XL 为 Platform Model License 1.0） | **否** |
| **D-FINE** | **Apache-2.0** | **是**（需留意上游若含 Objects365 预训练权重的附带条款） | **否** |
| **YOLOX** | **Apache-2.0** | **是** | **否** |

> 若本项目是**学术研究 / 毕设 / 个人学习 / AGPL 开源项目**，直接用 Ultralytics **YOLO26 / YOLO11** 效率最高；若计划**闭源商用且无商业授权预算**，建议在立项阶段就评估 Apache-2.0 路线（`RF-DETR` / `D-FINE` / `YOLOX`）。

---

## 3. 公开数据集盘点（严格区分模态与标注类型）

> **首要区分**：牙齿疾病数据在模态上分为 **口内可见光 RGB（内窥镜/手机/相机视频）** 与 **放射影像（全景 X 光 OPG / 根尖片 / CBCT）**。两者视觉特征完全不同，**不能混训**！且公开原始口内视频因隐私与体积较少，通常采用 **“公开口内静态 RGB 图预训练 + 自有视频抽帧微调”** 的两阶段策略。

### 3.1 口内 RGB — 目标检测 / 实例分割（视频模型最直接可用）

| 数据集名称 | 来源 / 标识 | 规模与内容 | 标注格式 | 备注 |
| :--- | :--- | :--- | :--- | :--- |
| **Annotated Intraoral Image Dataset for Dental Caries Detection** | Zenodo（DOI: `10.5281/zenodo.14827784`）/ *Nature Scientific Data* | **6,313 张**真实临床口内 RGB 图像（10–24 岁，混合/恒牙列，含/不含开口器），口腔医生复核 | **YOLO**、COCO、VOC、LabelMe | 质量极高的龋齿检测基准；文献中 YOLOv8s 基线 `mAP@0.5 = 0.841` |
| **MouthCare / intraoral-sample** | Hugging Face（`MouthCare/intraoral-sample`） | 精细多边形分割：牙齿、牙龈、牙结石（calculus）、龋齿（caries）、牙龈炎（gingivitis）、修复体等，含 ICDAS 评分 | 多边形分割 | 适合探索 `-seg` 实例分割与临床分级标准参考 |
| **Oral Diseases Detection** | GitHub（`vdquang1991/oral_diseases_detection`） | 常见口腔病灶检测，包含 **caries（龋齿）**、**calculus（牙结石）** 等 | 检测框 | 适合作为补充数据源，入库前需人工抽检标签质量 |
| **Roboflow Universe 社区数据集** | `https://universe.roboflow.com/`（如 `dental-disease-segmentation`、Dental Caries / RGB Teeth） | 涵盖 caries、calculus、gingivitis、abrasion、crown 等多类别 | 一键导出 YOLO / COCO | 质量参差不齐，**必须去重、检查 pre-baked 增强副本与错漏标** |
| **ODSI-DB** | 东芬兰大学（UEF）Oral and Dental Spectral Image Database | 口内反射高光谱 + RGB 图像（咬合面、前牙、黏膜等） | 像素级标注 | 偏科研/光谱方向，作为进阶参考 |

### 3.2 口内 RGB — 图像分类 / 慎用数据（注意数据泄漏陷阱！）

| 数据集名称 | 来源 | 类别 | 关键风险提示 |
| :--- | :--- | :--- | :--- |
| **Oral Diseases** (Salman Sajid) | Kaggle | caries, calculus, gingivitis, tooth discoloration, hypodontia, mouth ulcers（6 类） | **经典数据泄漏高发源**：1）混杂整图分类与裁剪图/框；2）包含大量**预先生成的静态增强副本**和**重复/近似重复图片**。直接随机切分会导致验证集虚高到 95%–99% 但真实视频完全失效。若使用，必须做 **MD5 + pHash 聚类去重** 并按内容组隔离切分，剔除不可溯源的预增强文件夹。 |
| **Dental Intraoral Image Dataset of Gingivitis for Image Captioning** | Mendeley Data / Hugging Face 镜像 | 1,000+ 张高分辨率前牙与牙龈照片，附改良牙龈指数（MGI）分级与描述 | 偏图像描述/严重度分级，非现成 YOLO 检测框，可作牙龈炎判读参考或辅助分类头数据 |

### 3.3 放射影像（全景 X 光 OPG — 仅当项目实际为 X 光而非口内 RGB 视频时使用）

- **DENTEX**（MICCAI 2023，Zenodo / Grand-Challenge）：全景 X 光分层标注（象限 → FDI 牙位编号 → 病灶：caries / deep caries / periapical lesion / impacted teeth）。
- **DentalOPG-1550**（Mendeley）：全景 X 光，14 类（含龋齿、充填体、根管治疗、牙周炎等），已提供 YOLOv8 格式。

---

## 4. 口内视频识别的核心技术难点与 2024–2026 最佳实践

### 4.1 唾液高光反光与光照剧变
- **现象**：口内相机自带环形 LED 或手机闪光灯在湿润牙釉质、唾液膜和金属修复体上产生强烈镜面高光，容易把正常牙面误判为白垩斑（早期龋）或遮蔽真实龋洞。
- **对策**：
  - 采集端（如可控）：优先使用带交叉偏振片/柔光的口内相机，或提醒受检者轻吸/吹干唾液。
  - 预处理（作为消融实验项）：部分 2024–2025 牙龈炎/龋齿研究采用 **CLAHE**（限制对比度自适应直方图均衡化）或 **Guided Filtering** 抑制局部高光与暗区不均；**注意**需在验证集对比“原图 vs CLAHE”再决定是否固化，且训练与推理预处理必须完全一致。
  - 数据增强：适度亮度/对比度扰动、局部过曝模拟（RandomBrightnessContrast / 小面积高亮斑点遮挡）。

### 4.2 色彩敏感性（牙科特有增强陷阱）
- 牙科病灶高度依赖**真实色相（Hue）**区分：
  - 牙龈炎：健康粉红 vs 充血暗红/鲜红；
  - 牙结石/着色/龋齿：浅黄 → 棕褐 → 黑褐；
  - 早期脱矿：白垩色斑块。
- **禁忌**：不要使用过大的 `hsv_h`（色相偏移）和 `hsv_s`（饱和度偏移），否则会把健康牙龈增强成“牙龈炎”，导致标签语义污染！
- **几何增强注意点**：
  - 仅做**病灶检测**时：上下颌本身倒置、口内镜旋转频繁，可开启 `flipud=0.5`、`fliplr=0.5` 和适度 `degrees=15~30`。
  - 若同时做 **FDI 牙位编号**（如区分 11 与 21、16 与 46）：**禁止直接翻转**，除非同步重写左右/上下象限标签 ID！

### 4.3 运动模糊与视频抖动
- **抽帧筛选**：不要按原视频 30/60 FPS 全量抽帧。推荐 **固定步长降采样（2–5 FPS）或基于帧间差异/光流的关键帧抽取**，再用 **Laplacian 方差** 过滤掉完全失焦的废帧（但需**刻意保留少量轻中度模糊帧**并配合 Albumentations 的 `MotionBlur` / `GaussianBlur` 增强，防止模型在真实视频轻微抖动时掉检）。
- **推理提速**：保持高帧率推理本身就能减小帧间位移，显著提升跟踪器关联成功率。

### 4.4 小目标病灶（早期龋、微裂、局部龈缘炎）
- 优先采用 **YOLO26**（内置 **STAL** 小目标标签分配）。
- 分辨率策略：先用 `imgsz=640` 快速迭代基线，再在微调阶段提升至 `imgsz=960`（8GB 显存可控）或离线高精度分析时使用 **SAHI 切片推理**。
- 进阶结构（参考 2026 年论文 **YOLO-ASPE** / **Intra-YOLO**）：在常规 P3/P4/P5 外增加 **P2 高分辨率检测头** 与轻量通道注意力（如 SE），显著改善极小龋点召回（需权衡计算量与显存）。

### 4.5 负样本 / 背景帧缺失（视频误报最大元凶）
- 公开数据集几乎全是“有病灶的特写图”；但真实口内视频里有大量**健康牙齿、舌头、颊黏膜、嘴唇、口镜、金属器械、牙渍、食物残渣、黑屏/入镜过渡帧**。
- **对策**：训练集中必须混入 **10%–20% 的纯负样本帧**（空 `.txt` 标签文件，覆盖上述干扰物与健康牙面），把视频连续播放时的误报率（FPPI）压下去。

### 4.6 严格防止数据泄漏（Patient / Video 级切分）
- 同一段视频的相邻帧、同一位患者的不同角度视频高度相似。
- **铁律**：**禁止**抽帧后 `train_test_split` 随机切分！必须按 **患者 ID（Patient ID）→ 视频 ID（Video ID）** 做 Group Split（如 70% / 15% / 15%），确保同一患者的所有帧只出现在单一集合中。外部下载图片先跑 `MD5` + `pHash` 相似聚类再按簇切分。

### 4.7 检测框（Detect）vs 实例分割（Seg）如何选？
- **Bounding Box (`detect`)**：标注快、显存省、推理快，适合边界较紧凑的病灶（龋洞、口腔溃疡、缺牙/畸形、牙冠修复）。
- **Instance Segmentation (`-seg`)**：能精确贴合不规则边缘并支持**面积/覆盖率量化**（如牙菌斑 O'Leary 指数、牙结石覆盖面积、牙龈炎红肿缘带），适合牙龈炎/牙菌斑/牙结石。
- **务实建议**：若标注资源有限，**V1 先用 `detect` 跑通全链路**；若需要计算病灶面积或牙龈炎/结石占比，利用 **CVAT + SAM 2** 辅助标注升级到 `yolo26s-seg`。

---

## 5. 视频推理、跟踪与时序稳定设计

### 5.1 跟踪器选型：BoT-SORT vs ByteTrack

| 维度 | BoT-SORT（Ultralytics 默认） | ByteTrack |
| :--- | :--- | :--- |
| 核心机制 | 卡尔曼滤波 + **相机运动补偿（CMC）** + 可选 Re-ID 外观特征 | 高/低置信度两阶段关联（利用低分框找回短暂模糊/遮挡目标） |
| 速度 | 较快（开启 CMC 略增 CPU 开销） | 极快、极轻量 |
| 口内视频适配 | **更推荐**：手持口内相机/手机持续平移旋转，CMC 能有效抵消镜头自身运动带来的 ID 跳变 | 适合算力受限的端侧设备或镜头移动较平稳的场景 |

> 建议同时支持配置切换（`botsort.yaml` / `bytetrack.yaml`），在自有验证视频上实测 **ID Switches** 与 **FPS**。

### 5.2 四层时序后处理管线（消除闪烁与误报）

1. **坐标平滑（EMA）**：对同一 `track_id` 的检测框做指数移动平均：$\hat{B}_t = \alpha B_t + (1 - \alpha)\hat{B}_{t-1}$（典型 $\alpha \in [0.4, 0.7]$，镜头越快 $\alpha$ 越大以降低拖影）。
2. **迟滞确认（N-of-M 防抖）**：同一 `track_id` 需在连续 $M$ 帧中至少命中 $N$ 帧（例如 5 帧中命中 3 帧）才正式点亮告警，过滤单帧高光/残渣闪现误报；消失时容忍 $K$ 帧缓冲再撤销。
3. **类别投票（Track-level Voting）**：同一病灶在相邻帧偶发在“龋齿 vs 着色”或“牙结石 vs 菌斑”间跳变时，用滑动窗口内**置信度加权投票**输出稳定类别。
4. **视频级汇总报告**：按 `track_id` 去重统计疑似病灶数量、出现时间区间（起止时间戳），并自动截取每个 `track_id` **清晰度（Laplacian）× 置信度最高**的代表关键帧供医生/用户复核。

---

## 6. 参考论文与开源项目索引

- **框架与模型**：
  - Ultralytics YOLO26 官方文档与技术报告（2026-01，Dual-head NMS-free / DFL-free / STAL / ProgLoss / MuSGD）
  - YOLOV / YOLOV++（AAAI，视频目标检测时序特征聚合）
  - CVAT + Meta SAM 2 集成文档（视频交互式掩码传播标注）
- **代表性牙科 YOLO 论文（2024–2026）**：
  - *YOLO-ASPE*（2026, MDPI）：基于 YOLOv11n 的轻量化微小龋齿检测（P2 分支 + 通道注意力，高 FPS 实时推理）
  - *Intra-YOLO*（2026, arXiv）：口内照片龋齿与 MIH 小目标检测
  - *Gingivitis Detection via YOLOv8 & Histogram Processing*（2024/2025）：CLAHE / BBHE / Guided Filtering + MGI 分级标注
  - *YOLOv10 vs. YOLOv11 Caries Severity Studies*（2026）：原发/继发及轻中重度龋齿分级基准
- **参考 GitHub 仓库**：
  - `adityadattamallick/cse499-dental-disease-detection`（YOLOv8 多病种检测/分割 + Streamlit）
  - `MehulMathodia/Dental-Caries-Segmentation-YOLO`（YOLOv8-Seg 龋齿分割）
  - `DanialSoleimany/YOLOv12-Tooth-Cavity-Detection`（YOLOv12m 龋洞实时筛查）
  - `vdquang1991/oral_diseases_detection`（口内病灶数据集）
