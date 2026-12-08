# 训练过程记录（V1，2026-12-05 至 12-06）

本文记录 V1 两个模型从数据准备到训练、评估的完整过程，以及踩过的坑，供复现和协作者参考。整体计划与长期方案见 [training-plan.md](training-plan.md)。

| 模型 | 任务 | 数据 | 测试集结果 |
| :-- | :-- | :-- | :-- |
| `teeth_det`（`yolo26s`） | FDI 牙位检测（框） | IOP-Compass v4，993 名患者 | **Box mAP50 0.946**，mAP50-95 0.906 |
| `lesion_seg` 阶段 A（`yolo26s-seg`） | 龋病 / 修复体实例分割（轮廓） | AlphaDent，293 名患者 | Mask mAP50 0.517（caries 0.354，restoration 0.680） |

两个模型都只用了公开数据，**均为成人恒牙**，还没有乳牙、菌斑和牙结石的数据。这三类要等自有数据标注后，在阶段 B 引入。

---

## 1. 环境

| 项 | 本地（数据准备） | 云端（训练） |
| :-- | :-- | :-- |
| 硬件 | Windows 11 PC | AutoDL RTX 5090 32GB，按量计费约 ¥3/时 |
| Python | 3.12.9（`uv sync`，见 `pyproject.toml` / `uv.lock`） | 3.12，AutoDL 基础镜像 PyTorch 2.8.0 / CUDA 12.8 |
| 关键库 | torch 2.11.0+cu128，ultralytics 8.4.227 | ultralytics 8.4.227 |

- 所有缓存、数据、权重放在 D 盘（`.env` 里设置 `UV_CACHE_DIR`、`TORCH_HOME`、`YOLO_CONFIG_DIR` 等）。
- 预训练权重 `yolo26n/s/m(-seg).pt` 放在 `weights/`，不进 git。

## 2. 数据准备

### 2.1 AlphaDent → 病灶分割

- 来源：Zenodo 16582489（CC-BY-4.0），下载后校验 MD5。
- 脚本：`python src/prepare_alphadent.py` → `data/processed/lesions_alphadent/`
- 类别映射（`configs/lesions.yaml`）：caries 1–6 合并为 `caries`；filling + crown 合并为 `restoration`；abrasion 丢弃。
- 切分（按**患者**，不按图片）：

| 切分 | 图片 | 患者 | 说明 |
| :-- | :-- | :-- | :-- |
| train | 1129 | 244 | |
| val | 83 | 22 | 官方 valid |
| test | 108 | 27 | 官方 test 没有标签，从 train 按患者留出 10%（seed 0） |

  脚本内断言各切分之间没有患者重叠。
- 上传云端前把图片缩到长边 1600px，节省上传时间。

### 2.2 IOP-Compass → 牙位检测

- 来源：ditto.ing.unimore.it/iop-compass，需注册账号下载。完整包 `IOP-Compass-v4.zip` 共 47.25 GB，SHA-256 为 `c7fc119a…0fb0fc5842`，已校验通过。
- 脚本：`python src/prepare_iop_compass.py data/raw/iop_compass/IOP-Compass-v4.zip --workers 8` → `data/processed/teeth_iop/`
- 处理要点：
  1. **直接读 zip，不解压**：按本地文件头顺序扫描，所以下载到一半的 zip 也能用。只保留 5 个视角齐全的患者，截断处的患者整个丢掉。
  2. **镜像校正**：左右颊侧视角是通过口镜拍的镜像图，而口内窥镜视频是直视。脚本按牙齿质心的几何关系判断这张图是否镜像，镜像的就水平翻回直视，FDI 编号不变。否则模型会把左右牙位学反。
     - 全量结果：Left / Right 视角 993 张全部翻转；Center、Down 全部不翻；Upper 只有 1 张被判为镜像。
  3. **审计规则**（沿用数据集作者的做法）：
     - 轮廓超出图像 8px 以上，整张图丢弃；
     - 颊侧视角的象限一致率低于 0.4，判为视角标错，丢弃。
     - 全量数据没有一张被丢弃。
  4. 牙齿实例掩码转成外接框；图片缩到长边 1600px，存为 JPEG（质量 92）。
  5. **切分**：用 `sha256("iop-compass:{患者ID}") % 10` 决定，0 → test，1–2 → val，其余 → train。这样增量到达的数据不会让已有患者换组，测试集不会泄漏进训练集。
- 结果：993 名患者，4,965 张图。train 3410 / val 1080 / test 475。
- 类别：`configs/teeth.yaml` 共 52 类，恒牙 11–48 是 id 0–31，乳牙 51–85 是 id 32–51 预留。本数据只有恒牙。

## 3. 云端训练流程（AutoDL）

1. **租机**：算力市场选有空闲卡的 RTX 5090，基础镜像选 PyTorch 2.8.0 / Python 3.12 / CUDA 12.8；在账号里设置 SSH 公钥免密登录。
2. **装依赖**：

   ```bash
   pip install ultralytics==8.4.227 -i https://mirrors.cloud.tencent.com/pypi/simple
   ```

   各区可用的镜像源不同：北京B区用清华源可以，西北B区清华源返回 403，阿里云源没有新版 ultralytics，腾讯云和华为云源可用。
3. **上传**：服务器访问 GitHub / Hugging Face / Zenodo 很慢或不通，所以数据和权重在本地准备好，打成 tar 用 `scp` 传到 `/root/autodl-tmp/yolo/`。要传的东西：
   - 数据集；
   - `yolo26s.pt`；
   - `yolo26n.pt`（AMP 检查要用）；
   - 字体 `Arial.ttf`，放到 `/root/.config/Ultralytics/`。
4. **改路径**：`data.yaml` 里的 `path` 改成服务器上的绝对路径。
5. **后台训练**：用 `setsid nohup bash train.sh > train.log 2>&1 &` 启动，SSH 断开也不会中断。
6. **收尾**：训练完把 `runs/` 打包下载回本地，然后**立刻关机**（按量计费，关机后不扣 GPU 费用）。

### 牙位检测训练命令

```bash
yolo detect train model=weights/yolo26s.pt data=teeth_iop/data.yaml imgsz=960 epochs=100 patience=20 \
  batch=0.70 workers=4 cache=False fliplr=0.0 flipud=0.0 project=teeth name=iop_s960
yolo detect val model=runs/detect/teeth/iop_s960/weights/best.pt data=teeth_iop/data.yaml split=test imgsz=960
```

**`fliplr=0`、`flipud=0` 必须关**：翻转会把左右、上下牙位对调，FDI 标签就错了。

### 病灶分割训练命令

```bash
yolo segment train model=weights/yolo26s-seg.pt data=lesions_alphadent/data.yaml imgsz=1280 epochs=100 patience=20 \
  batch=0.70 workers=4 cache=False project=lesions name=stageA_s1280
yolo segment val model=runs/segment/lesions/stageA_s1280/weights/best.pt data=lesions_alphadent/data.yaml split=test imgsz=1280
```

## 4. 实验结果

### 4.1 牙位检测 `teeth iop_s960`

- 第 43 轮最佳，第 63 轮早停（`patience=20`）。
- 训练约 20 分钟，每轮约 20 秒；推理约 2 ms/张。
- 测试集：95 名留出患者，475 张，8,436 颗牙。

| 指标 | 数值 |
| :-- | :-- |
| Box mAP50 | 0.946 |
| Box mAP50-95 | 0.906 |
| Precision / Recall | 0.919 / 0.925 |

各牙位（mAP50）：

- **中切牙最好**：11 为 0.990，21 为 0.994。
- **大多数牙在 0.93–0.98**。
- **第三磨牙最差**：18 为 0.915，28 为 0.902，38 为 0.765，48 为 0.649。原因是样本太少，测试集里每颗只有 15–34 个。
- 同一象限内，越往后牙的成绩越低：x6–x7 普遍低于 x1–x3。

权重：GitHub Release [v0.1-teeth](https://github.com/riwshss/dental-video-yolo/releases/tag/v0.1-teeth)（`teeth_det_iop_s960.pt`，20 MB）。

### 4.2 病灶分割阶段 A（AlphaDent，测试集 27 名患者，108 张）

| 实验 | 模型 / imgsz | Mask mAP50 全部 | caries | restoration | 备注 |
| :-- | :-- | :-- | :-- | :-- | :-- |
| stageA_s640 | s / 640 | 0.456 | 0.330 | 0.581 | 约 15 分钟 |
| stageA_s960 | s / 960 | 0.466 | 0.315 | 0.616 | 第 35 轮最佳，55 轮早停 |
| stageA_m960 | m / 960 | 0.485 | 0.327 | 0.644 | 第 72 轮最佳，92 轮早停 |
| **stageA_s1280** | s / 1280 | **0.517** | **0.354** | **0.680** | 第 54 轮最佳，74 轮早停；当前最佳 |

**结论**：提高分辨率和换大模型，主要提升的是修复体（0.58 → 0.68）；龋病只从 0.33 升到 0.35。瓶颈不在分辨率，更可能在于：

- **标注定义**：AlphaDent 的龋病包含隐匿龋迹象，6 个等级合并后边界不一致；
- **测试集小**：只有 310 个龋病实例。

所以龋病的进一步提升应放在阶段 B 的自有数据上，不再在 AlphaDent 上调参。

**为什么分两阶段**：AlphaDent 没有标菌斑和牙结石。如果一开始就混成四类训练，图里存在的菌斑、牙结石会被当成背景，模型学到的是“不要报菌斑/牙结石”。所以阶段 A 只训 caries、restoration 两类，阶段 B 用四类全标的自有数据再加入另外两类。

## 5. 踩过的坑

| 问题 | 现象 | 解决 |
| :-- | :-- | :-- |
| `workers=8` + `cache=ram` | 第 91 轮崩溃（Bus error，共享内存不足） | 云端一律 `workers=4`、`cache=False`；改 `last.pt` 里的 `train_args` 后用 `resume` 续训 |
| 崩溃后残留进程 | `resume` 报 `CUDA error: unknown error`，残留进程占着 21GB 显存 | `nvidia-smi` 找到残留进程，kill 掉后再续训 |
| `data.yaml` 写 `path: .` | 被解析到 Ultralytics 的 `datasets_dir`，找不到图片 | 改成绝对路径 |
| `project=runs/xxx` | 输出路径套娃成 `runs/detect/runs/xxx` | `project` 写相对名，如 `project=teeth` |
| 服务器下载字体失败 | 绘图时卡住，或字体文件损坏 | 本地 `Arial.ttf` 传到 `/root/.config/Ultralytics/`，并核对 md5 |
| pip 镜像源 | 清华源在西北B区返回 403，阿里云源没有新版 ultralytics | 换腾讯云源 |
| `pkill -f "pip install"` | 把执行它的 SSH 会话也一起杀了 | 用 `pkill -f "[p]ip install"` |
| IOP-Compass 下载慢 | 走代理约 5 MB/s，直连意大利只有 0.04 MB/s，国内没有镜像 | 浏览器登录态下按 256MB 分块 Range 请求、可续传，47GB 约 3 小时下完 |
| 浏览器原生下载 | 暂存文件 `.crdownload` 先写在 C 盘，下载失败后留下约 46GB 残留 | 大文件只用分块请求直接写到 D 盘；下载后检查 `~/.ego-browser/state/downloads` |
| 训练时翻转增强 | 左右翻转会让 FDI 编号错位 | 牙位检测器 `fliplr=0 flipud=0` |

## 6. 复现步骤（摘要）

```bash
uv sync                                                    # 本地环境
python src/prepare_alphadent.py                            # → data/processed/lesions_alphadent
python src/prepare_iop_compass.py data/raw/iop_compass/IOP-Compass-v4.zip --workers 8   # → data/processed/teeth_iop
# 打包 data/processed/* 和 weights/，scp 到 AutoDL，按第 3 节训练
```

两个转换脚本运行时都会先跑自带的 `_self_check()`，用断言检查镜像判断、框坐标转换、患者切分不重叠。

## 7. 下一步

1. **试跑影片**：用牙位模型跑自有青少年口内视频（放在 `data/raw/videos/P01_V01.mp4`），看它在口内窥镜画面上的实际效果（域差异）。
2. **预标注**：视频按 2 fps 抽关键帧，导入 CVAT，用两个模型预标注、SAM 2 辅助，再人工修正。要标的内容：
   - FDI 牙齿框；
   - 龋病、菌斑、牙结石、修复体的多边形；
   - 牙面视角。
3. **阶段 B 微调**：病灶模型扩到四类，牙位模型做域微调；按患者留出 3–4 人做视频级测试。
4. **乳牙**：乳牙 51–85 还没有公开数据，要等 Phase 1/2 的儿童数据。
