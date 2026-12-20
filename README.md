<img src="assets/icon.svg" width="64" height="64" alt="">

# yolo视频模型关于牙齿疾病识别的训练

本项目研究如何从口内视频中识别牙位和病灶，按牙面汇总发现，并保留可供复核的证据帧。当前已完成 V1 公开图片基线和 M1 文档定稿，尚未开始 M2 视频开发或新一轮训练。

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
| [源文件](src/) | 现有 AlphaDent 与 IOP-Compass 数据准备脚本 |

## 协作约定

`riwshss` 与 `taohanbo0423-svg` 共同遵守以下约定。

1. 开工前先执行 `git pull`，阅读下方最新记录，确认另一位共创人已完成的工作和待办事项。
2. **每次 commit 或 push 前，必须在「协作变更日志」顶部登记日期、作者、改动摘要和当前状态。** 日志与改动一起提交。推送前核对待推送内容，已有记录覆盖同一批改动时无需重复登记。
3. 原始视频、数据集、模型权重及 `.env` 不入库。提交前用 `git diff --cached` 检查暂存内容。

## 协作变更日志

| 日期 | 作者 | 改动摘要 | 当前状态 |
| --- | --- | --- | --- |
| 2026-12-21 | riwshss | 定稿 `docs/training-plan.md` v0.5，明确双轨解耦、视频预处理与分段、逐镜头镜像、2D→3D 接口及含预标注导出的 M1–M3 规划。补交 `docs/data-collection-plan.md`，更新 README 并建立协作日志 | 仅定稿文档，暂未开始 M2 编码与新训练 |
| 2026-12-21 | taohanbo0423-svg · `5ba8326` | 清理 README 默认模板行 | 已合入 master |
| 2026-12-06 | riwshss | 新增 V1 公开数据训练过程记录 `docs/training-process.md` | 已记录两项基线与复现步骤 |
| 2026-12-06 | riwshss · `04e98bf` | 初始化 AlphaDent / IOP-Compass 数据准备脚本、类别契约与训练规划 v0.4 | 已发布 `v0.1-teeth` |
