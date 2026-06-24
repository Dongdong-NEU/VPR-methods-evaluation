# 跨车道评估功能说明

## 概述

将原系统 `scripts/run_test_cross_lane.sh` 的跨车道评估功能迁移到 `VPR-methods-evaluation` 框架中，使其可以使用框架内置的 20+ 种 VPR 方法评估跨车道数据，同时保留原有的 Top1/Top3 指标和自定义图像预处理。

## 环境准备

首次使用前需要安装依赖并初始化 git 子模块：

```bash
# 1. 安装依赖（在目标 conda 环境中执行）
conda activate vpr-test
pip install -r requirements.txt

# 2. 初始化 git 子模块（下载各 VPR 方法的代码）
git submodule update --init --recursive
```

> **常见报错**：如果出现 `ModuleNotFoundError: No module named 'huggingface_hub'` 等依赖缺失错误，
> 确认是在正确的 conda 环境下执行了 `pip install -r requirements.txt`。

## 改动文件

### 新建文件

| 文件 | 说明 |
|------|------|
| `cross_lane_dataset.py` | 跨车道数据集类，包含文件名解析、距离计算、图像预处理、数据集工厂函数 |
| `run_cross_lane.sh` | 跨车道评估示例脚本 |
| `docs/cross_lane_evaluation.md` | 本文档 |

### 修改文件

| 文件 | 改动 |
|------|------|
| `parser.py` | 新增跨车道参数组（`--cross_lane_folder`、`--camera`、阈值、transform 参数）；`--database_folder` 和 `--queries_folder` 改为非必填；添加互斥验证逻辑 |
| `main.py` | 提取 `evaluate_dataset()` 函数支持复用；跨车道分支创建多 camera 数据集并循环评估；输出 R@K + Top1/Top3 双指标 |
| `visualizations.py` | 保持宽高比不变形；多行标注（标签/文件名/距离信息）；新增 XY 物理距离显示；自动检测数据集位置属性 |

## 跨车道评估参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--cross_lane_folder` | - | 跨车道数据根目录，包含 `left/` 和 `right/` 子目录。与 `--database_folder`/`--queries_folder` 互斥 |
| `--camera` | `all` | 评估哪个相机：`camera_1`（前视）、`camera_4`（后视）、`all`（两个都评估） |
| `--horizontal_threshold` | `6.0` | 正样本水平距离阈值（米） |
| `--height_threshold` | `1.0` | 正样本高度差阈值（米） |
| `--use_custom_transform` | `False` | 启用停车场专用预处理（Resize→CenterCrop→Scale→Normalize） |
| `--crop_width` | `1440` | 裁剪宽度（仅 `--use_custom_transform` 时生效） |
| `--crop_height` | `800` | 裁剪高度 |
| `--crop_top` | `0` | 裁剪起始位置（从上边沿往下） |
| `--final_scale` | `0.5` | 裁剪后等比缩放因子 |

## 数据目录结构

```
cross_lane_folder/
├── left/
│   ├── camera_1/
│   │   ├── {mapid}_{x}_{y}_{z}_{roll}_{pitch}_{yaw}_{ts}_camera_1.png
│   │   └── ...
│   └── camera_4/
│       └── ...
└── right/
    ├── camera_1/
    │   └── ...
    └── camera_4/
        └── ...
```

Query 来自 `left/`，Database 来自 `right/`。正样本定义：水平距离 < `horizontal_threshold` 且 高度差 ≤ `height_threshold`。

## 使用示例

### 基本用法 — EigenPlaces 评估

```bash
python3 main.py \
    --method=eigenplaces \
    --backbone=ResNet50 \
    --descriptors_dimension=2048 \
    --cross_lane_folder="/path/to/cross_lane_data" \
    --camera=all \
    --horizontal_threshold=6.0 \
    --height_threshold=1.0 \
    --use_custom_transform \
    --crop_width=1440 --crop_height=800 --final_scale=0.5 \
    --batch_size=64 \
    --log_dir=cross_lane_eigenplaces
```

### 使用 CosPlace 评估

```bash
python3 main.py \
    --method=cosplace \
    --backbone=ResNet50 \
    --descriptors_dimension=512 \
    --cross_lane_folder="/path/to/cross_lane_data" \
    --camera=camera_1 \
    --horizontal_threshold=6.0 \
    --height_threshold=1.0 \
    --batch_size=64 \
    --log_dir=cross_lane_cosplace
```

### 生成可视化预测图

添加 `--num_preds_to_save` 参数即可生成预测可视化图：

```bash
python3 main.py \
    --method=eigenplaces \
    --backbone=ResNet50 \
    --descriptors_dimension=2048 \
    --cross_lane_folder="/path/to/cross_lane_data" \
    --camera=camera_1 \
    --use_custom_transform \
    --crop_width=1440 --crop_height=800 --final_scale=0.5 \
    --num_preds_to_save=3 \
    --save_only_wrong_preds \
    --log_dir=cross_lane_viz
```

生成的可视化图片包含：
- 主标签：Query / Pred0 ✓ / Pred0 ✗（绿色/红色标注正确性）
- 文件名：截断显示的文件名（包含坐标信息）
- 距离信息：L2 描述子距离 + XY 物理距离（米）

> **注意**：加上 `--save_only_wrong_preds` 后只会保存 Top1 预测错误的 query 图片，
> 正确的不保存。浏览 `preds/` 目录时看到的全是错误样例，这是正常行为，不代表模型效果差。
> 去掉该参数则保存所有 query 的预测可视化。

### 仅评估单个相机

```bash
--camera=camera_1   # 只评估前视相机
--camera=camera_4   # 只评估后视相机
--camera=all        # 两个都评估（默认）
```

## 输出指标

跨车道模式同时输出两套指标：

1. **R@K（标准 VPR 指标）**：R@1, R@5, R@10, R@20 — Top-K 中至少有一个正样本的比例
2. **Top1/Top3（原系统指标）**：
   - Top1：最近邻是否为正样本
   - Top3_AllCorrect：前 3 个最近邻是否全部为正样本

## 输出目录结构

```
logs/{log_dir}/{timestamp}/
├── info.log                              # 主日志
├── debug.log                             # 调试日志
├── CrossLane_{mapid}_camera_1/
│   └── preds/                            # 可视化（需 --num_preds_to_save）
│       ├── 002.jpg                       # 预测可视化图
│       └── 002.txt                       # 详细路径和距离信息
└── CrossLane_{mapid}_camera_4/
    └── preds/
        └── ...
```

## 注意事项

- `--use_custom_transform` 会覆盖 `--image_size` 参数。某些方法（如 BoQ、DinoMix）有固定输入尺寸要求，与 `--use_custom_transform` 同时使用时会发出警告
- 原系统的标准评估流程（`--database_folder` + `--queries_folder`）完全不受影响
- 跨车道模式会自动设置 `use_labels=True`，忽略 `--no_labels` 参数
