# Underwater Detection

基于 YOLOv8、Deformable ConvNets v2（DCNv2）和物理启发特征增强（PFE）的水下目标检测研究代码。

本仓库是公开精简版，仅保留模型、训练、验证和实验代码。论文稿件、投稿信、审稿回复、论文图表、原始实验数据和模型权重由独立的私有仓库维护。

## 主要内容

- DCNv2 与 PFE 模块实现
- YOLOv8 配置、训练和验证脚本
- 鲁棒性、跨域、少样本和消融实验代码
- 混淆矩阵、Grad-CAM 和结果分析工具
- 轻量结果记录与实验配置

## 环境

建议使用 Python 3.10+ 和独立虚拟环境：

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Windows 激活虚拟环境时使用 `.venv\Scripts\activate`。

## 目录概览

```text
.
├── dcn_module.py                 # DCNv2 模块
├── pfe_module.py                 # PFE 模块
├── train_*.py                    # 训练入口
├── validate_*.py                 # 验证入口
├── run_*.py                      # 实验入口
├── yolov8m-*.yaml                # 模型配置
├── data*.yaml                    # 数据配置模板
└── experiments/                  # 可复现实验协议与脚本
```

## 数据与模型

URPC、DUO、UIEB 等数据集、训练输出和模型权重不包含在仓库中。使用前请修改 `data*.yaml` 中的本地路径，并确认数据集许可证与使用条件。

示例验证流程：

```bash
python validate_pretrained.py
```

不同实验脚本接受的参数和所需数据目录可能不同，请先查看对应脚本及 YAML 配置。

## 安全说明

仓库不包含服务器凭据、内部主机地址或个人环境变量。远程训练所需信息应通过本机环境变量或未纳入 Git 的配置文件提供。

## 说明

本仓库用于公开研究代码。论文与投稿材料由独立的私有仓库维护。
