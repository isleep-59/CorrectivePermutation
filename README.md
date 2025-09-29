# ViT Patch Optimizer

本项目旨在使用遗传算法 (Genetic Algorithm) 来优化 Vision Transformer (ViT) 输入图像的补丁 (Patch) 排列顺序，以探索模型对空间信息的敏感性。

## 项目结构

```
vit-patch-optimizer/
├── configs/
├── data/
├── notebooks/
├── results/
├── src/
├── libs/
├── run.py
├── requirements.txt
├── README.md
└── .gitignore
```

## 安装

1. 克隆仓库:
   ```bash
   git clone <your-repo-url>
   cd vit-patch-optimizer
   ```

2. 创建并激活虚拟环境 (推荐):
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   ```

3. 安装依赖:
   ```bash
   pip install -r requirements.txt
   ```

## 使用方法

```bash
python run.py --config configs/base_experiment.yaml
```
