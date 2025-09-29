# PPS(Patch Permutation Search)

本项目旨在使用 各类优化算法 来搜索 各类视觉分类模型 输入图像的Patch 排列顺序，以探索模型对空间信息的敏感性。

## 项目结构

```
vit-patch-optimizer/
├── configs/                  # 存放所有实验的配置文件 (例如YAML)
│   └── base_experiment.yaml
├── datasets/                     # 存放数据集 (或软链接到数据集)
│   └── imagenet/
├── notebooks/                # Jupyter notebooks，用于探索性分析和可视化
│   ├── 01_data_patching_test.ipynb
│   └── 02_model_inference_test.ipynb
├── results/                  # 存放实验结果，如logs, 图片, checkpoints
│   └── exp_20231027_run1/
│       ├── logs.txt
│       ├── best_permutation.npy
│       ├── final_image.png
│       └── fitness_plot.png
├── src/                      # 项目核心源代码
│   ├── __init__.py
│   ├── data/                 # 数据处理模块
│   │   ├── __init__.py
│   │   └── patch_manager.py  # 核心：负责图像的patch拆分与重组
│   ├── models/               # 模型推理模块
│   │   ├── __init__.py
│   │   └── vit_evaluator.py  # 核心：加载模型并提供评估函数(计算loss)
│   ├── ga/                   # 遗传算法模块
│   │   ├── __init__.py
│   │   ├── custom_ops.py     # 核心：自定义的交叉和变异算子
│   │   └── optimizer.py      # 核心：封装和配置GA流程
│   └── utils/                # 通用工具函数
│       ├── __init__.py
│       └── logging_utils.py  # 日志配置
├── libs/                     # 存放第三方修改过的库
│   └── GeneticAlgorithmPython/ # submodle GA库
├── run.py                    # 主运行脚本，启动实验
├── requirements.txt          # 项目依赖
├── README.md                 # 项目说明
└── .gitignore                # Git忽略文件
```

## 安装

1. 克隆仓库:
   ```bash
   git clone https://github.com/isleep-59/CorrectivePermutation.git
   cd CorrectivePermutation
   ```

2. 创建并激活虚拟环境 (推荐):
   ```bash
   conda create -n cp python=3.10
   conda activate cp
   ```

3. 安装依赖:
   ```bash
   pip install -r requirements.txt
   ```

## 使用方法

```bash
python run.py --config configs/base_experiment.yaml
```
