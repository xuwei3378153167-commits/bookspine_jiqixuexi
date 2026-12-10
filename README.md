# BookSpine：YOLO 书脊检测 + PaddleOCR

Windows 机器学习实验：训练书脊检测器、切出书脊，再识别文字。本仓库只保存源码和部署配置。

## 一键部署

安装 **64 位 Python 3.13**（包含 `py` 启动器）与支持 CUDA 13 的 NVIDIA 驱动，然后双击 `setup.bat`，或在项目目录运行 `.\setup.bat`。首次安装需联网下载依赖。脚本不训练、不下载训练数据或模型权重；它创建两个独立环境，以免 Torch 与 Paddle 的 CUDA/cuDNN 冲突：

- `.venv`：YOLO + PyTorch 2.11 / CUDA 12.8。
- `.venv-ocr`：PaddleOCR 3.8 + PaddlePaddle 3.3.1 / CUDA 13.0。

## 运行

在仓库目录打开 PowerShell。无须激活虚拟环境。

```powershell
# 训练：先按 data.yaml 的目录放好图片和同名 YOLO 标签
.\.venv\Scripts\python.exe .\train_YOLO.py
# 有自己的 best.pt 时，可跳过训练并指定权重和输入目录
.\.venv\Scripts\python.exe .\run_YOLO.py --weights .\weights\best.pt --source .\dataset\images\test
# 识别 YOLO 切出的书脊，结果写入 OCR_output/results.txt
.\.venv-ocr\Scripts\python.exe .\run_Paddle.py
```

YOLO 的 `--output` 可指定新的预测文件夹；对应地把该目录下的 `crops\spine` 传给 OCR 的 `--source`，可避免读到上一批裁图。OCR 默认使用 `PP-OCRv6-medium\det`、`rec` 和 `ori` 中的本地模型；对应目录不存在时由 PaddleOCR 尝试下载。训练优先使用 `weights\yolo26n.pt`，未提供时由 Ultralytics 尝试下载预训练权重。`run_all.ps1` 会从训练开始，已有权重时建议只运行推理步骤。

数据集、原始照片、权重、预测结果和虚拟环境均不纳入 Git。克隆仓库不会得到训练好的 `best.pt`。
