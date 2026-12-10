# 书脊识别（机器学习课程作业）

用 YOLO 检测并裁切书脊，再用 PaddleOCR 识别书名等文字。训练、推理、OCR、运行脚本与本机原文件一致。安装脚本和依赖清单单独提供。目录中的 `.gitkeep` 只用于保留空文件夹，不是数据或模型。

## 环境安装

Windows、64 位 Python 3.13（含 `py` 启动器）、支持 CUDA 13 的 NVIDIA 驱动。双击 `setup.bat`，或在项目根目录运行 `.\setup.bat`。它只安装和检查依赖，不训练、不运行 OCR、不下载模型。
运行 `run_all.ps1` 脚本时发现用同一个虚拟环境会报错。所以 YOLO 和 PaddleOCR 分别使用 `.venv` 和 `.venv-ocr`，避免两套 CUDA/cuDNN 相互干扰。应该有更好的办法解决但是机你实在是太美。

## 原版运行顺序

原脚本和 `data.yaml` 使用固定项目路径 `D:\Documents\BookSpine_jiqixuexi`。不修改源码时，把仓库放到该位置运行；不要用克隆覆盖现有本机项目。

1. **训练 YOLO**：把数据集的图片和标签按 `dataset/images`、`dataset/labels` 的 `train`、`val`、`test` 子目录放好，需要 `weights/yolo26n.pt`。运行 `.\.venv\Scripts\python.exe .\train_YOLO.py`。
2. **YOLO 预测**：已有训练好的权重可跳过训练。将 `best.pt` 放在 `YOLO训练结果/yolo26n_书脊识别训练结果/weights/`，测试图片放在 `dataset/images/test`，运行 `.\.venv\Scripts\python.exe .\run_YOLO.py`。裁图写到预测目录内的 `crops/spine`。
3. **PaddleOCR 识别**：将检测、识别和方向模型分别放到 `PP-OCRv6-medium/det`、`rec`、`ori`，运行 `.\run_paddle.ps1`。文字结果写到 `OCR_output/results.txt`。

## 运行注意事项

- 本仓库不上传数据集、权重、运行结果、虚拟环境或工具缓存。只克隆仓库、安装依赖，还不能直接得到识别结果。
- 原脚本使用 GPU。非 NVIDIA 设备或驱动不兼容时，不能按当前配置直接运行。
- `run_all.ps1` 会从训练开始，不适合只复查预测结果。YOLO 会复用现有预测目录，可能混入上一批裁图；有需要时先把旧裁图移走。OCR 会覆盖已有的 `results.txt`，需要保留时先备份。
- `data.yaml`, `.py` 不是AI写的，变量赋值的地址是我本机文件的地址，运行需要改成实际的地址。
