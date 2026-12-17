# 书脊识别（机器学习课程作业）

用 YOLO 检测并裁切书脊，再用 PaddleOCR 识别书名等文字。训练、推理、OCR、运行脚本与本机原文件一致。安装脚本和依赖清单单独提供。目录中的 `.gitkeep` 只用于保留空文件夹，不是数据或模型。

## 数据集来源

- **YOLO 书脊检测数据集**：[wenrenchuyu/book-spine-dataset](https://github.com/wenrenchuyu/book-spine-dataset)。原始数据包含 442 张图片及 LabelMe 标注；本项目使用的数据位于 `dataset/`，原始文件位于 `dataset/raw/book-spine-dataset-main/`。
- **OCR 对比数据集**：[BookSpineDataset 的 SpineText-40](https://github.com/wyn2282145606-crypto/BookSpineDataset)，完整数据集通过该仓库的 [Releases](https://github.com/wyn2282145606-crypto/BookSpineDataset/releases) 下载。本地 `dataset_OCR/` 含 40 张图片及文字标注，其数量、文件名和标注用途与 SpineText-40 相符；具体下载记录未保存在项目中，此对应关系根据现有文件核对。上游注明供学术研究使用，商业用途需取得许可。

数据集文件未随本仓库上传，请从上述来源获取并参照各自的使用许可。

## 环境安装

Windows、64 位 Python 3.13（含 `py` 启动器）、支持 CUDA 13 的 NVIDIA 驱动。双击 `setup.bat`，或在项目根目录运行 `.\setup.bat`。它只安装和检查依赖，不训练、不运行 OCR、不下载模型。
仓库原有的安装脚本配置 `.venv` 和 `.venv-ocr` 两个环境；新版本的 `run_paddle.ps1` 和 `run_all_merged.ps1` 使用 `.venv`，运行前请确认该环境包含所需依赖。

## 原版运行顺序

原脚本和 `data.yaml` 使用固定项目路径 `D:\Documents\BookSpine_jiqixuexi`。不修改源码时，把仓库放到该位置运行；不要用克隆覆盖现有本机项目。

1. **训练 YOLO**：把数据集的图片和标签按 `dataset/images`、`dataset/labels` 的 `train`、`val`、`test` 子目录放好，需要 `weights/yolo26n.pt`。运行 `.\.venv\Scripts\python.exe .\train_YOLO.py`。
2. **YOLO 预测**：已有训练好的权重可跳过训练。将 `best.pt` 放在 `YOLO训练结果/yolo26n_书脊识别训练结果/weights/`，测试图片放在 `dataset/images/test`，运行 `.\.venv\Scripts\python.exe .\run_YOLO.py`。裁图写到预测目录内的 `crops/spine`。
3. **PaddleOCR 识别**：将检测、识别和方向模型分别放到 `PP-OCRv6-medium/det`、`rec`、`ori`，运行 `.\run_paddle.ps1`。按照提示输入原图目录、YOLO 预测目录名称和输出文件名，文字结果写入 `OCR_output`。

## 运行注意事项

- 本仓库不上传数据集、权重、运行结果、虚拟环境或工具缓存。只克隆仓库、安装依赖，还不能直接得到识别结果。
- 原脚本使用 GPU。非 NVIDIA 设备或驱动不兼容时，不能按当前配置直接运行。
- `run_all.ps1` 会从训练开始，不适合只复查预测结果。YOLO 会复用现有预测目录，可能混入上一批裁图；有需要时先把旧裁图移走。OCR 会覆盖同名输出文件，需要保留时先备份。
- `data.yaml` 不是 AI 编写的。`compare_OCR.py` 由 AI 编写；`run_Paddle.py` 中以 `###` 标记的部分由 AI 编写。其他代码的作者归属不在此概括。
- 部分脚本中的路径指向本机，运行时需要根据实际位置调整。

## OCR 对比

`compare_OCR.py` 对比原图和 YOLO 裁剪后的 OCR 字符错误率（CER），默认将报告写入 `OCR_output/ocr_comparison.csv`。它需要 `dataset_OCR/images`、标注文件 `dataset_OCR/instance_text_annotations.json.json`、YOLO 权重及 PaddleOCR 模型；可用 `--limit N` 限制评估图片数量，或用 `--output` 指定报告路径。`run_Paddle.py` 运行时会提示输入图片目录、预测结果目录和输出文件名；通过 `run_paddle.ps1` 启动时，OCR 成功后会自动运行该对比。
