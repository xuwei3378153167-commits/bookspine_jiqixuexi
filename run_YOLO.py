import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parent

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=Path,
                        default=ROOT / "YOLO训练结果/yolo26n_书脊识别训练结果/weights/best.pt")
    parser.add_argument("--source", type=Path, default=ROOT / "dataset/images/test")
    parser.add_argument("--output", type=Path,
                        default=ROOT / "YOLO预测结果/yolo26n_书脊识别预测结果")
    args = parser.parse_args()
    from ultralytics import YOLO
    YOLO(str(args.weights)).predict(
        source=str(args.source), imgsz=1024, conf=0.25,
        project=str(args.output.resolve().parent), name=args.output.name,
        save=True, save_crop=True, exist_ok=True,
    )
