from pathlib import Path
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent

if __name__ == "__main__":
    weights = ROOT / "weights" / "yolo26n.pt"
    model = YOLO(str(weights) if weights.is_file() else "yolo26n.pt")
    model.train(
        data=str(ROOT / "data.yaml"), epochs=100, imgsz=1024, batch=2, device=0,
        project=str(ROOT / "YOLO训练结果"), name="yolo26n_书脊识别训练结果", exist_ok=True,
    )
