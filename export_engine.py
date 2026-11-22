"""Exporta un modelo YOLO (.pt) a un engine de TensorRT (.engine).

Ejecutar UNA vez, en la misma laptop donde se hará la demo y con tiempo de
sobra: la construcción puede tardar varios minutos.

    python export_engine.py --model yolo11m
"""
import argparse

from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="rtdetr-x", help="nombre sin extensión")
    ap.add_argument("--imgsz", type=int, default=640)
    args = ap.parse_args()

    model = YOLO(f"{args.model}.pt")  # descarga los pesos si no existen

    # Internamente: .pt -> ONNX -> TensorRT (fusión de capas, FP16, auto-tuning).
    # half=True  : permite FP16 (aprovecha los Tensor Cores de la RTX 4050)
    # batch=1    : se optimiza para el caso de la webcam (un frame por vez)
    path = model.export(
        format="engine",
        half=True,
        imgsz=args.imgsz,
        batch=1,
        device="cuda:0",
    )
    print(f"Engine generado en: {path}")


if __name__ == "__main__":
    main()
