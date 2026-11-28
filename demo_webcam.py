"""Demo en vivo: detección de personas con la webcam.

Procesa el MISMO frame con el modelo en PyTorch (FP32) y con el engine de
TensorRT (FP16), y muestra ambos resultados lado a lado con su tiempo de
inferencia.

Pasos previos:
    pip install ultralytics opencv-python
    python export_engine.py --model yolo11m

Uso:
    python demo_webcam.py --model yolo11m      (tecla q para salir)

Nota: el número que se muestra es el tiempo de INFERENCIA de cada modelo
(en ms), no la velocidad del bucle. Como los dos modelos corren uno tras otro
sobre cada frame, el bucle completo es más lento que cualquiera de ellos solo.
"""
import argparse

import cv2
import numpy as np
from ultralytics import YOLO

PERSON = [0]  # la clase 0 de COCO es "person"
FONT = cv2.FONT_HERSHEY_SIMPLEX


def smooth(prev, new, alpha=0.9):
    """Media móvil exponencial para que el número en pantalla no parpadee."""
    return new if prev is None else alpha * prev + (1 - alpha) * new


def draw_panel(result, title, ms):
    """Dibuja las cajas detectadas y la barra de métricas sobre el frame."""
    img = result.plot()
    fps_equiv = 1000.0 / ms if ms > 0 else 0.0
    cv2.rectangle(img, (0, 0), (img.shape[1], 70), (0, 0, 0), -1)
    cv2.putText(img, title, (10, 27), FONT, 0.8, (255, 255, 255), 2)
    cv2.putText(
        img,
        f"inferencia: {ms:5.1f} ms (~{fps_equiv:4.0f} FPS posibles)",
        (10, 58),
        FONT,
        0.65,
        (0, 255, 0),
        2,
    )
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="yolov9e-seg", help="nombre sin extensión")
    ap.add_argument("--imgsz", type=int, default=840)
    ap.add_argument("--cam", type=int, default=0)
    ap.add_argument(
        "--backend",
        choices=["pytorch", "tensorrt"],
        default="pytorch",
        help="backend de inferencia (siempre en GPU)",
    )
    args = ap.parse_args()

    # Mismo modelo, dos formatos: pesos de PyTorch y engine de TensorRT.
    if args.backend == "pytorch":
        model = YOLO(f"{args.model}.pt")
        model.to("cuda")
    else:
        model = YOLO(f"{args.model}.engine")  # generado con export_engine.py

    cap = cv2.VideoCapture(args.cam, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    ok, frame = cap.read()
    if not ok:
        raise RuntimeError("No se pudo leer la webcam")

    kw = dict(imgsz=args.imgsz, classes=PERSON, device=0, verbose=False)

    # Calentamiento: las primeras inferencias son más lentas (carga de kernels,
    # reserva de memoria) y no deben aparecer en la demo.
    for _ in range(15):
        if args.backend == "pytorch":
            model.predict(frame, half=False, **kw)
        else:
            model.predict(frame, **kw)

    ema = None
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        if args.backend == "pytorch":
            res = model.predict(frame, half=False, **kw)[0]
        else:
            res = model.predict(frame, **kw)[0]

        # result.speed = tiempos en ms de preproceso, inferencia y postproceso
        ema = smooth(ema, res.speed["inference"])

        panel = np.hstack(
            [
                draw_panel(res, "TensorRT FP16", ema),
            ]
        )
        cv2.imshow("PyTorch vs TensorRT", panel)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
