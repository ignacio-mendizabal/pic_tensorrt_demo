"""Exporta un modelo Ultralytics (.pt) a un engine de TensorRT (.engine).

Ejecutar UNA vez por configuración, en la misma laptop donde se hará la demo y
con tiempo de sobra: la construcción puede tardar varios minutos.

Qué hace TensorRT al construir el engine (siempre, sin que lo pidas):
  - Fusión de capas (conv + batchnorm + activación en un solo kernel).
  - Auto-tuning: prueba varios kernels para cada capa y elige el más rápido
    PARA ESTA GPU. Por eso el engine no es portable a otra tarjeta.

Lo que puedes cambiar desde aquí:
  --precision  fp32 | fp16 | int8   (fp16 por defecto)
  --imgsz      resolución de entrada (el engine queda compilado para ella)
  --workspace  memoria máxima (GB) que el optimizador puede usar para probar kernels
  --dynamic    shapes dinámicos (suele ser algo más lento que uno fijo)
  --no-simplify  salta la simplificación del grafo ONNX previa a TensorRT
  --data / --fraction  imágenes de calibración para INT8

Ejemplos:
    python export_engine.py --model yolo11x                       # FP16 -> yolo11x.engine
    python export_engine.py --model yolo11x --precision fp32      # -> yolo11x-fp32.engine
    python export_engine.py --model yolo11x --precision int8 --data coco128.yaml
    python export_engine.py --model yolo11x --imgsz 1280 --tag fp16-1280

El engine FP16 sin etiqueta se guarda como <modelo>.engine (lo que esperan por
defecto demo_webcam.py y benchmark.py). Las demás configuraciones llevan
etiqueta en el nombre para no pisarse entre sí.
"""
import argparse
import time
from pathlib import Path

from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser(description="Exporta un modelo a TensorRT")
    ap.add_argument("--model", default="rtdetr-x", help="nombre sin extensión")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--precision", choices=["fp32", "fp16", "int8"], default="fp16")
    ap.add_argument("--workspace", type=float, default=None,
                    help="GB de workspace de TensorRT (por defecto, automático)")
    ap.add_argument("--dynamic", action="store_true", help="shapes dinámicos")
    ap.add_argument("--no-simplify", action="store_true", help="no simplificar el ONNX")
    ap.add_argument("--data", default=None,
                    help="INT8: dataset .yaml de calibración (p. ej. coco128.yaml). "
                         "Si se omite, Ultralytics usa uno diminuto por defecto")
    ap.add_argument("--fraction", type=float, default=1.0,
                    help="INT8: fracción del dataset a usar para calibrar")
    ap.add_argument("--tag", default=None,
                    help="sufijo del nombre del engine. Por defecto: ninguno en fp16, "
                         "el nombre de la precisión en las demás")
    args = ap.parse_args()

    tag = args.tag if args.tag is not None else ("" if args.precision == "fp16" else args.precision)
    default_out = Path(f"{args.model}.engine")
    target = Path(f"{args.model}-{tag}.engine") if tag else default_out

    kw = dict(
        format="engine",
        imgsz=args.imgsz,
        batch=1,  # se optimiza para el caso de la webcam: un frame por vez
        dynamic=args.dynamic,
        simplify=not args.no_simplify,
        device="cuda:0",
    )
    if args.workspace is not None:
        kw["workspace"] = args.workspace
    if args.precision == "fp16":
        kw["quantize"] = 16
    elif args.precision == "int8":
        kw["quantize"] = 8
        if args.data:
            kw["data"] = args.data
        kw["fraction"] = args.fraction
    # fp32: sin argumento de cuantización (es el comportamiento por defecto)

    if args.precision != "int8" and (args.data or args.fraction != 1.0):
        print("[!] --data y --fraction solo se usan con --precision int8; se ignoran.")

    print(f"Exportando {args.model} -> {target}")
    print(f"Configuración: {kw}")

    model = YOLO(f"{args.model}.pt")  # descarga los pesos si no existen

    # Ultralytics siempre escribe <modelo>.engine: si hay uno previo (p. ej. el
    # FP16) y vamos a renombrar el nuevo, lo apartamos para no perderlo.
    backup = None
    if target != default_out and default_out.exists():
        backup = default_out.with_suffix(".engine.bak")
        default_out.replace(backup)

    t0 = time.perf_counter()
    try:
        path = Path(model.export(**kw))
        build_s = time.perf_counter() - t0
        if path.resolve() != target.resolve():
            path.replace(target)
    finally:
        if backup is not None:
            backup.replace(default_out)

    print(f"\nEngine generado: {target}  ({target.stat().st_size / 2**20:.0f} MB, "
          f"construcción en {build_s / 60:.1f} min)")
    print("Úsalo con el mismo --imgsz en la demo y el benchmark.")
    if tag:
        print(f"Benchmark: python benchmark.py --model {args.model} --engine {target} "
              f"--imgsz {args.imgsz}")


if __name__ == "__main__":
    main()