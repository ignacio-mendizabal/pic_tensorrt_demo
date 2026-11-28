"""Benchmark de rendimiento: PyTorch vs TensorRT en GPU.

Mide, para cada backend y sobre EXACTAMENTE los mismos frames:
  - Latencia: preproceso / inferencia / postproceso / total por frame
    (media, desviación, mín, p50, p95, p99, máx) y FPS equivalentes.
  - Primera inferencia ("en frío") y tiempo de carga del modelo.
  - Memoria: VRAM usada por el modelo, pico del allocator de PyTorch,
    RAM del proceso y tamaño del archivo.
  - Estado de la GPU durante la prueba: utilización, temperatura, potencia
    y reloj (para detectar throttling térmico, muy común en portátiles).
  - Detecciones medias por frame (comprobación de que ambos backends
    producen resultados comparables).

Uso:
    python benchmark.py --model rtdetr-x                    (ambos backends)
    python benchmark.py --model rtdetr-x --backend tensorrt
    python benchmark.py --model rtdetr-x --pt-half          (PyTorch en FP16)
    python benchmark.py --model yolo11x --backend tensorrt \
        --engine yolo11x-fp32.engine yolo11x.engine yolo11x-int8.engine
    python benchmark.py --model rtdetr-x --source video.mp4 --json resultados.json

Requisitos: haber exportado antes el engine (python export_engine.py --model ...).
Opcionales (más datos): pip install nvidia-ml-py psutil
Sin nvidia-ml-py se usa nvidia-smi, que está incluido con el driver.

IMPORTANTE (portátil): conéctalo a la corriente, ponlo en modo de máximo
rendimiento y cierra otras apps que usen la GPU (navegador, juegos, OBS).
"""
import argparse
import gc
import json
import os
import platform
import subprocess
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

PERSON = [0]  # clase 0 de COCO = "person"

try:
    import psutil
except ImportError:
    psutil = None


# --------------------------------------------------------------------------- #
# Lectura de la GPU (pynvml si está, nvidia-smi si no)
# --------------------------------------------------------------------------- #
def _num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None  # p. ej. "[N/A]"


class GpuProbe:
    """Consulta memoria, utilización, temperatura, potencia y reloj de la GPU."""

    def __init__(self, index=0):
        self.index = index
        self.nvml = None
        try:
            import pynvml

            pynvml.nvmlInit()
            self.nvml = pynvml
            self.handle = pynvml.nvmlDeviceGetHandleByIndex(index)
        except Exception:
            self.nvml = None

    def query(self):
        """Devuelve dict con mem_mb, util, temp, power_w, clock_mhz (None si no hay dato)."""
        if self.nvml is not None:
            n = self.nvml
            try:
                try:
                    power = n.nvmlDeviceGetPowerUsage(self.handle) / 1000.0
                except Exception:
                    power = None
                return {
                    "mem_mb": n.nvmlDeviceGetMemoryInfo(self.handle).used / 2**20,
                    "util": float(n.nvmlDeviceGetUtilizationRates(self.handle).gpu),
                    "temp": float(n.nvmlDeviceGetTemperature(self.handle, n.NVML_TEMPERATURE_GPU)),
                    "power_w": power,
                    "clock_mhz": float(n.nvmlDeviceGetClockInfo(self.handle, n.NVML_CLOCK_SM)),
                }
            except Exception:
                pass
        try:
            out = subprocess.run(
                [
                    "nvidia-smi",
                    f"--id={self.index}",
                    "--query-gpu=memory.used,utilization.gpu,temperature.gpu,power.draw,clocks.sm",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=5,
            ).stdout.strip()
            v = [_num(p.strip()) for p in out.split(",")]
            return {"mem_mb": v[0], "util": v[1], "temp": v[2], "power_w": v[3], "clock_mhz": v[4]}
        except Exception:
            return {"mem_mb": None, "util": None, "temp": None, "power_w": None, "clock_mhz": None}

    def driver_version(self):
        try:
            if self.nvml is not None:
                v = self.nvml.nvmlSystemGetDriverVersion()
                return v.decode() if isinstance(v, bytes) else v
            return subprocess.run(
                ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                capture_output=True,
                text=True,
                timeout=5,
            ).stdout.strip()
        except Exception:
            return None


class GpuSampler(threading.Thread):
    """Hilo que muestrea el estado de la GPU mientras corre el benchmark."""

    def __init__(self, probe, interval):
        super().__init__(daemon=True)
        self.probe = probe
        # nvidia-smi tarda más en responder: no lo consultes demasiado a menudo
        self.interval = interval if probe.nvml is not None else max(interval, 0.5)
        self.samples = []
        self._stop_evt = threading.Event()

    def run(self):
        while not self._stop_evt.is_set():
            self.samples.append(self.probe.query())
            self._stop_evt.wait(self.interval)

    def stop(self):
        self._stop_evt.set()
        self.join()

    def summary(self):
        out = {}
        for key in ("util", "temp", "power_w", "clock_mhz", "mem_mb"):
            vals = [s[key] for s in self.samples if s.get(key) is not None]
            out[key] = (
                {"mean": float(np.mean(vals)), "min": float(np.min(vals)), "max": float(np.max(vals))}
                if vals
                else None
            )
        out["n_samples"] = len(self.samples)
        return out


# --------------------------------------------------------------------------- #
# Frames de entrada
# --------------------------------------------------------------------------- #
def load_frames(source, n, cam):
    """Carga n frames en memoria para que ambos backends vean lo mismo y la
    velocidad de la cámara no influya en la medida."""
    if source == "synthetic":
        rng = np.random.default_rng(0)
        return [rng.integers(0, 255, (480, 640, 3), dtype=np.uint8) for _ in range(n)]

    if source == "webcam":
        cap = cv2.VideoCapture(cam, cv2.CAP_DSHOW)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    else:
        if not Path(source).exists():
            raise SystemExit(f"No existe el archivo: {source}")
        img = cv2.imread(source)
        if img is not None:  # es una imagen: se repite n veces
            return [img.copy() for _ in range(n)]
        cap = cv2.VideoCapture(source)

    if not cap.isOpened():
        raise SystemExit(
            "No se pudo abrir la fuente de vídeo. Prueba con --source <imagen o vídeo> "
            "o --source synthetic."
        )
    for _ in range(10):  # descarta los primeros frames (autoexposición)
        cap.read()
    frames = []
    while len(frames) < n:
        ok, f = cap.read()
        if not ok:
            if source == "webcam" or not frames:
                break
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)  # vídeo corto: da la vuelta
            continue
        frames.append(f)
    cap.release()
    if not frames:
        raise SystemExit("No se pudo leer ningún frame de la fuente.")
    return frames


# --------------------------------------------------------------------------- #
# Estadísticas y medida
# --------------------------------------------------------------------------- #
def stats(values):
    a = np.asarray(values, dtype=float)
    return {
        "mean": float(a.mean()),
        "std": float(a.std()),
        "min": float(a.min()),
        "p50": float(np.percentile(a, 50)),
        "p95": float(np.percentile(a, 95)),
        "p99": float(np.percentile(a, 99)),
        "max": float(a.max()),
    }


def sync():
    torch.cuda.synchronize()


def rss_mb():
    return psutil.Process(os.getpid()).memory_info().rss / 2**20 if psutil else None


def engine_label(path, model):
    """Etiqueta legible a partir del nombre del engine (yolo11x-int8.engine -> TensorRT INT8)."""
    stem = Path(path).stem
    tag = stem[len(model):].lstrip("-_") if stem.startswith(model) else stem
    return f"TensorRT {tag.upper()}" if tag else "TensorRT FP16"


def run_backend(backend, path, args, frames, probe):
    half = args.pt_half and backend == "pytorch"
    if backend == "pytorch":
        label = "PyTorch FP16" if half else "PyTorch FP32"
    else:
        label = engine_label(path, args.model)

    if not Path(path).exists():
        print(f"[!] No existe {path}; se omite {label}."
              + (" Exporta antes con export_engine.py." if backend == "tensorrt" else ""))
        return None

    print(f"\n=== {label} ({path}) ===")
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    time.sleep(1.0)  # deja que la memoria liberada se refleje en nvidia
    base_mem = probe.query()["mem_mb"]
    base_rss = rss_mb()

    # Carga
    t0 = time.perf_counter()
    model = YOLO(path)
    if backend == "pytorch":
        model.to("cuda")
    sync()
    load_s = time.perf_counter() - t0

    kw = dict(imgsz=args.imgsz, classes=PERSON, device=0, verbose=False)
    if backend == "pytorch":
        kw["half"] = half

    # Primera inferencia ("en frío")
    sync()
    t0 = time.perf_counter()
    model.predict(frames[0], **kw)
    sync()
    cold_ms = (time.perf_counter() - t0) * 1000

    # Calentamiento
    print(f"Calentamiento: {args.warmup} inferencias...")
    for i in range(args.warmup):
        model.predict(frames[i % len(frames)], **kw)
    sync()

    mem_loaded = probe.query()["mem_mb"]

    # Medida
    print(f"Midiendo: {args.iters} inferencias...")
    sampler = GpuSampler(probe, args.interval)
    sampler.start()
    pre, inf, post, total, ndet = [], [], [], [], []
    for i in range(args.iters):
        frame = frames[i % len(frames)]
        sync()
        t0 = time.perf_counter()
        res = model.predict(frame, **kw)[0]
        sync()
        total.append((time.perf_counter() - t0) * 1000)
        pre.append(res.speed["preprocess"])
        inf.append(res.speed["inference"])
        post.append(res.speed["postprocess"])
        ndet.append(len(res.boxes))
    sampler.stop()

    mem_after = probe.query()["mem_mb"]
    result = {
        "label": label,
        "path": path,
        "file_mb": Path(path).stat().st_size / 2**20,
        "load_s": load_s,
        "cold_ms": cold_ms,
        "preprocess_ms": stats(pre),
        "inference_ms": stats(inf),
        "postprocess_ms": stats(post),
        "total_ms": stats(total),
        "fps_inference": 1000.0 / float(np.mean(inf)),
        "fps_total": 1000.0 / float(np.mean(total)),
        "detections_mean": float(np.mean(ndet)),
        "vram_delta_mb": (mem_loaded - base_mem) if None not in (mem_loaded, base_mem) else None,
        "vram_peak_delta_mb": (
            (max(mem_after, mem_loaded) - base_mem) if None not in (mem_after, mem_loaded, base_mem) else None
        ),
        "torch_peak_alloc_mb": (
            torch.cuda.max_memory_allocated() / 2**20 if backend == "pytorch" else None
        ),
        "ram_delta_mb": (rss_mb() - base_rss) if base_rss is not None else None,
        "params_m": None,
        "gpu_during": sampler.summary(),
        "raw": {"inference_ms": inf, "total_ms": total},
    }
    if backend == "pytorch":
        try:
            result["params_m"] = sum(p.numel() for p in model.model.parameters()) / 1e6
        except Exception:
            pass

    del model
    gc.collect()
    torch.cuda.empty_cache()
    return result


# --------------------------------------------------------------------------- #
# Informe
# --------------------------------------------------------------------------- #
def system_info(probe, args):
    props = torch.cuda.get_device_properties(0)
    info = {
        "gpu": props.name,
        "vram_total_mb": props.total_memory / 2**20,
        "compute_capability": f"{props.major}.{props.minor}",
        "driver": probe.driver_version(),
        "cuda_torch": torch.version.cuda,
        "torch": torch.__version__,
        "python": platform.python_version(),
        "os": platform.platform(),
        "cpu": platform.processor(),
    }
    try:
        import ultralytics

        info["ultralytics"] = ultralytics.__version__
    except Exception:
        pass
    try:
        import tensorrt

        info["tensorrt"] = tensorrt.__version__
    except Exception:
        info["tensorrt"] = None
    if psutil is not None:
        info["cpu_cores"] = f"{psutil.cpu_count(logical=False)}C/{psutil.cpu_count()}T"
        info["ram_total_gb"] = psutil.virtual_memory().total / 2**30
        bat = psutil.sensors_battery()
        info["on_ac_power"] = None if bat is None else bool(bat.power_plugged)
    return info


def _get(r, *path):
    try:
        for p in path:
            r = r[p]
        return r
    except (KeyError, TypeError):
        return None


def print_report(info, results, args):
    print("\n" + "=" * 78)
    print("SISTEMA")
    print("=" * 78)
    print(f"GPU: {info['gpu']}  ({info['vram_total_mb']:.0f} MB, cc {info['compute_capability']})")
    print(f"Driver: {info['driver']} | CUDA (torch): {info['cuda_torch']} | TensorRT: {info['tensorrt']}")
    print(f"torch {info['torch']} | ultralytics {info.get('ultralytics')} | python {info['python']}")
    if info.get("on_ac_power") is False:
        print("[!] El portátil está a batería: los resultados NO son representativos.")
    print(f"Modelo: {args.model} | imgsz {args.imgsz} | fuente: {args.source} | "
          f"{args.iters} iteraciones ({args.warmup} de calentamiento)")

    labels = [r["label"] for r in results]
    w = 20
    print("\n" + "=" * 78)
    print(f"{'RESULTADOS':<34}" + "".join(f"{l:>{w}}" for l in labels))
    print("=" * 78)

    def row(title, getter, fmt=".2f"):
        cells = []
        for r in results:
            v = getter(r)
            cells.append(f"{'n/d':>{w}}" if v is None else f"{format(v, fmt):>{w}}")
        print(f"{title:<34}" + "".join(cells))

    def section(t):
        print(f"--- {t}")

    section("Latencia por frame (ms)")
    row("Inferencia (media)", lambda r: _get(r, "inference_ms", "mean"))
    row("Inferencia (desv. típica)", lambda r: _get(r, "inference_ms", "std"))
    row("Inferencia (mín)", lambda r: _get(r, "inference_ms", "min"))
    row("Inferencia (p50)", lambda r: _get(r, "inference_ms", "p50"))
    row("Inferencia (p95)", lambda r: _get(r, "inference_ms", "p95"))
    row("Inferencia (p99)", lambda r: _get(r, "inference_ms", "p99"))
    row("Inferencia (máx)", lambda r: _get(r, "inference_ms", "max"))
    row("Preproceso (media)", lambda r: _get(r, "preprocess_ms", "mean"))
    row("Postproceso (media)", lambda r: _get(r, "postprocess_ms", "mean"))
    row("Total por frame (media)", lambda r: _get(r, "total_ms", "mean"))
    row("Total por frame (p99)", lambda r: _get(r, "total_ms", "p99"))
    section("Throughput")
    row("FPS (solo inferencia)", lambda r: r["fps_inference"], ".1f")
    row("FPS (pipeline completo)", lambda r: r["fps_total"], ".1f")
    section("Arranque")
    row("Carga del modelo (s)", lambda r: r["load_s"])
    row("Primera inferencia en frío (ms)", lambda r: r["cold_ms"], ".1f")
    section("Memoria")
    row("VRAM usada por el modelo (MB)", lambda r: r["vram_delta_mb"], ".0f")
    row("VRAM pico en la prueba (MB)", lambda r: r["vram_peak_delta_mb"], ".0f")
    row("Pico allocator PyTorch (MB)", lambda r: r["torch_peak_alloc_mb"], ".0f")
    row("RAM del proceso, delta (MB)", lambda r: r["ram_delta_mb"], ".0f")
    row("Tamaño del archivo (MB)", lambda r: r["file_mb"], ".0f")
    row("Parámetros (M)", lambda r: r["params_m"], ".1f")
    section("GPU durante la prueba")
    row("Utilización media (%)", lambda r: _get(r, "gpu_during", "util", "mean"), ".0f")
    row("Temperatura máx (°C)", lambda r: _get(r, "gpu_during", "temp", "max"), ".0f")
    row("Potencia media (W)", lambda r: _get(r, "gpu_during", "power_w", "mean"), ".1f")
    row("Reloj SM medio (MHz)", lambda r: _get(r, "gpu_during", "clock_mhz", "mean"), ".0f")
    row("Reloj SM mínimo (MHz)", lambda r: _get(r, "gpu_during", "clock_mhz", "min"), ".0f")
    section("Calidad (comprobación)")
    row("Personas detectadas / frame", lambda r: r["detections_mean"])

    if len(results) >= 2:
        a = results[0]  # referencia: el primero que se midió
        for b in results[1:]:
            print("\n" + "=" * 78)
            print(f"COMPARACIÓN: {b['label']} frente a {a['label']}")
            print("=" * 78)
            print(f"Aceleración (inferencia):       x{a['inference_ms']['mean'] / b['inference_ms']['mean']:.2f}")
            print(f"Aceleración (pipeline total):   x{a['total_ms']['mean'] / b['total_ms']['mean']:.2f}")
            if a["vram_delta_mb"] is not None and b["vram_delta_mb"] is not None:
                print(f"Diferencia de VRAM:             {b['vram_delta_mb'] - a['vram_delta_mb']:+.0f} MB")
            print(f"Detecciones/frame:              {a['detections_mean']:.2f} -> {b['detections_mean']:.2f}")

    print("\nNotas:")
    print(" * 'Inferencia/Preproceso/Postproceso' son los tiempos que reporta Ultralytics;")
    print("   'Total' mide la llamada completa a predict() con la GPU sincronizada.")
    print(" * La VRAM es la que nvidia reporta para toda la GPU (delta antes/después de cargar),")
    print("   porque el allocator de PyTorch no ve la memoria que reserva TensorRT.")
    print(" * Si el reloj mínimo cae mucho respecto al medio, hubo throttling térmico o de potencia.")
    print(" * Cada backend se mide dentro del mismo proceso, uno tras otro. Para aislar al máximo")
    print("   la memoria, ejecuta cada backend por separado con --backend.")


def main():
    ap = argparse.ArgumentParser(description="Benchmark PyTorch vs TensorRT en GPU")
    ap.add_argument("--model", default="rtdetr-x", help="nombre sin extensión")
    ap.add_argument("--backend", choices=["pytorch", "tensorrt", "both"], default="both")
    ap.add_argument("--imgsz", type=int, default=640, help="debe coincidir con el del engine")
    ap.add_argument("--pt-half", action="store_true", help="PyTorch en FP16 (comparación más justa)")
    ap.add_argument("--engine", nargs="+", default=None,
                    help="uno o varios .engine a medir (por defecto <modelo>.engine). "
                         "Permite comparar FP32/FP16/INT8 en una sola ejecución")
    ap.add_argument("--source", default="webcam",
                    help="'webcam', 'synthetic' o ruta a una imagen o vídeo")
    ap.add_argument("--cam", type=int, default=0)
    ap.add_argument("--frames", type=int, default=100, help="frames distintos que se cargan")
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--iters", type=int, default=300)
    ap.add_argument("--interval", type=float, default=0.2, help="segundos entre muestras de GPU")
    ap.add_argument("--json", default=None, help="guarda los resultados en este archivo JSON")
    args = ap.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA no está disponible: este benchmark requiere GPU NVIDIA.")

    probe = GpuProbe(0)
    info = system_info(probe, args)

    print(f"Cargando frames desde '{args.source}'...")
    frames = load_frames(args.source, args.frames, args.cam)
    print(f"{len(frames)} frames de {frames[0].shape[1]}x{frames[0].shape[0]}")

    jobs = []
    if args.backend in ("pytorch", "both"):
        jobs.append(("pytorch", f"{args.model}.pt"))
    if args.backend in ("tensorrt", "both"):
        for p in args.engine or [f"{args.model}.engine"]:
            jobs.append(("tensorrt", p))
    results = [r for r in (run_backend(b, p, args, frames, probe) for b, p in jobs) if r is not None]
    if not results:
        raise SystemExit("No se pudo medir ningún backend.")

    print_report(info, results, args)

    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump({"system": info, "args": vars(args), "results": results}, f, indent=2)
        print(f"\nResultados guardados en {args.json}")


if __name__ == "__main__":
    main()