# PyTorch vs TensorRT: detección de personas en tiempo real

Demo para la asignatura **Procesamiento de Imágenes por Computador** del Máster en Robótica y Automatización (Universidad Carlos III de Madrid).

La demo detecta personas en directo con la webcam y muestra, sobre cada frame, el **tiempo de inferencia** del modelo. Sirve para comparar la misma red ejecutada en la GPU con dos backends:

| Backend | Qué es | Precisión |
|---|---|---|
| `pytorch` | Pesos `.pt` ejecutados con PyTorch en la GPU | FP32 |
| `tensorrt` | Engine `.engine` optimizado con NVIDIA TensorRT | FP16 |

TensorRT optimiza la red para la GPU concreta: fusiona capas, elige los kernels más rápidos (auto-tuning) y aprovecha los Tensor Cores con FP16. El resultado es la misma detección con una inferencia más rápida.

## Contenido

| Archivo | Función |
|---|---|
| `export_engine.py` | Convierte un modelo `.pt` en un engine de TensorRT (`.engine`). Se ejecuta una vez. |
| `demo_webcam.py` | Captura la webcam, detecta personas y dibuja las cajas y el tiempo de inferencia. |
| `requirements.txt` | Dependencias de Python. |

## Requisitos

- Windows con una **GPU NVIDIA** (la demo se desarrolló con una RTX 4050 portátil) y drivers actualizados.
- Python 3.13 (probado con 3.13.2). Si alguna dependencia no tiene versión para 3.13, usa 3.12.
- Una webcam.
- Varios GB libres en disco: los modelos grandes y sus engines ocupan bastante.

## Instalación

Desde la carpeta del proyecto:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Comprueba que PyTorch y torchvision ven la GPU. Los dos deben llevar el mismo sufijo CUDA (por ejemplo `+cu128`):

```powershell
pip list | findstr /i "torch"
python -c "import torch, torchvision; b=torch.rand(5,4).cuda(); s=torch.rand(5).cuda(); print(torch.cuda.is_available(), torchvision.ops.nms(b,s,0.5))"
```

Si `torchvision` no lleva sufijo `+cu...` (versión de CPU), reinstálalos juntos desde el índice de PyTorch con CUDA:

```powershell
pip uninstall -y torch torchvision torchaudio
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128 --no-cache-dir
```

## Uso

### 1. Exportar el engine de TensorRT (solo una vez)

El engine se compila para la GPU y la versión de TensorRT de la máquina donde se genera, así que **hay que exportarlo en el mismo equipo donde se hará la demo**. Con modelos grandes puede tardar varios minutos.

```powershell
python export_engine.py --model rtdetr-x
```

Argumentos:

| Argumento | Por defecto | Descripción |
|---|---|---|
| `--model` | `rtdetr-x` | Nombre del modelo sin extensión. Ultralytics descarga los pesos `.pt` si no existen. |
| `--imgsz` | `640` | Tamaño de entrada. |

El engine se exporta con FP16 (`half=True`) y `batch=1`, pensado para procesar un frame cada vez, como en la webcam. Se genera junto al `.pt`, con el nombre `<modelo>.engine`.

### 2. Ejecutar la demo

```powershell
# PyTorch en GPU (FP32)
python demo_webcam.py --model rtdetr-x --backend pytorch

# TensorRT en GPU (FP16)
python demo_webcam.py --model rtdetr-x --backend tensorrt
```

Argumentos:

| Argumento | Por defecto | Descripción |
|---|---|---|
| `--model` | `rtdetr-x` | Nombre del modelo sin extensión. Debe existir el `.pt` o el `.engine` según el backend. |
| `--imgsz` | `640` | Tamaño de entrada. **Debe coincidir con el usado al exportar el engine.** |
| `--cam` | `0` | Índice de la webcam. |
| `--backend` | `pytorch` | `pytorch` o `tensorrt`. |

Pulsa **`q`** para salir.

### Cómo hacer la comparación

Ejecuta la demo dos veces con el mismo modelo, una con cada backend, y compara los milisegundos que aparecen en pantalla. Conviene usar un modelo pesado (`rtdetr-x`, `yolo12x`, `yolo11x`...) porque la diferencia se nota más cuanto más cómputo tiene la red. Puedes subir también `--imgsz` (exportando el engine con el mismo valor) para aumentar la carga.

## Qué hace el código

**`export_engine.py`** carga el modelo con Ultralytics y lo exporta. Internamente el flujo es `.pt` → ONNX → TensorRT.

**`demo_webcam.py`**:

1. Carga el modelo según `--backend`. En PyTorch lo mueve a la GPU; en TensorRT carga el `.engine`.
2. Abre la webcam (con DirectShow, que es más estable en Windows) a 640x480.
3. Hace 15 inferencias de **calentamiento**: las primeras son más lentas por la carga de kernels y la reserva de memoria, y no deben aparecer en la medida.
4. En cada frame detecta solo la clase `person` (clase 0 de COCO), dibuja las cajas y muestra el tiempo de inferencia suavizado con una media móvil exponencial para que el número no parpadee.

El número mostrado es el tiempo de **inferencia** del modelo (`result.speed["inference"]`), sin preproceso ni postproceso. No es la velocidad del bucle completo, y la webcam limita el vídeo a unos 30 FPS, así que la diferencia entre backends se ve en los milisegundos y no en la fluidez de la imagen.

## Problemas frecuentes

- **`torchvision::nms` no disponible en CUDA**: tienes torchvision de CPU. Reinstala torch y torchvision con CUDA (ver Instalación).
- **No se abre la webcam o se cierra enseguida**: cierra otras aplicaciones que la usen, revisa los permisos de cámara de Windows (incluido "aplicaciones de escritorio") y prueba otro `--cam`. Si el equipo tiene obturador físico o tecla de privacidad, comprueba que esté abierta.
- **Error de `onnxruntime` / `modelopt` al exportar**: suele ser una instalación de `onnxruntime` a medias, por ejemplo con `onnxruntime` y `onnxruntime-gpu` mezclados. Desinstala ambos, borra la carpeta `onnxruntime*` de `.venv\Lib\site-packages` e instala solo `onnxruntime`.
- **"Acceso denegado" al instalar paquetes**: algo mantiene archivos abiertos. Cierra VS Code y los procesos de Python, y considera mover el proyecto fuera de OneDrive, que sincroniza el `.venv`.
- **`CUDA out of memory`**: usa un modelo más pequeño o baja `--imgsz`.
- **El engine falla o no coincide**: vuelve a exportarlo con el mismo `--imgsz` que usas en la demo y en el mismo equipo.
