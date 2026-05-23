# Clasificación de lesiones cutáneas con ResNet50 — PAD-UFES-20

Pipeline de transfer learning sobre **ResNet50** para clasificación de lesiones cutáneas en imágenes clínicas capturadas con smartphones, usando el dataset público **PAD-UFES-20**.

## Enfoque

- **Arquitectura**: ResNet50 pre-entrenada en ImageNet, fine-tuned en dos etapas (head only → fine-tune `layer4` + `fc`).
- **Tarea de entrenamiento**: clasificación multi-clase 6-vías (BCC, ACK, NEV, SEK, SCC, MEL).
- **Tarea de evaluación**: binaria (`cancer = {BCC, MEL, SCC}` vs `no_cancer = {ACK, NEV, SEK}`), agregando probabilidades softmax.
- **Manejo del desbalance**: `CrossEntropyLoss` ponderada por inverso de frecuencia + augmentation (RandomResizedCrop, HFlip/VFlip, Rotation, ColorJitter).
- **Split**: 70/15/15 estratificado por `diagnostic` (6 clases) y agrupado por `patient_id` (sin fuga de pacientes entre splits).

## Requisitos

- Linux con Python 3.12+
- ~6 GB de espacio en disco para el dataset (~3.5 GB ZIPs + ~2.5 GB extraídos)
- **Para entrenar**: GPU NVIDIA (CUDA 12.4+). Ver tabla de hardware abajo.
- **Para solo evaluar** un checkpoint ya entrenado: CPU es suficiente.

## Hardware

**Entrenamiento (~20 epochs total):**

| GPU | VRAM | `BATCH_SIZE` | Tiempo aprox. |
|---|---|---|---|
| RTX 4090 | 24 GB | 128 | ~3 min |
| **RTX 3090** | **24 GB** | **128 (default)** | **~5 min** ← baseline |
| RTX 3080 / 4070 | 10-12 GB | 64 | ~7-10 min |
| RTX 3060 12 GB | 12 GB | 64 | ~12-15 min |
| RTX 2060 / T4 (Colab) | 6-8 GB | 32 | ~25-30 min |
| GTX 1660 6 GB | 6 GB | 16 | ~40-50 min |
| **CPU 8-core moderno** | — | 32 | **~4-8 horas (no recomendado)** |

Si tu GPU tiene menos de 16 GB, ajusta `BATCH_SIZE` en la celda de configuración del notebook. El modelo ResNet50 (~24M parámetros) entra en cualquier GPU ≥4 GB; el batch es lo que limita.

**Inferencia / evaluación (test set, 460 imágenes):**

| Hardware | Tiempo |
|---|---|
| GPU cualquiera | <5 s |
| CPU 8-core moderno | ~1 min |

## Setup del entorno

### Opción A — `uv` (recomendado, rápido, sin sudo)

```bash
# 1. Instalar uv si no lo tienes
curl -LsSf https://astral.sh/uv/install.sh | sh

# 2. Crear venv con Python 3.12
uv venv --python 3.12 .venv

# 3. Instalar PyTorch (CUDA 12.4) + dependencias
uv pip install --python .venv/bin/python \
    torch torchvision --index-url https://download.pytorch.org/whl/cu124
uv pip install --python .venv/bin/python \
    numpy pandas scikit-learn matplotlib pillow tqdm jupyter ipykernel requests

# 4. Registrar kernel jupyter
.venv/bin/python -m ipykernel install --user --name padufes --display-name "Python (padufes)"
```

### Opción B — `pip` estándar

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip wheel
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
python -m ipykernel install --user --name padufes --display-name "Python (padufes)"
```

### Verificar GPU

```bash
.venv/bin/python -c "import torch; print('CUDA:', torch.cuda.is_available()); print('Device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

## Descarga del dataset

El dataset PAD-UFES-20 (~3.5 GB) **no está incluido en el repo**. Descargar de Mendeley:

```bash
mkdir -p data/raw

# Metadata (~315 KB)
curl -L -o data/raw/metadata.csv \
    "https://data.mendeley.com/public-files/datasets/zr7vgbcyr2/files/fa850265-57da-48f0-ba3e-998b3e44b1f6/file_downloaded"

# Imágenes en 3 ZIP (~3.5 GB total — esto puede tomar varios minutos)
curl -L -C - -o data/raw/imgs_part_1.zip \
    "https://data.mendeley.com/public-files/datasets/zr7vgbcyr2/files/1cc2f71f-20a2-412d-b746-a9b9bc20c966/file_downloaded"
curl -L -C - -o data/raw/imgs_part_2.zip \
    "https://data.mendeley.com/public-files/datasets/zr7vgbcyr2/files/559a60ed-5504-475d-996c-6a8bc253b5e7/file_downloaded"
curl -L -C - -o data/raw/imgs_part_3.zip \
    "https://data.mendeley.com/public-files/datasets/zr7vgbcyr2/files/34dcdf8e-e5f1-4b35-aa0b-5135051ff852/file_downloaded"

# Descomprimir y aplanar los PNG a data/images/
python3 -c "
import zipfile
from pathlib import Path
out = Path('data/images'); out.mkdir(parents=True, exist_ok=True)
for z in ['data/raw/imgs_part_1.zip','data/raw/imgs_part_2.zip','data/raw/imgs_part_3.zip']:
    with zipfile.ZipFile(z) as zf:
        for m in zf.namelist():
            if m.endswith('.png'):
                (out / Path(m).name).write_bytes(zf.read(m))
print(f'{len(list(out.glob(\"*.png\")))} PNG extraídos en {out}')
"

# Mover metadata a su sitio canónico
mv data/raw/metadata.csv data/metadata.csv
```

**Verificación**: `ls data/images | wc -l` debe imprimir `2298`.

## Ejecución del pipeline

```bash
.venv/bin/jupyter lab notebooks/train_resnet50_padufes.ipynb
```

Y ejecutar celdas manualmente (el notebook se puede ejecutar desde cualquier CWD: la raíz del repo o `notebooks/`).

## Inferencia (usar el modelo ya entrenado, sin re-entrenar)

Si solo quieres usar el modelo entrenado para predecir sobre imágenes nuevas — **funciona en CPU o GPU**, sin necesidad del dataset completo:

1. **Clona el repo** (si aún no lo hiciste):

   ```bash
   git clone https://github.com/JustGerman/lesiones-cutaneas-xai.git
   cd lesiones-cutaneas-xai
   ```

2. **Crea la carpeta `models/`, descarga el ZIP del modelo y descomprímelo**. El modelo (`resnet_configurado.pt`, ~90 MB) está distribuido como `resnet_configurado.zip` en **GitHub Releases**:

   ```bash
   # Crear la carpeta donde irá el modelo (no se incluye en el repo por su tamaño)
   mkdir -p models

   # Descargar el ZIP a models/
   wget -O models/resnet_configurado.zip \
       https://github.com/JustGerman/lesiones-cutaneas-xai/releases/latest/download/resnet_configurado.zip

   # Descomprimir (deja resnet_configurado.pt dentro de models/)
   unzip -o models/resnet_configurado.zip -d models/

   # Opcional: borrar el ZIP, ya no lo necesitas
   rm models/resnet_configurado.zip

   # Verificar que el .pt quedó en su sitio
   ls -lh models/resnet_configurado.pt
   ```

   Alternativas:
   - **Con `curl`** en vez de wget: `curl -L -o models/resnet_configurado.zip https://github.com/JustGerman/lesiones-cutaneas-xai/releases/latest/download/resnet_configurado.zip`
   - **Con GitHub CLI**: `gh release download --repo JustGerman/lesiones-cutaneas-xai --pattern resnet_configurado.zip --dir models/`
   - **Re-entrenar** desde cero ejecutando `notebooks/train_resnet50_padufes.ipynb` (~5 min con GPU).

3. **Instala las dependencias mínimas** (solo si no tienes ya el venv del proyecto — ver sección "Setup del entorno"):

   ```bash
   pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu  # o cu124 si tienes GPU
   pip install pillow numpy matplotlib jupyter
   ```

4. **Abre el notebook de inferencia** y ejecutalo:

   ```bash
   jupyter lab notebooks/inference.ipynb
   ```

5. **Modifica `IMAGE_PATH`** (predicción individual) o **`FOLDER`** (predicción por lotes) con la ruta a tu imagen / carpeta y ejecuta las celdas.

El notebook devuelve:

- Probabilidad por cada clase original (ACK, BCC, MEL, NEV, SCC, SEK)
- Predicción multi-clase (argmax) con su confianza
- `P(cancer) = softmax[BCC] + softmax[MEL] + softmax[SCC]` y predicción binaria
- Visualización (imagen original + barplot de probabilidades coloreado por categoría)

> **Nota**: no necesitas descargar el dataset PAD-UFES-20 para hacer inferencia — solo el modelo `.pt` (~90 MB) y la(s) imagen(es) que quieras predecir.

## Estructura del repositorio

```
.
├── README.md
├── .gitignore
├── requirements.txt
├── notebooks/
│   ├── train_resnet50_padufes.ipynb    # entrenamiento (requiere GPU)
│   └── inference.ipynb                  # inferencia (CPU o GPU)
├── data/                         # excluido de git, ver "Descarga"
│   ├── metadata.csv
│   ├── images/                   # 2298 PNG
│   └── raw/                      # ZIPs originales de Mendeley
├── models/                       # excluido (*.pt regenerables)
│   └── resnet_configurado.pt
├── outputs/                      # tracked en git: métricas, splits, plots
│   ├── metrics.json
│   ├── splits.json
│   ├── training_history.csv       # loss/métrica epoch-a-epoch
│   ├── training_curves.png        # curvas train vs val (estilo Géron)
│   ├── confusion_matrix.png
│   ├── confusion_matrix_6way.png
│   ├── roc_curve.png
│   └── samples_grid.png
└── Explicabilidad_ResNet50_GradCAM_LesionesCutaneas (2).pdf
```

Detalles completos en `outputs/metrics.json` y plots en `outputs/`.

## Reproducibilidad

- Seed fijo: `SEED=42` en `random`, `numpy`, `torch`, `torch.cuda` y `DataLoader.generator`.
- `cudnn.benchmark=True` (priorizamos throughput sobre determinismo estricto).
- Splits guardados en `outputs/splits.json` con los `img_id` exactos por subconjunto.
- `requirements.txt` congela versiones exactas de las dependencias.

## Para mantenedores — Publicar el modelo en Releases

El archivo `models/resnet_configurado.pt` (~90 MB) está excluido del repo por su tamaño. Cuando se entrena una nueva versión hay que **comprimir el `.pt` en un ZIP** y subirlo a **GitHub Releases** para que otros puedan descargarlo.

### Comprimir el modelo antes de subir

```bash
cd models
zip resnet_configurado.zip resnet_configurado.pt
cd ..
ls -lh models/resnet_configurado.zip
```

### Con GitHub CLI (`gh`) — recomendado

```bash
# 1. Versionar el código asociado al modelo
git tag v1.0.0
git push origin v1.0.0

# 2. Crear release y subir el ZIP
gh release create v1.0.0 models/resnet_configurado.zip \
    --title "v1.0.0 — Modelo ResNet50 multi-clase" \
    --notes "Checkpoint ResNet50 entrenado sobre PAD-UFES-20.
- F1 test = 0.78  |  ROC-AUC = 0.86  |  MEL recall = 0.40
- Ver outputs/metrics.json para detalle completo.
- Descomprimir tras descargar: unzip resnet_configurado.zip"
```

### Manualmente desde la web

1. `git tag v1.0.0 && git push origin v1.0.0`
2. En GitHub: pestaña **Releases** → **Draft a new release**
3. Seleccionar el tag `v1.0.0`
4. Drag-and-drop `models/resnet_configurado.zip` (el ZIP, NO el `.pt` directo) en la zona de assets
5. **Publish release**

Para una nueva iteración del modelo, crear un tag nuevo (`v1.1.0`, `v2.0.0`) y repetir.

## Cita del dataset

Pacheco, A. G. C., Lima, G. R., Salomão, A. S., et al. (2020). *PAD-UFES-20: A skin lesion dataset composed of patient data and clinical images collected from smartphones.* **Data in Brief**, 32, 106221. <https://doi.org/10.1016/j.dib.2020.106221>
