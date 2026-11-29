# Instrucciones para entrenar la CNN y el ViT en la computadora con GPU

Esta guía es para correr los Pasos 5 y 6 del proyecto en la computadora con la GTX 1070. Todo el código ya está listo y probado, así que solo hay que preparar el entorno, ejecutar tres comandos y regresar la carpeta `resultados/`. No hace falta modificar ningún archivo.

Tiempo total aproximado: entre 1.5 y 2.5 horas, la mayor parte sin intervención.

## 1. Lo que se necesita antes de empezar

* Windows con el driver de NVIDIA actualizado (versión 525 o mayor). Se revisa con `nvidia-smi` en una terminal.
* [Python 3.12](https://www.python.org/downloads/) instalado. No sirve 3.13 ni 3.14 para esta parte, ya que la versión de PyTorch que soporta la GTX 1070 no tiene paquetes para ellas.
* Git.
* Unos 10 GB libres, contando el dataset (1.6 GB comprimido) y los pesos de los modelos que se descargan solos.

## 2. Descargar el código y el dataset

```powershell
git clone https://github.com/Noelllp/Proyecto_ML_Clasificador_Imagenes_IA_vs_Humanos-.git
cd Proyecto_ML_Clasificador_Imagenes_IA_vs_Humanos-
```

Si ya tenías el repositorio, basta con `git pull`.

El dataset DeepGuardDB se descarga de IEEE DataPort (DOI 10.21227/10ap-pk52) y se descomprime **junto** a la carpeta del repositorio, de modo que quede así.

```
carpeta_cualquiera/
├── Proyecto_ML_Clasificador_Imagenes_IA_vs_Humanos-/
└── DeepGuardDB_v1/
    └── DeepGuardDB_v1/
        ├── json_files/
        ├── SD_dataset/
        └── ...
```

Si prefieres dejarlo en otro lado, define la variable de entorno antes de correr cualquier comando, por ejemplo `$env:DEEPGUARD_DIR = "D:\datos\DeepGuardDB_v1\DeepGuardDB_v1"`. La carpeta correcta es la que contiene `json_files/`.

## 3. Crear el entorno

Todos los comandos se corren desde la carpeta del repositorio en PowerShell.

```powershell
py -3.12 -m venv .venv-gpu
.venv-gpu\Scripts\activate
python -m pip install --upgrade pip
pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements-gpu.txt
```

Se usa PyTorch 2.7.1 con CUDA 11.8 porque las versiones más nuevas de PyTorch ya no incluyen soporte para las tarjetas Pascal como la GTX 1070. Las demás librerías tienen versiones fijas para que la partición de los datos salga idéntica a la de la laptop.

Si PowerShell no deja activar el entorno, se corre una vez `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` y se vuelve a intentar.

## 4. Revisar que la GPU funciona

```powershell
python -m src.verificar_gpu
```

Al final debe decir `Todo listo para entrenar`, junto con el nombre de la GTX 1070, la capacidad `sm_61` y una estimación del tiempo por época. Si dice que PyTorch no ve la GPU o que falta `sm_61`, hay que detenerse y avisar con el mensaje completo.

## 5. Generar la partición y comprobar que es la misma

```powershell
python -m src.datos
```

La primera vez tarda unos minutos porque revisa las 13,000 imágenes. Al final imprime una línea como esta.

```
Huella de la partición: 79484158318de0d31cd4d71cb066f65e
```

**La huella debe ser exactamente `79484158318de0d31cd4d71cb066f65e`.** Si sale otra, la partición es distinta a la de la laptop y los modelos no serían comparables, así que hay que detenerse y avisar.

## 6. Entrenar la CNN (ResNet-50)

```powershell
python -m src.cnn
```

* Tiempo estimado entre 30 y 60 minutos. Al inicio descarga los pesos de ImageNet (unos 100 MB).
* En cada época imprime la pérdida y el AUC de validación. El entrenamiento se detiene solo cuando el AUC deja de mejorar 3 épocas seguidas o al llegar a 10.
* Si aparece un error de memoria (`CUDA out of memory`), se vuelve a correr con `python -m src.cnn --recalcular --batch 16`.
* Si la computadora se queda sin RAM o se congela, se baja el número de procesos con `--workers 2`.

## 7. Entrenar el ViT

Nivel A (obligatorio), con DINOv2 y CLIP congelados.

```powershell
python -m src.vit --nivel A
```

* Tiempo estimado entre 15 y 30 minutos. Descarga cerca de 700 MB de pesos la primera vez.
* Calcula los embeddings una sola vez y los guarda en `data/processed/`, así que si se vuelve a correr es mucho más rápido.

Si hay tiempo, se puede agregar CLIP ViT-L/14, que es más grande (unos 30 minutos más y 1.7 GB de descarga). **Hay que listar los tres extractores juntos**, porque el archivo de resultados se reescribe con los que se indiquen en el comando.

```powershell
python -m src.vit --nivel A --extractores dinov2_vits14 clip_vitb16 clip_vitl14
```

Nivel B (opcional), fine-tuning completo de ViT-Small. Solo si el Nivel A ya terminó bien.

```powershell
python -m src.vit --nivel B
```

Tarda entre 30 y 60 minutos y también acepta `--batch` y `--workers` si hay problemas de memoria.

## 8. Qué hay que regresar

Toda la carpeta `resultados/`, que debe contener estos archivos además de los del modelo base.

```
cnn.csv                    vit.csv
cnn_historial.csv          vit_por_generador.csv
cnn_por_generador.csv      predicciones_vit.csv
predicciones_cnn.csv       (y si se corrió el Nivel B)
                           vit_ft.csv, vit_ft_historial.csv,
                           vit_ft_por_generador.csv, predicciones_vit_ft.csv
```

También conviene copiar todo lo que imprimió la terminal en cada comando, sobre todo los tiempos, ya que el reporte pide el tiempo por época.

Los pesos (`models/cnn_resnet50.pt`, `models/vit_*.joblib` y `models/vit_small_ft.pt`) no se suben a GitHub porque pesan mucho. No son necesarios para el análisis, pero vale la pena guardarlos en Drive por si hay que revisar algo.

Los notebooks `notebooks/4-cnn.ipynb` y `notebooks/5-vit.ipynb` solo leen esos CSV, así que se pueden ejecutar en cualquier computadora una vez que estén los resultados.

## Notas

* Los comandos se corren en la terminal y no dentro de Jupyter, debido a que en Windows los procesos que leen imágenes en paralelo funcionan mejor desde un script.
* Si algo se interrumpe a la mitad, se puede volver a correr el mismo comando. Los embeddings y los modelos ya terminados se leen de la caché y no se recalculan, salvo que se agregue `--recalcular`.
* La precisión mixta (AMP) está apagada a propósito, ya que en la GTX 1070 los cálculos en float16 son más lentos que en float32.

---

## Prompt para Claude Code (opcional)

Si en la computadora con GPU se usa Claude Code, se puede pegar este prompt desde la carpeta del repositorio.

```
Necesito correr los Pasos 5 y 6 de este proyecto en esta computadora, que tiene una GTX 1070.
Sigue al pie de la letra esta guía, sin modificar ningún archivo de src/ ni de notebooks/.

1. Revisa que exista Python 3.12 (py -3.12 --version) y que nvidia-smi funcione. Si falta algo, dime qué instalar y espera.
2. Pregúntame dónde está el dataset DeepGuardDB y, si no está junto al repositorio, define DEEPGUARD_DIR.
3. Crea el entorno .venv-gpu e instala PyTorch 2.7.1 con CUDA 11.8 y luego requirements-gpu.txt, como dice la guía.
4. Corre python -m src.verificar_gpu. Si no dice "Todo listo para entrenar", detente y muéstrame el error.
5. Corre python -m src.datos y comprueba que la huella sea 79484158318de0d31cd4d71cb066f65e. Si no coincide, detente.
6. Avísame el tiempo estimado y después corre python -m src.cnn, luego python -m src.vit --nivel A
   y, si te lo confirmo, python -m src.vit --nivel B. Si aparece "CUDA out of memory", repite con --recalcular --batch 16.
7. Al terminar, muéstrame la lista de archivos de resultados/ y un resumen con el AUC de validación y de prueba de cada modelo
   y el tiempo por época.

No hagas commits ni push, yo me encargo de compartir los resultados.
```
