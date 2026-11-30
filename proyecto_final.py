"""Proyecto Final de Aprendizaje Automático: clasificador de imágenes reales contra imágenes generadas por IA.

Ejecuta de principio a fin el pipeline sobre DeepGuardDB con la misma partición para todos los modelos.

    1. datos       Manifiesto, exclusiones del EDA y partición 70/15/15 por grupos (foto real de origen),
                   estratificada por generador y clase, con verificación de fugas y de su huella.
    2. baseline    Características hechas a mano (LBP, espectro radial, color y residuo de ruido) con
                   XGBoost, Random Forest y SVM-RBF, ajustados con validación cruzada por grupos sobre train.
    3. cnn         ResNet-50 preentrenada en ImageNet con fine-tuning y early stopping sobre validación.
    4. vit         Nivel A: DINOv2 ViT-S/14, CLIP ViT-B/16 y CLIP ViT-L/14 congelados con regresión logística
                   y MLP encima. Nivel B: fine-tuning de ViT-Small/16.
    5. evaluacion  Tabla comparativa en train y test, evaluación dejando un generador fuera, auditoría de
                   fugas y prueba de robustez.

Cada paso guarda sus resultados en caché (data/processed/, models/ y resultados/) y no recalcula nada que ya
exista, salvo que se pida con --recalcular. Con las cachés completas el script corre en unos 6 minutos con GPU
y reproduce las cifras de resultados/comparacion.csv. Desde cero, con una GTX 1070, tarda alrededor de 2.5 horas.

Uso desde la raíz del repositorio:
    python proyecto_final.py                          # todos los pasos, usando las cachés
    python proyecto_final.py --pasos datos baseline   # solo algunos pasos
    python proyecto_final.py --pasos evaluacion       # solo la comparación (no necesita GPU si hay cachés)
    python proyecto_final.py --recalcular             # ignora todas las cachés y entrena todo de nuevo
"""
import argparse
import os
import random
import time

import numpy as np
import pandas as pd

from src.config import MODELS_DIR, PROCESSED_DIR, SEED
from src.evaluacion import METRICAS, RESULTADOS_DIR

PASOS = ['datos', 'baseline', 'cnn', 'vit', 'evaluacion']
CONJUNTOS = ['train', 'val', 'test', 'prueba_extra']
EXTRACTORES_VIT = ['dinov2_vits14', 'clip_vitb16', 'clip_vitl14']


def fijar_semilla(semilla = SEED):
    """
    Función que fija la semilla de Python, NumPy y PyTorch y pone cuDNN en modo determinista

    inputs:
    --------
        semilla (int): Semilla única del proyecto

    outputs:
    --------
        None
    """
    os.environ['PYTHONHASHSEED'] = str(semilla)
    random.seed(semilla)
    np.random.seed(semilla)
    try:
        import torch
    except ImportError:
        return
    torch.manual_seed(semilla)
    torch.cuda.manual_seed_all(semilla)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def hay_gpu():
    """
    Función que indica si PyTorch puede usar una GPU con CUDA

    inputs:
    --------
        Ninguno

    outputs:
    --------
        bool: True si hay una GPU disponible
    """
    try:
        import torch
        return torch.cuda.is_available()
    except ImportError:
        return False


def revisar_gpu(paso, caches, recalcular):
    """
    Función que detiene el script si un paso necesita entrenar o extraer con la GPU y no hay una disponible

    inputs:
    --------
        paso (str): Nombre del paso, solo para los mensajes
        caches (list): Archivos que evitan usar la GPU si ya existen
        recalcular (bool): True si se van a ignorar las cachés

    outputs:
    --------
        None
    """
    faltantes = [c for c in caches if not c.exists()]
    if hay_gpu():
        return
    if recalcular or faltantes:
        lista = '\n    '.join(str(c.relative_to(MODELS_DIR.parent)) for c in (faltantes or caches))
        raise SystemExit(f'El paso "{paso}" necesita una GPU con CUDA para entrenar o extraer embeddings y no se '
                         f'encontró ninguna. Faltan estos archivos de caché:\n    {lista}\n'
                         'Copia las cachés del proyecto o corre este paso en una computadora con GPU.')
    print(f'Aviso: no hay GPU, el paso "{paso}" solo va a predecir con los modelos guardados y será más lento en CPU.')


def preparar_datos(recalcular = False):
    """
    Función que construye el manifiesto, aplica las exclusiones del EDA y genera la partición verificada

    inputs:
    --------
        recalcular (bool): True para volver a leer todas las imágenes del dataset

    outputs:
    --------
        pandas.DataFrame: Partición con la columna conjunto ('train', 'val', 'test' o 'prueba_extra')
    """
    from src import datos
    particion, _ = datos.ejecutar(recalcular = recalcular)
    return particion


def entrenar_baseline(recalcular = False):
    """
    Función que calcula las características hechas a mano y ajusta XGBoost, Random Forest y SVM-RBF

    inputs:
    --------
        recalcular (bool): True para recalcular las características y volver a buscar los hiperparámetros

    outputs:
    --------
        pandas.DataFrame: Métricas del modelo base por modelo y conjunto
    """
    from src import baseline
    return baseline.ejecutar(recalcular = recalcular)


def entrenar_cnn(recalcular = False, workers = 4):
    """
    Función que entrena la ResNet-50 con fine-tuning (o lee su checkpoint) y predice los cuatro conjuntos

    inputs:
    --------
        recalcular (bool): True para entrenar aunque exista el checkpoint
        workers (int): Procesos que leen imágenes en paralelo

    outputs:
    --------
        pandas.DataFrame: Métricas de la CNN por conjunto
    """
    revisar_gpu('cnn', [MODELS_DIR / 'cnn_resnet50.pt'], recalcular)
    from src import cnn
    return cnn.ejecutar(arquitectura = 'resnet50', workers = workers, recalcular = recalcular)


def entrenar_vit(recalcular = False, workers = 4):
    """
    Función que ejecuta el Nivel A (ViT congelados con regresión logística y MLP) y el Nivel B (fine-tuning de ViT-Small)

    inputs:
    --------
        recalcular (bool): True para recalcular embeddings, clasificadores y el checkpoint del Nivel B
        workers (int): Procesos que leen imágenes en paralelo

    outputs:
    --------
        None
    """
    embeddings = [PROCESSED_DIR / f'emb_{e}_{c}.npy' for e in EXTRACTORES_VIT for c in CONJUNTOS]
    revisar_gpu('vit', embeddings + [MODELS_DIR / 'vit_small_ft.pt'], recalcular)
    from src import vit
    vit.ejecutar(nivel = 'AB', extractores = EXTRACTORES_VIT, workers = workers, recalcular = recalcular)


def evaluar_todo(recalcular = False, trabajos = 8):
    """
    Función que une los resultados de todos los modelos, evalúa dejando un generador fuera y ejecuta la auditoría de fugas y la prueba de robustez

    inputs:
    --------
        recalcular (bool): True para repetir LOGO, los hashes perceptuales y la prueba de robustez
        trabajos (int): Procesos en paralelo de la búsqueda de hiperparámetros en LOGO

    outputs:
    --------
        pandas.DataFrame: Métricas de todos los modelos por conjunto (resultados/comparacion.csv)
    """
    from src import comparacion, robustez
    generales, _ = comparacion.ejecutar(recalcular = recalcular, trabajos = trabajos)
    revisar_gpu('evaluacion (prueba de robustez)', [RESULTADOS_DIR / 'predicciones_robustez.csv'], recalcular)
    robustez.ejecutar(recalcular = recalcular)
    return generales


def imprimir_tabla_final(generales):
    """
    Función que imprime las métricas obligatorias de todos los modelos en entrenamiento y prueba y el mejor modelo según validación

    inputs:
    --------
        generales (pandas.DataFrame): Métricas por modelo y conjunto, con las columnas familia y modelo

    outputs:
    --------
        None
    """
    from src.comparacion import NOMBRES, elegir_representantes

    tabla = generales[generales['conjunto'].isin(['train', 'test'])].copy()
    tabla['modelo'] = tabla['modelo'].map(lambda m: NOMBRES.get(m, m))
    tabla = tabla.pivot_table(index = ['familia', 'modelo'], columns = 'conjunto', values = METRICAS, sort = False)
    tabla = tabla.reindex(columns = pd.MultiIndex.from_product([METRICAS, ['train', 'test']]))
    with pd.option_context('display.width', 250, 'display.max_columns', None):
        print('\n' + '=' * 100)
        print('Tabla comparativa final: métricas obligatorias en entrenamiento y prueba')
        print('=' * 100)
        print(tabla.round(4).to_string())

    validacion = generales[generales['conjunto'] == 'val']
    representantes = elegir_representantes(generales)
    mejor = validacion.loc[validacion['auc_roc'].idxmax(), 'modelo']
    print('\nRepresentante de cada familia según el AUC de validación:', ', '.join(NOMBRES.get(m, m) for m in representantes))
    print(f'Mayor AUC de validación: {NOMBRES.get(mejor, mejor)}')
    extra = generales[generales['conjunto'] == 'prueba_extra'].set_index('modelo')['auc_roc']
    if len(extra):
        robusto = extra.idxmax()
        print(f'Mayor AUC en las resoluciones no vistas (prueba_extra): {NOMBRES.get(robusto, robusto)} ({extra.max():.4f})')


def main():
    """
    Función principal: lee los argumentos, fija la semilla y ejecuta los pasos pedidos en orden

    inputs:
    --------
        Ninguno, lee --pasos, --recalcular, --workers y --trabajos de la línea de comandos

    outputs:
    --------
        None
    """
    parser = argparse.ArgumentParser(description = 'Clasificador de imágenes reales contra imágenes generadas por IA (DeepGuardDB)')
    parser.add_argument('--pasos', nargs = '+', choices = PASOS, default = PASOS,
                        help = 'Pasos a ejecutar, en el orden del pipeline (por defecto todos)')
    parser.add_argument('--recalcular', action = 'store_true', help = 'Ignora las cachés de los pasos elegidos')
    parser.add_argument('--workers', type = int, default = 4, help = 'Procesos que leen imágenes en la CNN y el ViT')
    parser.add_argument('--trabajos', type = int, default = 8, help = 'Procesos en paralelo de la búsqueda de LOGO')
    args = parser.parse_args()

    fijar_semilla()
    pasos = [p for p in PASOS if p in args.pasos]
    print(f'Pasos: {", ".join(pasos)} | recalcular: {args.recalcular} | GPU disponible: {hay_gpu()} | semilla: {SEED}')
    funciones = {'datos': lambda: preparar_datos(args.recalcular),
                 'baseline': lambda: entrenar_baseline(args.recalcular),
                 'cnn': lambda: entrenar_cnn(args.recalcular, args.workers),
                 'vit': lambda: entrenar_vit(args.recalcular, args.workers),
                 'evaluacion': lambda: evaluar_todo(args.recalcular, args.trabajos)}

    tiempos = {}
    for paso in pasos:
        print(f'\n{"#" * 30} Paso: {paso} {"#" * 30}')
        inicio = time.time()
        funciones[paso]()
        tiempos[paso] = (time.time() - inicio) / 60

    print('\nTiempo por paso: ' + ', '.join(f'{p} {t:.1f} min' for p, t in tiempos.items()))
    if (RESULTADOS_DIR / 'comparacion.csv').exists():
        if 'evaluacion' not in pasos:
            print('Aviso: no se corrió el paso evaluacion, la tabla final es la última guardada en resultados/comparacion.csv')
        generales = pd.read_csv(RESULTADOS_DIR / 'comparacion.csv')
        imprimir_tabla_final(generales)


if __name__ == '__main__':
    main()
