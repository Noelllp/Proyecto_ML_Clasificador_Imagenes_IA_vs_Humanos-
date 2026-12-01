"""Copia a app/ los recursos que necesita la demo, a partir de los resultados del proyecto.

Se ejecuta una sola vez desde la raíz del repositorio, después de correr proyecto_final.py:
    python app/preparar_recursos.py

Copia el clasificador de CLIP ViT-L/14 (solo el Pipeline de sklearn), una muestra estratificada de imágenes
del conjunto de prueba con la probabilidad que les asignó el modelo, las figuras principales y las tablas de
resultados. El resultado ya queda versionado en app/, así que la demo no necesita el dataset completo.
"""
import shutil
import sys
from pathlib import Path

import joblib
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))

from src.config import DATA_DIR, FIGURES_DIR, MODELS_DIR, SEED  # noqa: E402
from src.evaluacion import RESULTADOS_DIR  # noqa: E402

APP = RAIZ / 'app'
MODELO = 'clip_vitl14_logistica'
EJEMPLOS_POR_GRUPO = 2
FIGURAS = ['29_roc_pr_comparacion.png', '31_generalizacion_resolucion.png',
           '32_dejar_generador_fuera.png', '34_robustez_perturbaciones.png']
TABLAS = ['comparacion.csv', 'logo.csv', 'robustez.csv']


def copiar_modelo():
    """
    Función que guarda solo el Pipeline (escalador y regresión logística) del clasificador sobre CLIP ViT-L/14

    inputs:
    --------
        Ninguno

    outputs:
    --------
        None
    """
    (APP / 'modelos').mkdir(parents = True, exist_ok = True)
    pipeline = joblib.load(MODELS_DIR / f'vit_{MODELO}.joblib')['modelo']
    joblib.dump(pipeline, APP / 'modelos' / f'{MODELO}.joblib')


def copiar_ejemplos():
    """
    Función que elige imágenes del conjunto de prueba, estratificadas por generador y clase, y las copia con su probabilidad

    inputs:
    --------
        Ninguno

    outputs:
    --------
        pandas.DataFrame: Una fila por ejemplo con archivo, generador, clase y prob_fake del proyecto
    """
    carpeta = APP / 'ejemplos'
    if carpeta.exists():
        shutil.rmtree(carpeta)
    carpeta.mkdir(parents = True)
    predicciones = pd.read_csv(RESULTADOS_DIR / 'predicciones_vit.csv')
    prueba = predicciones[(predicciones['modelo'] == MODELO) & (predicciones['conjunto'] == 'test')]
    muestra = (prueba.groupby(['generador', 'clase'], group_keys = False)
               .apply(lambda t: t.sample(EJEMPLOS_POR_GRUPO, random_state = SEED))
               .sort_values(['generador', 'clase']).reset_index(drop = True))
    filas = []
    for k, fila in muestra.iterrows():
        origen = DATA_DIR / fila['ruta']
        destino = f'ejemplo_{k + 1:02d}{origen.suffix.lower()}'
        shutil.copy2(origen, carpeta / destino)
        filas.append({'archivo': destino, 'generador': fila['generador'], 'clase': fila['clase'],
                      'prob_fake': round(float(fila['prob_fake']), 6), 'ruta_original': fila['ruta']})
    tabla = pd.DataFrame(filas)
    tabla.to_csv(carpeta / 'ejemplos.csv', index = False)
    return tabla


def copiar_resultados():
    """
    Función que copia las figuras y las tablas de resultados que muestra la demo

    inputs:
    --------
        Ninguno

    outputs:
    --------
        None
    """
    for subcarpeta, origen, archivos in [('figuras', FIGURES_DIR, FIGURAS), ('resultados', RESULTADOS_DIR, TABLAS)]:
        (APP / subcarpeta).mkdir(parents = True, exist_ok = True)
        for archivo in archivos:
            shutil.copy2(origen / archivo, APP / subcarpeta / archivo)


if __name__ == '__main__':
    copiar_modelo()
    ejemplos = copiar_ejemplos()
    copiar_resultados()
    print(ejemplos[['archivo', 'generador', 'clase', 'prob_fake']].to_string(index = False))
