"""Modelo 3: Vision Transformer.

Nivel A (obligatorio). Un ViT preentrenado y congelado convierte cada imagen (recorte central de 224)
en un embedding, que se calcula una sola vez y se guarda en data/processed/emb_{extractor}_{conjunto}.npy.
Encima se ajustan una regresión logística y un MLP de sklearn con la misma validación cruzada por grupos
del modelo base. Extractores disponibles: DINOv2 ViT-S/14, CLIP ViT-B/16 y CLIP ViT-L/14.

Nivel B (opcional). Fine-tuning de ViT-Small/16 de timm con el mismo bucle y early stopping de la CNN.

Uso desde la raíz del repositorio (en la computadora con GPU):
    python -m src.vit --nivel A                                   # DINOv2 y CLIP ViT-B/16
    python -m src.vit --nivel A --extractores clip_vitl14         # agrega CLIP ViT-L/14
    python -m src.vit --nivel B                                   # fine-tuning de ViT-Small
    python -m src.vit --nivel A --prueba                          # prueba de humo sin descargar pesos
"""
import argparse
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import MODELS_DIR, PROCESSED_DIR, SEED
from src.datos import cargar_particion
from src.evaluacion import RESULTADOS_DIR, resumir_metricas
from src.modelos_profundos import (ARQUITECTURAS, cargar_modelo, entrenar_modelo, extraer_embeddings,
                                   fijar_semillas, predecir_particion)

CONJUNTOS = ['train', 'val', 'test', 'prueba_extra']
CLASIFICADORES = ['logistica', 'mlp']

# Configuración del fine-tuning de ViT-Small (Nivel B)
CONFIG_VIT = {'arquitectura': 'vit_small', 'epocas_cabeza': 1, 'epocas_max': 8, 'lr_calentamiento': 1e-3,
              'lr_cabeza': 5e-4, 'lr_cuerpo': 5e-5, 'peso_decaimiento': 0.05, 'batch': 32, 'paciencia': 3}


def obtener_embeddings(extractor, particion, carpeta, recalcular = False, **kwargs):
    """
    Función que calcula, o lee de la caché, los embeddings de los cuatro conjuntos con un extractor

    inputs:
    --------
        extractor (str): Llave de EXTRACTORES
        particion (pandas.DataFrame): Partición leída con cargar_particion
        carpeta (pathlib.Path): Carpeta de la caché
        recalcular (bool): True para ignorar la caché
        **kwargs: Argumentos de extraer_embeddings (batch, num_workers, preentrenado, max_lotes)

    outputs:
    --------
        dict: Conjunto -> (X, y, filas de la partición)
    """
    datos = {}
    for conjunto in CONJUNTOS:
        filas = particion[particion['conjunto'] == conjunto].reset_index(drop = True)
        archivo = carpeta / f'emb_{extractor}_{conjunto}.npy'
        if archivo.exists() and not recalcular:
            X = np.load(archivo)
        else:
            inicio = time.time()
            X = extraer_embeddings(extractor, filas, **kwargs)
            np.save(archivo, X)
            print(f'{extractor} {conjunto}: {X.shape} en {time.time() - inicio:.0f} s')
        filas = filas.iloc[:len(X)]
        datos[conjunto] = (X, filas['label'].to_numpy(), filas)
    return datos


def definir_clasificadores(pliegues):
    """
    Función que define la regresión logística y el MLP con su malla de hiperparámetros

    inputs:
    --------
        pliegues (list): Pliegues de validación cruzada por grupos sobre train

    outputs:
    --------
        dict: Nombre del clasificador -> GridSearchCV sin ajustar
    """
    comunes = {'cv': pliegues, 'scoring': 'roc_auc', 'n_jobs': -1, 'refit': True, 'return_train_score': True}
    logistica = Pipeline([('escalador', StandardScaler()), ('clf', LogisticRegression(max_iter = 5000))])
    mlp = Pipeline([('escalador', StandardScaler()),
                    ('clf', MLPClassifier(max_iter = 300, early_stopping = True, random_state = SEED))])
    return {'logistica': GridSearchCV(logistica, {'clf__C': [0.001, 0.01, 0.1, 1, 10]}, **comunes),
            'mlp': GridSearchCV(mlp, {'clf__hidden_layer_sizes': [(256,), (512,), (256, 128)],
                                      'clf__alpha': [1e-4, 1e-3, 1e-2]}, **comunes)}


def nivel_a(particion, extractores, carpeta_modelos, carpeta_resultados, recalcular = False, prueba = False, workers = 4):
    """
    Función que ejecuta el Nivel A completo: embeddings, clasificadores y métricas

    inputs:
    --------
        particion (pandas.DataFrame): Partición leída con cargar_particion
        extractores (list): Llaves de EXTRACTORES
        carpeta_modelos (pathlib.Path): Dónde se guardan los .joblib
        carpeta_resultados (pathlib.Path): Dónde se guardan los CSV
        recalcular (bool): True para ignorar las cachés
        prueba (bool): True para una prueba de humo sin pesos preentrenados
        workers (int): Procesos que leen imágenes

    outputs:
    --------
        None
    """
    from src.baseline import pliegues_por_grupo, predecir

    carpeta_embeddings = carpeta_modelos if prueba else PROCESSED_DIR
    opciones = {'batch': 8, 'num_workers': 0, 'preentrenado': False} if prueba else {'num_workers': workers}
    todas = []
    for extractor in extractores:
        datos = obtener_embeddings(extractor, particion, carpeta_embeddings, recalcular or prueba, **opciones)
        X_train, y_train, filas_train = datos['train']
        pliegues = pliegues_por_grupo(filas_train, n_pliegues = 2 if prueba else 5)
        busquedas = definir_clasificadores(pliegues)
        ajustados = {}
        for clasificador in CLASIFICADORES:
            nombre = f'{extractor}_{clasificador}'
            archivo = carpeta_modelos / f'vit_{nombre}.joblib'
            if archivo.exists() and not recalcular and not prueba:
                ajustados[nombre] = joblib.load(archivo)
                continue
            inicio = time.time()
            busqueda = busquedas[clasificador].fit(X_train, y_train)
            ajustados[nombre] = {'modelo': busqueda.best_estimator_, 'mejores_parametros': busqueda.best_params_,
                                 'auc_cv': busqueda.best_score_, 'resultados_cv': pd.DataFrame(busqueda.cv_results_),
                                 'segundos': time.time() - inicio}
            joblib.dump(ajustados[nombre], archivo)
            print(f'{nombre}: AUC en validación cruzada {busqueda.best_score_:.4f} ({ajustados[nombre]["segundos"]:.0f} s)')
        todas.append(predecir(ajustados, datos))

    predicciones = pd.concat(todas, ignore_index = True)
    generales, por_generador = resumir_metricas(predicciones)
    generales.to_csv(carpeta_resultados / 'vit.csv', index = False)
    por_generador.to_csv(carpeta_resultados / 'vit_por_generador.csv', index = False)
    predicciones.to_csv(carpeta_resultados / 'predicciones_vit.csv', index = False)
    print(generales.round(4).to_string(index = False))


def nivel_b(particion, carpeta_modelos, carpeta_resultados, recalcular = False, prueba = False, workers = 4, epocas = None):
    """
    Función que ejecuta el Nivel B: fine-tuning de ViT-Small y sus métricas

    inputs:
    --------
        particion (pandas.DataFrame): Partición leída con cargar_particion
        carpeta_modelos (pathlib.Path): Dónde se guarda el checkpoint
        carpeta_resultados (pathlib.Path): Dónde se guardan los CSV
        recalcular (bool): True para entrenar aunque exista el checkpoint
        prueba (bool): True para una prueba de humo sin pesos preentrenados
        workers (int): Procesos que leen imágenes
        epocas (int): Máximo de épocas, por defecto el de CONFIG_VIT

    outputs:
    --------
        None
    """
    config = {**CONFIG_VIT, 'num_workers': workers}
    if epocas:
        config['epocas_max'] = epocas
    if prueba:
        config.update({'epocas_max': 2, 'batch': 4, 'max_lotes': 2, 'preentrenado': False, 'num_workers': 0})
    ruta_pesos = carpeta_modelos / 'vit_small_ft.pt'
    if ruta_pesos.exists() and not recalcular and not prueba:
        modelo, _ = cargar_modelo(ruta_pesos)
    else:
        filas_train = particion[particion['conjunto'] == 'train'].reset_index(drop = True)
        filas_val = particion[particion['conjunto'] == 'val'].reset_index(drop = True)
        modelo, _ = entrenar_modelo(config, filas_train, filas_val, ruta_pesos, carpeta_resultados / 'vit_ft_historial.csv')

    predicciones = predecir_particion(modelo, particion, 'vit_small_ft', ARQUITECTURAS['vit_small']['estadisticas'],
                                      batch = config['batch'] * 2, num_workers = config['num_workers'],
                                      max_lotes = config.get('max_lotes'))
    generales, por_generador = resumir_metricas(predicciones)
    generales.to_csv(carpeta_resultados / 'vit_ft.csv', index = False)
    por_generador.to_csv(carpeta_resultados / 'vit_ft_por_generador.csv', index = False)
    predicciones.to_csv(carpeta_resultados / 'predicciones_vit_ft.csv', index = False)
    print(generales.round(4).to_string(index = False))


def ejecutar(nivel = 'A', extractores = ('dinov2_vits14', 'clip_vitb16'), epocas = None, workers = 4,
             recalcular = False, prueba = False):
    """
    Función que ejecuta el Nivel A, el Nivel B o ambos

    inputs:
    --------
        nivel (str): 'A', 'B' o 'AB'
        extractores (list): Llaves de EXTRACTORES para el Nivel A
        epocas (int): Máximo de épocas del Nivel B, por defecto el de CONFIG_VIT
        workers (int): Procesos que leen imágenes
        recalcular (bool): True para ignorar embeddings, modelos y checkpoints guardados
        prueba (bool): True para una prueba de humo con pocas imágenes y sin pesos preentrenados

    outputs:
    --------
        None
    """
    fijar_semillas()
    particion = cargar_particion()
    carpeta_modelos = PROCESSED_DIR / 'prueba' if prueba else MODELS_DIR
    carpeta_resultados = PROCESSED_DIR / 'prueba' if prueba else RESULTADOS_DIR
    carpeta_modelos.mkdir(parents = True, exist_ok = True)
    carpeta_resultados.mkdir(parents = True, exist_ok = True)
    if prueba:
        particion = particion.groupby(['conjunto', 'generador', 'clase'], group_keys = False).head(12)

    inicio = time.time()
    if 'A' in nivel:
        nivel_a(particion, list(extractores), carpeta_modelos, carpeta_resultados, recalcular, prueba, workers)
    if 'B' in nivel:
        nivel_b(particion, carpeta_modelos, carpeta_resultados, recalcular, prueba, workers, epocas)
    print(f'Tiempo total: {(time.time() - inicio) / 60:.1f} min')


def main():
    """
    Función que ejecuta el Nivel A, el Nivel B o ambos desde la terminal

    inputs:
    --------
        Ninguno, lee los argumentos de la línea de comandos

    outputs:
    --------
        None
    """
    parser = argparse.ArgumentParser(description = 'Vision Transformer congelado (Nivel A) o con fine-tuning (Nivel B)')
    parser.add_argument('--nivel', default = 'A', choices = ['A', 'B', 'AB'])
    parser.add_argument('--extractores', nargs = '+', default = ['dinov2_vits14', 'clip_vitb16'],
                        choices = ['dinov2_vits14', 'clip_vitb16', 'clip_vitl14'])
    parser.add_argument('--epocas', type = int, default = None, help = 'Máximo de épocas del Nivel B')
    parser.add_argument('--workers', type = int, default = 4, help = 'Procesos que leen imágenes')
    parser.add_argument('--recalcular', action = 'store_true', help = 'Ignora embeddings, modelos y checkpoints guardados')
    parser.add_argument('--prueba', action = 'store_true', help = 'Prueba de humo con pocas imágenes y sin pesos preentrenados')
    args = parser.parse_args()
    ejecutar(args.nivel, args.extractores, args.epocas, args.workers, args.recalcular, args.prueba)


if __name__ == '__main__':
    main()
