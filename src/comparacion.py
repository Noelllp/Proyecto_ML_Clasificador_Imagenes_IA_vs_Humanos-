"""Paso 7: comparación de todos los modelos y evaluación dejando un generador fuera.

Une las métricas y predicciones que dejan src.baseline, src.cnn y src.vit en una sola tabla
(resultados/comparacion.csv), elige el representante de cada familia por su AUC en validación y
ejecuta la evaluación dejando un generador fuera (LOGO, leave-one-generator-out) para los modelos
baratos: el mejor modelo base y los clasificadores sobre CLIP ViT-L/14 congelado.

En LOGO, para cada generador se entrena con el train de los otros tres y se evalúa con el test del
generador excluido. Los hiperparámetros se vuelven a buscar en cada pliegue con la misma validación
cruzada por grupos, así que ni el generador excluido ni el conjunto de prueba intervienen en el ajuste.
Como la partición es por foto real, ninguna foto del test aparece en el entrenamiento.

Uso desde la raíz del repositorio:
    python -m src.comparacion               # une resultados y corre LOGO si no está en caché
    python -m src.comparacion --sin-logo    # solo une los resultados
    python -m src.comparacion --recalcular  # vuelve a correr LOGO aunque exista la caché
"""
import argparse
import time

import numpy as np
import pandas as pd

from src.config import GENERATORS, PROCESSED_DIR
from src.evaluacion import RESULTADOS_DIR, evaluar

# Archivo de resultados de cada script y la familia de modelos a la que pertenece
FAMILIAS = {'baseline': 'Modelo base', 'cnn': 'CNN', 'vit': 'ViT Nivel A', 'vit_ft': 'ViT Nivel B'}

NOMBRES = {'xgboost': 'XGBoost', 'random_forest': 'Random Forest', 'svm_rbf': 'SVM-RBF',
           'resnet50': 'ResNet-50',
           'dinov2_vits14_logistica': 'DINOv2 ViT-S/14 + LR', 'dinov2_vits14_mlp': 'DINOv2 ViT-S/14 + MLP',
           'clip_vitb16_logistica': 'CLIP ViT-B/16 + LR', 'clip_vitb16_mlp': 'CLIP ViT-B/16 + MLP',
           'clip_vitl14_logistica': 'CLIP ViT-L/14 + LR', 'clip_vitl14_mlp': 'CLIP ViT-L/14 + MLP',
           'vit_small_ft': 'ViT-Small (fine-tuning)'}

# Modelos que se evalúan dejando un generador fuera (los que no necesitan GPU para reentrenarse)
MODELOS_LOGO = ['svm_rbf', 'clip_vitl14_logistica', 'clip_vitl14_mlp']


def unir_resultados(carpeta = RESULTADOS_DIR):
    """
    Función que junta las métricas, las métricas por generador y las predicciones de todos los modelos

    inputs:
    --------
        carpeta (pathlib.Path): Carpeta con los CSV que dejan los scripts de entrenamiento

    outputs:
    --------
        pandas.DataFrame: Métricas por modelo y conjunto, con la familia
        pandas.DataFrame: Métricas por modelo, conjunto y generador, con la familia
        pandas.DataFrame: Predicciones de todos los modelos, con la familia
    """
    generales, por_generador, predicciones = [], [], []
    for archivo, familia in FAMILIAS.items():
        if not (carpeta / f'{archivo}.csv').exists():
            print(f'Aviso: falta resultados/{archivo}.csv, se omite la familia {familia}')
            continue
        for lista, nombre in [(generales, f'{archivo}.csv'), (por_generador, f'{archivo}_por_generador.csv'),
                              (predicciones, f'predicciones_{archivo}.csv')]:
            tabla = pd.read_csv(carpeta / nombre)
            tabla.insert(0, 'familia', familia)
            lista.append(tabla)
    return (pd.concat(generales, ignore_index = True), pd.concat(por_generador, ignore_index = True),
            pd.concat(predicciones, ignore_index = True))


def elegir_representantes(generales):
    """
    Función que elige el mejor modelo de cada familia según su AUC en validación, nunca en prueba

    inputs:
    --------
        generales (pandas.DataFrame): Primera salida de unir_resultados

    outputs:
    --------
        list: Nombre del modelo representante de cada familia, en el orden de FAMILIAS
    """
    validacion = generales[generales['conjunto'] == 'val']
    return [validacion.loc[validacion[validacion['familia'] == familia]['auc_roc'].idxmax(), 'modelo']
            for familia in FAMILIAS.values() if familia in set(validacion['familia'])]


def cargar_matriz(modelo, particion):
    """
    Función que lee las características (modelo base) o los embeddings (ViT) de train y test de un modelo

    inputs:
    --------
        modelo (str): Nombre del modelo de MODELOS_LOGO
        particion (pandas.DataFrame): Partición leída con cargar_particion

    outputs:
    --------
        dict: Conjunto -> (X, filas de la partición) para train y test
    """
    datos = {}
    for conjunto in ['train', 'test']:
        filas = particion[particion['conjunto'] == conjunto].reset_index(drop = True)
        if modelo in ['xgboost', 'random_forest', 'svm_rbf']:
            from src.caracteristicas import calcular_caracteristicas
            X = calcular_caracteristicas(particion, conjunto)
        else:
            extractor = modelo.rsplit('_', 1)[0]
            X = np.load(PROCESSED_DIR / f'emb_{extractor}_{conjunto}.npy')
        if len(X) != len(filas):
            raise ValueError(f'{modelo} {conjunto}: {len(X)} filas en la caché y {len(filas)} en la partición')
        datos[conjunto] = (X, filas)
    return datos


def definir_busqueda(modelo, pliegues):
    """
    Función que devuelve la misma búsqueda de hiperparámetros que se usó con la partición completa

    inputs:
    --------
        modelo (str): Nombre del modelo de MODELOS_LOGO
        pliegues (list): Pliegues de validación cruzada por grupos

    outputs:
    --------
        sklearn.model_selection.BaseSearchCV: Búsqueda sin ajustar
    """
    if modelo in ['xgboost', 'random_forest', 'svm_rbf']:
        from src.baseline import definir_busquedas
        return definir_busquedas(pliegues)[modelo]
    from src.vit import definir_clasificadores
    return definir_clasificadores(pliegues)[modelo.rsplit('_', 1)[1]]


def dejar_generador_fuera(particion, predicciones, modelos = MODELOS_LOGO, recalcular = False, trabajos = -1):
    """
    Función que entrena cada modelo con tres generadores y lo evalúa en el test del cuarto

    Cada pliegue (modelo, generador excluido) se guarda en data/processed/logo/ en cuanto termina,
    de modo que si el proceso se interrumpe se retoma desde el último pliegue completo.

    inputs:
    --------
        particion (pandas.DataFrame): Partición leída con cargar_particion
        predicciones (pandas.DataFrame): Predicciones de unir_resultados, para la referencia con los cuatro generadores
        modelos (list): Modelos que se evalúan
        recalcular (bool): True para ignorar los pliegues guardados
        trabajos (int): Procesos en paralelo de la búsqueda de hiperparámetros (-1 usa todos los núcleos)

    outputs:
    --------
        pandas.DataFrame: Una fila por modelo y generador excluido con las métricas fuera y el AUC de referencia
        pandas.DataFrame: Probabilidades de cada imagen del generador excluido
    """
    from src.baseline import pliegues_por_grupo

    carpeta = PROCESSED_DIR / 'logo'
    carpeta.mkdir(parents = True, exist_ok = True)
    filas_logo, tablas_prob = [], []
    for modelo in modelos:
        datos = None
        for generador in GENERATORS:
            archivo = carpeta / f'{modelo}_sin_{generador}.csv'
            if archivo.exists() and not recalcular:
                tabla = pd.read_csv(archivo)
            else:
                if datos is None:
                    datos = cargar_matriz(modelo, particion)
                X_train, filas_train = datos['train']
                X_test, filas_test = datos['test']
                inicio = time.time()
                dentro = (filas_train['generador'] != generador).to_numpy()
                fuera = (filas_test['generador'] == generador).to_numpy()
                sub_train = filas_train[dentro].reset_index(drop = True)
                busqueda = definir_busqueda(modelo, pliegues_por_grupo(sub_train)).set_params(n_jobs = trabajos)
                busqueda.fit(X_train[dentro], sub_train['label'].to_numpy())
                tabla = filas_test.loc[fuera, ['ruta', 'generador', 'clase', 'label']].copy()
                tabla['modelo'] = modelo
                tabla['prob_fake'] = busqueda.predict_proba(X_test[fuera])[:, 1]
                tabla['auc_cv'], tabla['segundos'] = busqueda.best_score_, time.time() - inicio
                tabla.to_csv(archivo, index = False)

            referencia = predicciones[(predicciones['modelo'] == modelo) & (predicciones['conjunto'] == 'test')
                                      & (predicciones['generador'] == generador)]
            filas_logo.append({'modelo': modelo, 'generador_fuera': generador, 'n': len(tabla),
                               **evaluar(tabla['label'], tabla['prob_fake']),
                               'auc_con_los_cuatro': evaluar(referencia['label'], referencia['prob_fake'])['auc_roc'],
                               'auc_cv': tabla['auc_cv'].iloc[0], 'segundos': tabla['segundos'].iloc[0]})
            tablas_prob.append(tabla.drop(columns = ['auc_cv', 'segundos']))
            print(f'{modelo} sin {generador}: AUC {filas_logo[-1]["auc_roc"]:.4f} '
                  f'(con los cuatro {filas_logo[-1]["auc_con_los_cuatro"]:.4f}) en {filas_logo[-1]["segundos"]:.0f} s')
    return pd.DataFrame(filas_logo), pd.concat(tablas_prob, ignore_index = True)


def ejecutar(recalcular = False, sin_logo = False, trabajos = -1):
    """
    Función que guarda la tabla comparativa de todos los modelos y la evaluación dejando un generador fuera

    inputs:
    --------
        recalcular (bool): True para volver a correr LOGO aunque exista la caché
        sin_logo (bool): True para solo unir los resultados
        trabajos (int): Procesos en paralelo de la búsqueda de hiperparámetros de LOGO (-1 = todos)

    outputs:
    --------
        pandas.DataFrame: Métricas de todos los modelos por conjunto
        pandas.DataFrame: Métricas dejando un generador fuera, o None si no se corrió
    """
    generales, por_generador, predicciones = unir_resultados()
    generales.to_csv(RESULTADOS_DIR / 'comparacion.csv', index = False)
    por_generador.to_csv(RESULTADOS_DIR / 'comparacion_por_generador.csv', index = False)
    representantes = elegir_representantes(generales)
    print('Representantes elegidos por AUC en validación:', ', '.join(NOMBRES.get(m, m) for m in representantes))

    tabla = generales[generales['conjunto'].isin(['train', 'test'])].pivot_table(
        index = ['familia', 'modelo'], columns = 'conjunto', values = ['accuracy', 'f1_macro', 'auc_roc'], sort = False)
    print(tabla.round(4).to_string())

    archivo_logo = RESULTADOS_DIR / 'logo.csv'
    if sin_logo:
        return generales, None
    if archivo_logo.exists() and not recalcular:
        print('\nLOGO ya está en caché (usa --recalcular para repetirlo)')
        logo = pd.read_csv(archivo_logo)
    else:
        from src.datos import cargar_particion
        inicio = time.time()
        logo, prob_logo = dejar_generador_fuera(cargar_particion(), predicciones, recalcular = recalcular,
                                                trabajos = trabajos)
        logo.to_csv(archivo_logo, index = False)
        prob_logo.to_csv(RESULTADOS_DIR / 'predicciones_logo.csv', index = False)
        print(f'LOGO terminado en {(time.time() - inicio) / 60:.1f} min')
    print(logo.pivot(index = 'modelo', columns = 'generador_fuera', values = 'auc_roc').round(4).to_string())
    return generales, logo


def main():
    """
    Función que guarda la tabla comparativa de todos los modelos y la evaluación dejando un generador fuera

    inputs:
    --------
        Ninguno, lee --recalcular, --sin-logo y --trabajos de la línea de comandos

    outputs:
    --------
        None
    """
    parser = argparse.ArgumentParser(description = 'Compara todos los modelos y evalúa dejando un generador fuera')
    parser.add_argument('--recalcular', action = 'store_true', help = 'Vuelve a correr LOGO aunque exista la caché')
    parser.add_argument('--sin-logo', action = 'store_true', help = 'Solo une los resultados, sin LOGO')
    parser.add_argument('--trabajos', type = int, default = -1, help = 'Procesos en paralelo de la búsqueda (-1 = todos)')
    args = parser.parse_args()
    ejecutar(args.recalcular, args.sin_logo, args.trabajos)


if __name__ == '__main__':
    main()
