"""Modelo base: características hechas a mano con XGBoost, Random Forest y SVM-RBF.

Los hiperparámetros se eligen con validación cruzada de 5 pliegues sobre train, agrupada por
foto real y estratificada por generador y clase, igual que la partición principal. El conjunto
de validación solo se usa para reportar y para la importancia por permutación, y el de prueba
nunca interviene en ninguna decisión.

Uso desde la terminal:
    python -m src.baseline              # entrena lo que falte y guarda las métricas
    python -m src.baseline --recalcular # ignora los modelos guardados
"""
import argparse
import time

import joblib
import numpy as np
import pandas as pd
from scipy.stats import loguniform, randint, uniform
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

from src.caracteristicas import calcular_caracteristicas
from src.config import MODELS_DIR, SEED
from src.datos import cargar_particion
from src.evaluacion import RESULTADOS_DIR, resumir_metricas

N_PLIEGUES_CV = 5
CONJUNTOS = ['train', 'val', 'test', 'prueba_extra']
MODELOS = ['xgboost', 'random_forest', 'svm_rbf']
NOMBRES_BONITOS = {'xgboost': 'XGBoost', 'random_forest': 'Random Forest', 'svm_rbf': 'SVM-RBF'}


def pliegues_por_grupo(train, n_pliegues = N_PLIEGUES_CV):
    """
    Función que arma los pliegues de validación cruzada sobre train, agrupados por foto real y estratificados por generador y clase

    inputs:
    --------
        train (pandas.DataFrame): Filas de la partición con conjunto == 'train'
        n_pliegues (int): Número de pliegues

    outputs:
    --------
        list: Pares (índices de ajuste, índices de validación) en posiciones de train
    """
    estrato = train['generador'] + '_' + train['clase']
    sgkf = StratifiedGroupKFold(n_splits = n_pliegues, shuffle = True, random_state = SEED)
    return list(sgkf.split(np.zeros(len(train)), estrato, train['grupo']))


def definir_busquedas(pliegues):
    """
    Función que define el estimador y el espacio de hiperparámetros de cada modelo

    inputs:
    --------
        pliegues (list): Pliegues de validación cruzada de pliegues_por_grupo

    outputs:
    --------
        dict: Nombre del modelo -> objeto de búsqueda de sklearn sin ajustar
    """
    comunes = {'cv': pliegues, 'scoring': 'roc_auc', 'n_jobs': -1, 'refit': True, 'return_train_score': True}
    xgboost = XGBClassifier(tree_method = 'hist', n_jobs = 1, random_state = SEED, eval_metric = 'logloss')
    espacio_xgboost = {'n_estimators': randint(200, 1000),
                       'max_depth': randint(3, 9),
                       'learning_rate': loguniform(0.01, 0.2),
                       'subsample': uniform(0.6, 0.4),
                       'colsample_bytree': uniform(0.4, 0.6),
                       'min_child_weight': randint(1, 10),
                       'reg_lambda': loguniform(0.1, 10)}

    bosque = RandomForestClassifier(n_jobs = 1, random_state = SEED)
    espacio_bosque = {'n_estimators': [300, 500, 800],
                      'max_depth': [None, 10, 20, 30],
                      'max_features': ['sqrt', 0.2, 0.4],
                      'min_samples_leaf': [1, 2, 5, 10]}

    # El SVM sí necesita escalar, y el escalador va dentro del Pipeline para ajustarse solo con cada pliegue de ajuste
    svm = Pipeline([('escalador', StandardScaler()), ('svm', SVC(kernel = 'rbf', probability = True, random_state = SEED))])
    malla_svm = {'svm__C': [0.3, 1, 3, 10, 30], 'svm__gamma': ['scale', 0.003, 0.01, 0.03]}

    return {'xgboost': RandomizedSearchCV(xgboost, espacio_xgboost, n_iter = 40, random_state = SEED, **comunes),
            'random_forest': RandomizedSearchCV(bosque, espacio_bosque, n_iter = 20, random_state = SEED, **comunes),
            'svm_rbf': GridSearchCV(svm, malla_svm, **comunes)}


def ajustar_modelos(X_train, y_train, pliegues, recalcular = False):
    """
    Función que busca los hiperparámetros de cada modelo y lo guarda, o lo lee si ya existe

    inputs:
    --------
        X_train (numpy.ndarray): Características de train
        y_train (numpy.ndarray): Etiquetas de train
        pliegues (list): Pliegues de validación cruzada
        recalcular (bool): True para ignorar los modelos guardados

    outputs:
    --------
        dict: Nombre del modelo -> dict con 'modelo', 'mejores_parametros', 'auc_cv', 'resultados_cv' y 'segundos'
    """
    MODELS_DIR.mkdir(parents = True, exist_ok = True)
    busquedas = definir_busquedas(pliegues)
    ajustados = {}
    for nombre in MODELOS:
        archivo = MODELS_DIR / f'baseline_{nombre}.joblib'
        if archivo.exists() and not recalcular:
            ajustados[nombre] = joblib.load(archivo)
            continue
        inicio = time.time()
        busqueda = busquedas[nombre].fit(X_train, y_train)
        ajustados[nombre] = {'modelo': busqueda.best_estimator_,
                             'mejores_parametros': busqueda.best_params_,
                             'auc_cv': busqueda.best_score_,
                             'resultados_cv': pd.DataFrame(busqueda.cv_results_),
                             'segundos': time.time() - inicio}
        joblib.dump(ajustados[nombre], archivo)
        print(f'{nombre}: AUC en validación cruzada {busqueda.best_score_:.4f} ({ajustados[nombre]["segundos"]:.0f} s)')
    return ajustados


def cargar_datos(recalcular = False):
    """
    Función que lee la partición y las características de los cuatro conjuntos

    inputs:
    --------
        recalcular (bool): True para recalcular las características

    outputs:
    --------
        pandas.DataFrame: Partición completa
        dict: Conjunto -> (X, y, filas de la partición)
    """
    particion = cargar_particion()
    datos = {}
    for conjunto in CONJUNTOS:
        filas = particion[particion['conjunto'] == conjunto].reset_index(drop = True)
        X = calcular_caracteristicas(particion, conjunto, recalcular = recalcular)
        datos[conjunto] = (X, filas['label'].to_numpy(), filas)
    return particion, datos


def predecir(ajustados, datos):
    """
    Función que calcula la probabilidad de fake de cada modelo en cada conjunto

    inputs:
    --------
        ajustados (dict): Salida de ajustar_modelos
        datos (dict): Salida de cargar_datos

    outputs:
    --------
        pandas.DataFrame: Una fila por imagen, conjunto y modelo con ruta, generador, label y prob_fake
    """
    tablas = []
    for nombre, info in ajustados.items():
        for conjunto, (X, y, filas) in datos.items():
            tabla = filas[['ruta', 'generador', 'clase', 'label', 'conjunto']].copy()
            tabla['modelo'] = nombre
            tabla['prob_fake'] = info['modelo'].predict_proba(X)[:, 1]
            tablas.append(tabla)
    return pd.concat(tablas, ignore_index = True)


def ejecutar(recalcular = False):
    """
    Función que entrena el modelo base completo (o lee los modelos guardados) y guarda sus métricas y predicciones

    inputs:
    --------
        recalcular (bool): True para ignorar las cachés de características y modelos

    outputs:
    --------
        pandas.DataFrame: Métricas por modelo y conjunto
    """
    _, datos = cargar_datos(recalcular = recalcular)
    X_train, y_train, filas_train = datos['train']
    ajustados = ajustar_modelos(X_train, y_train, pliegues_por_grupo(filas_train), recalcular = recalcular)

    predicciones = predecir(ajustados, datos)
    generales, por_generador = resumir_metricas(predicciones)
    RESULTADOS_DIR.mkdir(parents = True, exist_ok = True)
    generales.to_csv(RESULTADOS_DIR / 'baseline.csv', index = False)
    por_generador.to_csv(RESULTADOS_DIR / 'baseline_por_generador.csv', index = False)
    predicciones.to_csv(RESULTADOS_DIR / 'predicciones_baseline.csv', index = False)
    print(generales.round(4).to_string(index = False))
    return generales


def main():
    """
    Función que entrena el modelo base completo y guarda sus métricas y predicciones

    inputs:
    --------
        Ninguno, lee --recalcular de la línea de comandos

    outputs:
    --------
        None
    """
    parser = argparse.ArgumentParser(description = 'Entrena el modelo base con características hechas a mano')
    parser.add_argument('--recalcular', action = 'store_true', help = 'Ignora las cachés de características y modelos')
    args = parser.parse_args()
    ejecutar(recalcular = args.recalcular)


if __name__ == '__main__':
    main()
