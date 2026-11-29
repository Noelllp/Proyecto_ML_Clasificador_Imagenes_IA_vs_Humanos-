"""Métricas y gráficas comunes para evaluar todos los modelos de la misma forma.

Las métricas obligatorias del proyecto son Accuracy, Precision, Recall, F1 (macro y ponderado)
y AUC-ROC, y las gráficas obligatorias son la matriz de confusión normalizada y las curvas ROC
y Precision-Recall. La clase positiva siempre es fake (label = 1).
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score, roc_curve, average_precision_score)

from src.config import PROJECT_ROOT

RESULTADOS_DIR = PROJECT_ROOT / 'resultados'
METRICAS = ['accuracy', 'precision', 'recall', 'f1_macro', 'f1_ponderado', 'auc_roc']
ETIQUETAS = ['real', 'fake']


def evaluar(y_real, y_prob, umbral = 0.5):
    """
    Función que calcula las métricas obligatorias a partir de las probabilidades de la clase fake

    inputs:
    --------
        y_real (array): Etiquetas verdaderas (0 = real, 1 = fake)
        y_prob (array): Probabilidad estimada de que cada imagen sea fake
        umbral (float): Probabilidad a partir de la cual se predice fake

    outputs:
    --------
        dict: Accuracy, Precision, Recall, F1 macro, F1 ponderado y AUC-ROC
    """
    y_real = np.asarray(y_real)
    y_pred = (np.asarray(y_prob) >= umbral).astype(int)
    return {'accuracy': accuracy_score(y_real, y_pred),
            'precision': precision_score(y_real, y_pred, zero_division = 0),
            'recall': recall_score(y_real, y_pred, zero_division = 0),
            'f1_macro': f1_score(y_real, y_pred, average = 'macro'),
            'f1_ponderado': f1_score(y_real, y_pred, average = 'weighted'),
            'auc_roc': roc_auc_score(y_real, y_prob) if len(np.unique(y_real)) == 2 else np.nan}


def metricas_por_grupo(y_real, y_prob, grupos, umbral = 0.5):
    """
    Función que calcula las métricas obligatorias por separado para cada valor de una columna, por ejemplo el generador

    inputs:
    --------
        y_real (array): Etiquetas verdaderas
        y_prob (array): Probabilidad estimada de la clase fake
        grupos (array): Valor del grupo de cada imagen
        umbral (float): Probabilidad a partir de la cual se predice fake

    outputs:
    --------
        pandas.DataFrame: Una fila por grupo con n y las métricas
    """
    y_real, y_prob, grupos = np.asarray(y_real), np.asarray(y_prob), np.asarray(grupos)
    filas = []
    for g in pd.unique(grupos):
        mascara = grupos == g
        filas.append({'grupo': g, 'n': int(mascara.sum()), **evaluar(y_real[mascara], y_prob[mascara], umbral)})
    return pd.DataFrame(filas).set_index('grupo')


def resumir_metricas(predicciones):
    """
    Función que calcula las métricas obligatorias por modelo y conjunto, y por generador en test y prueba_extra

    inputs:
    --------
        predicciones (pandas.DataFrame): Salida de predecir

    outputs:
    --------
        pandas.DataFrame: Métricas por modelo y conjunto
        pandas.DataFrame: Métricas por modelo, conjunto y generador
    """
    generales, por_generador = [], []
    for (modelo, conjunto), tabla in predicciones.groupby(['modelo', 'conjunto'], sort = False):
        generales.append({'modelo': modelo, 'conjunto': conjunto, 'n': len(tabla), **evaluar(tabla['label'], tabla['prob_fake'])})
        if conjunto in ['test', 'prueba_extra']:
            metricas = metricas_por_grupo(tabla['label'], tabla['prob_fake'], tabla['generador']).reset_index(names = 'generador')
            metricas.insert(0, 'conjunto', conjunto)
            metricas.insert(0, 'modelo', modelo)
            por_generador.append(metricas)
    return pd.DataFrame(generales), pd.concat(por_generador, ignore_index = True)


def graficar_matrices_confusion(predicciones, titulo = '', umbral = 0.5):
    """
    Función que dibuja la matriz de confusión normalizada por fila de varios modelos lado a lado

    inputs:
    --------
        predicciones (dict): Nombre del modelo -> (y_real, y_prob)
        titulo (str): Título general de la figura
        umbral (float): Probabilidad a partir de la cual se predice fake

    outputs:
    --------
        matplotlib.figure.Figure: La figura creada
    """
    fig = plt.figure(figsize = (5 * len(predicciones), 4.3))
    for k, (nombre, (y_real, y_prob)) in enumerate(predicciones.items()):
        matriz = confusion_matrix(y_real, (np.asarray(y_prob) >= umbral).astype(int), normalize = 'true')
        plt.subplot(1, len(predicciones), k + 1)
        sns.heatmap(matriz, annot = True, fmt = '.3f', cmap = 'Blues', vmin = 0, vmax = 1, cbar = False,
                    xticklabels = ETIQUETAS, yticklabels = ETIQUETAS)
        plt.xlabel('Predicción')
        plt.ylabel('Clase real')
        plt.title(nombre)
    plt.suptitle(titulo)
    plt.tight_layout()
    return fig


def errores_mas_confiados(predicciones, n = 6, umbral = 0.5):
    """
    Función que encuentra los falsos positivos y falsos negativos en los que el modelo estaba más seguro

    inputs:
    --------
        predicciones (pandas.DataFrame): Predicciones de un solo modelo con label y prob_fake
        n (int): Número de errores de cada tipo
        umbral (float): Probabilidad a partir de la cual se predice fake

    outputs:
    --------
        pandas.DataFrame: Falsos positivos (reales con la prob_fake más alta) seguidos de falsos negativos (falsas con la más baja)
    """
    falsos_positivos = predicciones[(predicciones['label'] == 0) & (predicciones['prob_fake'] >= umbral)]
    falsos_negativos = predicciones[(predicciones['label'] == 1) & (predicciones['prob_fake'] < umbral)]
    falsos_positivos = falsos_positivos.nlargest(n, 'prob_fake').assign(error = 'Falso positivo')
    falsos_negativos = falsos_negativos.nsmallest(n, 'prob_fake').assign(error = 'Falso negativo')
    return pd.concat([falsos_positivos, falsos_negativos], ignore_index = True)


def graficar_errores(errores, titulo = ''):
    """
    Función que muestra el recorte central de 224 de cada error, en una fila por tipo de error

    inputs:
    --------
        errores (pandas.DataFrame): Salida de errores_mas_confiados
        titulo (str): Título general de la figura

    outputs:
    --------
        matplotlib.figure.Figure: La figura creada
    """
    from src.transformaciones import transformar

    tipos = ['Falso positivo', 'Falso negativo']
    columnas = max(1, errores['error'].value_counts().max())
    fig = plt.figure(figsize = (2.6 * columnas, 6.2))
    for fila, tipo in enumerate(tipos):
        for k, (_, error) in enumerate(errores[errores['error'] == tipo].iterrows()):
            plt.subplot(2, columnas, fila * columnas + k + 1)
            plt.imshow(transformar(error['ruta']))
            plt.title(f'{error["generador"]} · {error["clase"]}\nP(fake) = {error["prob_fake"]:.3f}', fontsize = 9)
            plt.xticks([])
            plt.yticks([])
            if k == 0:
                plt.ylabel(tipo, fontsize = 11)
    plt.suptitle(titulo)
    plt.tight_layout()
    return fig


def graficar_roc_pr(predicciones, titulo = ''):
    """
    Función que dibuja las curvas ROC y Precision-Recall de varios modelos superpuestas

    inputs:
    --------
        predicciones (dict): Nombre del modelo -> (y_real, y_prob)
        titulo (str): Título general de la figura

    outputs:
    --------
        matplotlib.figure.Figure: La figura creada
    """
    fig = plt.figure(figsize = (13, 5))
    plt.subplot(1, 2, 1)
    for nombre, (y_real, y_prob) in predicciones.items():
        fpr, tpr, _ = roc_curve(y_real, y_prob)
        plt.plot(fpr, tpr, label = f'{nombre} (AUC = {roc_auc_score(y_real, y_prob):.3f})')
    plt.plot([0, 1], [0, 1], color = 'gray', linestyle = '--', linewidth = 1)
    plt.xlabel('Tasa de falsos positivos')
    plt.ylabel('Tasa de verdaderos positivos')
    plt.title('Curva ROC')
    plt.legend(loc = 'lower right')

    plt.subplot(1, 2, 2)
    for nombre, (y_real, y_prob) in predicciones.items():
        precision, recall, _ = precision_recall_curve(y_real, y_prob)
        plt.plot(recall, precision, label = f'{nombre} (AP = {average_precision_score(y_real, y_prob):.3f})')
    plt.axhline(np.mean(next(iter(predicciones.values()))[0]), color = 'gray', linestyle = '--', linewidth = 1)
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Curva Precision-Recall')
    plt.legend(loc = 'lower left')
    plt.suptitle(titulo)
    plt.tight_layout()
    return fig
