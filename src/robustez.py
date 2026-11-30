"""Auditoría de fugas de datos y prueba de robustez de los modelos ya entrenados.

La auditoría revisa que ningún grupo, pareja o imagen (exacta o casi idéntica) cruce entre conjuntos
y mide cuánto se puede predecir la clase solo con los metadatos del archivo. La prueba de robustez
aplica la misma perturbación a reales y falsas del conjunto de prueba (recompresión JPEG, reescalado
y desenfoque) y vuelve a evaluar los modelos sin reentrenarlos. También se revisa qué predicen los
modelos para las pocas reales que conservan su resolución original y no pasaron por el reescalado a 512.

Uso desde la raíz del repositorio (la prueba de robustez necesita la GPU):
    python -m src.robustez               # calcula lo que falte y guarda los CSV
    python -m src.robustez --recalcular  # ignora las cachés
"""
import argparse
import io
import time

import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from PIL import Image, ImageFilter
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold, cross_val_score

from src.config import DATA_DIR, MODELS_DIR, PROCESSED_DIR, SEED
from src.evaluacion import RESULTADOS_DIR, evaluar
from src.transformaciones import abrir_imagen, normalizar, recorte_central

PERTURBACIONES = ['original', 'jpeg75', 'reescalado', 'desenfoque']
CONJUNTOS_PRINCIPALES = ['train', 'val', 'test']
MODELOS_ROBUSTEZ = ['svm_rbf', 'resnet50', 'clip_vitl14_logistica', 'clip_vitl14_mlp', 'vit_small_ft']
UMBRAL_CASI_DUPLICADO = 20  # bits distintos de 256 en el hash perceptual


def cargar_tablas():
    """
    Función que une la partición con el manifiesto y los metadatos de cada imagen

    inputs:
    --------
        Ninguno, lee los CSV de data/processed

    outputs:
    --------
        pandas.DataFrame: Una fila por imagen de la partición con formato, resolución, modo, peso, md5 y tabla de cuantización
    """
    particion = pd.read_csv(PROCESSED_DIR / 'particion.csv')
    manifiesto = pd.read_csv(PROCESSED_DIR / 'manifiesto.csv')
    metadatos = pd.read_csv(PROCESSED_DIR / 'metadatos_imagenes.csv')[['md5', 'tabla_q_media']].drop_duplicates('md5')
    columnas = ['ruta', 'formato', 'resolucion', 'modo', 'peso_kb', 'md5']
    tabla = particion.merge(manifiesto[columnas], on = 'ruta', how = 'left').merge(metadatos, on = 'md5', how = 'left')
    assert len(tabla) == len(particion)
    return tabla


def hash_perceptual(ruta, lado = 16):
    """
    Función que calcula un hash por diferencias de la imagen completa en gris, robusto a reescalado y recompresión

    inputs:
    --------
        ruta (str): Ruta relativa de la imagen dentro de la carpeta del dataset
        lado (int): Lado de la cuadrícula, el hash tiene lado × lado bits

    outputs:
    --------
        numpy.ndarray: Arreglo de lado × lado bits empaquetados en bytes
    """
    with Image.open(DATA_DIR / ruta) as img:
        gris = np.asarray(img.convert('L').resize((lado + 1, lado), Image.Resampling.BILINEAR), dtype = np.int16)
    return np.packbits((gris[:, 1:] > gris[:, :-1]).ravel())


def buscar_casi_duplicados(tabla, recalcular = False):
    """
    Función que busca parejas de imágenes casi idénticas según la distancia de Hamming entre sus hashes perceptuales

    inputs:
    --------
        tabla (pandas.DataFrame): Imágenes de la partición principal
        recalcular (bool): True para ignorar la caché de hashes

    outputs:
    --------
        pandas.DataFrame: Parejas con distancia menor o igual a UMBRAL_CASI_DUPLICADO, su conjunto, clase y si son del mismo grupo
    """
    archivo = PROCESSED_DIR / 'hash_perceptual.npy'
    if archivo.exists() and not recalcular and len(np.load(archivo)) == len(tabla):
        hashes = np.load(archivo)
    else:
        hashes = np.stack(Parallel(n_jobs = 8, batch_size = 64)(delayed(hash_perceptual)(r) for r in tabla['ruta']))
        np.save(archivo, hashes)
    bits = np.unpackbits(hashes, axis = 1).astype(np.float32)
    distancia = bits @ (1 - bits).T + (1 - bits) @ bits.T
    i, j = np.where(np.triu(distancia <= UMBRAL_CASI_DUPLICADO, k = 1))
    return pd.DataFrame({'ruta_a': tabla['ruta'].values[i], 'ruta_b': tabla['ruta'].values[j],
                         'distancia': distancia[i, j].astype(int),
                         'conjunto_a': tabla['conjunto'].values[i], 'conjunto_b': tabla['conjunto'].values[j],
                         'clase_a': tabla['clase'].values[i], 'clase_b': tabla['clase'].values[j],
                         'mismo_grupo': tabla['grupo'].values[i] == tabla['grupo'].values[j]})


def auc_metadatos(tabla):
    """
    Función que mide qué tan bien se predice la clase solo con los metadatos del archivo, sin mirar la imagen

    inputs:
    --------
        tabla (pandas.DataFrame): Imágenes de la partición principal

    outputs:
    --------
        dict: Combinación de metadatos -> AUC medio en validación cruzada por grupos
    """
    X = pd.get_dummies(tabla[['peso_kb', 'tabla_q_media', 'formato', 'modo']].fillna(-1),
                       columns = ['formato', 'modo']).astype(float)
    estrato = tabla['generador'] + '_' + tabla['clase']
    pliegues = list(StratifiedGroupKFold(5, shuffle = True, random_state = SEED).split(X, estrato, tabla['grupo']))
    combinaciones = {'peso, cuantización, formato y modo': list(X.columns),
                     'cuantización, formato y modo': [c for c in X.columns if c != 'peso_kb'],
                     'solo el peso': ['peso_kb']}
    bosque = RandomForestClassifier(300, min_samples_leaf = 5, random_state = SEED, n_jobs = 8)
    return {nombre: cross_val_score(bosque, X[columnas], tabla['label'], cv = pliegues, scoring = 'roc_auc').mean()
            for nombre, columnas in combinaciones.items()}


def auditar_fugas(recalcular = False):
    """
    Función que ejecuta todas las revisiones de fugas sobre la partición principal

    inputs:
    --------
        recalcular (bool): True para recalcular los hashes perceptuales

    outputs:
    --------
        pandas.DataFrame: Una fila por revisión con su resultado
        pandas.DataFrame: Casi duplicados encontrados
    """
    tabla = cargar_tablas()
    principal = tabla[tabla['conjunto'].isin(CONJUNTOS_PRINCIPALES)].reset_index(drop = True)
    md5 = principal.groupby('md5').agg(n = ('ruta', 'size'), conjuntos = ('conjunto', 'nunique'))
    casi = buscar_casi_duplicados(principal, recalcular)
    cruzados = casi[casi['conjunto_a'] != casi['conjunto_b']]
    revisiones = [
        ('Grupos (foto real) en más de un conjunto', (principal.groupby('grupo')['conjunto'].nunique() > 1).sum()),
        ('Parejas real/fake separadas en conjuntos distintos', (principal.groupby('id_pareja')['conjunto'].nunique() > 1).sum()),
        ('Archivos idénticos (MD5) en más de un conjunto', (md5['conjuntos'] > 1).sum()),
        ('Casi duplicados en conjuntos distintos', len(cruzados)),
        ('Casi duplicados en conjuntos distintos y de la misma clase', (cruzados['clase_a'] == cruzados['clase_b']).sum()),
        ('Falsas en PNG o WEBP (todas las reales son JPEG)', ((principal['label'] == 1) & (principal['formato'] != 'JPEG')).sum()),
        ('Reales que no son de 512×512 (ninguna falsa lo es)', ((principal['label'] == 0) & (principal['resolucion'] != '512x512')).sum()),
    ]
    revisiones += [(f'AUC de un bosque con metadatos ({nombre})', round(auc, 4)) for nombre, auc in auc_metadatos(principal).items()]
    return pd.DataFrame(revisiones, columns = ['revision', 'resultado']), casi


def cargar_perturbada(ruta, perturbacion):
    """
    Función que abre una imagen con la transformación de evaluación y le aplica una perturbación

    inputs:
    --------
        ruta (str): Ruta relativa de la imagen dentro de la carpeta del dataset
        perturbacion (str): 'original', 'jpeg75' (recompresión con calidad 75), 'reescalado' (recorte de 256 reducido a 224) o 'desenfoque' (gaussiano de radio 1)

    outputs:
    --------
        numpy.ndarray: Recorte uint8 de forma (224, 224, 3)
    """
    img = abrir_imagen(ruta)
    if perturbacion == 'reescalado':
        recorte = recorte_central(img, 256).resize((224, 224), Image.Resampling.BICUBIC)
    else:
        recorte = recorte_central(img, 224)
    if perturbacion == 'jpeg75':
        buffer = io.BytesIO()
        recorte.save(buffer, format = 'JPEG', quality = 75)
        buffer.seek(0)
        recorte = Image.open(buffer).convert('RGB')
    elif perturbacion == 'desenfoque':
        recorte = recorte.filter(ImageFilter.GaussianBlur(1))
    return np.asarray(recorte, dtype = np.uint8)


def caracteristicas_perturbadas(ruta, perturbacion):
    """
    Función que calcula las características del modelo base sobre la imagen perturbada

    inputs:
    --------
        ruta (str): Ruta relativa de la imagen
        perturbacion (str): Una de PERTURBACIONES

    outputs:
    --------
        numpy.ndarray: Vector de características
    """
    from src.caracteristicas import extraer_caracteristicas
    return extraer_caracteristicas(cargar_perturbada(ruta, perturbacion))


def crear_dataset_perturbado(rutas, perturbacion, estadisticas):
    """
    Función que arma un Dataset de PyTorch que entrega las imágenes perturbadas y normalizadas

    inputs:
    --------
        rutas (list): Rutas relativas de las imágenes
        perturbacion (str): Una de PERTURBACIONES
        estadisticas (str): Familia de normalización del modelo

    outputs:
    --------
        torch.utils.data.Dataset: Dataset que devuelve (tensor, 0)
    """
    import torch
    from torch.utils.data import Dataset

    class DatasetPerturbado(Dataset):
        def __len__(self):
            return len(rutas)

        def __getitem__(self, i):
            return torch.from_numpy(normalizar(cargar_perturbada(rutas[i], perturbacion), estadisticas)), 0

    return DatasetPerturbado()


def salida_red(red, rutas, perturbacion, estadisticas, sigmoide):
    """
    Función que pasa las imágenes perturbadas por una red y devuelve su probabilidad de fake o su embedding

    inputs:
    --------
        red (torch.nn.Module): Red en la GPU y en modo evaluación
        rutas (list): Rutas relativas de las imágenes
        perturbacion (str): Una de PERTURBACIONES
        estadisticas (str): Familia de normalización
        sigmoide (bool): True para devolver probabilidades, False para devolver embeddings

    outputs:
    --------
        numpy.ndarray: Probabilidades (n,) o embeddings (n, dimensión)
    """
    import torch
    from torch.utils.data import DataLoader

    dispositivo = next(red.parameters()).device
    # num_workers = 0 porque el Dataset se define dentro de una función y no se puede enviar a otros procesos en Windows
    cargador = DataLoader(crear_dataset_perturbado(rutas, perturbacion, estadisticas), batch_size = 64, num_workers = 0)
    salidas = []
    with torch.no_grad():
        for x, _ in cargador:
            y = red(x.to(dispositivo)).float()
            salidas.append((torch.sigmoid(y).squeeze(1) if sigmoide else y).cpu().numpy())
    return np.concatenate(salidas)


def probar_robustez(recalcular = False):
    """
    Función que evalúa los modelos ya entrenados en el test con cada perturbación, igual para reales y falsas

    inputs:
    --------
        recalcular (bool): True para ignorar la caché de predicciones

    outputs:
    --------
        pandas.DataFrame: Probabilidad de fake de cada imagen del test por perturbación y modelo
    """
    archivo = RESULTADOS_DIR / 'predicciones_robustez.csv'
    if archivo.exists() and not recalcular:
        return pd.read_csv(archivo)

    from src.modelos_profundos import ARQUITECTURAS, EXTRACTORES, ExtractorCongelado, cargar_modelo
    tabla = cargar_tablas()
    test = tabla[tabla['conjunto'] == 'test'].reset_index(drop = True)
    rutas = test['ruta'].tolist()
    redes = {'resnet50': (cargar_modelo(MODELS_DIR / 'cnn_resnet50.pt')[0], 'resnet50'),
             'vit_small_ft': (cargar_modelo(MODELS_DIR / 'vit_small_ft.pt')[0], 'vit_small')}
    dispositivo = next(redes['resnet50'][0].parameters()).device
    clip = ExtractorCongelado('clip_vitl14').to(dispositivo).eval()
    cabezas = {c: joblib.load(MODELS_DIR / f'vit_clip_vitl14_{c}.joblib')['modelo'] for c in ['logistica', 'mlp']}
    svm = joblib.load(MODELS_DIR / 'baseline_svm_rbf.joblib')['modelo']

    tablas = []
    for perturbacion in PERTURBACIONES:
        inicio = time.time()
        prob = {nombre: salida_red(red, rutas, perturbacion, ARQUITECTURAS[arq]['estadisticas'], True)
                for nombre, (red, arq) in redes.items()}
        embeddings = salida_red(clip, rutas, perturbacion, EXTRACTORES['clip_vitl14']['estadisticas'], False)
        prob.update({f'clip_vitl14_{c}': cabeza.predict_proba(embeddings)[:, 1] for c, cabeza in cabezas.items()})
        X = np.stack(Parallel(n_jobs = 8, batch_size = 32)(delayed(caracteristicas_perturbadas)(r, perturbacion) for r in rutas))
        prob['svm_rbf'] = svm.predict_proba(X)[:, 1]
        for modelo in MODELOS_ROBUSTEZ:
            parte = test[['ruta', 'generador', 'clase', 'label', 'formato', 'resolucion']].copy()
            parte['perturbacion'], parte['modelo'], parte['prob_fake'] = perturbacion, modelo, prob[modelo]
            tablas.append(parte)
        print(f'{perturbacion}: {time.time() - inicio:.0f} s')
    predicciones = pd.concat(tablas, ignore_index = True)
    predicciones.to_csv(archivo, index = False)
    return predicciones


def resumir_robustez(predicciones):
    """
    Función que calcula las métricas de cada modelo con cada perturbación

    inputs:
    --------
        predicciones (pandas.DataFrame): Salida de probar_robustez

    outputs:
    --------
        pandas.DataFrame: Una fila por perturbación y modelo con AUC, accuracy, recall de falsas y tasa de reales bien clasificadas
    """
    filas = []
    for (perturbacion, modelo), tabla in predicciones.groupby(['perturbacion', 'modelo'], sort = False):
        metricas = evaluar(tabla['label'], tabla['prob_fake'])
        reales = tabla['label'] == 0
        filas.append({'perturbacion': perturbacion, 'modelo': modelo, 'auc_roc': metricas['auc_roc'],
                      'accuracy': metricas['accuracy'], 'recall_fake': metricas['recall'],
                      'aciertos_real': (tabla.loc[reales, 'prob_fake'] < 0.5).mean()})
    return pd.DataFrame(filas)


def revisar_reales_nativas(carpeta = RESULTADOS_DIR):
    """
    Función que compara cómo clasifican los modelos las reales reescaladas a 512 contra las que conservan su resolución original

    inputs:
    --------
        carpeta (pathlib.Path): Carpeta con las predicciones de cada script de entrenamiento

    outputs:
    --------
        pandas.DataFrame: Por modelo, conjunto y tipo de real, el número de imágenes y el porcentaje clasificado como fake
    """
    from src.comparacion import FAMILIAS
    resoluciones = pd.read_csv(PROCESSED_DIR / 'manifiesto.csv')[['ruta', 'resolucion']]
    predicciones = pd.concat([pd.read_csv(carpeta / f'predicciones_{archivo}.csv') for archivo in FAMILIAS
                              if (carpeta / f'predicciones_{archivo}.csv').exists()])
    reales = predicciones[(predicciones['label'] == 0) & predicciones['modelo'].isin(MODELOS_ROBUSTEZ)
                          & predicciones['conjunto'].isin(CONJUNTOS_PRINCIPALES)].merge(resoluciones, on = 'ruta')
    reales['tipo_real'] = np.where(reales['resolucion'] == '512x512', 'reescalada a 512', 'resolución original')
    reales['evaluacion'] = np.where(reales['conjunto'] == 'train', 'train', 'val y test')
    reales['clasificada_fake'] = reales['prob_fake'] >= 0.5
    return (reales.groupby(['modelo', 'evaluacion', 'tipo_real'])
            .agg(n = ('clasificada_fake', 'size'), pct_fake = ('clasificada_fake', 'mean'), prob_media = ('prob_fake', 'mean'))
            .reset_index())


def ejecutar(recalcular = False):
    """
    Función que ejecuta la auditoría de fugas, la prueba de robustez y la revisión de reales nativas y guarda sus CSV

    inputs:
    --------
        recalcular (bool): True para ignorar las cachés de hashes y predicciones

    outputs:
    --------
        pandas.DataFrame: Resultado de cada revisión de fugas
        pandas.DataFrame: Métricas por perturbación y modelo
    """
    pd.set_option('display.width', 200)
    auditoria, casi = auditar_fugas(recalcular)
    auditoria.to_csv(RESULTADOS_DIR / 'auditoria_fugas.csv', index = False)
    casi.to_csv(RESULTADOS_DIR / 'casi_duplicados.csv', index = False)
    print(auditoria.to_string(index = False))

    resumen = resumir_robustez(probar_robustez(recalcular))
    resumen.to_csv(RESULTADOS_DIR / 'robustez.csv', index = False)
    print('\nAUC por perturbación')
    print(resumen.pivot(index = 'modelo', columns = 'perturbacion', values = 'auc_roc')[PERTURBACIONES].round(4).to_string())

    nativas = revisar_reales_nativas()
    nativas.to_csv(RESULTADOS_DIR / 'reales_nativas.csv', index = False)
    print('\nPorcentaje de reales clasificadas como fake')
    print(nativas.pivot_table(index = 'modelo', columns = ['evaluacion', 'tipo_real'], values = 'pct_fake').round(3).to_string())
    return auditoria, resumen


def main():
    """
    Función que ejecuta la auditoría de fugas, la prueba de robustez y la revisión de reales nativas desde la terminal

    inputs:
    --------
        Ninguno, lee --recalcular de la línea de comandos

    outputs:
    --------
        None
    """
    parser = argparse.ArgumentParser(description = 'Auditoría de fugas y prueba de robustez')
    parser.add_argument('--recalcular', action = 'store_true', help = 'Ignora las cachés de hashes y predicciones')
    args = parser.parse_args()
    ejecutar(args.recalcular)


if __name__ == '__main__':
    main()
