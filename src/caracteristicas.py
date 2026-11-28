"""Características hechas a mano para el modelo base.

Todas se calculan sobre el recorte central de 224 que devuelve src.transformaciones.transformar,
de modo que el modelo base ve exactamente la misma imagen que la CNN y el ViT en evaluación.
Hay cuatro familias que salen directo del análisis exploratorio.
    1. Color (11): media y desviación de cada canal RGB, brillo, saturación y contraste.
    2. Textura (30): histograma de LBP uniforme en cada canal RGB.
    3. Espectro (32): perfil radial de la magnitud logarítmica de Fourier en 32 bandas.
    4. Residuo de ruido (4): estadísticas de la imagen menos su versión filtrada con la mediana.

Uso desde la terminal:
    python -m src.caracteristicas              # calcula lo que falte en la caché
    python -m src.caracteristicas --recalcular # ignora la caché
"""
import argparse

import numpy as np
from joblib import Parallel, delayed
from PIL import Image
from scipy.ndimage import median_filter
from scipy.stats import kurtosis
from skimage.feature import local_binary_pattern

from src.config import PROCESSED_DIR
from src.datos import N_HILOS, cargar_particion
from src.transformaciones import transformar

# Parámetros del LBP uniforme. Con 8 vecinos hay 10 códigos posibles (9 uniformes y 1 no uniforme)
LBP_VECINOS = 8
LBP_RADIO = 1
LBP_CODIGOS = LBP_VECINOS + 2

N_BANDAS = 32
CANALES = ['r', 'g', 'b']

NOMBRES_CARACTERISTICAS = (
    [f'color_media_{c}' for c in CANALES] + [f'color_desv_{c}' for c in CANALES]
    + ['color_brillo_media', 'color_brillo_desv', 'color_saturacion_media', 'color_saturacion_desv', 'color_contraste']
    + [f'lbp_{c}_{k}' for c in CANALES for k in range(LBP_CODIGOS)]
    + [f'espectro_banda_{k:02d}' for k in range(N_BANDAS)]
    + ['residuo_desv', 'residuo_media_abs', 'residuo_curtosis', 'residuo_autocorrelacion']
)
FAMILIAS = ['color', 'lbp', 'espectro', 'residuo']


def caracteristicas_color(rgb, hsv, gris):
    """
    Función que calcula estadísticas globales de color, brillo, saturación y contraste

    inputs:
    --------
        rgb (numpy.ndarray): Recorte RGB en [0, 1] de forma (alto, ancho, 3)
        hsv (numpy.ndarray): El mismo recorte en HSV en [0, 1]
        gris (numpy.ndarray): El mismo recorte en escala de grises en [0, 1]

    outputs:
    --------
        numpy.ndarray: Vector de 11 valores
    """
    return np.concatenate([rgb.mean(axis = (0, 1)), rgb.std(axis = (0, 1)),
                           [hsv[..., 2].mean(), hsv[..., 2].std(), hsv[..., 1].mean(), hsv[..., 1].std(), gris.std()]])


def caracteristicas_lbp(arreglo):
    """
    Función que calcula el histograma normalizado de LBP uniforme en cada canal RGB

    inputs:
    --------
        arreglo (numpy.ndarray): Recorte uint8 de forma (alto, ancho, 3)

    outputs:
    --------
        numpy.ndarray: Vector de 3 * LBP_CODIGOS valores, cada histograma suma 1
    """
    histogramas = []
    for canal in range(3):
        codigos = local_binary_pattern(arreglo[..., canal], LBP_VECINOS, LBP_RADIO, method = 'uniform')
        conteo = np.bincount(codigos.astype(int).ravel(), minlength = LBP_CODIGOS)
        histogramas.append(conteo / conteo.sum())
    return np.concatenate(histogramas)


def caracteristicas_espectro(gris, n_bandas = N_BANDAS):
    """
    Función que resume el espectro de Fourier con su perfil radial agrupado en bandas

    inputs:
    --------
        gris (numpy.ndarray): Recorte cuadrado en escala de grises
        n_bandas (int): Número de bandas de frecuencia, de las bajas a las altas

    outputs:
    --------
        numpy.ndarray: Magnitud logarítmica promedio en cada banda
    """
    espectro = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(gris - gris.mean()))))
    c = espectro.shape[0] // 2
    y, x = np.indices(espectro.shape)
    radio = np.hypot(x - c, y - c)
    # Solo se usan los radios dentro del círculo inscrito, donde todas las direcciones están completas
    banda = np.floor(radio / c * n_bandas).astype(int)
    dentro = banda < n_bandas
    suma = np.bincount(banda[dentro], espectro[dentro], minlength = n_bandas)
    return suma / np.bincount(banda[dentro], minlength = n_bandas)


def caracteristicas_residuo(gris):
    """
    Función que describe el ruido fino de la imagen, es decir lo que queda al quitarle su versión suavizada

    inputs:
    --------
        gris (numpy.ndarray): Recorte en escala de grises en [0, 255]

    outputs:
    --------
        numpy.ndarray: Desviación, media absoluta, curtosis y autocorrelación horizontal del residuo
    """
    residuo = gris - median_filter(gris, size = 3)
    centrado = residuo - residuo.mean()
    autocorrelacion = (centrado[:, 1:] * centrado[:, :-1]).mean() / (centrado.var() + 1e-8)
    return np.array([residuo.std(), np.abs(residuo).mean(), kurtosis(residuo.ravel()), autocorrelacion])


def extraer_caracteristicas(arreglo):
    """
    Función que calcula el vector completo de características de un recorte

    inputs:
    --------
        arreglo (numpy.ndarray): Recorte uint8 de forma (224, 224, 3), salida de transformar

    outputs:
    --------
        numpy.ndarray: Vector float32 con len(NOMBRES_CARACTERISTICAS) valores
    """
    img = Image.fromarray(arreglo)
    rgb = arreglo.astype(np.float32) / 255
    hsv = np.asarray(img.convert('HSV'), dtype = np.float32) / 255
    gris = np.asarray(img.convert('L'), dtype = np.float32)
    vector = np.concatenate([caracteristicas_color(rgb, hsv, gris / 255),
                             caracteristicas_lbp(arreglo),
                             caracteristicas_espectro(gris),
                             caracteristicas_residuo(gris)])
    return vector.astype(np.float32)


def caracteristicas_de_ruta(ruta):
    """
    Función que abre una imagen, le aplica la transformación de evaluación y calcula sus características

    inputs:
    --------
        ruta (str): Ruta relativa de la imagen dentro de la carpeta del dataset

    outputs:
    --------
        numpy.ndarray: Vector de características de la imagen
    """
    return extraer_caracteristicas(transformar(ruta))


def ruta_cache(conjunto):
    """
    Función que devuelve la ruta del archivo de caché de un conjunto

    inputs:
    --------
        conjunto (str): Nombre del conjunto ('train', 'val', 'test' o 'prueba_extra')

    outputs:
    --------
        pathlib.Path: Ruta de data/processed/caracteristicas_{conjunto}.npy
    """
    return PROCESSED_DIR / f'caracteristicas_{conjunto}.npy'


def calcular_caracteristicas(particion, conjunto, recalcular = False):
    """
    Función que calcula, o lee de la caché, las características de todas las imágenes de un conjunto

    inputs:
    --------
        particion (pandas.DataFrame): Partición leída con cargar_particion
        conjunto (str): Nombre del conjunto ('train', 'val', 'test' o 'prueba_extra')
        recalcular (bool): True para ignorar la caché

    outputs:
    --------
        numpy.ndarray: Matriz float32 con una fila por imagen, en el mismo orden que la partición
    """
    rutas = particion.loc[particion['conjunto'] == conjunto, 'ruta'].tolist()
    archivo = ruta_cache(conjunto)
    if archivo.exists() and not recalcular:
        X = np.load(archivo)
        if X.shape == (len(rutas), len(NOMBRES_CARACTERISTICAS)):
            return X
        print(f'La caché de {conjunto} no coincide con la partición, se vuelve a calcular')

    filas = Parallel(n_jobs = N_HILOS, batch_size = 32)(delayed(caracteristicas_de_ruta)(r) for r in rutas)
    X = np.stack(filas)
    archivo.parent.mkdir(parents = True, exist_ok = True)
    np.save(archivo, X)
    return X


def main():
    """
    Función que calcula las características de los cuatro conjuntos desde la terminal

    inputs:
    --------
        Ninguno, lee --recalcular de la línea de comandos

    outputs:
    --------
        None
    """
    parser = argparse.ArgumentParser(description = 'Calcula las características del modelo base')
    parser.add_argument('--recalcular', action = 'store_true', help = 'Ignora la caché')
    args = parser.parse_args()

    particion = cargar_particion()
    for conjunto in ['train', 'val', 'test', 'prueba_extra']:
        X = calcular_caracteristicas(particion, conjunto, recalcular = args.recalcular)
        print(f'{conjunto}: {X.shape}')


if __name__ == '__main__':
    main()
