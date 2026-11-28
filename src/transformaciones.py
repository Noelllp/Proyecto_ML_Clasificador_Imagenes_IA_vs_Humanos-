"""Transformaciones comunes para que los tres modelos vean exactamente la misma imagen.

El orden siempre es el mismo:
    1. Abrir con Pillow sin fiarse de la extensión y convertir a RGB.
    2. Quitar la franja inferior (conservar el 90% superior), donde está la marca de agua de SD.
    3. Recortar 224x224 sin reescalar, aleatorio con volteo horizontal en entrenamiento y central en validación y prueba.
    4. Solo para los modelos profundos, normalizar con la media y la desviación del modelo preentrenado.
"""
from pathlib import Path

import numpy as np
from PIL import Image

from src.config import DATA_DIR

TAMANO_RECORTE = 224
FRACCION_SUPERIOR = 0.9

# Media y desviación por canal (RGB) de cada familia de modelos preentrenados.
# ResNet, EfficientNet y DINOv2 usan las de ImageNet, CLIP usa las suyas y el ViT de timm (augreg) usa 0.5
ESTADISTICAS = {
    'imagenet': {'media': (0.485, 0.456, 0.406), 'desviacion': (0.229, 0.224, 0.225)},
    'clip': {'media': (0.48145466, 0.4578275, 0.40821073), 'desviacion': (0.26862954, 0.26130258, 0.27577711)},
    'vit': {'media': (0.5, 0.5, 0.5), 'desviacion': (0.5, 0.5, 0.5)},
}


def abrir_imagen(ruta):
    """
    Función que abre una imagen sin fiarse de su extensión, la convierte a RGB y le quita la franja inferior

    inputs:
    --------
        ruta (str o Path): Ruta absoluta o relativa a la carpeta del dataset

    outputs:
    --------
        PIL.Image.Image: Imagen RGB con el 90% superior de su altura
    """
    ruta = Path(ruta)
    if not ruta.is_absolute():
        ruta = DATA_DIR / ruta
    with Image.open(ruta) as img:
        img = img.convert('RGB')
    return quitar_franja_inferior(img)


def quitar_franja_inferior(img, fraccion = FRACCION_SUPERIOR):
    """
    Función que conserva solo la parte superior de una imagen para eliminar la marca de agua de SD

    inputs:
    --------
        img (PIL.Image.Image): Imagen de entrada
        fraccion (float): Fracción de la altura que se conserva, contada desde arriba

    outputs:
    --------
        PIL.Image.Image: Imagen de forma (ancho, int(alto * fraccion))
    """
    ancho, alto = img.size
    return img.crop((0, 0, ancho, int(alto * fraccion)))


def recorte_central(img, tamano = TAMANO_RECORTE):
    """
    Función que toma el recorte cuadrado central de una imagen sin reescalarla

    inputs:
    --------
        img (PIL.Image.Image): Imagen de entrada con ambos lados de al menos tamano píxeles
        tamano (int): Lado en píxeles del recorte

    outputs:
    --------
        PIL.Image.Image: Recorte de forma (tamano, tamano)
    """
    ancho, alto = img.size
    izquierda, arriba = (ancho - tamano) // 2, (alto - tamano) // 2
    return img.crop((izquierda, arriba, izquierda + tamano, arriba + tamano))


def recorte_aleatorio(img, rng, tamano = TAMANO_RECORTE):
    """
    Función que toma un recorte cuadrado en una posición aleatoria de la imagen sin reescalarla

    inputs:
    --------
        img (PIL.Image.Image): Imagen de entrada con ambos lados de al menos tamano píxeles
        rng (numpy.random.Generator): Generador de números aleatorios
        tamano (int): Lado en píxeles del recorte

    outputs:
    --------
        PIL.Image.Image: Recorte de forma (tamano, tamano)
    """
    ancho, alto = img.size
    izquierda = int(rng.integers(0, ancho - tamano + 1))
    arriba = int(rng.integers(0, alto - tamano + 1))
    return img.crop((izquierda, arriba, izquierda + tamano, arriba + tamano))


def transformar(ruta, entrenamiento = False, rng = None, tamano = TAMANO_RECORTE):
    """
    Función que aplica la transformación común a una imagen y la devuelve como arreglo

    inputs:
    --------
        ruta (str o Path): Ruta absoluta o relativa a la carpeta del dataset
        entrenamiento (bool): True para recorte aleatorio y volteo horizontal, False para recorte central
        rng (numpy.random.Generator): Generador de números aleatorios, obligatorio en entrenamiento
        tamano (int): Lado en píxeles del recorte

    outputs:
    --------
        numpy.ndarray: Arreglo uint8 de forma (tamano, tamano, 3) con valores en [0, 255]
    """
    img = abrir_imagen(ruta)
    if entrenamiento:
        if rng is None:
            raise ValueError('En entrenamiento hace falta un generador rng para que sea reproducible')
        img = recorte_aleatorio(img, rng, tamano)
        if rng.random() < 0.5:
            img = img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    else:
        img = recorte_central(img, tamano)
    return np.asarray(img, dtype = np.uint8)


def normalizar(arreglo, estadisticas = 'imagenet'):
    """
    Función que normaliza un recorte con la media y la desviación de un modelo preentrenado

    inputs:
    --------
        arreglo (numpy.ndarray): Arreglo uint8 de forma (alto, ancho, 3), salida de transformar
        estadisticas (str): Familia del modelo preentrenado ('imagenet' o 'clip')

    outputs:
    --------
        numpy.ndarray: Arreglo float32 de forma (3, alto, ancho), listo para un tensor de PyTorch
    """
    media = np.array(ESTADISTICAS[estadisticas]['media'], dtype = np.float32)
    desviacion = np.array(ESTADISTICAS[estadisticas]['desviacion'], dtype = np.float32)
    normalizado = (arreglo.astype(np.float32) / 255 - media) / desviacion
    return normalizado.transpose(2, 0, 1)
