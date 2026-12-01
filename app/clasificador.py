"""Clasificador de la demo: CLIP ViT-L/14 congelado con una regresión logística encima.

Replica exactamente el preprocesamiento de src/transformaciones.py (que no se importa porque necesita el
dataset completo): convertir a RGB, conservar el 90 % superior de la imagen para quitar la marca de agua de
Stable Diffusion, tomar el recorte central de 224 × 224 sin reescalar y normalizar con las estadísticas de CLIP.
"""
from pathlib import Path

import joblib
import numpy as np
from PIL import Image

TAMANO_RECORTE = 224
FRACCION_SUPERIOR = 0.9
MEDIA_CLIP = np.array((0.48145466, 0.4578275, 0.40821073), dtype = np.float32)
DESVIACION_CLIP = np.array((0.26862954, 0.26130258, 0.27577711), dtype = np.float32)
RUTA_MODELO = Path(__file__).resolve().parent / 'modelos' / 'clip_vitl14_logistica.joblib'
UMBRAL = 0.5


def preparar_recorte(img, tamano = TAMANO_RECORTE, fraccion = FRACCION_SUPERIOR):
    """
    Función que aplica a una imagen la misma transformación de evaluación del proyecto

    inputs:
    --------
        img (PIL.Image.Image): Imagen en cualquier modo de color
        tamano (int): Lado en píxeles del recorte central
        fraccion (float): Fracción de la altura que se conserva, contada desde arriba

    outputs:
    --------
        PIL.Image.Image: Recorte RGB de forma (tamano, tamano)
    """
    img = img.convert('RGB')
    ancho, alto = img.size
    img = img.crop((0, 0, ancho, int(alto * fraccion)))
    ancho, alto = img.size
    if ancho < tamano or alto < tamano:
        raise ValueError(f'La imagen es demasiado pequeña: se necesitan al menos {tamano} × {int(np.ceil(tamano / fraccion))} '
                         f'píxeles (ancho × alto) y tiene {ancho} × {int(round(alto / fraccion))}.')
    izquierda, arriba = (ancho - tamano) // 2, (alto - tamano) // 2
    return img.crop((izquierda, arriba, izquierda + tamano, arriba + tamano))


def normalizar(recorte):
    """
    Función que normaliza un recorte con la media y la desviación de CLIP

    inputs:
    --------
        recorte (PIL.Image.Image): Recorte RGB de 224 × 224

    outputs:
    --------
        numpy.ndarray: Arreglo float32 de forma (3, 224, 224)
    """
    arreglo = (np.asarray(recorte, dtype = np.uint8).astype(np.float32) / 255 - MEDIA_CLIP) / DESVIACION_CLIP
    return arreglo.transpose(2, 0, 1)


def cargar_torre_imagen(arquitectura = 'ViT-L-14', pesos = 'openai'):
    """
    Función que carga solo la torre de imagen de CLIP, sin el modelo de texto y sin duplicar los pesos en memoria

    La torre se construye en el dispositivo 'meta' (sin reservar memoria) y después se le asignan los tensores
    visual.* leídos uno a uno del archivo safetensors. Así el pico de memoria es de ~1.2 GB en lugar de ~2.6 GB,
    y el resultado es idéntico al de open_clip.create_model(...).encode_image.

    inputs:
    --------
        arquitectura (str): Nombre del modelo en open_clip
        pesos (str): Etiqueta de los pesos preentrenados en open_clip

    outputs:
    --------
        torch.nn.Module: Torre de imagen en modo evaluación, en CPU
    """
    import open_clip
    import torch
    from open_clip import pretrained
    from open_clip.model import CLIPVisionCfg, _build_vision_tower
    from safetensors import safe_open

    configuracion = open_clip.get_model_config(arquitectura)
    info_pesos = pretrained.get_pretrained_cfg(arquitectura, pesos)
    # El proyecto extrajo los embeddings con open_clip.create_model('ViT-L-14', pretrained = 'openai'), que usa GELU
    # estándar porque el nombre no lleva el sufijo '-quickgelu' (open_clip solo lo advierte). La regresión logística
    # se entrenó sobre esos embeddings, así que aquí se usa la misma activación para obtener las mismas probabilidades.
    with torch.device('meta'):
        torre = _build_vision_tower(configuracion['embed_dim'], CLIPVisionCfg(**configuracion['vision_cfg']),
                                    quick_gelu = False)
    estado = {}
    with safe_open(pretrained.download_pretrained(info_pesos), framework = 'pt') as archivo:
        for llave in archivo.keys():
            if llave.startswith('visual.'):
                estado[llave[len('visual.'):]] = archivo.get_tensor(llave)
    torre.load_state_dict(estado, strict = True, assign = True)
    restantes = [n for n, t in list(torre.named_parameters()) + list(torre.named_buffers()) if t.is_meta]
    if restantes:
        raise RuntimeError(f'Quedaron tensores sin pesos en la torre de imagen: {restantes}')
    return torre.eval()


class DetectorCLIP:
    """
    Clase que carga la torre de imagen de CLIP ViT-L/14 y la regresión logística del proyecto y estima la probabilidad de que una imagen sea generada

    inputs:
    --------
        ruta_modelo (pathlib.Path): Archivo .joblib con el Pipeline de sklearn (escalador y regresión logística)

    outputs:
    --------
        DetectorCLIP: Objeto con el método predecir
    """

    def __init__(self, ruta_modelo = RUTA_MODELO):
        import torch
        from open_clip.model import _pooled_image_features

        self.torch = torch
        self.agrupar = _pooled_image_features
        self.dispositivo = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.red = cargar_torre_imagen().to(self.dispositivo)
        self.clasificador = joblib.load(ruta_modelo)

    def embedding(self, recorte):
        """
        Función que calcula el embedding de CLIP de un recorte

        inputs:
        --------
            recorte (PIL.Image.Image): Recorte RGB de 224 × 224

        outputs:
        --------
            numpy.ndarray: Embedding de forma (1, 768)
        """
        x = self.torch.from_numpy(normalizar(recorte)).unsqueeze(0).to(self.dispositivo)
        with self.torch.no_grad():
            return self.agrupar(self.red(x)).float().cpu().numpy()

    def predecir(self, img):
        """
        Función que estima la probabilidad de que una imagen sea generada por IA

        inputs:
        --------
            img (PIL.Image.Image): Imagen original

        outputs:
        --------
            dict: prob_fake (float), etiqueta ('real' o 'fake') y recorte (PIL.Image.Image) que vio el modelo
        """
        recorte = preparar_recorte(img)
        prob_fake = float(self.clasificador.predict_proba(self.embedding(recorte))[0, 1])
        return {'prob_fake': prob_fake, 'etiqueta': 'fake' if prob_fake >= UMBRAL else 'real', 'recorte': recorte}


def abrir(ruta_o_archivo):
    """
    Función que abre una imagen sin fiarse de su extensión

    inputs:
    --------
        ruta_o_archivo (str, Path o archivo): Ruta o archivo subido

    outputs:
    --------
        PIL.Image.Image: Imagen cargada en memoria
    """
    with Image.open(ruta_o_archivo) as img:
        img.load()
        return img.copy()
