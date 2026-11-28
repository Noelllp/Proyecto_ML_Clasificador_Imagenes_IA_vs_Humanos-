"""Piezas comunes de los modelos profundos: datos, arquitecturas, bucle de entrenamiento y predicción.

Las imágenes pasan por src.transformaciones igual que en el modelo base, es decir, sin la franja
inferior y con un recorte de 224 sin reescalar (aleatorio con volteo en entrenamiento y central en
validación y prueba). Lo usan src.cnn (ResNet-50) y src.vit (extractor congelado y fine-tuning).

En una GTX 1070 (Pascal) la precisión mixta no acelera, porque esa tarjeta calcula en float16 mucho
más lento que en float32, por eso usar_amp está apagado por defecto.
"""
import random
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from torch import nn
from torch.utils.data import DataLoader, Dataset

from src.config import SEED
from src.transformaciones import normalizar, transformar

# Arquitecturas disponibles, la familia de estadísticas que esperan y el nombre del módulo de salida
ARQUITECTURAS = {
    'resnet50': {'estadisticas': 'imagenet', 'cabeza': 'fc'},
    'resnet18': {'estadisticas': 'imagenet', 'cabeza': 'fc'},
    'efficientnet_b0': {'estadisticas': 'imagenet', 'cabeza': 'classifier'},
    'vit_small': {'estadisticas': 'vit', 'cabeza': 'head', 'timm': 'vit_small_patch16_224.augreg_in21k_ft_in1k'},
}

# Extractores congelados del ViT (Nivel A)
EXTRACTORES = {
    'dinov2_vits14': {'libreria': 'timm', 'nombre': 'vit_small_patch14_dinov2.lvd142m', 'estadisticas': 'imagenet'},
    'clip_vitb16': {'libreria': 'open_clip', 'nombre': 'ViT-B-16', 'pesos': 'openai', 'estadisticas': 'clip'},
    'clip_vitl14': {'libreria': 'open_clip', 'nombre': 'ViT-L-14', 'pesos': 'openai', 'estadisticas': 'clip'},
}

CONFIG_BASE = {
    'arquitectura': 'resnet50',
    'epocas_cabeza': 1,          # épocas iniciales en las que solo se entrena la cabeza
    'epocas_max': 10,            # máximo de épocas en total
    'lr_calentamiento': 1e-3,    # tasa de aprendizaje de la cabeza mientras el cuerpo está congelado
    'lr_cabeza': 1e-4,
    'lr_cuerpo': 1e-5,
    'peso_decaimiento': 1e-4,
    'batch': 32,
    'paciencia': 3,              # épocas sin mejorar el AUC de validación antes de detenerse
    'num_workers': 4,
    'usar_amp': False,
    'max_lotes': None,           # solo para pruebas rápidas, limita los lotes por época
    'preentrenado': True,
}


def fijar_semillas(semilla = SEED):
    """
    Función que fija todas las semillas para que el entrenamiento sea reproducible

    inputs:
    --------
        semilla (int): Semilla única del proyecto

    outputs:
    --------
        None
    """
    random.seed(semilla)
    np.random.seed(semilla)
    torch.manual_seed(semilla)
    torch.cuda.manual_seed_all(semilla)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def elegir_dispositivo():
    """
    Función que usa la GPU si está disponible y si no la CPU

    inputs:
    --------
        None

    outputs:
    --------
        torch.device: Dispositivo de cómputo
    """
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


class DatasetImagenes(Dataset):
    """
    Clase que entrega cada imagen ya transformada y normalizada junto con su etiqueta

    inputs:
    --------
        rutas (list): Rutas relativas de las imágenes dentro de la carpeta del dataset
        etiquetas (list): 0 para real y 1 para fake
        entrenamiento (bool): True para recorte aleatorio con volteo, False para recorte central
        estadisticas (str): Familia de normalización ('imagenet', 'clip' o 'vit')

    outputs:
    --------
        tuple: Tensor float32 de forma (3, 224, 224) y etiqueta float32
    """

    def __init__(self, rutas, etiquetas, entrenamiento = False, estadisticas = 'imagenet'):
        self.rutas = list(rutas)
        self.etiquetas = np.asarray(etiquetas, dtype = np.float32)
        self.entrenamiento = entrenamiento
        self.estadisticas = estadisticas
        self.epoca = 0

    def set_epoca(self, epoca):
        """
        Función que cambia la época para que los recortes aleatorios cambien entre épocas pero sean reproducibles

        inputs:
        --------
            epoca (int): Número de época

        outputs:
        --------
            None
        """
        self.epoca = epoca

    def __len__(self):
        return len(self.rutas)

    def __getitem__(self, indice):
        # Cada imagen tiene su propio generador, así el resultado no depende del número de workers
        rng = np.random.default_rng([SEED, self.epoca, indice]) if self.entrenamiento else None
        arreglo = transformar(self.rutas[indice], entrenamiento = self.entrenamiento, rng = rng)
        return torch.from_numpy(normalizar(arreglo, self.estadisticas)), torch.tensor(self.etiquetas[indice])


def crear_cargador(filas, entrenamiento, estadisticas, batch, num_workers):
    """
    Función que arma el DataLoader de un conjunto de la partición

    inputs:
    --------
        filas (pandas.DataFrame): Filas de la partición con columnas ruta y label
        entrenamiento (bool): True para barajar y aplicar el aumento de datos
        estadisticas (str): Familia de normalización
        batch (int): Tamaño de lote
        num_workers (int): Procesos que leen imágenes en paralelo

    outputs:
    --------
        torch.utils.data.DataLoader: Cargador del conjunto
    """
    dataset = DatasetImagenes(filas['ruta'], filas['label'], entrenamiento, estadisticas)
    generador = torch.Generator().manual_seed(SEED)
    return DataLoader(dataset, batch_size = batch, shuffle = entrenamiento, generator = generador,
                      num_workers = num_workers, pin_memory = torch.cuda.is_available(),
                      persistent_workers = False, drop_last = False)


def crear_modelo(arquitectura = 'resnet50', preentrenado = True):
    """
    Función que crea una red preentrenada y cambia su salida por una cabeza de regresión logística (un solo logit)

    inputs:
    --------
        arquitectura (str): Llave de ARQUITECTURAS
        preentrenado (bool): True para cargar los pesos de ImageNet

    outputs:
    --------
        torch.nn.Module: Red con salida de forma (batch, 1)
    """
    import torchvision
    if arquitectura == 'resnet50':
        pesos = torchvision.models.ResNet50_Weights.IMAGENET1K_V2 if preentrenado else None
        modelo = torchvision.models.resnet50(weights = pesos)
        modelo.fc = nn.Sequential(nn.Dropout(0.2), nn.Linear(modelo.fc.in_features, 1))
    elif arquitectura == 'resnet18':
        pesos = torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if preentrenado else None
        modelo = torchvision.models.resnet18(weights = pesos)
        modelo.fc = nn.Sequential(nn.Dropout(0.2), nn.Linear(modelo.fc.in_features, 1))
    elif arquitectura == 'efficientnet_b0':
        pesos = torchvision.models.EfficientNet_B0_Weights.IMAGENET1K_V1 if preentrenado else None
        modelo = torchvision.models.efficientnet_b0(weights = pesos)
        modelo.classifier = nn.Sequential(nn.Dropout(0.2), nn.Linear(modelo.classifier[1].in_features, 1))
    elif arquitectura == 'vit_small':
        import timm
        modelo = timm.create_model(ARQUITECTURAS['vit_small']['timm'], pretrained = preentrenado, num_classes = 1)
    else:
        raise ValueError(f'Arquitectura desconocida: {arquitectura}')
    return modelo


def separar_parametros(modelo, arquitectura):
    """
    Función que separa los parámetros de la cabeza de los del cuerpo para usar tasas de aprendizaje distintas

    inputs:
    --------
        modelo (torch.nn.Module): Red creada con crear_modelo
        arquitectura (str): Llave de ARQUITECTURAS

    outputs:
    --------
        list: Parámetros de la cabeza
        list: Parámetros del cuerpo
    """
    prefijo = ARQUITECTURAS[arquitectura]['cabeza'] + '.'
    cabeza = [p for n, p in modelo.named_parameters() if n.startswith(prefijo)]
    cuerpo = [p for n, p in modelo.named_parameters() if not n.startswith(prefijo)]
    return cabeza, cuerpo


def entrenar_una_epoca(modelo, cargador, optimizador, dispositivo, usar_amp = False, max_lotes = None):
    """
    Función que recorre una vez el conjunto de entrenamiento y actualiza los pesos

    inputs:
    --------
        modelo (torch.nn.Module): Red a entrenar
        cargador (DataLoader): Cargador de entrenamiento
        optimizador (torch.optim.Optimizer): Optimizador
        dispositivo (torch.device): CPU o GPU
        usar_amp (bool): True para precisión mixta
        max_lotes (int): Límite de lotes, solo para pruebas rápidas

    outputs:
    --------
        float: Pérdida promedio de la época
    """
    modelo.train()
    perdida_fn = nn.BCEWithLogitsLoss()
    escalador = torch.amp.GradScaler('cuda', enabled = usar_amp)
    total, n = 0.0, 0
    for k, (x, y) in enumerate(cargador):
        if max_lotes is not None and k >= max_lotes:
            break
        x, y = x.to(dispositivo, non_blocking = True), y.to(dispositivo, non_blocking = True)
        optimizador.zero_grad(set_to_none = True)
        with torch.autocast(device_type = dispositivo.type, enabled = usar_amp):
            perdida = perdida_fn(modelo(x).squeeze(1), y)
        escalador.scale(perdida).backward()
        escalador.step(optimizador)
        escalador.update()
        total += perdida.item() * len(y)
        n += len(y)
    return total / max(n, 1)


@torch.no_grad()
def predecir_probabilidades(modelo, cargador, dispositivo, max_lotes = None):
    """
    Función que calcula la probabilidad de fake de cada imagen de un cargador

    inputs:
    --------
        modelo (torch.nn.Module): Red entrenada
        cargador (DataLoader): Cargador sin barajar
        dispositivo (torch.device): CPU o GPU
        max_lotes (int): Límite de lotes, solo para pruebas rápidas

    outputs:
    --------
        numpy.ndarray: Probabilidad de fake en el orden del cargador
        numpy.ndarray: Etiquetas en el mismo orden
    """
    modelo.eval()
    probabilidades, etiquetas = [], []
    for k, (x, y) in enumerate(cargador):
        if max_lotes is not None and k >= max_lotes:
            break
        probabilidades.append(torch.sigmoid(modelo(x.to(dispositivo)).squeeze(1)).float().cpu().numpy())
        etiquetas.append(y.numpy())
    return np.concatenate(probabilidades), np.concatenate(etiquetas)


def crear_optimizador(modelo, config, solo_cabeza):
    """
    Función que congela o descongela el cuerpo y crea el optimizador AdamW de la fase correspondiente

    inputs:
    --------
        modelo (torch.nn.Module): Red a entrenar
        config (dict): Configuración del entrenamiento
        solo_cabeza (bool): True para congelar el cuerpo y entrenar solo la cabeza

    outputs:
    --------
        torch.optim.AdamW: Optimizador de la fase
    """
    cabeza, cuerpo = separar_parametros(modelo, config['arquitectura'])
    for p in cuerpo:
        p.requires_grad = not solo_cabeza
    if solo_cabeza:
        grupos = [{'params': cabeza, 'lr': config['lr_calentamiento']}]
    else:
        grupos = [{'params': cabeza, 'lr': config['lr_cabeza']}, {'params': cuerpo, 'lr': config['lr_cuerpo']}]
    return torch.optim.AdamW(grupos, weight_decay = config['peso_decaimiento'])


def entrenar_modelo(config, filas_train, filas_val, ruta_pesos, ruta_historial):
    """
    Función que entrena una red con calentamiento de la cabeza, fine-tuning completo y early stopping sobre el AUC de validación

    inputs:
    --------
        config (dict): Configuración, ver CONFIG_BASE
        filas_train (pandas.DataFrame): Filas de train de la partición
        filas_val (pandas.DataFrame): Filas de validación de la partición
        ruta_pesos (pathlib.Path): Archivo .pt donde se guarda el mejor checkpoint
        ruta_historial (pathlib.Path): Archivo CSV con la pérdida y el AUC por época

    outputs:
    --------
        torch.nn.Module: Red con los pesos del mejor checkpoint
        pandas.DataFrame: Historial por época
    """
    config = {**CONFIG_BASE, **config}
    fijar_semillas()
    dispositivo = elegir_dispositivo()
    estadisticas = ARQUITECTURAS[config['arquitectura']]['estadisticas']
    modelo = crear_modelo(config['arquitectura'], config['preentrenado']).to(dispositivo)
    cargador_train = crear_cargador(filas_train, True, estadisticas, config['batch'], config['num_workers'])
    cargador_val = crear_cargador(filas_val, False, estadisticas, config['batch'] * 2, config['num_workers'])

    print(f'Entrenando {config["arquitectura"]} en {dispositivo} con {len(filas_train):,} imágenes de train y {len(filas_val):,} de validación')
    historial, mejor_auc, sin_mejorar = [], -np.inf, 0
    optimizador = crear_optimizador(modelo, config, solo_cabeza = config['epocas_cabeza'] > 0)
    for epoca in range(1, config['epocas_max'] + 1):
        fase = 'cabeza' if epoca <= config['epocas_cabeza'] else 'completo'
        if epoca == config['epocas_cabeza'] + 1:
            optimizador = crear_optimizador(modelo, config, solo_cabeza = False)

        inicio = time.time()
        cargador_train.dataset.set_epoca(epoca)
        perdida_train = entrenar_una_epoca(modelo, cargador_train, optimizador, dispositivo,
                                           config['usar_amp'], config['max_lotes'])
        segundos_train = time.time() - inicio
        prob_val, y_val = predecir_probabilidades(modelo, cargador_val, dispositivo, config['max_lotes'])
        perdida_val = float(nn.functional.binary_cross_entropy(torch.tensor(prob_val).clamp(1e-7, 1 - 1e-7),
                                                               torch.tensor(y_val)))
        auc_val = roc_auc_score(y_val, prob_val) if len(np.unique(y_val)) == 2 else np.nan
        historial.append({'epoca': epoca, 'fase': fase, 'perdida_train': perdida_train, 'perdida_val': perdida_val,
                          'auc_val': auc_val, 'accuracy_val': float(((prob_val >= 0.5) == y_val).mean()),
                          'segundos_train': segundos_train, 'segundos_total': time.time() - inicio})
        pd.DataFrame(historial).to_csv(ruta_historial, index = False)

        mejoro = auc_val > mejor_auc
        if mejoro:
            mejor_auc, sin_mejorar = auc_val, 0
            torch.save({'estado': modelo.state_dict(), 'config': config, 'epoca': epoca, 'auc_val': auc_val}, ruta_pesos)
        else:
            sin_mejorar += 1
        print(f'Época {epoca:2d} ({fase}) | pérdida train {perdida_train:.4f} | pérdida val {perdida_val:.4f} | '
              f'AUC val {auc_val:.4f} | {historial[-1]["segundos_total"] / 60:.1f} min' + (' | mejor' if mejoro else ''))
        if sin_mejorar >= config['paciencia']:
            print(f'Early stopping: {config["paciencia"]} épocas sin mejorar el AUC de validación')
            break

    modelo, _ = cargar_modelo(ruta_pesos, dispositivo)
    return modelo, pd.DataFrame(historial)


def cargar_modelo(ruta_pesos, dispositivo = None):
    """
    Función que reconstruye una red a partir de un checkpoint guardado por entrenar_modelo

    inputs:
    --------
        ruta_pesos (pathlib.Path): Archivo .pt
        dispositivo (torch.device): Dispositivo destino, por defecto el disponible

    outputs:
    --------
        torch.nn.Module: Red con los pesos cargados
        dict: Contenido del checkpoint (config, epoca y auc_val)
    """
    dispositivo = dispositivo or elegir_dispositivo()
    checkpoint = torch.load(ruta_pesos, map_location = dispositivo, weights_only = False)
    modelo = crear_modelo(checkpoint['config']['arquitectura'], preentrenado = False)
    modelo.load_state_dict(checkpoint['estado'])
    return modelo.to(dispositivo).eval(), checkpoint


def predecir_particion(modelo, particion, nombre_modelo, estadisticas, batch = 64, num_workers = 4, max_lotes = None):
    """
    Función que calcula la probabilidad de fake de cada imagen de los cuatro conjuntos con el recorte central

    inputs:
    --------
        modelo (torch.nn.Module): Red entrenada
        particion (pandas.DataFrame): Partición leída con cargar_particion
        nombre_modelo (str): Nombre que se guarda en la columna modelo
        estadisticas (str): Familia de normalización
        batch (int): Tamaño de lote
        num_workers (int): Procesos que leen imágenes
        max_lotes (int): Límite de lotes, solo para pruebas rápidas

    outputs:
    --------
        pandas.DataFrame: Misma estructura que predicciones_baseline.csv
    """
    dispositivo = next(modelo.parameters()).device
    tablas = []
    for conjunto in ['train', 'val', 'test', 'prueba_extra']:
        filas = particion[particion['conjunto'] == conjunto].reset_index(drop = True)
        cargador = crear_cargador(filas, False, estadisticas, batch, num_workers)
        prob, _ = predecir_probabilidades(modelo, cargador, dispositivo, max_lotes)
        tabla = filas[['ruta', 'generador', 'clase', 'label', 'conjunto']].iloc[:len(prob)].copy()
        tabla['modelo'] = nombre_modelo
        tabla['prob_fake'] = prob
        tablas.append(tabla)
    return pd.concat(tablas, ignore_index = True)


class ExtractorCongelado(nn.Module):
    """
    Clase que envuelve un ViT preentrenado para que devuelva solo su embedding

    inputs:
    --------
        nombre (str): Llave de EXTRACTORES
        preentrenado (bool): True para descargar los pesos originales

    outputs:
    --------
        torch.Tensor: Embedding de forma (batch, dimensión)
    """

    def __init__(self, nombre, preentrenado = True):
        super().__init__()
        info = EXTRACTORES[nombre]
        self.libreria = info['libreria']
        if self.libreria == 'timm':
            import timm
            # DINOv2 se entrenó con 518 píxeles, img_size = 224 interpola sus posiciones al recorte del proyecto
            self.red = timm.create_model(info['nombre'], pretrained = preentrenado, num_classes = 0, img_size = 224)
        else:
            import open_clip
            self.red = open_clip.create_model(info['nombre'], pretrained = info['pesos'] if preentrenado else None)

    def forward(self, x):
        if self.libreria == 'timm':
            return self.red(x)
        return self.red.encode_image(x)


@torch.no_grad()
def extraer_embeddings(nombre, filas, batch = 64, num_workers = 4, preentrenado = True, max_lotes = None):
    """
    Función que calcula el embedding de cada imagen con un ViT congelado y el recorte central de 224

    inputs:
    --------
        nombre (str): Llave de EXTRACTORES
        filas (pandas.DataFrame): Filas de la partición de un conjunto
        batch (int): Tamaño de lote
        num_workers (int): Procesos que leen imágenes
        preentrenado (bool): True para usar los pesos originales
        max_lotes (int): Límite de lotes, solo para pruebas rápidas

    outputs:
    --------
        numpy.ndarray: Matriz float32 con un embedding por fila, en el orden de filas
    """
    dispositivo = elegir_dispositivo()
    extractor = ExtractorCongelado(nombre, preentrenado).to(dispositivo).eval()
    cargador = crear_cargador(filas, False, EXTRACTORES[nombre]['estadisticas'], batch, num_workers)
    embeddings = []
    for k, (x, _) in enumerate(cargador):
        if max_lotes is not None and k >= max_lotes:
            break
        embeddings.append(extractor(x.to(dispositivo)).float().cpu().numpy())
    return np.concatenate(embeddings).astype(np.float32)
