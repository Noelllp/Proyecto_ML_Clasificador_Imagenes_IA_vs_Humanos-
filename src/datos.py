"""Manifiesto de imágenes, exclusiones y partición del conjunto DeepGuardDB.

Uso desde la raíz del repositorio:
    python -m src.datos               # usa las cachés si existen
    python -m src.datos --recalcular  # vuelve a leer todas las imágenes
"""
import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
import os

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold

from src.config import DATA_DIR, GENERATORS, PROCESSED_DIR, SEED

# Archivos que produce este módulo
RUTA_METADATOS = PROCESSED_DIR / 'metadatos_imagenes.csv'
RUTA_MANIFIESTO = PROCESSED_DIR / 'manifiesto.csv'
RUTA_PARTICION = PROCESSED_DIR / 'particion.csv'

# Motivos de exclusión en orden de prioridad. Si una pareja tiene varios, se reporta el primero
MOTIVOS = ['imagen_negra', 'imagen_pequena', 'falsa_duplicada', 'real_duplicada', 'resolucion_grande']

# Partición 70/15/15 con 20 pliegues de 5% cada uno
N_PLIEGUES = 20
PLIEGUES_TEST = [0, 1, 2]
PLIEGUES_VAL = [3, 4, 5]

# Lado mínimo que debe quedar después de quitar la franja inferior (10%) para el recorte de 224
LADO_MINIMO = 224
FRACCION_SUPERIOR = 0.9

N_HILOS = min(8, os.cpu_count() or 1)

# Columnas que deben leerse como texto, ya que los nombres de COCO empiezan con ceros
TIPOS_TEXTO = {'grupo': str, 'archivo': str, 'md5': str, 'tanda': str}

# Huella de la partición con la que se entrenaron todos los modelos (ver huella_particion)
HUELLA_ESPERADA = '79484158318de0d31cd4d71cb066f65e'


def leer_encabezado(ruta):
    """
    Función que lee el encabezado de una imagen sin decodificar sus píxeles y calcula su hash MD5

    inputs:
    --------
        ruta (str): Ruta del archivo de imagen

    outputs:
    --------
        tuple: Formato real, ancho, alto, modo de color, promedio de la tabla de cuantización JPEG y hash MD5
    """
    with open(ruta, 'rb') as f:
        md5 = hashlib.md5(f.read()).hexdigest()
    with Image.open(ruta) as img:
        tabla_q = np.mean(img.quantization[0]) if img.format == 'JPEG' else np.nan
        return img.format, img.width, img.height, img.mode, tabla_q, md5


def es_imagen_negra(ruta):
    """
    Función que indica si una imagen es completamente negra

    inputs:
    --------
        ruta (str): Ruta del archivo de imagen

    outputs:
    --------
        bool: True si todos sus píxeles valen cero
    """
    with Image.open(ruta) as img:
        img.draft('L', (64, 64))
        return np.asarray(img.convert('L')).max() == 0


def inventariar_imagenes(recalcular = False):
    """
    Función que recorre las carpetas del dataset y obtiene los metadatos de cada imagen

    inputs:
    --------
        recalcular (bool): Si es True ignora la caché y vuelve a leer todos los archivos

    outputs:
    --------
        pandas.DataFrame: Una fila por imagen con generador, clase, archivo, ruta, extensión, peso,
                          formato, dimensiones, modo de color, calidad JPEG y hash MD5
    """
    if RUTA_METADATOS.exists() and not recalcular:
        return pd.read_csv(RUTA_METADATOS, dtype = {'archivo': str, 'md5': str})

    filas = []
    for gen, info in GENERATORS.items():
        for clase in ['real', 'fake']:
            for archivo in os.scandir(DATA_DIR / info['folder'] / clase):
                filas.append({'generador': gen,
                              'clase': clase,
                              'archivo': archivo.name,
                              'ruta': archivo.path,
                              'extension': os.path.splitext(archivo.name)[1].lower().lstrip('.'),
                              'peso_kb': archivo.stat().st_size / 1024})
    imagenes = pd.DataFrame(filas)

    columnas = ['formato', 'ancho', 'alto', 'modo', 'tabla_q_media', 'md5']
    with ThreadPoolExecutor(max_workers = N_HILOS) as ejecutor:
        encabezados = list(ejecutor.map(leer_encabezado, imagenes['ruta']))
    imagenes[columnas] = pd.DataFrame(encabezados, index = imagenes.index)

    PROCESSED_DIR.mkdir(parents = True, exist_ok = True)
    imagenes.to_csv(RUTA_METADATOS, index = False)
    return imagenes


def cargar_parejas():
    """
    Función que carga las parejas real/falsa del archivo DeepGuardDB.json

    inputs:
    --------
        None

    outputs:
    --------
        pandas.DataFrame: Una fila por pareja con su id, generador, archivo real, archivo falso y prompt
    """
    with open(DATA_DIR / 'json_files' / 'DeepGuardDB.json', encoding = 'utf-8') as f:
        parejas = pd.DataFrame(json.load(f))
    plataforma_a_generador = {info['platform']: gen for gen, info in GENERATORS.items()}
    return pd.DataFrame({'id_pareja': parejas['id'],
                         'generador': parejas['platform'].map(plataforma_a_generador),
                         'real': parejas['real_image_file_name'],
                         'fake': parejas['fake_image_file_name'],
                         'prompt': parejas['prompts'].str.strip()})


def nombre_de_grupo(archivo_real):
    """
    Función que obtiene el grupo de una pareja, es decir, el nombre de la foto real sin extensión ni sufijo A

    inputs:
    --------
        archivo_real (pandas.Series): Nombres de archivo de las imágenes reales

    outputs:
    --------
        pandas.Series: Nombre de la foto original de COCO o Flickr30k
    """
    return archivo_real.str.rsplit('.', n = 1).str[0].str.replace(r'A$', '', regex = True)


def marcar_motivos(manifiesto):
    """
    Función que marca, imagen por imagen, cada motivo de exclusión que le aplica

    inputs:
    --------
        manifiesto (pandas.DataFrame): Manifiesto con metadatos y la columna es_negra

    outputs:
    --------
        pandas.DataFrame: Una columna booleana por motivo, con el mismo índice que el manifiesto
    """
    es_fake = manifiesto['clase'] == 'fake'
    es_real = ~es_fake
    marcas = pd.DataFrame(False, index = manifiesto.index, columns = MOTIVOS)

    # Falsas completamente negras (bloqueadas por el filtro de contenido del generador)
    marcas['imagen_negra'] = manifiesto['es_negra']

    # Imágenes que no admiten un recorte de 224 después de quitar la franja inferior
    alto_util = (manifiesto['alto'] * FRACCION_SUPERIOR).astype(int)
    marcas['imagen_pequena'] = (manifiesto['ancho'] < LADO_MINIMO) | (alto_util < LADO_MINIMO)

    # Falsas idénticas byte por byte, se conserva la de menor id_pareja
    falsas = manifiesto[es_fake & ~manifiesto['es_negra']].sort_values('id_pareja')
    marcas.loc[falsas.index[falsas.duplicated('md5')], 'falsa_duplicada'] = True

    # Reales con sufijo A cuya foto base existe en el mismo generador, se conserva la versión sin A
    reales = manifiesto[es_real]
    base = reales['archivo'].str.rsplit('.', n = 1).str[0]
    existentes = set(zip(reales['generador'], base))
    con_sufijo = base.str.endswith('A')
    tiene_base = np.array([(g, b[:-1]) in existentes for g, b in zip(reales['generador'], base)])
    marcas.loc[reales.index[con_sufijo & tiene_base], 'real_duplicada'] = True

    # Falsas con resoluciones que ninguna real tiene (1024 y 1536)
    marcas['resolucion_grande'] = es_fake & (manifiesto[['ancho', 'alto']].max(axis = 1) > 512)
    return marcas


def construir_manifiesto(recalcular = False):
    """
    Función que arma la tabla única con todas las imágenes y aplica las exclusiones del EDA por pareja

    inputs:
    --------
        recalcular (bool): Si es True ignora las cachés y vuelve a leer todas las imágenes

    outputs:
    --------
        pandas.DataFrame: Una fila por imagen con ruta relativa, label (0 real, 1 fake), generador, grupo,
                          formato real, resolución, excluir y motivo_exclusion. Se guarda en data/processed/manifiesto.csv
    """
    if RUTA_MANIFIESTO.exists() and not recalcular:
        manifiesto = pd.read_csv(RUTA_MANIFIESTO, dtype = TIPOS_TEXTO)
        manifiesto['tanda'] = manifiesto['tanda'].fillna('')
        return manifiesto

    imagenes = inventariar_imagenes(recalcular)
    parejas = cargar_parejas()
    parejas['grupo'] = nombre_de_grupo(parejas['real'])

    # Se pasa de una fila por pareja a una fila por imagen
    filas = []
    for clase in ['real', 'fake']:
        filas.append(parejas[['id_pareja', 'generador', 'grupo', 'prompt']]
                     .assign(clase = clase, archivo = parejas[clase]))
    manifiesto = pd.concat(filas, ignore_index = True)
    manifiesto = manifiesto.merge(imagenes.drop(columns = ['ruta']), on = ['generador', 'clase', 'archivo'],
                                  how = 'outer', validate = 'one_to_one', indicator = True)
    assert (manifiesto['_merge'] == 'both').all(), 'Hay imágenes sin pareja en el JSON o parejas sin imagen'
    manifiesto = manifiesto.drop(columns = ['_merge'])

    carpeta = manifiesto['generador'].map({g: info['folder'] for g, info in GENERATORS.items()})
    manifiesto['ruta'] = carpeta + '/' + manifiesto['clase'] + '/' + manifiesto['archivo']
    manifiesto['label'] = (manifiesto['clase'] == 'fake').astype(int)
    manifiesto['resolucion'] = manifiesto['ancho'].astype(str) + 'x' + manifiesto['alto'].astype(str)

    # Tanda de las falsas de SD, la tanda UUID es la que trae la marca de agua
    es_sd_fake = (manifiesto['generador'] == 'SD') & (manifiesto['clase'] == 'fake')
    tanda = np.select([manifiesto['archivo'].str.startswith('Image_sd2'),
                       manifiesto['archivo'].str.startswith('Images_sd3'),
                       manifiesto['archivo'].str.match(r'image_\d')],
                      ['Image_sd2', 'Images_sd3', 'image_N'], default = 'UUID')
    manifiesto['tanda'] = np.where(es_sd_fake, tanda, '')
    manifiesto['marca_agua'] = manifiesto['tanda'] == 'UUID'

    # Solo se revisan las falsas porque ahí aparecieron las imágenes negras
    manifiesto['es_negra'] = False
    falsas = manifiesto.index[manifiesto['clase'] == 'fake']
    with ThreadPoolExecutor(max_workers = N_HILOS) as ejecutor:
        negras = list(ejecutor.map(es_imagen_negra, [DATA_DIR / r for r in manifiesto.loc[falsas, 'ruta']]))
    manifiesto.loc[falsas, 'es_negra'] = negras

    # Cada imagen recibe sus motivos y la pareja completa hereda el de mayor prioridad
    marcas = marcar_motivos(manifiesto)
    marcas_pareja = marcas.groupby(manifiesto['id_pareja']).transform('any')
    manifiesto['motivo_exclusion'] = None
    for motivo in reversed(MOTIVOS):
        manifiesto.loc[marcas_pareja[motivo], 'motivo_exclusion'] = motivo
    manifiesto['excluir'] = manifiesto['motivo_exclusion'].notna()

    columnas = ['ruta', 'archivo', 'id_pareja', 'label', 'clase', 'generador', 'grupo', 'prompt',
                'formato', 'ancho', 'alto', 'resolucion', 'modo', 'peso_kb', 'md5',
                'tanda', 'marca_agua', 'es_negra', 'excluir', 'motivo_exclusion']
    manifiesto = manifiesto[columnas].sort_values(['generador', 'id_pareja', 'label']).reset_index(drop = True)

    PROCESSED_DIR.mkdir(parents = True, exist_ok = True)
    manifiesto.to_csv(RUTA_MANIFIESTO, index = False)
    return manifiesto


def particionar(manifiesto, guardar = True):
    """
    Función que divide el manifiesto en train, val y test (70/15/15) por grupos, estratificando por generador y clase

    Las falsas de resolución grande forman el conjunto prueba_extra, siempre que la foto real de su grupo
    no aparezca en train, val o test.

    inputs:
    --------
        manifiesto (pandas.DataFrame): Salida de construir_manifiesto
        guardar (bool): Si es True guarda el resultado en data/processed/particion.csv

    outputs:
    --------
        pandas.DataFrame: Una fila por imagen usada con ruta, id_pareja, grupo, generador, clase, label,
                          marca_agua y conjunto ('train', 'val', 'test' o 'prueba_extra')
    """
    principal = manifiesto[~manifiesto['excluir']].reset_index(drop = True)
    estrato = principal['generador'] + '_' + principal['clase']

    validacion = StratifiedGroupKFold(n_splits = N_PLIEGUES, shuffle = True, random_state = SEED)
    pliegue = np.empty(len(principal), dtype = int)
    for k, (_, indices) in enumerate(validacion.split(principal, estrato, groups = principal['grupo'])):
        pliegue[indices] = k

    principal['conjunto'] = np.select([np.isin(pliegue, PLIEGUES_TEST), np.isin(pliegue, PLIEGUES_VAL)],
                                      ['test', 'val'], default = 'train')

    # Prueba adicional: falsas de 1024 y 1536 con su pareja, solo de grupos ausentes en la partición principal
    extra = manifiesto[(manifiesto['motivo_exclusion'] == 'resolucion_grande')
                       & ~manifiesto['grupo'].isin(principal['grupo'])].assign(conjunto = 'prueba_extra')

    columnas = ['ruta', 'id_pareja', 'grupo', 'generador', 'clase', 'label', 'tanda', 'marca_agua', 'conjunto']
    particion = pd.concat([principal, extra], ignore_index = True)[columnas]
    particion = particion.sort_values(['conjunto', 'generador', 'id_pareja', 'label']).reset_index(drop = True)

    if guardar:
        particion.to_csv(RUTA_PARTICION, index = False)
    return particion


def cargar_particion():
    """
    Función que lee la partición guardada respetando los tipos de cada columna

    inputs:
    --------
        None

    outputs:
    --------
        pandas.DataFrame: Contenido de data/processed/particion.csv
    """
    particion = pd.read_csv(RUTA_PARTICION, dtype = TIPOS_TEXTO)
    particion['tanda'] = particion['tanda'].fillna('')
    return particion


def huella_particion(particion):
    """
    Función que resume la partición en un hash corto para comprobar que dos computadoras tienen la misma

    inputs:
    --------
        particion (pandas.DataFrame): Partición leída con cargar_particion

    outputs:
    --------
        str: Hash MD5 de las parejas (ruta, conjunto) ordenadas, independiente del sistema operativo
    """
    lineas = sorted(f'{r}|{c}' for r, c in zip(particion['ruta'].str.replace('\\', '/'), particion['conjunto']))
    return hashlib.md5('\n'.join(lineas).encode('utf-8')).hexdigest()


def verificar_particion(particion, tolerancia = 2.0):
    """
    Función que revisa con assert que la partición no tenga fugas y conserve el balance

    inputs:
    --------
        particion (pandas.DataFrame): Salida de particionar
        tolerancia (float): Diferencia máxima permitida, en puntos porcentuales, en la proporción de cada generador

    outputs:
    --------
        None
    """
    # Ningún grupo aparece en dos conjuntos
    conjuntos_por_grupo = particion.groupby('grupo')['conjunto'].nunique()
    assert (conjuntos_por_grupo == 1).all(), f'{(conjuntos_por_grupo > 1).sum()} grupos aparecen en más de un conjunto'

    # Cada pareja completa cae en un solo conjunto
    assert (particion.groupby('id_pareja')['conjunto'].nunique() == 1).all(), 'Hay parejas partidas'
    assert (particion.groupby('id_pareja').size() == 2).all(), 'Hay parejas incompletas'

    # Balance real/fake de ~50% en cada conjunto
    proporcion_fake = particion.groupby('conjunto')['label'].mean()
    assert proporcion_fake.between(0.45, 0.55).all(), f'Balance fuera de rango: {proporcion_fake.to_dict()}'

    # Proporción de cada generador parecida entre train, val y test
    principal = particion[particion['conjunto'] != 'prueba_extra']
    proporciones = 100 * pd.crosstab(principal['conjunto'], principal['generador'], normalize = 'index')
    diferencia = (proporciones - proporciones.loc['train']).abs().max().max()
    assert diferencia <= tolerancia, f'La proporción de generadores difiere {diferencia:.2f} puntos entre conjuntos'


def ejecutar(recalcular = False):
    """
    Función que construye el manifiesto y la partición, la verifica y compara su huella con la de referencia

    inputs:
    --------
        recalcular (bool): Si es True ignora las cachés y vuelve a leer todas las imágenes

    outputs:
    --------
        pandas.DataFrame: Partición verificada
        str: Huella de la partición
    """
    manifiesto = construir_manifiesto(recalcular = recalcular)
    particion = particionar(manifiesto)
    verificar_particion(particion)

    # La partición debe ser la misma si se reconstruye desde los archivos guardados
    assert particionar(construir_manifiesto(), guardar = False).equals(cargar_particion()), \
        'La partición cambia al leerla desde disco'
    print(particion.groupby(['conjunto', 'clase']).size().unstack())
    huella = huella_particion(particion)
    print(f'Huella de la partición: {huella}')
    if huella != HUELLA_ESPERADA:
        print(f'Aviso: la huella no coincide con la de referencia ({HUELLA_ESPERADA}). La partición es distinta '
              'a la usada para entrenar los modelos guardados, así que sus métricas no serían comparables.')
    return particion, huella


def main():
    """
    Función que construye el manifiesto y la partición desde la línea de comandos

    inputs:
    --------
        None

    outputs:
    --------
        None
    """
    parser = argparse.ArgumentParser(description = 'Manifiesto y partición de DeepGuardDB')
    parser.add_argument('--recalcular', action = 'store_true', help = 'Ignora las cachés y relee las imágenes')
    args = parser.parse_args()
    ejecutar(recalcular = args.recalcular)


if __name__ == '__main__':
    main()
