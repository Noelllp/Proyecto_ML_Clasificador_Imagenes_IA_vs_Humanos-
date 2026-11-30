"""Modelo 2: ResNet-50 preentrenada en ImageNet con fine-tuning.

Esquema de entrenamiento:
    1. Una época solo de la cabeza (lr 1e-3) con el cuerpo congelado.
    2. Fine-tuning completo con AdamW (lr 1e-4 en la cabeza y 1e-5 en el cuerpo), batch de 32.
    3. Early stopping con paciencia de 3 sobre el AUC de validación y máximo 10 épocas.
El mejor checkpoint según validación se guarda en models/cnn_resnet50.pt. El conjunto de prueba
solo se usa al final para reportar.

Uso desde la raíz del repositorio (en la computadora con GPU):
    python -m src.cnn                  # entrena si no existe el checkpoint y guarda las métricas
    python -m src.cnn --recalcular     # vuelve a entrenar aunque exista el checkpoint
    python -m src.cnn --prueba         # prueba de humo de un par de lotes, sin pesos preentrenados
"""
import argparse
import time

from src.config import MODELS_DIR, PROCESSED_DIR
from src.datos import cargar_particion
from src.evaluacion import RESULTADOS_DIR, resumir_metricas
from src.modelos_profundos import (ARQUITECTURAS, cargar_modelo, elegir_dispositivo, entrenar_modelo,
                                   fijar_semillas, predecir_particion)


def rutas_de_salida(arquitectura, prueba = False):
    """
    Función que define dónde se guardan el checkpoint y los CSV de resultados

    inputs:
    --------
        arquitectura (str): Llave de ARQUITECTURAS
        prueba (bool): True para mandar todo a una carpeta temporal y no tocar los resultados reales

    outputs:
    --------
        dict: Rutas de pesos, historial, métricas, métricas por generador y predicciones
    """
    carpeta_modelos = PROCESSED_DIR / 'prueba' if prueba else MODELS_DIR
    carpeta_resultados = PROCESSED_DIR / 'prueba' if prueba else RESULTADOS_DIR
    carpeta_modelos.mkdir(parents = True, exist_ok = True)
    carpeta_resultados.mkdir(parents = True, exist_ok = True)
    return {'pesos': carpeta_modelos / f'cnn_{arquitectura}.pt',
            'historial': carpeta_resultados / 'cnn_historial.csv',
            'metricas': carpeta_resultados / 'cnn.csv',
            'por_generador': carpeta_resultados / 'cnn_por_generador.csv',
            'predicciones': carpeta_resultados / 'predicciones_cnn.csv'}


def ejecutar(arquitectura = 'resnet50', epocas = 10, batch = 32, workers = 4, recalcular = False, prueba = False):
    """
    Función que entrena la CNN (o lee su checkpoint) y guarda sus métricas en los cuatro conjuntos

    inputs:
    --------
        arquitectura (str): Llave de ARQUITECTURAS
        epocas (int): Máximo de épocas
        batch (int): Tamaño de lote
        workers (int): Procesos que leen imágenes
        recalcular (bool): True para entrenar aunque exista el checkpoint
        prueba (bool): True para una prueba de humo de 2 lotes por conjunto

    outputs:
    --------
        pandas.DataFrame: Métricas por conjunto
    """
    fijar_semillas()
    rutas = rutas_de_salida(arquitectura, prueba)
    particion = cargar_particion()
    config = {'arquitectura': arquitectura, 'epocas_max': epocas, 'batch': batch, 'num_workers': workers}
    if prueba:
        config.update({'epocas_max': 2, 'batch': 4, 'max_lotes': 2, 'preentrenado': False, 'num_workers': 0})
        # Con pocas imágenes por conjunto basta para revisar que todo el flujo corre
        particion = particion.groupby(['conjunto', 'generador', 'clase'], group_keys = False).head(2)

    inicio = time.time()
    if rutas['pesos'].exists() and not recalcular and not prueba:
        print(f'Se usa el checkpoint existente {rutas["pesos"]}')
        modelo, checkpoint = cargar_modelo(rutas['pesos'])
    else:
        filas_train = particion[particion['conjunto'] == 'train'].reset_index(drop = True)
        filas_val = particion[particion['conjunto'] == 'val'].reset_index(drop = True)
        modelo, _ = entrenar_modelo(config, filas_train, filas_val, rutas['pesos'], rutas['historial'])
        print(f'Entrenamiento terminado en {(time.time() - inicio) / 60:.1f} min')

    print(f'Prediciendo los cuatro conjuntos en {elegir_dispositivo()}')
    predicciones = predecir_particion(modelo, particion, arquitectura, ARQUITECTURAS[arquitectura]['estadisticas'],
                                      batch = config['batch'] * 2, num_workers = config['num_workers'],
                                      max_lotes = config.get('max_lotes'))
    generales, por_generador = resumir_metricas(predicciones)
    generales.to_csv(rutas['metricas'], index = False)
    por_generador.to_csv(rutas['por_generador'], index = False)
    predicciones.to_csv(rutas['predicciones'], index = False)
    print(generales.round(4).to_string(index = False))
    print(f'Tiempo total: {(time.time() - inicio) / 60:.1f} min')
    return generales


def main():
    """
    Función que entrena la CNN (o lee su checkpoint) y guarda sus métricas en los cuatro conjuntos

    inputs:
    --------
        Ninguno, lee los argumentos de la línea de comandos

    outputs:
    --------
        None
    """
    parser = argparse.ArgumentParser(description = 'Fine-tuning de una CNN preentrenada')
    parser.add_argument('--arquitectura', default = 'resnet50', choices = ['resnet50', 'resnet18', 'efficientnet_b0'])
    parser.add_argument('--epocas', type = int, default = 10, help = 'Máximo de épocas')
    parser.add_argument('--batch', type = int, default = 32)
    parser.add_argument('--workers', type = int, default = 4, help = 'Procesos que leen imágenes')
    parser.add_argument('--recalcular', action = 'store_true', help = 'Entrena aunque exista el checkpoint')
    parser.add_argument('--prueba', action = 'store_true', help = 'Prueba de humo con 2 lotes por conjunto')
    args = parser.parse_args()
    ejecutar(args.arquitectura, args.epocas, args.batch, args.workers, args.recalcular, args.prueba)


if __name__ == '__main__':
    main()
