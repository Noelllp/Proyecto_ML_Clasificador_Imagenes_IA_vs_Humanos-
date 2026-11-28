"""Revisa que PyTorch vea la GPU y estima cuánto tardará cada época de ResNet-50.

Uso desde la raíz del repositorio:
    python -m src.verificar_gpu
"""
import time

import torch
from torch import nn

from src.modelos_profundos import crear_modelo, fijar_semillas


def main():
    """
    Función que imprime la información de la GPU y mide la velocidad de entrenamiento de ResNet-50

    inputs:
    --------
        None

    outputs:
    --------
        None
    """
    print(f'PyTorch {torch.__version__} | CUDA de compilación {torch.version.cuda}')
    if not torch.cuda.is_available():
        raise SystemExit('PyTorch no ve ninguna GPU. Revisa el driver de NVIDIA y que instalaste la versión con CUDA.')

    nombre = torch.cuda.get_device_name(0)
    capacidad = torch.cuda.get_device_capability(0)
    arquitecturas = torch.cuda.get_arch_list()
    memoria = torch.cuda.get_device_properties(0).total_memory / 1024 ** 3
    print(f'GPU: {nombre} | capacidad sm_{capacidad[0]}{capacidad[1]} | {memoria:.1f} GB')
    print(f'Arquitecturas compiladas en esta versión de PyTorch: {arquitecturas}')
    if f'sm_{capacidad[0]}{capacidad[1]}' not in arquitecturas:
        raise SystemExit(f'Esta versión de PyTorch no incluye sm_{capacidad[0]}{capacidad[1]}. '
                         'Instala torch==2.7.1 y torchvision==0.22.1 desde https://download.pytorch.org/whl/cu118.')

    # Unos pasos de entrenamiento con datos aleatorios para medir la velocidad real
    fijar_semillas()
    dispositivo = torch.device('cuda')
    modelo = crear_modelo('resnet50', preentrenado = False).to(dispositivo).train()
    optimizador = torch.optim.AdamW(modelo.parameters(), lr = 1e-4)
    perdida_fn = nn.BCEWithLogitsLoss()
    x = torch.randn(32, 3, 224, 224, device = dispositivo)
    y = torch.randint(0, 2, (32,), device = dispositivo).float()
    for paso in range(25):
        if paso == 5:
            torch.cuda.synchronize()
            inicio = time.time()
        optimizador.zero_grad()
        perdida_fn(modelo(x).squeeze(1), y).backward()
        optimizador.step()
    torch.cuda.synchronize()
    por_lote = (time.time() - inicio) / 20
    lotes_por_epoca = 7738 / 32
    print(f'Memoria máxima usada con batch de 32: {torch.cuda.max_memory_allocated() / 1024 ** 3:.1f} GB')
    print(f'{por_lote:.3f} s por lote, unos {por_lote * lotes_por_epoca / 60:.1f} min de cómputo por época de train '
          '(sin contar la lectura de imágenes ni la validación)')
    print('Todo listo para entrenar')


if __name__ == '__main__':
    main()
