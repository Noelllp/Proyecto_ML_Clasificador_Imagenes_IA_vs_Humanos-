# Clasificador de imágenes generadas por IA vs. imágenes reales

Proyecto de machine learning cuyo objetivo es construir un modelo que distinga fotografías reales de imágenes creadas por generadores de texto a imagen (Stable Diffusion, DALL·E 3, Imagen y GLIDE).

## Dataset

Usamos **DeepGuardDB: Real and Text-to-Image Synthetic Images Dataset** (Reghioua, Namani, Bendiab, Labiod y Shiaeles, IEEE DataPort, 2024).

* DOI: [10.21227/10ap-pk52](https://dx.doi.org/10.21227/10ap-pk52)
* Licencia: CC BY 4.0
* Tamaño: 13,000 imágenes (6,500 reales y 6,500 falsas), cerca de 1.6 GB comprimido.

Las fotos reales vienen de MS COCO y Flickr30k. Los autores tomaron la descripción de cada foto y la usaron como prompt para que cada generador creara su propia versión de la escena, por eso cada imagen falsa tiene una "gemela" real con el mismo contenido. Así el modelo no puede apoyarse en el tema de la imagen y tiene que fijarse en cómo fue producida.

| Generador | Parejas real/falsa |
|---|---|
| Stable Diffusion | 2,675 |
| DALL·E 3 | 2,150 |
| Imagen | 1,175 |
| GLIDE | 500 |

El dataset no se incluye en el repositorio. En [`data/README.md`](data/README.md) se explica cómo descargarlo y dónde colocarlo.

## Estructura del repositorio

```
.
├── data/
│   ├── raw/            # dataset original (no se sube a GitHub)
│   ├── processed/      # archivos generados por los notebooks (no se suben)
│   └── README.md       # instrucciones para obtener los datos
├── notebooks/
│   ├── 1-analisis_exploratorio.ipynb   # análisis exploratorio
│   └── _archivo/                       # versiones anteriores de los notebooks
├── src/
│   ├── __init__.py
│   └── config.py       # rutas y constantes compartidas
├── reports/
│   └── figures/        # gráficas exportadas por los notebooks
├── models/             # modelos entrenados (no se suben)
├── requirements.txt
└── README.md
```

## Cómo empezar

```bash
python -m venv .venv
.venv\Scripts\activate          # en Windows
# source .venv/bin/activate     # en Linux o macOS
pip install -r requirements.txt
jupyter lab
```

Después abre `notebooks/1-analisis_exploratorio.ipynb`. La primera ejecución completa tarda unos dos minutos, ya que la mayor parte del análisis solo lee los encabezados de las imágenes y los cálculos pesados se hacen sobre una muestra.

## Hallazgos principales del EDA

* Las clases están perfectamente balanceadas, pero los generadores no (GLIDE solo aporta el 8 %).
* La extensión de muchos archivos no coincide con su formato real, y las falsas de DALL·E 3 e Imagen mezclan JPEG, PNG y WEBP con resoluciones que no aparecen entre las reales. Hay que reprocesar todo igual para que el modelo no aprenda el formato.
* 1,175 imágenes falsas de Stable Diffusion tienen la marca de agua "stablediffusionweb.com". Es un atajo que hay que neutralizar.
* Hay 13 imágenes negras, algunos duplicados y 93 fotos reales repetidas entre generadores, por lo que la división en entrenamiento y prueba debe agruparse por foto real.
* GLIDE es muy fácil de detectar (imágenes borrosas). Las diferencias en SD, DALL·E 3 e Imagen son sutiles y se notan sobre todo en la saturación y en el espectro de frecuencias.

## Próximos pasos

1. Limpieza de datos y división en entrenamiento, validación y prueba.
2. Modelo base con características de color y de frecuencia.
3. CNN preentrenada ajustada al problema.
4. Prueba de generalización dejando fuera un generador.

## Cita del dataset

```
Reghioua, I., Namani, M. Y., Bendiab, G., Labiod, M. A., & Shiaeles, S. (2024).
DeepGuardDB: Real and Text-to-Image Synthetic Images Dataset. IEEE Dataport.
https://dx.doi.org/10.21227/10ap-pk52
```
