---
title: Detector de imágenes generadas por IA
emoji: 🔍
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
license: cc-by-4.0
short_description: CLIP ViT-L/14 + regresión logística entrenado con DeepGuardDB
---

# Detector de imágenes generadas por IA

Demo del proyecto final de Aprendizaje Automático (Licenciatura en Ciencia de Datos, IIMAS, UNAM) de Ángel J. Zamora y Ángel N. Pérez.

Sube una imagen y el modelo estima la probabilidad de que haya sido generada por un modelo de texto a imagen. El clasificador es **CLIP ViT-L/14 congelado con una regresión logística encima**, entrenado con [DeepGuardDB](https://dx.doi.org/10.21227/10ap-pk52) (fotos reales de COCO y Flickr30k y sus versiones generadas con Stable Diffusion, DALL·E 3, Imagen y GLIDE).

| Conjunto | Accuracy | AUC-ROC |
|:--|:--:|:--:|
| Prueba (512 × 512) | 0.964 | 0.995 |
| Resoluciones no vistas (1024 y 1536) | – | 0.986 |
| Generador no visto (promedio de los cuatro) | – | 0.978 |

Cada imagen pasa por el mismo preprocesamiento del proyecto: se convierte a RGB, se descarta el 10 % inferior (donde algunas imágenes de Stable Diffusion traen marca de agua) y se analiza el recorte central de 224 × 224 píxeles sin reescalar.

**Limitaciones.** Todas las fotos reales del entrenamiento se reescalaron a 512 píxeles y se guardaron como JPEG con calidad 75, así que fotos con otro procesamiento pueden clasificarse como generadas con más frecuencia. El modelo es sensible al desenfoque y no conoce generadores posteriores a 2023. Es una demostración académica, no una herramienta de verificación.

El código, el reporte y la evaluación completa están en [GitHub](https://github.com/Noelllp/Proyecto_ML_Clasificador_Imagenes_IA_vs_Humanos-).

Las imágenes de ejemplo provienen de DeepGuardDB (Reghioua et al., 2024), distribuido bajo la licencia CC BY 4.0.
