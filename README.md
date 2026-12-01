<div align="center">

<img src="https://raw.githubusercontent.com/makore-0612/vibe-rhythming/refs/heads/main/assets/logoinst.png" width="260" alt="UNAM · IIMAS · Licenciatura en Ciencia de Datos"/><br/>

# Detección de imágenes generadas por IA con características hechas a mano, CNN y Vision Transformers

### **DeepGuardDB: imágenes reales frente a imágenes de texto a imagen**

#### Ángel J. Zamora, Ángel N. Pérez

*Instituto de Investigaciones en Matemáticas Aplicadas y en Sistemas*<br/>
*Universidad Nacional Autónoma de México*

Noviembre, 2026

</div>

> **Notas de los autores.** El proyecto fue realizado como proyecto final del curso Aprendizaje Automático, impartido para la Licenciatura en Ciencia de Datos por la Dra. Grissel Rodríguez Roldán.

---

## Resumen

Los generadores de texto a imagen producen fotografías sintéticas cada vez más difíciles de distinguir de las reales, lo que complica verificar el origen del contenido visual. Este trabajo aborda la clasificación binaria de imágenes reales contra imágenes generadas sobre DeepGuardDB, un conjunto de 13,000 imágenes en el que cada falsa de Stable Diffusion, DALL·E 3, Imagen o GLIDE nació del pie de foto de una fotografía real. Comparamos tres familias de modelos ajustadas con la misma partición por grupos: un modelo base con 77 características hechas a mano (LBP, espectro radial de Fourier, color y residuo de ruido) con XGBoost, Random Forest y SVM-RBF; una ResNet-50 con fine-tuning; y Vision Transformers, tanto congelados como extractores (DINOv2 y CLIP) como con fine-tuning (ViT-Small). En la partición de prueba, los modelos profundos alcanzan un AUC de entre 0.995 y 0.998, frente a 0.945 del mejor modelo base. Las diferencias aparecen fuera de la distribución de entrenamiento: con resoluciones no vistas, CLIP ViT-L/14 congelado mantiene un AUC de 0.986 frente a 0.928 de la ResNet-50, y dejando un generador fuera promedia 0.978 frente a 0.884 del modelo base. Una auditoría descarta fugas entre conjuntos y atajos por formato de archivo, pero revela que los modelos con fine-tuning asocian la clase real con el procesamiento específico que recibieron las fotos de este conjunto.

---

## 1. Introducción

Distinguir una fotografía real de una imagen sintética es útil para combatir la desinformación, verificar evidencia visual y moderar contenido. Los detectores entrenados sobre un conjunto de imágenes suelen alcanzar métricas casi perfectas dentro de él, pero generalizan mal a generadores o condiciones que no vieron, porque aprenden huellas específicas en lugar de rasgos generales de las imágenes generadas.

DeepGuardDB tiene una propiedad que hace la tarea más exigente que en otros conjuntos: cada imagen falsa comparte el contenido de una real, porque nació de su pie de foto. Un modelo no puede apoyarse en el tema de la escena y tiene que fijarse en cómo se produjo la imagen.

Este trabajo compara representaciones de complejidad creciente, desde características diseñadas a mano hasta Vision Transformers preentrenados, y pone el acento en dos preguntas que una métrica global no responde: si el desempeño se sostiene ante resoluciones y generadores no vistos, y si las métricas altas provienen de una fuga de datos o de un atajo.

**Contribuciones:**

1. Un preprocesamiento que neutraliza las pistas fáciles encontradas en el análisis exploratorio (extensiones inconsistentes, marcas de agua, resoluciones exclusivas de una clase y fotos compartidas entre generadores) y una partición por grupos que impide que una misma foto real aparezca en dos conjuntos.
2. Una comparación controlada de 11 modelos de tres familias con la misma partición, las mismas transformaciones y la misma evaluación, con selección de modelos exclusivamente por validación.
3. Una evaluación de generalización con un conjunto de resoluciones no vistas y con validación dejando un generador fuera.
4. Una auditoría de fugas y una prueba de robustez que distinguen entre fugas, atajos por formato y sesgos propios del conjunto de datos.

---

## 2. Tarea y datos

### 2.1 Problema y métricas

La tarea es una clasificación binaria supervisada, con `real` = 0 y `fake` = 1. Reportamos Accuracy, Precision, Recall, F1 macro y ponderado y AUC-ROC, en entrenamiento y en prueba, con un umbral de decisión de 0.5. El F1 macro promedia el F1 de ambas clases:

$$F_1^{\text{macro}} = \frac{1}{2}\sum_{c \in \lbrace 0, 1 \rbrace} \frac{2\,VP_c}{2\,VP_c + FP_c + FN_c}$$

Como el AUC-ROC no depende del umbral, lo usamos como métrica principal para elegir modelos y comparar familias.

### 2.2 Conjunto de datos

DeepGuardDB contiene 13,000 imágenes, 6,500 reales y 6,500 falsas, organizadas en 6,500 parejas. Las fotos reales provienen de MS COCO y Flickr30k.

| Generador | Parejas real/falsa | Proporción |
|:--|:--:|:--:|
| Stable Diffusion (SD) | 2,675 | 41.2 % |
| DALL·E 3 | 2,150 | 33.1 % |
| Imagen | 1,175 | 18.1 % |
| GLIDE | 500 | 7.7 % |

<p align="center"><img src="reports/figures/04_balance_generadores.png" width="80%"/></p>

<p align="center"><em><b>Figura 1.</b> Número de imágenes por generador y clase. Las clases están balanceadas dentro de cada generador, pero los generadores no lo están entre sí.</em></p>

El análisis exploratorio encontró varias pistas que un modelo podría aprovechar sin aprender nada útil:

- **Formato y extensión.** El 75.3 % de las falsas de DALL·E 3 y el 36.1 % de las de Imagen tienen una extensión que no coincide con su formato real, y algunas están guardadas como PNG o WEBP, mientras que todas las reales son JPEG.
- **Resolución.** Hay 775 falsas de DALL·E 3 de 1024×1024 y 175 de Imagen de 1536×1536 sin equivalente entre las reales, que son casi todas de 512×512.
- **Marca de agua.** 1,175 falsas de SD traen el texto "stablediffusionweb.com" en la esquina inferior derecha.
- **Calidad de los datos.** Hay 13 falsas totalmente negras, duplicados exactos y 93 fotos reales que aparecen en más de un generador.
- **Compresión.** Todos los JPEG tienen calidad 75, lo que atenúa las huellas de alta frecuencia de los generadores.

<p align="center"><img src="reports/figures/10_perfil_radial.png" width="80%"/></p>

<p align="center"><em><b>Figura 2.</b> Perfil radial del espectro de Fourier por generador y clase. GLIDE tiene mucha menos energía en las frecuencias altas que sus reales (4.64 contra 6.93), mientras que en SD, DALL·E 3 e Imagen las diferencias son sutiles.</em></p>

---

## 3. Metodología

```mermaid
flowchart LR
    A[Imagen<br/>cualquier formato] --> B[Pillow → RGB<br/>sin fiarse de la extensión]
    B --> C[Recorte del 10 % inferior<br/>elimina la marca de agua]
    C --> D[Recorte de 224<br/>aleatorio en train, central en evaluación]
    D --> E1[77 características<br/>LBP · espectro · color · residuo]
    D --> E2[ResNet-50<br/>fine-tuning]
    D --> E3[ViT congelado<br/>DINOv2 · CLIP]
    D --> E4[ViT-Small<br/>fine-tuning]
    E1 --> F1[XGBoost · RF · SVM-RBF]
    E3 --> F3[Regresión logística · MLP]
    F1 --> G[Probabilidad de fake]
    E2 --> G
    F3 --> G
    E4 --> G
```

<p align="center"><em><b>Figura 3.</b> Pipeline común a todos los modelos.</em></p>

### 3.1 Limpieza y exclusiones

Cada imagen se abre con Pillow sin fiarse de su extensión y se convierte a RGB. El formato nunca se usa como variable. Las exclusiones se aplican siempre a la pareja completa, para que cada real conserve su falsa:

<p align="center"><em><b>Tabla 1.</b> Parejas excluidas de la partición principal por motivo.</em></p>

| Motivo | Parejas |
|:--|:--:|
| Falsa de 1024 o 1536 píxeles (forman el conjunto `prueba_extra`) | 895 |
| Real duplicada (incluye las reales con sufijo `A`) | 56 |
| Falsa totalmente negra | 13 |
| Falsa duplicada | 5 |
| Falsa de 64×64 | 1 |
| **Total** | **970** |

Las falsas de alta resolución no se reescalan, porque hacerlo solo a ellas dejaría una huella de interpolación exclusiva de la clase falsa. En su lugar, las 815 parejas cuyas fotos reales no aparecen en la partición principal forman un conjunto de prueba adicional para medir la generalización a resoluciones no vistas.

### 3.2 Partición por grupos

El grupo de cada imagen es su foto real de origen, sin el sufijo `A`. Dividimos las 11,060 imágenes restantes en 20 pliegues con `StratifiedGroupKFold`, estratificado por generador y clase, y asignamos 14 pliegues a entrenamiento, 3 a validación y 3 a prueba (70/15/15). Así, una pareja real/falsa y todas las apariciones de una foto compartida entre generadores caen en el mismo conjunto. La partición se verifica con aserciones automáticas y se resume en una huella MD5 (`79484158318de0d31cd4d71cb066f65e`) que permite comprobar que es idéntica en distintas computadoras.

| Conjunto | Imágenes | Reales | Falsas |
|:--|:--:|:--:|:--:|
| Entrenamiento | 7,738 | 3,869 | 3,869 |
| Validación | 1,660 | 830 | 830 |
| Prueba | 1,662 | 831 | 831 |
| Prueba adicional (`prueba_extra`) | 1,630 | 815 | 815 |

### 3.3 Transformaciones comunes

Todos los modelos ven exactamente la misma imagen procesada. A cada imagen se le recorta el 10 % inferior, lo que elimina la marca de agua de SD, y después se toma un recorte de 224×224: aleatorio y con volteo horizontal en entrenamiento, central en validación y prueba. Las imágenes de 512 no se reescalan para no borrar las huellas de alta frecuencia. Los modelos profundos normalizan con las estadísticas de su preentrenamiento (ImageNet o CLIP).

<p align="center"><img src="reports/figures/13_transformaciones.png" width="85%"/></p>

<p align="center"><em><b>Figura 4.</b> Imágenes antes y después de la transformación. El recorte inferior elimina la marca de agua de las falsas de SD.</em></p>

### 3.4 Modelo base: características hechas a mano

Sobre el recorte central de cada imagen calculamos 77 características: estadísticas de color, brillo, saturación y contraste (11), histogramas de LBP uniforme con 8 vecinos y radio 1 por canal (30), el perfil radial del espectro de Fourier en 32 bandas (32) y estadísticas del residuo de ruido, definido como la imagen menos su versión filtrada (4). Encima ajustamos XGBoost, Random Forest y SVM con kernel RBF. XGBoost construye un ensamble aditivo de árboles minimizando una pérdida regularizada:

$$\mathcal{L} = \sum_i \ell\big(y_i, \hat{y}_i\big) + \sum_k \Big(\gamma T_k + \tfrac{1}{2}\lambda \lVert w_k \rVert^2\Big), \qquad \hat{y}_i = \sum_k f_k(x_i)$$

donde $T_k$ es el número de hojas y $w_k$ los pesos de las hojas del árbol $f_k$. Los hiperparámetros se eligen con búsqueda aleatoria (XGBoost y Random Forest) o en malla (SVM) y validación cruzada de 5 pliegues agrupada por foto real sobre entrenamiento. El SVM lleva un `StandardScaler` dentro del `Pipeline`, de modo que el escalador se ajusta solo con cada pliegue de entrenamiento.

### 3.5 CNN: ResNet-50 con fine-tuning

ResNet-50 se organiza en bloques residuales que aprenden una corrección sobre su entrada, $\mathbf{y} = \mathcal{F}(\mathbf{x}) + \mathbf{x}$, lo que permite entrenar redes profundas sin que el gradiente se desvanezca. Partimos de los pesos de ImageNet y reemplazamos la última capa por una neurona con dropout de 0.2. Entrenamos una época solo la cabeza (tasa de aprendizaje de 10⁻³) y después toda la red con AdamW (10⁻⁴ en la cabeza y 10⁻⁵ en el cuerpo), lotes de 32 y entropía cruzada binaria. Guardamos el checkpoint con mejor AUC de validación y detenemos el entrenamiento tras 3 épocas sin mejora o al llegar a 10.

### 3.6 Vision Transformers

Un ViT divide la imagen en parches, los convierte en vectores y los procesa con capas de autoatención, en las que cada parche combina la información de todos los demás:

$$\text{Atención}(Q, K, V) = \text{softmax}\!\left(\frac{QK^\top}{\sqrt{d}}\right)V$$

donde $Q$, $K$ y $V$ son proyecciones lineales de los parches y $d$ es su dimensión. A diferencia de una CNN, la red relaciona regiones lejanas desde la primera capa.

- **Nivel A, extractores congelados.** Extraemos una sola vez el embedding de cada imagen con DINOv2 ViT-S/14 (384 dimensiones, autosupervisado), CLIP ViT-B/16 (512) y CLIP ViT-L/14 (768), ambos de CLIP entrenados con 400 millones de parejas de imagen y texto. Encima ajustamos una regresión logística y un MLP con la misma validación cruzada por grupos del modelo base. Este enfoque sigue a Ojha, Li y Lee (2023), quienes mostraron que los embeddings de CLIP separan bien las imágenes generadas sin reentrenar la red.
- **Nivel B, fine-tuning.** Ajustamos ViT-Small/16 completo con el mismo esquema de la ResNet-50: una época de calentamiento, AdamW (5·10⁻⁴ en la cabeza y 5·10⁻⁵ en el cuerpo), decaimiento de pesos de 0.05 y early stopping sobre el AUC de validación, con un máximo de 8 épocas.

---

## 4. Configuración experimental

Todos los hiperparámetros, checkpoints y la elección del representante de cada familia se deciden con el conjunto de validación o con validación cruzada por grupos sobre entrenamiento. El conjunto de prueba se usa una sola vez, para la comparación final.

Usamos la semilla fija `random_state = 42` en Python, NumPy, scikit-learn y PyTorch, con cuDNN en modo determinista. Los modelos se entrenaron en una GTX 1070 de 8 GB con Python 3.12, PyTorch 2.7.1 (CUDA 11.8), scikit-learn 1.8, XGBoost 3.4, timm 1.0 y open_clip 4.2. Volver a ejecutar el pipeline con las cachés reproduce todas las métricas de forma exacta.

---

## 5. Resultados

### 5.1 Comparación general

<p align="center"><em><b>Tabla 2.</b> Métricas de los 11 modelos. Las métricas de las columnas tercera a octava son sobre el conjunto de prueba, con umbral 0.5. En negritas, el mejor valor de cada columna.</em></p>

| Familia | Modelo | AUC train | AUC val | Accuracy | Precision | Recall | F1 macro | AUC test |
|:--|:--|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| Modelo base | XGBoost | 1.0000 | 0.9475 | 0.8664 | 0.8621 | 0.8724 | 0.8664 | 0.9372 |
| | Random Forest | 1.0000 | 0.9329 | 0.8460 | 0.8419 | 0.8520 | 0.8460 | 0.9268 |
| | SVM-RBF | 0.9808 | 0.9481 | 0.8779 | 0.8703 | 0.8881 | 0.8778 | 0.9449 |
| CNN | ResNet-50 | 0.9993 | 0.9961 | 0.9627 | 0.9345 | **0.9952** | 0.9627 | 0.9951 |
| ViT Nivel A | DINOv2 ViT-S/14 + LR | 0.9246 | 0.9076 | 0.8321 | 0.8294 | 0.8363 | 0.8321 | 0.9096 |
| | DINOv2 ViT-S/14 + MLP | 0.9973 | 0.9342 | 0.8724 | 0.8663 | 0.8809 | 0.8724 | 0.9379 |
| | CLIP ViT-B/16 + LR | 0.9943 | 0.9930 | 0.9501 | 0.9463 | 0.9543 | 0.9501 | 0.9901 |
| | CLIP ViT-B/16 + MLP | 0.9994 | 0.9941 | 0.9573 | 0.9450 | 0.9711 | 0.9573 | 0.9916 |
| | CLIP ViT-L/14 + LR | 0.9990 | 0.9950 | 0.9639 | 0.9628 | 0.9651 | 0.9639 | 0.9948 |
| | CLIP ViT-L/14 + MLP | 0.9998 | 0.9957 | **0.9705** | **0.9722** | 0.9687 | **0.9705** | 0.9955 |
| ViT Nivel B | ViT-Small (fine-tuning) | 0.9997 | **0.9989** | 0.9687 | 0.9462 | 0.9940 | 0.9687 | **0.9977** |

Las tres familias basadas en redes profundas superan con claridad al modelo base: el mejor de ellos, SVM-RBF, llega a 0.945 de AUC, y la ResNet-50, CLIP ViT-L/14 y el ViT-Small quedan entre 0.995 y 0.998. Dentro del Nivel A, el extractor importa mucho más que el clasificador: con DINOv2 el AUC no pasa de 0.938, y con CLIP ViT-L/14 hasta una regresión logística alcanza 0.995, lo que indica que las clases quedan casi linealmente separadas en ese embedding.

XGBoost, Random Forest y DINOv2 con MLP memorizan el entrenamiento (AUC de 0.997 a 1.000) y caen entre 0.06 y 0.07 en prueba, mientras que los modelos profundos con CLIP o fine-tuning pierden menos de 0.01. Los dos modelos con fine-tuning tienen un recall de 0.994–0.995 pero una precisión de 0.935–0.946: casi nunca dejan pasar una falsa, a costa de marcar como falsas algunas reales.

<p align="center"><img src="reports/figures/28_matriz_confusion_comparacion.png" width="100%"/></p>

<p align="center"><em><b>Figura 5.</b> Matriz de confusión normalizada en prueba del representante de cada familia, elegido por su AUC de validación.</em></p>

<p align="center"><img src="reports/figures/29_roc_pr_comparacion.png" width="90%"/></p>

<p align="center"><em><b>Figura 6.</b> Curvas ROC y Precision-Recall en prueba de los representantes de cada familia.</em></p>

### 5.2 Resultados por generador

<p align="center"><em><b>Tabla 3.</b> AUC-ROC en prueba por generador.</em></p>

| Modelo | SD | DALL·E 3 | Imagen | GLIDE |
|:--|:--:|:--:|:--:|:--:|
| SVM-RBF | 0.9182 | 0.9675 | 0.9559 | 0.9931 |
| ResNet-50 | 0.9937 | 0.9950 | 0.9970 | 0.9993 |
| CLIP ViT-L/14 + MLP | 0.9938 | **0.9999** | 0.9915 | 0.9995 |
| ViT-Small (fine-tuning) | **0.9963** | 0.9985 | **0.9987** | **1.0000** |

SD es el generador más difícil para el modelo base, con un AUC de 0.918; también es el más numeroso y mezcla cuatro tandas de generación con nombres de archivo distintos. GLIDE es el más fácil (0.993), lo que coincide con su espectro de frecuencias tan distinto (Figura 2). Con los modelos profundos, todos los generadores superan 0.99 de AUC, así que el desbalance entre generadores no los perjudica.

### 5.3 Generalización

<p align="center"><em><b>Tabla 4.</b> AUC-ROC en prueba (512×512) y en el conjunto de resoluciones no vistas (falsas de 1024 y 1536 píxeles).</em></p>

| Modelo | Prueba | `prueba_extra` | Caída |
|:--|:--:|:--:|:--:|
| SVM-RBF | 0.9449 | 0.8001 | 0.145 |
| XGBoost | 0.9372 | 0.8405 | 0.097 |
| ResNet-50 | 0.9951 | 0.9282 | 0.067 |
| ViT-Small (fine-tuning) | 0.9977 | 0.9566 | 0.041 |
| CLIP ViT-B/16 + LR | 0.9901 | 0.9782 | 0.012 |
| CLIP ViT-L/14 + MLP | 0.9955 | 0.9809 | 0.015 |
| CLIP ViT-L/14 + LR | 0.9948 | **0.9863** | **0.009** |

Los modelos que aprenden huellas de bajo nivel pierden mucho con resoluciones que no vieron. El caso más claro es el de las falsas de 1536 de Imagen, en las que el recall de la ResNet-50 cae a 0.408. Los clasificadores sobre CLIP congelado casi no cambian. El mejor modelo en prueba, el ViT-Small, no es el que mejor generaliza: CLIP ViT-L/14 con regresión logística pierde menos de un punto.

<p align="center"><em><b>Tabla 5.</b> AUC-ROC en la prueba de un generador que el modelo nunca vio, reentrenando con los otros tres y volviendo a buscar los hiperparámetros en cada pliegue. Entre paréntesis, el AUC del modelo entrenado con los cuatro.</em></p>

| Modelo | Sin SD | Sin DALL·E 3 | Sin Imagen | Sin GLIDE | Promedio |
|:--|:--:|:--:|:--:|:--:|:--:|
| SVM-RBF | 0.832 (0.918) | 0.948 (0.968) | 0.858 (0.956) | 0.899 (0.993) | 0.884 |
| CLIP ViT-L/14 + LR | **0.986** (0.993) | **1.000** (1.000) | 0.981 (0.990) | 0.944 (0.999) | **0.978** |
| CLIP ViT-L/14 + MLP | 0.982 (0.994) | 0.999 (1.000) | **0.981** (0.992) | **0.945** (1.000) | 0.977 |

<p align="center"><img src="reports/figures/32_dejar_generador_fuera.png" width="100%"/></p>

<p align="center"><em><b>Figura 7.</b> AUC-ROC en el generador excluido frente al modelo entrenado con los cuatro.</em></p>

Con CLIP, el AUC en un generador nunca visto queda a 0.011 o menos del modelo completo en SD, DALL·E 3 e Imagen. La excepción es GLIDE (0.944), el generador más antiguo y distinto del grupo. El SVM-RBF pierde entre 0.02 y 0.10, lo que indica que sus características captan sobre todo huellas propias de cada generador.

### 5.4 Auditoría de fugas y robustez

Ante métricas tan altas, revisamos que no provinieran de una fuga ni de un atajo:

- Ningún grupo ni pareja aparece en dos conjuntos, no hay archivos idénticos entre conjuntos (MD5) y, de las imágenes casi idénticas según un hash perceptual, solo una pareja cruza entre conjuntos, y es de clases distintas.
- Un bosque aleatorio que solo ve los metadatos del archivo (peso, tabla de cuantización, formato y modo de color) predice la clase con un AUC de apenas 0.656.

Después aplicamos la misma perturbación a reales y falsas del conjunto de prueba y volvimos a evaluar los modelos sin reentrenarlos:

<p align="center"><em><b>Tabla 6.</b> AUC-ROC en prueba con cada perturbación.</em></p>

| Modelo | Original | JPEG calidad 75 | Reescalado | Desenfoque |
|:--|:--:|:--:|:--:|:--:|
| SVM-RBF | 0.9449 | 0.9342 | 0.9335 | 0.7171 |
| ResNet-50 | 0.9951 | 0.9917 | 0.9920 | 0.8635 |
| CLIP ViT-L/14 + LR | 0.9948 | 0.9845 | 0.9895 | 0.9406 |
| CLIP ViT-L/14 + MLP | 0.9955 | 0.9853 | 0.9908 | 0.9414 |
| ViT-Small (fine-tuning) | **0.9977** | **0.9956** | **0.9963** | **0.9566** |

<p align="center"><img src="reports/figures/34_robustez_perturbaciones.png" width="100%"/></p>

<p align="center"><em><b>Figura 8.</b> AUC-ROC y accuracy en prueba con cada perturbación.</em></p>

Recomprimir todo como JPEG o reescalar todo cambia el AUC 0.011 o menos. Tras la recompresión, las falsas de DALL·E 3 que eran PNG o WEBP se siguen detectando entre el 97.1 % y el 98.5 % de las veces, así que el formato original no es un atajo. El desenfoque, en cambio, afecta a todos los modelos: la accuracy cae a entre 0.55 y 0.72 porque casi todas las reales pasan a clasificarse como falsas.

---

## 6. Análisis y discusión

Las huellas que usan los modelos están en el detalle fino. En el modelo base, la característica más importante es la autocorrelación del residuo de ruido: revolver sus valores hace caer el AUC de validación en 0.136. Por familias, el residuo provoca la mayor caída (0.158), seguido del espectro (0.063), del LBP (0.039) y del color (0.016), y dentro del espectro las bandas más útiles son las de frecuencia más alta. Esto es consistente con la sensibilidad de todos los modelos al desenfoque.

Los modelos con fine-tuning tienen un concepto estrecho de "real". Casi todas las reales del conjunto son fotos de COCO o Flickr30k que se reescalaron a 512×512 al construir DeepGuardDB, y solo 18 conservan su resolución original.

<p align="center"><em><b>Tabla 7.</b> Porcentaje de reales de validación y prueba clasificadas como falsas, según si se reescalaron a 512 al construir el conjunto.</em></p>

| Modelo | Reescaladas a 512 (n = 1,654) | Resolución original (n = 7) |
|:--|:--:|:--:|
| SVM-RBF | 12.9 % | 57.1 % |
| ResNet-50 | 6.0 % | 71.4 % |
| ViT-Small (fine-tuning) | 4.3 % | 85.7 % |
| CLIP ViT-L/14 + LR | 4.2 % | 14.3 % |
| CLIP ViT-L/14 + MLP | 3.1 % | 14.3 % |

Son pocas imágenes, pero la diferencia es demasiado grande para ser casualidad. No es una fuga, porque ese procesamiento es igual en entrenamiento y en prueba, pero sí indica que parte del desempeño se apoya en lo homogénea que es la clase real dentro del conjunto, y que no se trasladaría tal cual a fotos reales de otras fuentes. CLIP congelado es el menos afectado.

El mejor modelo según validación, el ViT-Small, comete 52 errores en las 1,662 imágenes de prueba: 47 falsos positivos y 5 falsos negativos. Más de la mitad de los falsos positivos son fotos de COCO del conjunto de SD con compresión fuerte, desenfoque o colores lavados, rasgos que el modelo asocia con las imágenes generadas.

<p align="center"><img src="reports/figures/33_errores_mejor_modelo.png" width="100%"/></p>

<p align="center"><em><b>Figura 9.</b> Falsos positivos (arriba) y falsos negativos (abajo) con mayor confianza del ViT-Small en prueba.</em></p>

El AUC no cuenta toda la historia ante un generador nuevo. Sin GLIDE en el entrenamiento, los clasificadores sobre CLIP solo detectan el 42.7 % de sus falsas con el umbral de 0.5, aunque su AUC siga en 0.944: el modelo todavía ordena bien las imágenes, pero el umbral aprendido con los otros generadores ya no es el adecuado.

---

## 7. Limitaciones y trabajo futuro

La clase real de DeepGuardDB es muy homogénea: todas las fotos se reescalaron y se guardaron como JPEG con calidad 75 con el mismo procedimiento. Los modelos con fine-tuning aprovechan parte de esa homogeneidad, por lo que conviene evaluarlos con fotos reales de otras fuentes y resoluciones antes de usarlos fuera de este conjunto. La evidencia de este sesgo se apoya en solo 7 imágenes de validación y prueba.

Todos los modelos dependen de las frecuencias altas y fallan con imágenes desenfocadas. Aumentar los datos de entrenamiento con desenfoque y recompresión podría hacerlos más robustos.

Ante un generador nuevo, el umbral de decisión pierde calibración aunque el AUC se mantenga. Recalibrarlo con unas pocas imágenes del generador nuevo es una mejora directa.

Los cuatro generadores del conjunto son de 2021 a 2023. Evaluar generadores más recientes permitiría medir si la ventaja de CLIP congelado se sostiene.

---

## 8. Conclusiones

En DeepGuardDB, las representaciones aprendidas por redes profundas superan por mucho a las características hechas a mano: el mejor modelo base se queda en 0.945 de AUC en prueba, y la ResNet-50, CLIP ViT-L/14 y el ViT-Small pasan de 0.995. Dentro de la distribución de entrenamiento los tres modelos profundos están prácticamente empatados, y la diferencia real aparece fuera de ella. Con resoluciones y generadores no vistos, CLIP ViT-L/14 congelado con una regresión logística es el más robusto (0.986 en `prueba_extra` y 0.978 de AUC medio dejando un generador fuera), es el menos afectado por la homogeneidad de la clase real y usa el clasificador más simple. Por eso lo elegimos como el mejor modelo, aunque el ViT-Small con fine-tuning tenga el AUC más alto en prueba (0.998).

---

## Referencias

- Chen, T., & Guestrin, C. (2016). XGBoost: A Scalable Tree Boosting System. *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*, 785–794.
- Dosovitskiy, A., et al. (2021). An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale. *International Conference on Learning Representations*.
- He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep Residual Learning for Image Recognition. *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition*, 770–778.
- Ojha, U., Li, Y., & Lee, Y. J. (2023). Towards Universal Fake Image Detectors that Generalize Across Generative Models. *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition*, 24480–24489.
- Oquab, M., et al. (2024). DINOv2: Learning Robust Visual Features without Supervision. *Transactions on Machine Learning Research*.
- Pedregosa, F., et al. (2011). Scikit-learn: Machine Learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830.
- Radford, A., et al. (2021). Learning Transferable Visual Models From Natural Language Supervision. *Proceedings of the 38th International Conference on Machine Learning*, 8748–8763.
- Reghioua, I., Namani, M. Y., Bendiab, G., Labiod, M. A., & Shiaeles, S. (2024). *DeepGuardDB: Real and Text-to-Image Synthetic Images Dataset*. IEEE DataPort. https://dx.doi.org/10.21227/10ap-pk52

---

## Apéndice A. Reproducibilidad

### Estructura del repositorio

```
.
├── proyecto_final.py               # script principal: ejecuta todo el pipeline
├── requirements.txt                # versiones exactas (Python 3.12)
├── src/
│   ├── config.py                   # rutas, generadores y semilla
│   ├── datos.py                    # S3.1–3.2: manifiesto, exclusiones y partición
│   ├── transformaciones.py         # S3.3: recortes comunes
│   ├── caracteristicas.py          # S3.4: características hechas a mano
│   ├── baseline.py                 # S3.4: XGBoost, Random Forest y SVM-RBF
│   ├── modelos_profundos.py        # S3.5–3.6: datos, arquitecturas y bucle de entrenamiento
│   ├── cnn.py                      # S3.5: ResNet-50
│   ├── vit.py                      # S3.6: Niveles A y B
│   ├── evaluacion.py               # métricas y gráficas comunes
│   ├── comparacion.py              # S5.1–5.3: tabla comparativa y dejar un generador fuera
│   └── robustez.py                 # S5.4: auditoría de fugas y prueba de robustez
├── notebooks/
│   ├── 1-analisis_exploratorio.ipynb   # S2.2
│   ├── 2-preprocesamiento.ipynb        # S3.1–3.3
│   ├── 3-baseline.ipynb                # S3.4
│   ├── 4-cnn.ipynb                     # S3.5
│   ├── 5-vit.ipynb                     # S3.6
│   └── 6-comparacion.ipynb             # S5–6
├── data/
│   ├── raw/                        # DeepGuardDB original (excluido de git)
│   └── processed/                  # manifiesto, partición, características y embeddings (excluido de git)
├── models/                         # pesos .pt y modelos .joblib (excluido de git)
├── resultados/                     # métricas y predicciones de todos los modelos en CSV
└── reports/figures/
```

### Datos

IEEE DataPort pide iniciar sesión con una cuenta gratuita de IEEE, por lo que la descarga no se puede automatizar. Se descarga `DeepGuardDB_v1.zip` desde [https://dx.doi.org/10.21227/10ap-pk52](https://dx.doi.org/10.21227/10ap-pk52) y se descomprime en `data/raw/DeepGuardDB_v1/`, de modo que exista `data/raw/DeepGuardDB_v1/json_files/`. Para usar otra ubicación se define la variable de entorno `DEEPGUARD_DIR` con la carpeta que contiene `json_files/`. En [`data/README.md`](data/README.md) está la estructura esperada. El código nunca modifica los archivos originales.

### Ejecución

```powershell
py -3.12 -m venv .venv
.venv\Scripts\activate               # en Linux: source .venv/bin/activate
python -m pip install -r requirements.txt

python proyecto_final.py                          # todos los pasos, usando las cachés
python proyecto_final.py --pasos datos baseline   # solo algunos pasos
python proyecto_final.py --recalcular             # ignora las cachés y entrena todo de nuevo
```

`requirements.txt` instala PyTorch 2.7.1 con CUDA 11.8, la última versión con soporte para GPU Pascal como la GTX 1070. El script fija la semilla, imprime la huella de la partición y termina con la tabla comparativa de las métricas obligatorias en entrenamiento y prueba. Los pasos también pueden correrse por separado con `python -m src.<módulo>`.

| Paso | Contenido | Desde cero (GTX 1070) |
|:--|:--|:--:|
| `datos` | Manifiesto, exclusiones y partición verificada | ~5 min |
| `baseline` | Características y búsqueda de hiperparámetros | ~20 min |
| `cnn` | Fine-tuning de ResNet-50 (~2.3 min por época) | ~25 min |
| `vit` | Embeddings de los tres extractores, sus clasificadores y fine-tuning de ViT-Small | ~50 min |
| `evaluacion` | Comparación, dejar un generador fuera, auditoría y robustez | ~35 min |

Ningún paso caro se recalcula si su resultado ya existe en `data/processed/`, `models/` o `resultados/`. Con las cachés completas (unos 350 MB, que no se suben a GitHub por su tamaño), el script tarda unos 6 minutos con GPU y reproduce de forma exacta las cifras de `resultados/`. Sin ellas, los pasos `cnn` y `vit` necesitan GPU, y el script indica qué archivos faltan si no la encuentra.

---

## Apéndice B. Demo en vivo

La carpeta `app/` contiene una demo de Streamlit con el modelo elegido, CLIP ViT-L/14 + regresión logística, lista para publicarse en Streamlit Community Cloud. Permite subir una imagen, ver el recorte de 224 × 224 que analiza el modelo y su probabilidad de ser generada, probar ejemplos del conjunto de prueba y consultar los resultados principales. Aplica exactamente el mismo preprocesamiento del proyecto, y sus probabilidades en CPU coinciden con las de `resultados/` (diferencia máxima de 1.7·10⁻⁵). Tarda alrededor de 1.3 s por imagen.

```
app/
├── app.py                 # interfaz de Streamlit
├── clasificador.py        # preprocesamiento y torre de imagen de CLIP (no depende de src/ ni del dataset)
├── preparar_recursos.py   # copia el modelo, los ejemplos, las figuras y las tablas desde el proyecto
├── .streamlit/config.toml # tema: paleta azul y fuente Montserrat
├── assets/                # escudo del IIMAS y franja de logos
├── modelos/               # Pipeline de sklearn (escalador y regresión logística)
├── ejemplos/              # 16 imágenes del conjunto de prueba, 2 por generador y clase
├── figuras/, resultados/  # figuras y tablas que muestra la demo
├── requirements.txt       # dependencias para CPU
├── Dockerfile             # alternativa en contenedor (descarga los pesos de CLIP al construirse)
└── README.md              # descripción de la demo (y configuración si se publica en Hugging Face)
```

Para probarla en local se corre desde la carpeta `app/`, donde está el tema (`.streamlit/config.toml`, con la paleta azul del proyecto y la fuente Montserrat):

```powershell
python -m pip install streamlit==1.67.0
cd app
streamlit run app.py
```

La demo se publica gratis en [Streamlit Community Cloud](https://share.streamlit.io), que la despliega directo desde este repositorio de GitHub:

1. Iniciar sesión en [share.streamlit.io](https://share.streamlit.io) con la cuenta de GitHub que administra el repositorio.
2. **Create app** → *Deploy a public app from GitHub* → repositorio, rama `main` y archivo principal `app/app.py`.
3. En *Advanced settings*, elegir **Python 3.12** y desplegar.

Community Cloud instala `app/requirements.txt` (PyTorch para CPU) y aplica el tema de `.streamlit/config.toml`, que debe estar en la raíz del repositorio. En el primer arranque descarga los pesos de CLIP, por lo que tarda algunos minutos. El límite de memoria de Community Cloud es de 2.7 GB, así que la demo carga únicamente la torre de imagen de CLIP, leyendo del archivo safetensors solo los tensores que necesita: el pico medido en un contenedor con ese límite fue de 1.04 GB, frente a 2.70 GB al cargar el modelo completo, con las mismas probabilidades.

La carpeta también incluye un `Dockerfile` para publicarla en cualquier servicio de contenedores, por ejemplo Hugging Face Spaces con el SDK de Docker, que desde 2026 requiere una suscripción PRO. Si se vuelven a entrenar los modelos, `python app/preparar_recursos.py` actualiza los recursos de la demo.

---

## Cita

```bibtex
@misc{zamora_perez_2026_deepguard,
  title  = {Detección de imágenes generadas por IA con características hechas a mano, CNN y Vision Transformers},
  author = {Zamora, Ángel J. and Pérez, Ángel N.},
  year   = {2026},
  note   = {Proyecto final de Aprendizaje Automático, Licenciatura en Ciencia de Datos, IIMAS, UNAM}
}
```

## Licencia

El conjunto de datos DeepGuardDB se distribuye bajo la licencia [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) de sus autores originales.
