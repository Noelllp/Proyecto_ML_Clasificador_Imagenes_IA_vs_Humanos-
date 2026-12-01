"""Demo en vivo del detector de imágenes generadas por IA (CLIP ViT-L/14 + regresión logística).

Uso local desde la carpeta app/ (ahí está .streamlit/config.toml con el tema):
    cd app
    streamlit run app.py
"""
import base64
from pathlib import Path

import pandas as pd
import streamlit as st

from clasificador import UMBRAL, DetectorCLIP, abrir

CARPETA = Path(__file__).resolve().parent
ESCUDO = CARPETA / 'assets' / 'iimas_azul.png'
FRANJA_LOGOS = CARPETA / 'assets' / 'logoinst.png'
REPOSITORIO = 'https://github.com/Noelllp/Proyecto_ML_Clasificador_Imagenes_IA_vs_Humanos-'
NOMBRES = {'svm_rbf': 'SVM-RBF (modelo base)', 'resnet50': 'ResNet-50 (fine-tuning)',
           'clip_vitl14_logistica': 'CLIP ViT-L/14 + LR (esta demo)', 'clip_vitl14_mlp': 'CLIP ViT-L/14 + MLP',
           'vit_small_ft': 'ViT-Small (fine-tuning)'}
GENERADORES = {'SD': 'Stable Diffusion', 'DALLE3': 'DALL·E 3', 'IMAGEN': 'Imagen', 'GLIDE': 'GLIDE'}

st.set_page_config(page_title = 'Detector de imágenes generadas por IA', page_icon = str(ESCUDO), layout = 'wide')


@st.cache_resource(show_spinner = 'Cargando CLIP ViT-L/14. La primera vez tarda alrededor de un minuto...')
def cargar_detector():
    """
    Función que carga el detector una sola vez y lo comparte entre todas las sesiones

    inputs:
    --------
        Ninguno

    outputs:
    --------
        DetectorCLIP: Detector listo para predecir
    """
    return DetectorCLIP()


@st.cache_data
def leer_csv(nombre):
    """
    Función que lee una tabla de la carpeta de la app

    inputs:
    --------
        nombre (str): Ruta relativa del CSV dentro de app/

    outputs:
    --------
        pandas.DataFrame: Contenido del CSV
    """
    return pd.read_csv(CARPETA / nombre)


def mostrar_resultado(resultado):
    """
    Función que muestra la probabilidad, el veredicto y el recorte que vio el modelo

    inputs:
    --------
        resultado (dict): Salida de DetectorCLIP.predecir

    outputs:
    --------
        None
    """
    prob = resultado['prob_fake']
    st.metric('Probabilidad de que sea generada por IA', f'{prob:.1%}')
    st.progress(prob)
    if prob >= UMBRAL:
        st.error(f'**Generada por IA** (probabilidad ≥ {UMBRAL:.0%})')
    else:
        st.success(f'**Real** (probabilidad < {UMBRAL:.0%})')
    st.image(resultado['recorte'], caption = 'Recorte de 224 × 224 que analizó el modelo', width = 224)


# Barra lateral: la franja de logos es gris claro, pensada para el fondo oscuro de la barra
with st.sidebar:
    st.image(str(FRANJA_LOGOS), width = 'stretch')
    st.header('Acerca de')
    st.markdown(
        'Demo del proyecto final de **Aprendizaje Automático** (Licenciatura en Ciencia de Datos, IIMAS, UNAM) '
        'de Ángel J. Zamora y Ángel N. Pérez.\n\n'
        'El modelo es **CLIP ViT-L/14 congelado con una regresión logística**, entrenado con '
        '[DeepGuardDB](https://dx.doi.org/10.21227/10ap-pk52), que contiene imágenes reales de COCO y Flickr30k '
        'y sus versiones generadas con Stable Diffusion, DALL·E 3, Imagen y GLIDE.\n\n'
        'Se eligió este modelo porque es el que mejor generaliza a resoluciones y generadores que no vio '
        'durante el entrenamiento.')
    st.markdown(f'[Código y reporte en GitHub]({REPOSITORIO})')
    st.info(
        '**Limitaciones.** Todas las fotos reales del entrenamiento se reescalaron a 512 píxeles y se guardaron '
        'como JPEG, así que fotos con otro procesamiento (por ejemplo, tomadas con un celular) pueden '
        'clasificarse como generadas con más frecuencia. El modelo tampoco funciona bien con imágenes '
        'desenfocadas ni conoce generadores más recientes. Es una demostración académica, no una herramienta '
        'de verificación.')

# Encabezado con el escudo del IIMAS a la izquierda del título
escudo_base64 = base64.b64encode(ESCUDO.read_bytes()).decode()
st.markdown(
    f'<div style="display:flex;align-items:flex-start;gap:1rem;margin-bottom:0.25rem;">'
    f'<img src="data:image/png;base64,{escudo_base64}" alt="Escudo del IIMAS" '
    f'style="height:4.5rem;flex-shrink:0;margin-top:0.35rem;"/>'
    f'<div><h1 style="margin:0;padding:0;color:#050A30;">Detector de imágenes generadas por IA</h1>'
    f'<p style="margin:0.2rem 0 0 0;color:#2B59C3;font-weight:500;">'
    f'CLIP ViT-L/14 + regresión logística · AUC de 0.995 en el conjunto de prueba de DeepGuardDB</p></div></div>',
    unsafe_allow_html = True)

pestana_probar, pestana_ejemplos, pestana_resultados = st.tabs(
    ['Probar una imagen', 'Ejemplos del conjunto de prueba', 'Resultados del proyecto'])

# Pestaña 1: imagen del usuario
with pestana_probar:
    st.markdown('Sube una imagen y el modelo estimará la probabilidad de que haya sido generada por IA. '
                'Se le aplica el mismo preprocesamiento que en el proyecto: se descarta el 10 % inferior '
                '(donde algunas imágenes de Stable Diffusion traen marca de agua) y se analiza el recorte '
                'central de 224 × 224 píxeles, sin reescalar.')
    archivo = st.file_uploader('Imagen (JPEG, PNG o WEBP)', type = ['jpg', 'jpeg', 'png', 'webp'])
    if archivo is not None:
        try:
            imagen = abrir(archivo)
        except Exception:
            st.error('No se pudo abrir el archivo como imagen.')
            st.stop()
        izquierda, derecha = st.columns([3, 2])
        with izquierda:
            st.image(imagen, caption = f'Imagen original ({imagen.width} × {imagen.height})', width = 'stretch')
        with derecha:
            try:
                with st.spinner('Analizando...'):
                    resultado = cargar_detector().predecir(imagen)
            except ValueError as error:
                st.error(str(error))
            else:
                mostrar_resultado(resultado)
                if max(imagen.size) > 1024:
                    st.info('La imagen es grande, así que el recorte de 224 píxeles cubre solo una porción pequeña '
                            'de la escena. El modelo se entrenó con imágenes de 512 píxeles.')

# Pestaña 2: ejemplos del conjunto de prueba
with pestana_ejemplos:
    ejemplos = leer_csv('ejemplos/ejemplos.csv')
    st.markdown(f'Estas {len(ejemplos)} imágenes son una muestra aleatoria del conjunto de prueba (2 por generador y '
                'clase), que el modelo nunca vio durante el entrenamiento. Al elegir una se vuelve a analizar en vivo '
                'y se compara con la probabilidad que se obtuvo en el proyecto.')
    opciones = {f'Ejemplo {k + 1:02d} · {GENERADORES[f.generador]} · {"generada" if f.clase == "fake" else "real"}': k
                for k, f in ejemplos.iterrows()}
    eleccion = st.selectbox('Ejemplo', list(opciones))
    fila = ejemplos.loc[opciones[eleccion]]
    imagen = abrir(CARPETA / 'ejemplos' / fila['archivo'])
    izquierda, derecha = st.columns([3, 2])
    with izquierda:
        st.image(imagen, caption = f'Etiqueta real: {"generada por IA" if fila["clase"] == "fake" else "real"} '
                                   f'({GENERADORES[fila["generador"]]})', width = 'stretch')
    with derecha:
        with st.spinner('Analizando...'):
            resultado = cargar_detector().predecir(imagen)
        mostrar_resultado(resultado)
        acierto = resultado['etiqueta'] == fila['clase']
        st.markdown(f'{"✅ Acierto" if acierto else "❌ Error"} · probabilidad obtenida en el proyecto: '
                    f'**{fila["prob_fake"]:.1%}**')

    tabla = ejemplos.assign(
        Generador = ejemplos['generador'].map(GENERADORES),
        Etiqueta = ejemplos['clase'].map({'real': 'real', 'fake': 'generada'}),
        Probabilidad = ejemplos['prob_fake'].map('{:.1%}'.format),
        Resultado = ['✅' if (p >= UMBRAL) == (c == 'fake') else '❌' for p, c in zip(ejemplos['prob_fake'], ejemplos['clase'])])
    st.dataframe(tabla[['archivo', 'Generador', 'Etiqueta', 'Probabilidad', 'Resultado']], hide_index = True)

# Pestaña 3: resultados del proyecto
with pestana_resultados:
    comparacion = leer_csv('resultados/comparacion.csv')
    comparacion = comparacion[comparacion['modelo'].isin(NOMBRES)]
    resumen = comparacion.pivot_table(index = 'modelo', columns = 'conjunto', values = 'auc_roc')[['test', 'prueba_extra']]
    resumen['accuracy'] = comparacion[comparacion['conjunto'] == 'test'].set_index('modelo')['accuracy']
    resumen = resumen.loc[list(NOMBRES)].rename(index = NOMBRES)
    resumen.columns = ['AUC en prueba', 'AUC con resoluciones no vistas', 'Accuracy en prueba']
    st.subheader('Comparación de modelos')
    st.markdown('Los modelos profundos casi empatan en el conjunto de prueba, pero CLIP congelado es el que mejor '
                'aguanta imágenes de resoluciones que no vio durante el entrenamiento.')
    st.dataframe(resumen.round(4))
    st.image(str(CARPETA / 'figuras' / '29_roc_pr_comparacion.png'),
             caption = 'Curvas ROC y Precision-Recall en el conjunto de prueba')
    st.image(str(CARPETA / 'figuras' / '31_generalizacion_resolucion.png'),
             caption = 'AUC en prueba y en el conjunto de resoluciones no vistas')

    st.subheader('Generadores que el modelo nunca vio')
    logo = leer_csv('resultados/logo.csv')
    logo = logo.pivot(index = 'modelo', columns = 'generador_fuera', values = 'auc_roc')[list(GENERADORES)]
    st.markdown('Cada modelo se reentrenó con tres generadores y se evaluó con el cuarto. CLIP pierde muy poco, '
                'salvo con GLIDE, el generador más distinto del grupo.')
    st.dataframe(logo.rename(index = NOMBRES, columns = GENERADORES).round(4))
    st.image(str(CARPETA / 'figuras' / '32_dejar_generador_fuera.png'), caption = 'AUC dejando un generador fuera')

    st.subheader('Robustez')
    st.markdown('La misma perturbación se aplicó a reales y falsas del conjunto de prueba. Recomprimir o reescalar '
                'casi no afecta a los modelos, pero el desenfoque sí.')
    st.image(str(CARPETA / 'figuras' / '34_robustez_perturbaciones.png'), caption = 'AUC y accuracy con cada perturbación')
