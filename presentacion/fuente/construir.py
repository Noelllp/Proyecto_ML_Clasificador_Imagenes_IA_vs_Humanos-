"""Genera presentacion/index.html incrustando imágenes y datos en la plantilla (funciona sin internet)."""
import base64, io, json
from pathlib import Path
import numpy as np, pandas as pd
from PIL import Image
from sklearn.metrics import roc_curve, roc_auc_score

AQUI = Path(__file__).resolve().parent
RAIZ = AQUI.parents[1]
RES, FIG, ASSETS = RAIZ / 'resultados', RAIZ / 'reports' / 'figures', RAIZ / 'assets'

def data_uri(ruta, ancho=None, calidad=85):
    img = Image.open(ruta).convert('RGB')
    if ancho and img.width > ancho:
        img = img.resize((ancho, round(img.height * ancho / img.width)), Image.LANCZOS)
    b = io.BytesIO(); img.save(b, 'JPEG', quality=calidad)
    return 'data:image/jpeg;base64,' + base64.b64encode(b.getvalue()).decode()

def curvas_roc():
    fuentes = {'svm_rbf': 'predicciones_baseline.csv', 'resnet50': 'predicciones_cnn.csv',
               'clip_vitl14_logistica': 'predicciones_vit.csv', 'vit_small_ft': 'predicciones_vit_ft.csv'}
    malla = np.unique(np.concatenate([np.linspace(0, 1, 41), np.geomspace(1e-3, 1, 60)]))
    salida = {}
    for modelo, archivo in fuentes.items():
        d = pd.read_csv(RES / archivo)
        d = d[(d.modelo == modelo) & (d.conjunto == 'test')]
        fpr, tpr, _ = roc_curve(d.label, d.prob_fake)
        t = np.interp(malla, fpr, tpr)
        salida[modelo] = {'auc': round(roc_auc_score(d.label, d.prob_fake), 4),
                          'pts': [[round(a, 5), round(b, 4)] for a, b in zip(malla, t)]}
    return salida

html = (AQUI / 'plantilla.html').read_text(encoding='utf-8')
html = (html.replace('__IMG_REAL__', data_uri(ASSETS / '4900546628.jpg', calidad=92))
            .replace('__IMG_FAKE__', data_uri(ASSETS / 'image_fx_two_men_are_on_stage_giving_some_sort_of_pres.jpg', calidad=92))
            .replace('__IMG_FIG13__', data_uri(FIG / '13_transformaciones.png', 1680))
            .replace('__IMG_FIG28__', data_uri(FIG / '28_matriz_confusion_comparacion.png', 1680, 90))
            .replace('__ROC__', json.dumps(curvas_roc(), separators=(',', ':'))))
(AQUI.parent / 'index.html').write_text(html, encoding='utf-8')
print('OK', AQUI.parent / 'index.html', f'{len(html) / 1024:.0f} KB')
