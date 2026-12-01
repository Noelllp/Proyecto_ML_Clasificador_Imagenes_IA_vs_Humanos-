# Imagen de la demo para Hugging Face Spaces (SDK de Docker). Spaces ejecuta el contenedor con el usuario 1000.
FROM python:3.12-slim

RUN useradd -m -u 1000 usuario
USER usuario
ENV HOME=/home/usuario \
    PATH=/home/usuario/.local/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    HF_HUB_DISABLE_SYMLINKS_WARNING=1
WORKDIR /home/usuario/app

COPY --chown=usuario requirements.txt .
RUN pip install --no-cache-dir --user -r requirements.txt

# Se descargan los pesos de CLIP ViT-L/14 al construir la imagen para que la app no tarde en el primer uso
RUN python -c "from open_clip import pretrained as p; p.download_pretrained(p.get_pretrained_cfg('ViT-L-14', 'openai'))"

COPY --chown=usuario . .

EXPOSE 7860
# Spaces muestra la app dentro de un iframe, por eso se desactiva la protección XSRF (si no, falla la subida de archivos)
CMD ["streamlit", "run", "app.py", "--server.port=7860", "--server.address=0.0.0.0", \
     "--server.enableXsrfProtection=false", "--server.enableCORS=false", "--browser.gatherUsageStats=false"]
