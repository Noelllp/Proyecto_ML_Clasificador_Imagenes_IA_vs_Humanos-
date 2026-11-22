# Datos

El dataset no se sube a GitHub porque pesa cerca de 1.6 GB. Para usarlo hay que descargarlo de [IEEE DataPort](https://dx.doi.org/10.21227/10ap-pk52), descomprimir `DeepGuardDB_v1.zip` y dejarlo en alguna de estas ubicaciones.

1. `data/raw/DeepGuardDB_v1/` dentro de este repositorio.
2. Junto al repositorio, en `../DeepGuardDB_v1/DeepGuardDB_v1/` (así está en la máquina original).
3. En cualquier otra ruta, siempre que se defina la variable de entorno `DEEPGUARD_DIR` apuntando a ella.

`src/config.py` revisa esas tres opciones y usa la primera que encuentre.

La carpeta descomprimida debe verse así.

```
DeepGuardDB_v1/
├── SD_dataset/      ├── real/  └── fake/
├── DALLE_dataset/   ├── real/  └── fake/
├── IMAGEN_dataset/  ├── real/  └── fake/
├── GLIDE_dataset/   ├── real/  └── fake/
└── json_files/
    ├── DeepGuardDB.json   (las 6,500 parejas juntas)
    ├── sd_json.json
    ├── dalle3_json.json
    ├── imagen_json.json
    └── glide_json.json
```

`data/processed/` guarda archivos generados por los notebooks, por ejemplo la tabla de metadatos que produce el EDA. Tampoco se sube al repositorio porque se puede volver a generar.
