# 📁 Carpeta de Datos
Esta carpeta **no contiene los archivos del dataset original** por motivos de tamaño y licencia.  
Para obtener los datos, ejecuta el siguiente comando en la raíz del proyecto:

python src/download_data.py

El script descargará automáticamente el dataset desde Kaggle: [Agricultural Pests Image Dataset](https://www.kaggle.com/datasets/vencerlanz09/agricultural-pests-image-dataset)

## 🧱 Estructura esperada después de la descarga
data/
├── raw/        # Archivos originales descargados
├── pests/      # Dataset organizado por clases
└── split/      # Conjuntos de entrenamiento, validación y prueba

⚠️ **Nota:** asegúrate de tener configurado tu token de Kaggle en `~/.kaggle/kaggle.json` antes de ejecutar el script.
