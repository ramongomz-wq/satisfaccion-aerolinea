# Imagen base oficial de Python 3.12 ligera (Linux Debian slim)
FROM python:3.12-slim

# Directorio de trabajo dentro del contenedor
WORKDIR /app

# 1) Copiar primero requirements.txt para aprovechar la caché de capas de Docker
COPY requirements.txt .

# 2) Instalar dependencias sin guardar caché de pip (imagen más ligera)
RUN pip install --no-cache-dir -r requirements.txt

# 3) Copiar el resto del proyecto (respetando .dockerignore)
COPY . .

# Documentar el puerto en el que escucha Streamlit
EXPOSE 8501

# Arrancar la aplicación Streamlit accesible desde fuera del contenedor
CMD ["streamlit", "run", "src/app.py", "--server.port=8501", "--server.address=0.0.0.0"]
