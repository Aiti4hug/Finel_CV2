FROM python:3.10-slim

# Отключаем кэш и буферизацию
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# Рабочая директория
WORKDIR /app

# Устанавливаем системные зависимости (нужны для OpenCV)
RUN apt-get update && apt-get install -y \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Копируем зависимости
COPY req.txt .

# Обновляем pip и ставим зависимости
RUN pip install --upgrade pip \
    && pip install -r req.txt

# Копируем весь проект
COPY . .

# Команда запуска
CMD ["python", "main.py"]
