FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1
WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .

EXPOSE 8000
CMD ["sh", "-c", "python src/pipeline.py && python dashboard/build_dashboard.py && python report/fill_report.py && python -m http.server 8000 --directory outputs/dashboard"]
