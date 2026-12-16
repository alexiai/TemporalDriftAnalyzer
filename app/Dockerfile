FROM python:3.11-slim
WORKDIR /app
COPY requirements-web.txt .
RUN pip install --no-cache-dir -r requirements-web.txt
COPY dashboard.py .
COPY drift_analyzer drift_analyzer
COPY static static
COPY data/processed data/processed
COPY results/first_results results/first_results
ENV DASHBOARD_HOST=0.0.0.0 PORT=8051 PYTHONDONTWRITEBYTECODE=1
USER 10001
EXPOSE 8051
CMD ["python", "dashboard.py"]
