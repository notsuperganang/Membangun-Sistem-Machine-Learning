FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r requirements.txt
COPY prometheus_exporter.py /app/prometheus_exporter.py
COPY sample_input.json /app/sample_input.json
EXPOSE 8000
CMD ["python", "/app/prometheus_exporter.py"]