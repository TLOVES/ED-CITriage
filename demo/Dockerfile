FROM python:3.11-slim
WORKDIR /app
COPY . /app
RUN pip install --no-cache-dir -r requirements.txt
ENV PYTHONPATH=/app/src
EXPOSE 8501
CMD ["streamlit", "run", "demo/streamlit_app.py", "--server.address=0.0.0.0"]
