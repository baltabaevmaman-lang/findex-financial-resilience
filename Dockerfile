# Full containerisation: builds an image that runs the Streamlit app with the exact locked dependencies.
#   docker build -t findex-ml .
#   docker run -p 8501:8501 findex-ml        -> open http://localhost:8501
FROM python:3.13-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .
EXPOSE 8501
CMD ["streamlit", "run", "app/Home.py", "--server.port=8501", "--server.address=0.0.0.0"]
