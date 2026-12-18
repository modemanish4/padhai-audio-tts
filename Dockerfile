FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY server.py .
RUN mkdir -p voices && python -c "import urllib.request; [urllib.request.urlretrieve(u, p) for u, p in [('https://huggingface.co/rhasspy/piper-voices/resolve/main/hi/hi_IN/pratham/medium/hi_IN-pratham-medium.onnx', 'voices/hi_IN-pratham-medium.onnx'), ('https://huggingface.co/rhasspy/piper-voices/resolve/main/hi/hi_IN/pratham/medium/hi_IN-pratham-medium.onnx.json', 'voices/hi_IN-pratham-medium.onnx.json'), ('https://huggingface.co/rhasspy/piper-voices/resolve/main/hi/hi_IN/priyamvada/medium/hi_IN-priyamvada-medium.onnx', 'voices/hi_IN-priyamvada-medium.onnx'), ('https://huggingface.co/rhasspy/piper-voices/resolve/main/hi/hi_IN/priyamvada/medium/hi_IN-priyamvada-medium.onnx.json', 'voices/hi_IN-priyamvada-medium.onnx.json'), ('https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/amy/medium/en_US-amy-medium.onnx', 'voices/en_US-amy-medium.onnx'), ('https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/amy/medium/en_US-amy-medium.onnx.json', 'voices/en_US-amy-medium.onnx.json')]]"
EXPOSE 10000
CMD ["python", "server.py"]
