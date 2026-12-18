FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY server.py .
# Kul 6 voice: Hindi male/female/male + English female/male/female (sab free)
RUN mkdir -p voices && python -m piper.download_voices --data-dir voices \
    hi_IN-pratham-medium hi_IN-priyamvada-medium hi_IN-rohan-medium \
    en_US-amy-low en_US-joe-medium en_US-kristin-medium
EXPOSE 10000
CMD ["python", "server.py"]
