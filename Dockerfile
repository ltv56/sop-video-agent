FROM python:3.12-slim

WORKDIR /app
# torchvision too: open_clip needs it, and a PyPI torchvision that pins another torch
# version would pull the multi-GB CUDA build.
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install --no-cache-dir ".[embed]"

EXPOSE 8000
CMD ["uvicorn", "sop_video_agent.api:app", "--host", "0.0.0.0", "--port", "8000"]
