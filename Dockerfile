FROM node:24-slim AS dashboard
WORKDIR /dashboard
COPY dashboard/package.json dashboard/package-lock.json ./
RUN npm ci
COPY dashboard ./
RUN npm run build

FROM python:3.12-slim

WORKDIR /app
# torchvision too: open_clip needs it, and a PyPI torchvision that pins another torch
# version would pull the multi-GB CUDA build.
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install --no-cache-dir ".[embed]"
# the dashboard reads the published runs and the camera zones; frames need data/ and are
# left out of the image, so the dashboard shows a note instead of pictures
COPY results ./results
COPY config ./config
COPY eval/labels.jsonl ./eval/labels.jsonl
COPY --from=dashboard /dashboard/dist ./dashboard/dist

EXPOSE 8000
CMD ["uvicorn", "sop_video_agent.api:app", "--host", "0.0.0.0", "--port", "8000"]
