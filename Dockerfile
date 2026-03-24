FROM litellm/litellm:v1.82.3-stable

USER root

RUN pip install --no-cache-dir "headroom-ai"