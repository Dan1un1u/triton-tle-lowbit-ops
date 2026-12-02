ARG BASE_IMAGE
FROM ${BASE_IMAGE}

WORKDIR /opt/flagos-qwen3-int8
COPY bench_e2e.py /opt/flagos-qwen3-int8/bench_e2e.py
ENTRYPOINT ["python3", "/opt/flagos-qwen3-int8/bench_e2e.py"]
