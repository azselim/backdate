# Sandbox for the run_python tool. Versions are pinned to 2024 releases on purpose:
# a package newer than the simulated date would tell the model what year it really is.
FROM python:3.12.8-slim
RUN apt-get update && apt-get install -y --no-install-recommends faketime && rm -rf /var/lib/apt/lists/* \
    && ln -s /usr/lib/*/faketime/libfaketime.so.1 /usr/local/lib/libfaketime.so.1
RUN pip install --no-cache-dir numpy==2.2.1 pandas==2.2.3 scipy==1.14.1 statsmodels==0.14.4
