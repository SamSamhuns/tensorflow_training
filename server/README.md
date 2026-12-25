# Model Webserver

Serve the trained savedmodel with a FastAPI+uvicorn webserver with triton-server on a HTTP API endpoint.

## Add the model

Do this before you build the docker image. `MODEL_NAME` must be one of the names in `ModelName` in `server.py`, for example `mobilenetv3_large`.

```shell
# run in the server directory; train.py writes served_model
cp -r ../checkpoints/EXPERIMENT_NAME/RUN_ID/models/served_model triton_server/models/MODEL_NAME
```

## Docker Setup (Recommended)

```shell
# build docker
bash scripts/build_server_docker.sh
# run docker
bash scripts/run_server_docker.sh -p EXPOSED_HTTP_PORT -g CUDA_DEVICE_NUM
```

## Local Setup

```shell
# inside a virtual env or conda env
pip install -r requirements_server
# run the webserver
bash scripts/start_servers.sh
```