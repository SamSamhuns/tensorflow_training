# poetry.lock includes the CUDA libraries (tensorflow[and-cuda]); the host supplies only the NVIDIA driver
FROM python:3.12

# maintainer
LABEL maintainer="fname.lname@domain.com"

# set username & uid inside docker
ARG UNAME=user1
ARG UID=1000
ENV WORKDIR="/home/$UNAME/tensorflow_training"

# add user UNAME as a member of the sudoers group
RUN useradd -rm --home-dir "/home/$UNAME" --shell /bin/bash -g root -G sudo -u "$UID" "$UNAME"

# set workdir
WORKDIR ${WORKDIR}

ENV PYTHONDONTWRITEBYTECODE 1
ENV PYTHONUNBUFFERED 1

# setup virtual env for python
ENV VIRTUAL_ENV="/home/$UNAME/venv"
RUN python3 -m venv $VIRTUAL_ENV
ENV PATH="$VIRTUAL_ENV/bin:$PATH"

# install the locked python dependencies into VIRTUAL_ENV; poetry has its own venv
RUN python3 -m venv /opt/poetry && /opt/poetry/bin/pip install --no-cache-dir poetry==2.4.1
COPY pyproject.toml poetry.lock ./
RUN /opt/poetry/bin/poetry install --only main --no-root --no-interaction --no-cache

# freq changing files are added below
COPY . "$WORKDIR"

# change file ownership to docker user
RUN chown -R "$UNAME" "$WORKDIR"

USER "$UNAME"
