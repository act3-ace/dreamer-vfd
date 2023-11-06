ARG PIP_INDEX_URL
ARG POETRY_VERSION=1.3.0
ARG TENSORFLOW_TAG=2.13.0
ARG ACE_DT_VERSION=v1.3.8

FROM reg.git.act3-ace.com/ace/data/tool/ace-dt:${ACE_DT_VERSION} as acedt
FROM index.docker.io/tensorflow/tensorflow:${TENSORFLOW_TAG} as develop
# FROM nvcr.io/nvidia/cuda:11.7.0-base-ubuntu20.04 as develop

# #######################################################################################
# develop stage contains base requirements. Used as base for all other stages.

#   (1) APT Install deps for the base development only - i.e. items for running code
#   (2) Install the repository requirements
#   (3) logs file created

# ########################################################################################

# Re-declare ARGs
ARG PIP_INDEX_URL
ENV DEBIAN_FRONTEND=noninteractive
# Run basic app installs here
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    curl \
    build-essential \
    git \
    host \
    vim \
    net-tools \
    openssh-server \
    iproute2 \
    inetutils-ping \
    python3-dev \
    python-is-python3 \
    python3-pip \
    python3-venv \
    # libcudnn8=8.1.1.33-1+cuda11.2 \
    && rm -rf /var/lib/apt/lists/* \
    && apt-get clean 

# Install Poetry
# TODO create method for installing in 620
SHELL ["/bin/bash", "-o", "pipefail", "-c"]
RUN curl -sSL https://install.python-poetry.org | POETRY_HOME=/usr/local POETRY_VERSION=${POETRY_VERSION} /usr/bin/python - 

# Test that it is installed correctly
RUN poetry --version

#########################################################################################
# Python package installs 
#########################################################################################
FROM develop as poetry_install

# You may need to update pip to prevent package install issues
RUN python -m pip --version && python3 -m pip install --no-cache-dir --upgrade pip

WORKDIR /opt/project

COPY pyproject.toml poetry.lock ./

# export requirements.txt and then pip install - better for docker container
RUN poetry export -f requirements.txt -o requirements.main.txt --only main -vv && \
pip install --no-cache-dir -r requirements.main.txt


#########################################################################################
# Stage to create jupyter notebook for training in ace hub
#########################################################################################
FROM poetry_install as ace_hub_jupyter
# TODO build off ace-hub image https://git.act3-ace.com/ace/hub/custom-jupyter, 
# will need to install tensor packages if used. Will need to do for
# functionality in 620

# RUN poetry install --only jupyter
RUN poetry export -f requirements.txt -o requirements.ace-hub.txt --only ace-hub -vv && \
pip install --no-cache-dir -r requirements.ace-hub.txt

WORKDIR /opt/appuser

# Install tini
ENV TINI_VERSION v0.19.0
ADD https://github.com/krallin/tini/releases/download/${TINI_VERSION}/tini /tini
RUN chmod +x /tini
ENTRYPOINT ["/tini", "-g", "--"]

COPY jupyter_notebooks/config/jupyter_server_config.py /root/.jupyter/jupyter_server_config.py
COPY jupyter_notebooks code/
COPY  code/

# add ace-dt to be able to use in jupyter terminal
COPY --from=acedt /ko-app/ace-dt /usr/local/bin/ace-dt


ENV ACE_INSTANCE_NAME $HOSTNAME
CMD ["/bin/sh", "-c", "jupyter lab --ServerApp.base_url=/proxy/straight/${ACE_INSTANCE_NAME}-8888/"]

#########################################################################################
# Stage to create production server
#########################################################################################
FROM poetry_install as server

# pip install fastapi uvicorn pydantic
RUN poetry export -f requirements.txt -o requirements.server.txt --only server -vv && \
pip install --no-cache-dir -r requirements.server.txt
COPY . . 
RUN pip install --no-cache-dir -e .

WORKDIR /opt/project/


EXPOSE 8000
ENV SHELL=/bin/bash
ENTRYPOINT ["uvicorn", "main:app", "--host=0.0.0.0", "--port=8000"]

#########################################################################################
# the CI/CD pipeline uses the last stage by default so set your stage for CI/CD here with FROM your_ci_cd_stage as cicd
# this image should be able to run and test your source code
# python CI/CD jobs assume a python executable will be in the PATH to run all testing, documentation, etc.
#########################################################################################
FROM server as cicd

COPY . . 

# add ace-dt
COPY --from=acedt /ko-app/ace-dt /usr/local/bin/ace-dt

RUN poetry export -f requirements.txt -o requirements.cicd.txt --only test,lint,docs -vv && \
pip install --no-cache-dir -r requirements.cicd.txt

#########################################################################################
# Stage to create python job container image
#########################################################################################
FROM poetry_install as python_job_container

RUN poetry export -f requirements.txt -o requirements.python_job_container.txt --only tensor,job -vv && \
pip install --no-cache-dir -r requirements.python_job_container.txt

# add ace-dt to be able to use in jupyter terminal
COPY --from=acedt /ko-app/ace-dt /usr/local/bin/ace-dt

COPY /k8s_scripts/ ./
