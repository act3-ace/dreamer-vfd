ARG PIP_INDEX_URL
ARG POETRY_VERSION=1.6.1
ARG TENSORFLOW_TAG=2.16.1
ARG ACE_DT_VERSION=v1.11.0
ARG ACE_VSCODE_TAG=v0.13.28

FROM reg.git.act3-ace.com/ace/hub/vscode-server:${ACE_VSCODE_TAG} AS vscode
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
ARG PIP_INDEX_URL \
    POETRY_VERSION
ENV DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=off \
    POETRY_HOME="/opt/poetry" \
    POETRY_VIRTUALENVS_IN_PROJECT=true \
    POETRY_NO_INTERACTION=1 \
    PROJECT_DIR="/opt/project" \
    VENV_PATH="/opt/project/.venv"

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
    swig \
    # libcudnn8=8.1.1.33-1+cuda11.2 \
    && rm -rf /var/lib/apt/lists/* \
    && apt-get clean


# Install Poetry
# TODO create method for installing in 620
SHELL ["/bin/bash", "-o", "pipefail", "-c"]
RUN curl -sSL https://install.python-poetry.org | POETRY_HOME=${POETRY_HOME} POETRY_VERSION=${POETRY_VERSION} /usr/bin/python -

# Add poetry and venv to path
ENV PATH="$POETRY_HOME/bin:$VENV_PATH/bin:$PATH"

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
# due to sheeprl installing with github packages, the hash can't be resolved and throws an error
# so use poetry install instead
RUN poetry install --only main -vv --no-root

#########################################################################################
# Create the core ace hub dev container image
#########################################################################################
FROM vscode as code_dev

ARG POETRY_VERSION

ENV PIP_NO_CACHE_DIR=off \
    POETRY_HOME="/opt/poetry" \
    POETRY_VIRTUALENVS_IN_PROJECT=true \
    POETRY_NO_INTERACTION=1 \
    PROJECT_DIR="/opt/project" \
    POETRY_VIRTUALENVS_PATH="/opt/project/.venv" \
    GIT_ASKPASS=/ace/hub/envfile/GIT_ASKPASS

WORKDIR ${PROJECT_DIR}

RUN apt-get update && \
    apt-get install --no-install-recommends --yes \
        wget \
        bzip2 \
        ca-certificates \
        git \
        tini \
        bash-completion \
        locales \
        tmux \
        unzip \
        libgl1-mesa-dev \
        libgl1-mesa-glx \
        libglfw3 \
        libglew-dev \
        libosmesa6-dev \
        software-properties-common \
        net-tools \
        patchelf \
        swig \
        pre-commit

# Install Poetry
# TODO create method for installing in 620
SHELL ["/bin/bash", "-o", "pipefail", "-c"]
RUN curl -sSL https://install.python-poetry.org | POETRY_HOME=${POETRY_HOME} POETRY_VERSION=${POETRY_VERSION} /usr/bin/python -

# Add poetry and venv to path
ENV PATH="$POETRY_HOME/bin:$VENV_PATH/bin:$PATH"

COPY . .

RUN poetry install --with lint,test,dev,torch && \
    code-server --force \
        --install-extension alefragnani.project-manager \
        --install-extension bierner.markdown-preview-github-styles \
        --install-extension DavidAnson.vscode-markdownlint \
        --install-extension donjayamanne.python-environment-manager \
        --install-extension eamodio.gitlens \
        --install-extension exiasr.hadolint \
        --install-extension foxundermoon.shell-format \
        --install-extension GitLab.gitlab-workflow \
        --install-extension KevinRose.vsc-python-indent \
        --install-extension mhutchie.git-graph \
        --install-extension ms-python.black-formatter \
        --install-extension ms-python.isort \
        --install-extension ms-python.mypy-type-checker \
        --install-extension ms-python.pylint \
        --install-extension ms-python.python \
        --install-extension ms-vscode.test-adapter-converter \
        --install-extension njpwerner.autodocstring \
        --install-extension redhat.vscode-yaml \
        --install-extension shardulm94.trailing-spaces \
        --install-extension shd101wyy.markdown-preview-enhanced \
        --install-extension streetsidesoftware.code-spell-checker \
        --install-extension tamasfe.even-better-toml \
        --install-extension yzhang.markdown-all-in-one

# set up pre-commit
RUN curl -L -o /bin/hadolint https://github.com/hadolint/hadolint/releases/download/v2.12.0/hadolint-Linux-x86_64 && chmod +x /bin/hadolint
RUN pre-commit install --install-hooks

# launch code server
CMD ["code-server", "/opt/project/.vscode/dev/dev-workspace.code-workspace", "--auth", "none", "--port", "8888", "--host", "0.0.0.0"]

#########################################################################################
# the CI/CD pipeline uses the last stage by default so set your stage for CI/CD here with FROM your_ci_cd_stage as cicd
# this image should be able to run and test your source code
# python CI/CD jobs assume a python executable will be in the PATH to run all testing, documentation, etc.
#########################################################################################
FROM poetry_install as cicd

COPY . .

# add ace-dt
COPY --from=acedt /ko-app/ace-dt /usr/local/bin/ace-dt

RUN poetry install --only test,lint,docs -vv
