# Dreamer VFD Quick Start Guide

## Purpose

<!-- In this section, we tell the user what to expect in the quick start documentation for this product/process.

This should be a 1-2 sentence summary of the documentation. The first sentence is provided below. Add additional content if needed. -->

This Quick Start Guide is for users who have already installed Dreamer VFD and who are ready to take advantage of its features.

You will be guided through the steps necessary to begin using Dreamer VFD
<!-- Include a Table of Contents that links to steps below if possible -->

Contents for Dreamer VFD Quick Start Guide

- [Dreamer VFD Quick Start Guide](#dreamer-vfd-quick-start-guide)
  - [Purpose](#purpose)
  - [Configuration](#configuration)
    - [Prerequisites](#prerequisites)
    - [Set up locally](#set-up-locally)
    - [Set up in ACEHUB](#set-up-in-acehub)
  - [Initial Usage](#initial-usage)
  - [Additional Resources](#additional-resources)

## Configuration

<!-- This section will begin with a summary of the overall initial configuration process or set up steps a user must complete to begin interacting with the product.-->

This can be ran locally or in an ACEHUB pod. The development images for pods are found [here](https://git.act3-ace.com/stalwart/dreamer-vfd/container_registry/).

### Prerequisites

Dreamer VFD requires the following prerequisites:

- Git installed
- Poetry installed

Notes about prerequisites:

- prerequisites only apply to local developement

### Set up locally

The set up commands below assume you have poetry installed on you system. See the [poetry docs](https://python-poetry.org/docs/) to install poetry.

```bash

git clone https://git.act3-ace.com/stalwart/dreamer-vfd.git
cd dreamer-vfd
poetry install

```

### Set up in ACEHUB

Launch an ACEHUB pod with `reg.git.act3-ace.com/stalwart/dreamer-vfd/development/code_dev:latest`.

After the pod is open, run a basic script to pull repository updates and configure git.

```bash

git remote set-url origin https://${ACE_USER}@git.act3-ace.com/stalwart/dreamer-vfd.git
git pull
git checkout main
git config --global user.name "<your-username>"
git config --global user.email "<your-email>"
export GIT_ASKPASS="/ace/hub/envfile/GIT_ASKPASS"

```

## Initial Usage

<!-- Provide enough information in this section that a new "cold" user could begin using the product. Refrain from providing a deep dive into features, concepts, and other in-depth content that will be in the User Guide.-->
Most experiments are set up in the launch.json file but more can be added as needed.

In order to run VFD experiments with a mo-gymnasium environment, no additional set up is needed but to launch a run configuration.

If running an environment from sheeprl. Please run the install script for the particular environment. These scripts are found in the [/scripts](/scripts/) folder. For example, if running walker walk from the deepmind control suite, in the terminal in `/opt/project` with the venv activated:

```bash

. scripts/install_dmc.sh

```

## Additional Resources

- [SheepRL Repo](https://github.com/Eclectic-Sheep/sheeprl)
- [DreamerV3 Paper](https://arxiv.org/pdf/2301.04104.pdf)
