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
  - [Initial Usage](#initial-usage)
    - [Set Up Local REST HTTP Server](#set-up-local-rest-http-server)
    - [Launch and Train a Model in ACE Hub](#launch-and-train-a-model-in-ace-hub)
    - [Kubernetes Job: parameter sweep](#kubernetes-job-parameter-sweep)
    - [Deploy to ACT3 Kubernetes Cluster](#deploy-to-act3-kubernetes-cluster)
  - [Additional Resources](#additional-resources)

## Configuration

<!-- This section will begin with a summary of the overall initial configuration process or set up steps a user must complete to begin interacting with the product.-->

Configuring the dreamer-vfd is completed with Project Tool after the prerequisites have been fulfilled.

<!-- ### First sub-section

This sub-section should be clearly labeled and describe the first step in the configuration or set up process that must be completed.

### Additional sub-section(s)

Add as many sub-sections as needed.-->

### Prerequisites

Dreamer VFD requires the following prerequisites:

- Homebrew installed
- Git installed
- Poetry installed
- VPN connected
- [ACT3 Login script](https://github.com/act3-ace/aceup#new-user-setup) successfully run
- ACE Tools installed
- `ace-kubectl-plugins` installed

Notes about prerequisites:

- follow any action items from the output of the login script
- one action item will be locating the configuration file Project Tool generates and uploading it into ACE-Hub
- other action items may include adding items to the PATH

Limitations:

The ACT3 Login script is for Linux and macOS only

Dreamer VFD is generated from a Project Tool template by completing the following steps after prerequisites are fulfilled:

| Step | Command |
|-----------|-------|
|1. Make a directory for the project | `mkdir demo-project`|
|2. Change directory into demo project | `cd demo-project`|
|3. Initialize project with Project Tool| `act3-pt init --generate`|
|4. Select a template| `python-ml-api`|
|5. Provide project name| `Demo Project`|
|6. Provide project description| `A demo project`|
|7. Provide Git remote URL | `https://git.act3-ace.com/<username or groupname/subgroupname>/<project-name>.git` GitLab inherits privacy setting of the group|
|8. Provide value for Default Assignee| This is  your GitLab username|
|9. Provide value for CI prompt| Enter `Y` so that Project Tool automates the initial CI configuration for you|
|10. Push project to GitLab|`git push -u origin main`|
|11. Set up CI pipeline|`act3-pt ci setup`|

Other optional steps include:
| Step | Command |
|-----------|-------|
|Start release pipeline|`act3-pt release`|
|Open the project on GitLab|`act3-pt open`|
|Open project in VSCode|`code .`|

## Initial Usage

<!-- Provide enough information in this section that a new "cold" user could begin using the product. Refrain from providing a deep dive into features, concepts, and other in-depth content that will be in the User Guide.-->
dreamer-vfd sets up a local REST HTTP server, runs an image in ACE Hub, and deploy to the ACT3 Kubernetes Cluster. The following instructions will show how to start using dreamer-vfd.

### Set Up Local REST HTTP Server

To follow the sequence from the Jan 2023 ACE End to End Demo, complete the following:

| Step | Command |
|-----------|-------|
|Pull emnist data bottle|`ace-dt bottle pull us-central1-docker.pkg.dev/aw-df16163b-7044-4662-93fa-ec0/public-down-auth-up/emnist -d emnist`|
|See pulled bottle as directory|`ls emnist/`|
|Make directory for new bottle|`mkdir newbottle`|
|Relocate emnist model to new bottle directory|`mv emnist/model.h5 newbottle/`|
|Change directory to new bottle directory|`cd newbottle/`|
|Get more data|`curl http://yann.lecun.com/exdb/mnist/t10k-images-idx3-ubyte.gz -o t10k-images-idx3-ubyte.gz && gzip -d t10k-images-idx3-ubyte.gz`|
|Get more data|`curl http://yann.lecun.com/exdb/mnist/t10k-labels-idx1-ubyte.gz -o t10k-labels-idx1-ubyte.gz && gzip -d t10k-labels-idx1-ubyte.gz`|
|Initialize new bottle|`ace-dt bottle init`|
|Add bottle metadata describe|`ace-dt bottle describe "this is my demo bottle"`|
|Add bottle metadata author|`ace-dt bottle author add <name> <email@email>`|
|Add bottle metadata source|`ace-dt bottle source add emnist <path to emnist bottle dir> --path`|
|Add bottle metadata label for model|`ace-dt bottle part label type=model model.h5` |
|Add bottle metadata part label for images file|`ace-dt bottle part label type=training t10k-images-idx3-ubyte`|
|Add bottle metadata part label for labels file|`ace-dt bottle part label type=training t10k-labels-idx1-ubyte`|
|Show bottle manifest|`ace-dt bottle show`|
|Return to project directory|`cd ..`|
|Export bottle path|`export BOTTLE_PATH=./newbottle`|
|Run local test|`poetry run python jupyter_notebooks/smoke_test.py`|
|Export model path|`export MODEL_PATH=<<path to latest bottle>/model.h5>` (an easy way to do this in VS Code is to copy path from tree view on left side)|
|Change directory into template sub-directory| `cd demo_project`|
|Have Poetry kick off dev server to run locally|`poetry run uvicorn main:app`|
|View & test dev server locally|127.0.0.1:8000/predict|
|View Swagger API documentation locally|127.0.0.1:8000/docs|
|View more comprehensive API endpoint documentation locally|127.0.0.1:8000/redoc|
|Return to project root|`cd ..`|
|Build ace-hub image|`podman build . --target=ace_hub_jupyter --tag=reg.git.act3-ace.com/<user>/<project_name>/ace-hub/jupyter`|
|Push ACE Hub image|`podman push reg.git.act3-ace.com/<user>/<project_name>/ace-hub/jupyter:latest`|
|Change directory|`cd newbottle`|
|Push bottle|`ace-dt bottle push reg.git.act3-ace.com/<gitlabusername>/<project>/bottles/pretrained_emnist`|

> Note: the steps above correspond to the Work with Data Bottles and Container Registries section of the Run of Show.

Otherwise,

Use the `ace-dt bottle pull` command to pull a bottle relevant to your work.

Export model path:

```bash
export MODEL_PATH=<path to bottle>/model.h5
```

Navigate to the  directory and run uvicorn server:

```bash
cd  
poetry run uvicorn main:app --reload
```

The reload tag will reload the server every time a change is made to the main.py file

View test dev server locally:
`127.0.0.1:8000/predict`

View swagger API locally:
`127.0.0.1:8000/docs`

View Fast API locally:
`127.0.0.1:8000/redoc`

Use Podman to build an image and push to the registry:

```bash
podman build . --target=ace_hub_jupyter --tag=/local_builds/hub:latest

podman push /local_builds/hub:latest
```

### Launch and Train a Model in ACE Hub

To follow the sequence from the Jan 2023 ACE End to End Demo, complete the following:

| Step | Command |
|-----------|-------|
|Open Telemetry|Use link from terminal after bottle was pushed|
|Navigate to GitLab > Packages and registries > Container Registry|Select ACE Hub Jupyter image, then copy latest ACE Hub image|
|In the ACE Hub UI, replace image with build image|`reg.git.act3-ace.com/<user>/<project_name>/ace-hub/jupyter:latest`|
|Provide a value in ACE Hub UI for name|Name is a required field|
|Adjust ACE Hub memory setting|Set memory to 4 GB|
|Adjust ACE Hub proxy setting|Set `Proxy Type` to `Straight`|
|Launch pod|select the `launch` button on the bottom right|
|Open ACE Hub pod| Navigate to /opt/appuser/code/tensorboard_example.ipynb|
|Training|Run all code|
|Use Jupyter notebook to push retrained model bottle|`!ace-dt bottle push reg.git.act3-ace.com/<gitlabusername>/<project>/bottles/retrained_emnist -d bottle`|

> Note: the steps above correspond to the Launch and Train a Model section of the Run of Show.

Otherwise:

- navigate to [ACE Hub](<https://hub.ace.act3.ai/environments/0?replicas=1&image=/local_builds/hub:latest&hubName=dreamer-vfd&proxyType=straight&resources[cpu]=2&resources[memory]=4Gi&shm=64Mi>)
- conduct training
- push (re)trained model bottle to the ACT3 GitLab registry

### Kubernetes Job: parameter sweep

First, these prerequisites need to be followed

- The `pretrained_emnist` bottle needs to be pushed to the project's gitlab registry. (The steps for this are located in the [Set Up Local REST HTTP Server](#set-up-local-rest-http-server) section)
- Using podman, build and push the `python_job_container` image to the project's gitlab registry
  - `podman build . --target=python_job_container --tag=reg.git.act3-ace.com/<gitlab-username>/<project-name>/python_job_container`
  - `podman push reg.git.act3-ace.com/<gitlab-username>/<project-name>/python_job_container`

Optional:

- Open the desired `k8s/jobs` yaml file and change the value of the EXPERIMENT_ID env variable to a unique string to prevent ACE Leaderboard clobbering.

Then, use `kubectl` to apply any kubernetes yaml file in the `k8s/jobs` folder to run the jobs

- `kubectl apply -f k8s/jobs/parallel-job-completion-index.yaml` or
- `kubectl apply -f k8s/jobs/parallel-job-item-list.yaml`

Then wait for the jobs to complete

- `kubectl wait --for=condition=complete --timeout=300s job/indexed-job`

Once the wait command returns complete, navigate to either the project's gitlab registry or the telemetry server

- To get an easy link to the telemetry server, use `kubectl logs` to get the output of one of the jobs
- `kubectl get pods` to find the name of a job. Use one of the names in the next command
- `kubectl logs indexed-job-_-_____`
- Then, CTRL+click the telemetry host url link to navigate to the bottle

From the Telemetry Server, use the labels and the metrics to compare bottles across the parameter sweep on the ACE Leaderboard

Cleanup pods after completion with `kubectl delete`:

- `kubectl apply -f k8s/jobs/parallel-job-completion-index.yaml` or
- `kubectl apply -f k8s/jobs/parallel-job-item-list.yaml`

### Deploy to ACT3 Kubernetes Cluster

To follow the sequence from the Jan 2023 ACE End to End Demo, complete the following:

| Step | Command |
|-----------|-------|
|Return to project root directory|`cd ..`|
|Local work for skaffold to deploy to cluster|`skaffold dev --port-forward` Builds image, pushes to registry, deploys; watch output in terminal; readiness probe and liveness probe will show health (200 http codes)|
|ServiceDash|See service running; navigate to the ingress demo-project.lion.act3-ace.ai/predict; this is temporary until you `crtl-c` out of terminal|
|Deploy|`kubectl apply -f k8s/server/`|
|ServiceDash|see service running in permanent fashion (until `kubectl delete -f k8s/server`)

Otherwise,

note that the ACT3 Login script has created a Kubernetes secret for you. Use it to:

- test a deployment with Skaffold
- deploy to the ACT3 Kubernetes Cluster

## Additional Resources

- [Documentation](../README.md#documentation)
- [Support](../README.md#support)
