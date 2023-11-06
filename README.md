# Dreamer VFD

A simple Machine Learning Python API application that can be used to test the CI pipeline. It creates a simple REST HTTP server and a Jupyter Notebook for ML training.

Dreamer VFD is designed to:

- Be a starting point for new projects that utilize ACE Tools and custom GitLab pipelines
- Be an embedded tutorial for a project that can deploy a service to the ACT3 Kubernetes cluster
- Be an example of an ideal project environment configuration for an ACT3 project

Dreamer VFD has features such as:

- Dockerfile image examples
- CI/CD configuration files for testing and linting
- Templated demo-project for referencing best practices
- Production Release support

## Documentation

- **[Quick Start Guide](docs/quick-start-guide.md)**: provides documentation of prerequisites, downloading, installing, and configuring Dreamer VFD.
<!--Modify the description above, as needed, based on the product and what sections are actually in the doc -->

### Organization

- Source code is in /
- Unit tests go in /test
- Functional tests go in /ftest
- All runtime dependencies are in pyproject.toml

### API Documentation

Documentation can be served locally.

Install and run MkDocs:

```bash
poetry install --only docs
 
poetry run mkdocs build
```

Then, open a web browser to see the docs.  The web page should automatically refresh.
