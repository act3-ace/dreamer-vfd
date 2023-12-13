## [1.1.1](https://git.act3-ace.com/stalwart/dreamer-vfd/compare/v1.1.0...v1.1.1) (2023-12-13)


### Bug Fixes

* **.gitignore:** ignore some build files ([c6528c5](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/c6528c52adc9f4f01c2fecffc4891ef8a618fac9))
* **.gitlab-ci.yml:** change SRC_DIR path to opt/project to fix CI/CD ([1607ad3](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/1607ad3f9564318e78038ed688de3a008c5ff012))
* **Dockerfile:** add torch group to dev image install ([b308b6c](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/b308b6cc8aedf6887f6c38ed2b9fff5a2238dbbe))
* **pyproject.toml:** add twine test dependency for python package-build (poetry) CI/CD job ([824fd5e](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/824fd5eaa334bc18893917c4da87c887792bc76b))

# [1.1.0](https://git.act3-ace.com/stalwart/dreamer-vfd/compare/v1.0.1...v1.1.0) (2023-11-08)


### Bug Fixes

* **dev-workspace.code-workspace:** add /opt/project folder and fix typo in interpreter path ([cb29c49](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/cb29c498a7de6ecdb2a2376123c8c94d59e94752))


### Features

* **Dockerfile, .pre-commit-config.yaml:** add pre-commit ([e75edc6](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/e75edc69fce720b40e56507e19bcb66ec6b85241))

## [1.0.1](https://git.act3-ace.com/stalwart/dreamer-vfd/compare/v1.0.0...v1.0.1) (2023-11-07)


### Bug Fixes

* **.gitlab-ci.yml:** update job images to new version and set some jobs to manual ([25bedef](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/25bedefa4352a11021b02ba8eb6824da4839c7c1))

# 1.0.0 (2023-11-07)


### Bug Fixes

* **.gitlab-ce.yml:** fix typo in pages ([54b9070](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/54b9070106078462190a9974bf72714a7ba9936b))
* **.gitlab-ci.yml:** allow failure for tests for now ([b5e1258](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/b5e12581582b94cdaf134efad21982e451c4b682))
* **.gitlab-ci.yml:** allow pages failure, set DO_RELEASE to true in semantic release ([e11bc7d](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/e11bc7d0180aaa608d64071bae2a98d471c8945b))
* **.gitlab-ci.yml:** fix build tagged image ([f7ebd15](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/f7ebd15508bc371ceadf6a4a56dbd062746c0460))
* **.gitlab-ci.yml:** update semantic release image ([c9a21d0](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/c9a21d0e7a6d4ac31a04a975fdc4546eb8aaa24d))
* **Dockerfile:** do not install project in poetry_install image since project contents are not copied yet ([765f5e4](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/765f5e40508dbd2f1931808573bed796f3c1751b))
* **Dockerfile:** missing OCI_REGISTRY arg ([43b11da](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/43b11dab99359781a1ee53b76d83a95789dd1e48))
* **Dockerfile:** unable to install because of hashes when using github dependencies ([fe4b7af](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/fe4b7af03c3000d7042c23cd43d766fd0e466371))
* **pyproject.tom, poetry.lock:** update sheeprl to install with tar.gz ([b434a2f](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/b434a2fabbec22f862a83e5958db6c1515bd6ff8))
* **pyproject.toml, poetry.lock:** downgrade sheeprl back to v0.4.4 ([bb3589c](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/bb3589ce373004712b1c812cd99516a7126a7a36))


### Features

* **dreamer_vfd:** add some initial dreamer vfd files ([4e9ccc2](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/4e9ccc2e09c1865d31cbb9a917190cf7b93291f1))
* **pyproject.toml, poetry.lock:** update dependencies ([c69253b](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/c69253b58da2d8ecc7bdf66e3caf6be0c47ce734))
* **pyproject.toml, poetry.lock:** update sheeprl to v0.4.5 ([e45b43f](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/e45b43fd44f2b00f0c11bf300f5f10c25f049f71))
* remove unnecessary files ([31c8800](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/31c88002d0d6856328c3615ea68863f6e97da727))
* update Dockerfile and ci files ([50b3171](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/50b3171f04101db1a97edb0f5c130e7aa708f9f3))
