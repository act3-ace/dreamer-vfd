# [1.5.0](https://git.act3-ace.com/stalwart/dreamer-vfd/compare/v1.4.2...v1.5.0) (2024-1-22)


### Bug Fixes

* **.gitignore:** add some ignores for mujoco install/eval ([3bd700c](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/3bd700ceefab3ea2d8d1a758dfe87824c5a1bfd3))
* **.gitignore:** remove duplicate ([0afed8e](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/0afed8e7ad5f39adee85a014aea28270d7c0bfbc))
* **.gitlab-ci.yml:** clean up ci/cd file ([25b3683](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/25b3683c876ce456260fc3118a82e01f48b7daa9))
* **.releaserc:** add beta prerelease ([db33dbd](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/db33dbdc2f89be301164cdfc1b88cfac0b74dab1))
* **configs/exp:** indent reward model portion ([a7e3291](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/a7e329102fec0222f61bde90e87641f4754c161c))
* **configs/exp:** set base save dir to /opt/data/dreamer_vfd ([065b3e5](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/065b3e5dca5dfe7802c8b01598dedcca0280d722))
* **configs/exp:** update lunar lander exps ([3814412](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/3814412dd19937ce29aa41543971180fafaa31a7))
* **configs/exp:** update v3 configs ([b71b246](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/b71b2467db2a054c91da782b13b154b6c930d652))
* **dev-workspace.code-workspace:** add log dir to workspace ([6cacebe](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/6cacebe081d02ae274bf40c52cd9b30b74c4ca22))
* **dev-workspace.code-workspace:** change opt/data to opt/home ([c54ec66](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/c54ec667151acbe8e9813a05f09639154a596040))
* **dev-workspace.code-workspace:** exclude .venv from autoreveal ([82b9bcf](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/82b9bcfae896cd0e77b0bb46144d38c6439b8d5c))
* **Dockerfile:** update ace-dt version ([4c61207](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/4c61207143f12d09183fe1b14b4e3c3dec27ab23))
* **dreamer_v3_half_cheetah.yaml:** update config ([14f3295](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/14f329522f9ff747ed9ac86f8fd3007059aa5f50))
* **dreamer_vfd_four_rooms.yaml:** update num steps ([da664d9](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/da664d99e8e36db24c34d88fa807064ab9f738bc))
* **dreamer_vfd_half_cheetah.yaml:** update config ([928ad22](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/928ad22fd60c4b2ce878c503ff0cc4ba93379ef7))
* **dreamer_vfd_hopper.yaml:** update exp config ([f4a7368](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/f4a7368d7b74c0359fd9399ea427ec58595875f4))
* **dreamer_vfd.py:** expand range for continue dist ([ea152d1](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/ea152d1cb1399a4944b9cecde9e2dd7a1193bb01))
* **dreamer_vfd.yaml:** remove hyrda dir to opt/data ([a13583a](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/a13583a017b62ca33ca6c4f4b09d74c75da15ad0))
* **evaluate.py:** actually load the critic network ([cd639d3](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/cd639d307362ade8e4958745ec2083ee6b41bfca))
* **metrics.py:** add avg step reward for metric ([98d53fb](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/98d53fbc23a1f22f76e6bb2668c0838a23f79093))
* **metrics.py:** add reset method to FourRoomsSuccessReward metric ([57e4c17](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/57e4c17f2892cc007372f96e73a344e51b0eb635))
* **metrics.py:** convert actions to np array in Losses process func for performance ([523d339](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/523d339cfd1d78b6fc935694a1677c0fb7d00f24))
* **metrics.py:** issue with speed up, reverting ([ce0581b](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/ce0581b404f686ed78ee02693f9f42dad5703cdf))
* **metrics.py:** last value should be 0 in _calculate_values func ([5581654](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/558165496dccd34544eb12e95a9349ac9add5dbc))
* **metrics.py:** take np.abs of diff in acc metric ([f06e8a0](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/f06e8a0cbd702e3f961dbae49de90223e3e9c0ac))
* **metrics.py:** update FourRoomsSuccessReward metric ([4a37d4e](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/4a37d4e4756bcd6c3d59a068d48160086d7a84eb))
* **plot.py:** edit legend name ([ab54b8d](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/ab54b8d60474f3d61235c2d33edb7740bedf4255))
* **plot.py:** fix percentile calc with bools ([2ecb304](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/2ecb304222106d68496cc038dc15992c2ee195c9))
* **plot.py:** make plot dir if it doesn't exist ([de40a15](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/de40a15d68362d7975352a98d92f6175c15b68b5))


### Features

* **docs/example_videos:** add example videos ([43e29c8](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/43e29c820dfc351fd37d5af286a54475363bb743))
* **docs/example_videos:** add half-cheetah video ([7c17377](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/7c1737788dc03aee12dc073f456b841e2f2ced71))
* **metrics.py:** add Four Room env success metric ([60cd74b](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/60cd74be0c867aef988fbc875f59be1d3f1b2998))
* **metrics.py:** add RewardAccuracy eval metric ([561ae17](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/561ae1761d09b4014fdfc0a683ef76371ff98f66))
* **metrics.py:** add value accuracy to eval metric ([52660bb](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/52660bb9143292c68894eaebede49d942af76987))

## [1.4.2](https://git.act3-ace.com/stalwart/dreamer-vfd/compare/v1.4.1...v1.4.2) (2024-01-22)


### Bug Fixes

* **deps:** update dependency devsecops/cicd/pipeline to v14.0.21 ([ef7d25c](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/ef7d25c432e45db00232162f4472fbb602bc3bec))
* **deps:** update reg.git.act3-ace.com/ace/hub/vscode-server docker tag to v0.13.6 ([4a85482](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/4a854822a44feda9fcacafdc5866843b441bd46a))

## [1.4.1](https://git.act3-ace.com/stalwart/dreamer-vfd/compare/v1.4.0...v1.4.1) (2024-01-11)


### Bug Fixes

* add file VERSION (created by act3-pt) ([275cf98](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/275cf9856e8ec246c83274cbacacf56cfcd508b0))

## [1.4.1-beta.3](https://git.act3-ace.com/stalwart/dreamer-vfd/compare/v1.4.1-beta.2...v1.4.1-beta.3) (2024-1-16)


### Bug Fixes

* **Dockerfile:** update ace-dt version ([4c61207](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/4c61207143f12d09183fe1b14b4e3c3dec27ab23))

## [1.4.1-beta.2](https://git.act3-ace.com/stalwart/dreamer-vfd/compare/v1.4.1-beta.1...v1.4.1-beta.2) (2024-1-11)


### Bug Fixes

* **.gitlab-ci.yml:** clean up ci/cd file ([25b3683](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/25b3683c876ce456260fc3118a82e01f48b7daa9))

## [1.4.1-beta.1](https://git.act3-ace.com/stalwart/dreamer-vfd/compare/v1.4.0...v1.4.1-beta.1) (2024-01-11)


### Bug Fixes

* **.releaserc:** add beta prerelease ([db33dbd](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/db33dbdc2f89be301164cdfc1b88cfac0b74dab1))
* add file VERSION (created by act3-pt) ([275cf98](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/275cf9856e8ec246c83274cbacacf56cfcd508b0))

# [1.4.0](https://git.act3-ace.com/stalwart/dreamer-vfd/compare/v1.3.1...v1.4.0) (2023-12-21)


### Features

* **plot.py, dreamer_vfd_plot.py:** add additional plotting functionality ([34185c1](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/34185c1240b2b86048f768ed4511d332ff61b30f))
* **plot.py:** add violin plots of best agents by diff metrics ([0d0cdc7](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/0d0cdc7a3cd8402313af989f07e03073d3611939))

## [1.3.1](https://git.act3-ace.com/stalwart/dreamer-vfd/compare/v1.3.0...v1.3.1) (2023-12-20)


### Bug Fixes

* **dreamer_v3_eval.py, eval.py:** fix loading of previous ckpts and removal from ckpts to run ([98196b2](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/98196b2af61d5ca013598fde3c9e694e8363a3c2))
* **dreamer_v3_eval.py:** clean up DF indices ([440c579](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/440c57989bb1f7cdf379933efee9894a5df51634))
* **dreamer_v3_eval.py:** fix Last Checkpoint column being None for first checkpoint ([23d9386](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/23d9386dd4c26890fc30062691c955e67c222219))
* **dreamer_v3_eval.py:** save dataframe every ckpt ([dd969af](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/dd969af9388d935b377afe9f26b9408cedd6ae7a))
* **metrics.py, utils.py:** add metric reset ([a3ef7ef](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/a3ef7efb4c5a9223ba51dff6e0b1e22ae64ee052))
* **metrics.py:** add cfg to Metrics init and get reward components from cfg in Losses ([2353ea2](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/2353ea26150e22ec97bf15c2d0c4840518e9d154))
* **metrics.py:** add component rewards eval metric ([168b6d5](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/168b6d5dc6ac270e785142053ee1c8ba28024671))
* **metrics.py:** clean up imports ([0cef2ef](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/0cef2ef344a9e4af0f6d5f405798bfaff1c9df7a))
* **metrics.py:** minor import organization ([a6a92ec](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/a6a92ecf216a34d5671d06522664876a1108de08))
* **utils.py:** add progress bar and logging back ([2c46d1b](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/2c46d1bdebd137e3d3980fa67e62998b8659f326))
* **utils.py:** pass one hot encoded actions to metrics ([403514e](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/403514eeb28d60c9034bf99944082daa6b3390da))
* **utils.py:** remove line causing a batch size error ([b142ec6](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/b142ec69ff51613e2dbb4c8d6f2d05cfb0f8bbe3))
* **utils.py:** reorder imports ([0dc27a0](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/0dc27a0dc146bdb92403ebd8ccaee660548979d4))

# [1.3.0](https://git.act3-ace.com/stalwart/dreamer-vfd/compare/v1.2.0...v1.3.0) (2023-12-19)


### Bug Fixes

* **configs/exp:** update lunar lander exp name ([81f431b](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/81f431b40cf8a07c6655ca3fb4348154838c67bd))
* **dreamer_vfd.yaml:** update actor class ([bcae5ac](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/bcae5ac07360539cb2df0e9b627b4455d6f6676e))
* **mo_gym.py:** some mo-gym envs don't have original_reward key ([360848f](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/360848f99541d31a8e6845995770c3d4302f6880))
* **pyproject.toml:** add super mario group install ([289b023](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/289b023d1ff505fbc9be1be75feaa5fb8083d9f1))
* **scripts:** make install scripts executable ([54f2002](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/54f20021dfeb0c1c70e1a4f1c8cd3c33cb6d3cfe))


### Features

* **configs/env:** add hopper, half-cheetah, super mario env configs, untested ([4a77ab6](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/4a77ab6e9590e8fb625406a5ebbbda445a344589))
* **configs/exp:** add hopper, half-cheetah and super mario exp configs ([751f731](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/751f731e432fe94ee64128ac07f57f5a0eca0b21))
* **configs:** add four room exp configs v3/vfd ([afe6438](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/afe64383c905a77c90f342e6d724633de3e11b97))

# [1.2.0](https://git.act3-ace.com/stalwart/dreamer-vfd/compare/v1.1.1...v1.2.0) (2023-12-13)


### Bug Fixes

* **__init__.py:** add dreamer_vfd import ([90d4266](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/90d4266f55e1f82bd92f63a6ca32e1a9837f68b1))
* **.gitignore:** was ignoring any dir called env which is needed for sheeprl ([57aa393](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/57aa393da6b3fa94849c2774238f258478f7a70c))
* **.pre-commit-config.yaml:** remove markdown lint since executable wasn't found ([7734f92](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/7734f92f1a8e728fe51211b576e6553440294092))
* **.pylintc:** ignore faulty pyline error with torch ([68e70e1](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/68e70e1e99deb55bb2b179343b570776dfc2bb79))
* add __main__.py file so that we can call dreamer_vfd as a module before calling sheeprl. This allows us to add our configs path so sheeprl can find our dreamer vfd configs ([6dce52f](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/6dce52fb5a92c8cd16db200abe6fe652dc0ee66d))
* add last checkpoint bool to eval dataframe ([cbdad6a](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/cbdad6a4c1341e6e9892570c7084ffe9c723ce7c))
* **configs/exp:** change wrapper target to correct path ([28040b6](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/28040b6f99c85964fa1b39e1367310efbb1e5b1a))
* **configs/exp:** edit lunar lander hyperparams ([1600fa8](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/1600fa8db193af7814459d8b1a401491eefe4870))
* **dreamer_v3_scalar_mo_lander_lander.yaml:** update hyperparams ([5e91a69](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/5e91a69dcb11ca5835e45aa77736e6f9baa9b8da))
* **dreamer_vfd.py:** change training time metric ([63c91cf](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/63c91cf1867e19716951b6db8d61151f9651b66b))
* **dreamer_vfd.py:** solves a nan issue caused by Bernoulli distribution ([eb6288c](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/eb6288cd59e6ee073183a869f48974d1c9d6c2ca))
* **dreamer_vfd:** add files for incomplete dreamer vfd ([801fb15](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/801fb156ed9cc3741d38daa48f8d8e40ac088df6))
* **dreamer_vfd:** set back to original sheeprl files ([e6945fa](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/e6945fab10ab4fd191b843469599f0e2ab7ed6c8))
* **launch.json:** fix name of exp for scalar mo-lunar lander ([7ed89cb](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/7ed89cbf89bf08b71a1958693a3805a0162e99f3))
* **launch.json:** set MUJOCO_GL env var in lauch config, fixes glfw error ([b28b625](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/b28b6253e7671bd965d2cb3a1beed5d548284522))
* **mo_gym.py:** add kwargs argument for other env args to be used in MOGymWrapper ([417cdcd](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/417cdcd8e68a7bb85e0299b23231457348bdb69b))
* **pyproject.toml:** formatting changes ([c5712a2](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/c5712a22d60527284e4f744d1dd09bc9c36b0bbd))
* **pyproject.toml:** re-add pandas after merge with branch 1 ([de9d2de](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/de9d2de0381736bd7d82588f1888b75d2c8a5a7a))


### Features

* **pyproject.toml:** add pandas dependency needed for eval ([debabc2](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/debabc2016c62134852a247e16524a0b7a6e8d02))
* **scripts:** add install scripts for default sheeprl envs and documentation ([5ada3b5](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/5ada3b5616c4a9330c4515ddeb7d064051737ae2))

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
