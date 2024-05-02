## [1.6.1](https://git.act3-ace.com/stalwart/dreamer-vfd/compare/v1.6.0...v1.6.1) (2024-04-08)


### Bug Fixes

* **algo bugs:** scale value loss ([438ba80](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/438ba8038e542e2536fab37593d8cb06afee92b4))
* **deps:** large dependency update ([0c0f925](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/0c0f925e894072113d9503cf98d550a013a210cf))

# [1.6.0](https://git.act3-ace.com/stalwart/dreamer-vfd/compare/v1.5.0...v1.6.0) (2024-04-04)


### Bug Fixes

* **__init__.py:** remove unused eval import ([e10f39f](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/e10f39f47702a92d6f4c029dc18892ad95acd330))
* **action_strategies.py:** take determinstic sample of latent rep in tree search rollout ([98d3fcb](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/98d3fcb432558e8fa5323d026000ad2593ee2f6c))
* **agent.py:** linting fixes ([d6f849c](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/d6f849cc29d3e6a21f5d23b7bea43e6f184430af))
* **data:** update acehub data location in ws ([a564836](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/a564836f10b488a7c8528e2ec741a528207f31cd))
* **deps:** lock file ([9896425](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/9896425da34e29184686ed8c79642757e35d9452))
* **deps:** lock, change python min version to 3.9 ([b151627](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/b1516273ef10d10c3e88c9d04d6b1318d7e913b5))
* **deps:** poetry lock ([5e033e4](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/5e033e402cc88a7a0f68d636b67543d8a90c54e7))
* **deps:** python-multipart and uvicorn ([cf076be](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/cf076be843e35445fd2a7abdfe0d9657ad29bf88))
* **deps:** update dependency black to v24 ([593c75d](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/593c75d2c330efbb4a339d703f30e368fd122bc0))
* **deps:** update dependency detect-secrets to v1.4.0 ([2ce708b](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/2ce708b822ac939fc6a8658afc2b05cd89f4bd77))
* **deps:** update dependency devsecops/cicd/pipeline to v17.1.8 ([71034fc](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/71034fcdaa03ca76fe320959d0b95b68cca784b6))
* **deps:** update dependency devsecops/cicd/pipeline to v18 ([a52c717](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/a52c717bab733a2133efe4d8303794b689853ddd))
* **deps:** update dependency devsecops/cicd/pipeline to v18.0.17 ([499d7ea](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/499d7ea59695b91b9b067b576109349f978be6c2))
* **deps:** update dependency devsecops/cicd/pipeline to v19 ([e55802a](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/e55802a4768221861d8de32d49605376d999d62c))
* **deps:** update dependency fastapi to ^0.109.0 ([5cc9fa1](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/5cc9fa17c5e1e85f4f15535fed1b7dbe1a403e41))
* **deps:** update dependency httpx to ^0.26.0 ([6806fbb](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/6806fbb188fcca8af0d5b961211823ac65179e08))
* **deps:** update dependency inari to v0.2.1 ([49be6c4](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/49be6c4645f0e7bf7ed3aef3ee11402ebce3ca09))
* **deps:** update dependency isort to v5.13.2 ([1424723](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/1424723130c553fec654dfc5f9f65c4a3dd62b66))
* **deps:** update dependency mkdocstrings to v0.24.0 ([3b63f50](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/3b63f50f3848b813aff5128cdbabed083a10991a))
* **deps:** update dependency pre-commit to v3 ([6fe71f6](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/6fe71f6788d6c7436e440ab5b955159931d48180))
* **deps:** update dependency pylint to v2.17.7 ([8c78505](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/8c78505977a6cfd1782d32ce84c132ca2205018c))
* **deps:** update dependency python-multipart to ^0.0.6 ([5c9373d](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/5c9373d4d2d83eb132c274275434e92055cd82eb))
* **deps:** update dependency python-multipart to ^0.0.9 ([49cbf32](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/49cbf32b4ba83e84595dd34be8e14fa1006731e5))
* **deps:** update dependency uvicorn to ^0.27.0 ([40b34de](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/40b34de8a9fb6619b3df7b85a3e05c8922e122e7))
* **deps:** update dependency werkzeug to v3 ([9e9d65d](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/9e9d65d5d37010e83ae206e83ee08fbe3883ea47))
* **deps:** update index.docker.io/tensorflow/tensorflow docker tag to v2.15.0 ([924dcb3](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/924dcb37c45d856ea9d3fada9ffe6af5e2c8aa89))
* **deps:** update index.docker.io/tensorflow/tensorflow docker tag to v2.16.1 ([1718480](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/1718480ea47c5d259147f4d1ef57c30ef04dd07b))
* **deps:** update lock file ([0afb8f7](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/0afb8f72e856be802c667119830914fa8ab998db))
* **deps:** update lock file ([632eb94](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/632eb9428aa4ed105ce0c4b8aca24ed6b41e454a))
* **deps:** update lock file ([af561d9](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/af561d9adc840cd2e31384783bece66d04223c2e))
* **deps:** update lock file ([42df998](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/42df9986048eb39344b390ccda13146052185f6f))
* **deps:** update lock file ([b916a96](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/b916a962643f36e2e818259f2a5e05ec475798d3))
* **deps:** update lock file ([fc2d173](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/fc2d173ab16ccfeba83cae7dc760ac33974c6586))
* **deps:** update reg.git.act3-ace.com/ace/data/tool/ace-dt docker tag to v1.11.0 ([45ef857](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/45ef857cacd4516d6702a5055fbd015326e78f3c))
* **deps:** update reg.git.act3-ace.com/ace/hub/vscode-server docker tag to v0.13.18 ([6ece6fb](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/6ece6fb41a6aa08172dc1652208f024497dbeb68))
* **deps:** update reg.git.act3-ace.com/ace/hub/vscode-server docker tag to v0.13.9 ([f3b42b7](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/f3b42b70ffce3605a96787eb2160cd721e5bd5d0))
* **dreamer_tree_search_eval.py:** update output folder and config writing ([192e11b](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/192e11b35db3bd9597fa315e895cc7b11fb07406))
* **ImaginationAccuracy:** return list with Nones where we did not imagine rewards ([4015a82](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/4015a82f03ebd14bcb9fa5ced7028f97d138b4a8))
* **ImaginationAccuracy:** take deterministic sample for prior ([da440e2](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/da440e247908c6d2cfc3748cd14caf5d8ae88cb0))
* linting fixes ([75770d8](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/75770d8f6f85a2b02ffaf7ceb0a1e659ed2c3eda))
* **linting:** remove temp func in utils.py ([af5b153](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/af5b153651f1d2350bf6d0fac659091b3e4d9c2c))
* **linting:** small linting fixes ([db77586](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/db77586e0cf227f20de3ba1e4d6c289547d0e7c3))
* **lock file:** lock poetry file ([2c27bf8](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/2c27bf8ed9a723485ecaece3c84aaef939621bd0))
* **metrics.py:** linting fixes ([117eb5b](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/117eb5b58f9697d0a958bcd5c0b582e454fc5e11))
* **metrics:** improve ImaginationAccuracy ([17ebd18](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/17ebd189f586ef629e2df41714cf2c06257697ca))
* **pipeline:** fix python version for inari ([dd3b83f](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/dd3b83f4f809383126ff18565a175fdc9017847f))
* **pipeline:** install swig in develop ([fb82ed1](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/fb82ed1f16896cbb30ef001643af6100214562e3))
* **pipeline:** see if env use 3.9 works ([a846959](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/a846959b4c02cfd376c30c365cac19d82e443e71))
* **plot.py:** add method to find best checkpoint ([aad97e6](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/aad97e6ff93f87c1bfee5f65a1b1082f5c2a1b0e))
* **plot.py:** linting fixes ([e7ecbe9](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/e7ecbe9e538b23e70c9c757cfd3cf087e6ff03ae))
* **pre-commit:** install hadolint in dockerfile ([2f4539a](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/2f4539a8d82942d01aef81e7a850c3a0c1cfcf59))
* **RewardValueMetric:** fix reset size of posterior ([73d60f1](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/73d60f16e8a338762685c143f8b54229471978e5))
* **step metrics:** imagine indices out of range ([be94fe7](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/be94fe7532d665086d5b11da75e246848f3c7d8d))
* **tree search eval:** add check script ([f922948](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/f9229486fc26799591e632927fd4ecb3f290bc50))
* **tree search eval:** add exp name to track uniqueness ([a2f5afa](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/a2f5afa0d500d65bae8ac38eaf5d2a2b134963ed))
* **tree search eval:** add task handling ([12da454](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/12da454d2572408c93b37f81d56cfd0cdaf0b5df))
* **tree search eval:** big speed improvements ([36e4900](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/36e49009686a4a3d10050b192416cd76500ee3ec))
* **tree search eval:** big speed updates ([2fc3071](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/2fc3071390997251c4e1cbf9d0b17c202562ba1a))
* **tree search eval:** bug fixes for obs acc metric ([e7a399c](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/e7a399c743574fd3d83f79c4a9bac72687ccdf6e))
* **tree search eval:** default horizon node now empty ([25f6a64](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/25f6a6460d4f3a9f9118aaadcae37f44cbb012eb))
* **tree search eval:** fix skip and ImaginationAccuracy ([8eff800](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/8eff800f81e00112e021a8b13dcdcb6639ac6ae7))
* **tree search eval:** more speed ups ([03ad8b7](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/03ad8b72716a10628ef83beef372b1009f9b7675))
* **tree search eval:** more speed ups ([c467bef](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/c467bef19aedeffa67b56913c770281f610f1aac))
* **tree search eval:** plot scalar reward ([a0046a1](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/a0046a11a8dd4dd68ab45d92c39c1137c4aed07c))
* **tree search eval:** shift obs acc metric by one ([e304ace](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/e304ace6535613c0e77fe39e0fa23d29b601c394))
* **tree search eval:** some metric and process updates ([3b2c5e0](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/3b2c5e07443f1c6f970b3482fb1de14b3bd239c9))
* **tree search eval:** typo in skip method ([92fc803](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/92fc80359ba06fddfabdfc834ea829f9d03b7a08))
* **tree search eval:** typo in skip method ([16be2a5](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/16be2a5569d06040150370329b75b861bcf57cf9))
* **tree search eval:** update ckpt file typo ([b2e13fd](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/b2e13fdf1e3e0373fa04692df553c81981535463))
* **tree search eval:** update config and save paths ([7cc4c54](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/7cc4c541bcc4d16b77597fcfadb018fc8632ddaa))
* **tree search eval:** update for value bootstrapping ([106fd1d](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/106fd1dcd3ac2229648e4701965725ba2b3f120f))
* **tree search eval:** update skip method ([bb70821](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/bb7082175d48dc1587f852be6162e5d8c0d03d05))
* **tree search eval:** update work flow ([111302a](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/111302aff3111265ac04edad6e66a51d11ab1512))
* **tree search notebooks:** actually push them so I don't lose data again ([87c66f7](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/87c66f70ecababa86168b8ffe41aa74daaf18bbc))
* **tree search plots:** add avg diff imag reward plot ([d4c28fb](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/d4c28fbaef38236700e265586338f058bad41876))
* **tree search plots:** finish avg diff imag reward ([19b3bb3](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/19b3bb3d45895addf2828e70aee41971346d85f0))
* **tree search plots:** finish episode imagination reward plot ([9a6b30e](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/9a6b30e9f05b9c03f3ee121aa8cbb9dfd5d6ee7b))
* **tree search plots:** update avg imag reward plot ([d972275](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/d9722752fd013da51dbdccb27712dc8a9ea565f5))
* **tree search plots:** update half cheetah paths ([8882227](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/8882227901ebbb11a18b29b045ac4d44dbec05c1))
* **tree search plots:** update imag reward avg ([9c40a58](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/9c40a5892cefe53ba91aa3079cfb3c8591faa026))
* **tree search plots:** update plots ([8bd82e5](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/8bd82e5849770baacb1f6ca1fc124ee64f65a4b5))
* **tree search plots:** update plotting script ([8eae776](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/8eae776391ff3ed91e21b9bc3c9da87207709e95))
* **tree search plots:** update progress for new runs ([44ebcbf](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/44ebcbff925262a69ad4a26855ac74cac1a62e5c))
* **tree search plots:** update script ([e02b939](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/e02b939e0024c0e591da5dbaf4065731cd0916ee))
* **tree search:** change checkpoint location in script ([a27145d](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/a27145d6a03ba98a88c008d652977e8e361057cf))
* **Tree Search:** rename class to be compatible with John's branch ([46eec31](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/46eec316beb618627ca8927d941d676b2ec73254))
* **typo:** typo python version of pyproject.toml ([0e2314b](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/0e2314bbdbb56f341ed9d5a369cb2b5c0a738d4a))
* update black line length ([668d9cd](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/668d9cdf77da58ee53710c0bf63bd07efee9e2b3))


### Features

* **imagined traj acc:** add imagination trajectory accuracy metric ([da5c85e](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/da5c85e2c60cf73e42db2d18ec145ef610b3714e))
* **pyproject.toml:** add black formatter ([6abd30b](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/6abd30b889b95b79e05a669247db2bf1e4808daa))
* **tree search:** add imagination accuracy metric ([0896d96](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/0896d96dfa24aeff4702c8d6a3c7e2ffec8829ba))
* **tree search:** add tree search eval structure ([e6c4092](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/e6c4092fb20b430137241cfb5b99294c7871c411))
* **tree search:** finish updates, still needs testing ([bc0b416](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/bc0b4169452f6d34571baa9efde71d2ac47f62b2))

# [1.6.0-beta.1](https://git.act3-ace.com/stalwart/dreamer-vfd/compare/v1.5.0...v1.6.0-beta.1) (2024-04-04)


### Bug Fixes

* **__init__.py:** remove unused eval import ([e10f39f](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/e10f39f47702a92d6f4c029dc18892ad95acd330))
* **action_strategies.py:** take determinstic sample of latent rep in tree search rollout ([98d3fcb](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/98d3fcb432558e8fa5323d026000ad2593ee2f6c))
* **agent.py:** linting fixes ([d6f849c](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/d6f849cc29d3e6a21f5d23b7bea43e6f184430af))
* **data:** update acehub data location in ws ([a564836](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/a564836f10b488a7c8528e2ec741a528207f31cd))
* **deps:** lock file ([9896425](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/9896425da34e29184686ed8c79642757e35d9452))
* **deps:** lock, change python min version to 3.9 ([b151627](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/b1516273ef10d10c3e88c9d04d6b1318d7e913b5))
* **deps:** poetry lock ([5e033e4](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/5e033e402cc88a7a0f68d636b67543d8a90c54e7))
* **deps:** python-multipart and uvicorn ([cf076be](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/cf076be843e35445fd2a7abdfe0d9657ad29bf88))
* **deps:** update dependency black to v24 ([593c75d](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/593c75d2c330efbb4a339d703f30e368fd122bc0))
* **deps:** update dependency detect-secrets to v1.4.0 ([2ce708b](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/2ce708b822ac939fc6a8658afc2b05cd89f4bd77))
* **deps:** update dependency devsecops/cicd/pipeline to v17.1.8 ([71034fc](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/71034fcdaa03ca76fe320959d0b95b68cca784b6))
* **deps:** update dependency devsecops/cicd/pipeline to v18 ([a52c717](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/a52c717bab733a2133efe4d8303794b689853ddd))
* **deps:** update dependency devsecops/cicd/pipeline to v18.0.17 ([499d7ea](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/499d7ea59695b91b9b067b576109349f978be6c2))
* **deps:** update dependency devsecops/cicd/pipeline to v19 ([e55802a](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/e55802a4768221861d8de32d49605376d999d62c))
* **deps:** update dependency fastapi to ^0.109.0 ([5cc9fa1](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/5cc9fa17c5e1e85f4f15535fed1b7dbe1a403e41))
* **deps:** update dependency httpx to ^0.26.0 ([6806fbb](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/6806fbb188fcca8af0d5b961211823ac65179e08))
* **deps:** update dependency inari to v0.2.1 ([49be6c4](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/49be6c4645f0e7bf7ed3aef3ee11402ebce3ca09))
* **deps:** update dependency isort to v5.13.2 ([1424723](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/1424723130c553fec654dfc5f9f65c4a3dd62b66))
* **deps:** update dependency mkdocstrings to v0.24.0 ([3b63f50](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/3b63f50f3848b813aff5128cdbabed083a10991a))
* **deps:** update dependency pre-commit to v3 ([6fe71f6](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/6fe71f6788d6c7436e440ab5b955159931d48180))
* **deps:** update dependency pylint to v2.17.7 ([8c78505](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/8c78505977a6cfd1782d32ce84c132ca2205018c))
* **deps:** update dependency python-multipart to ^0.0.6 ([5c9373d](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/5c9373d4d2d83eb132c274275434e92055cd82eb))
* **deps:** update dependency python-multipart to ^0.0.9 ([49cbf32](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/49cbf32b4ba83e84595dd34be8e14fa1006731e5))
* **deps:** update dependency uvicorn to ^0.27.0 ([40b34de](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/40b34de8a9fb6619b3df7b85a3e05c8922e122e7))
* **deps:** update dependency werkzeug to v3 ([9e9d65d](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/9e9d65d5d37010e83ae206e83ee08fbe3883ea47))
* **deps:** update index.docker.io/tensorflow/tensorflow docker tag to v2.15.0 ([924dcb3](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/924dcb37c45d856ea9d3fada9ffe6af5e2c8aa89))
* **deps:** update index.docker.io/tensorflow/tensorflow docker tag to v2.16.1 ([1718480](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/1718480ea47c5d259147f4d1ef57c30ef04dd07b))
* **deps:** update lock file ([0afb8f7](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/0afb8f72e856be802c667119830914fa8ab998db))
* **deps:** update lock file ([632eb94](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/632eb9428aa4ed105ce0c4b8aca24ed6b41e454a))
* **deps:** update lock file ([af561d9](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/af561d9adc840cd2e31384783bece66d04223c2e))
* **deps:** update lock file ([42df998](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/42df9986048eb39344b390ccda13146052185f6f))
* **deps:** update lock file ([b916a96](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/b916a962643f36e2e818259f2a5e05ec475798d3))
* **deps:** update lock file ([fc2d173](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/fc2d173ab16ccfeba83cae7dc760ac33974c6586))
* **deps:** update reg.git.act3-ace.com/ace/data/tool/ace-dt docker tag to v1.11.0 ([45ef857](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/45ef857cacd4516d6702a5055fbd015326e78f3c))
* **deps:** update reg.git.act3-ace.com/ace/hub/vscode-server docker tag to v0.13.18 ([6ece6fb](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/6ece6fb41a6aa08172dc1652208f024497dbeb68))
* **deps:** update reg.git.act3-ace.com/ace/hub/vscode-server docker tag to v0.13.9 ([f3b42b7](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/f3b42b70ffce3605a96787eb2160cd721e5bd5d0))
* **dreamer_tree_search_eval.py:** update output folder and config writing ([192e11b](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/192e11b35db3bd9597fa315e895cc7b11fb07406))
* **ImaginationAccuracy:** return list with Nones where we did not imagine rewards ([4015a82](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/4015a82f03ebd14bcb9fa5ced7028f97d138b4a8))
* **ImaginationAccuracy:** take deterministic sample for prior ([da440e2](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/da440e247908c6d2cfc3748cd14caf5d8ae88cb0))
* linting fixes ([75770d8](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/75770d8f6f85a2b02ffaf7ceb0a1e659ed2c3eda))
* **linting:** remove temp func in utils.py ([af5b153](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/af5b153651f1d2350bf6d0fac659091b3e4d9c2c))
* **linting:** small linting fixes ([db77586](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/db77586e0cf227f20de3ba1e4d6c289547d0e7c3))
* **lock file:** lock poetry file ([2c27bf8](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/2c27bf8ed9a723485ecaece3c84aaef939621bd0))
* **metrics.py:** linting fixes ([117eb5b](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/117eb5b58f9697d0a958bcd5c0b582e454fc5e11))
* **metrics:** improve ImaginationAccuracy ([17ebd18](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/17ebd189f586ef629e2df41714cf2c06257697ca))
* **pipeline:** fix python version for inari ([dd3b83f](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/dd3b83f4f809383126ff18565a175fdc9017847f))
* **pipeline:** install swig in develop ([fb82ed1](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/fb82ed1f16896cbb30ef001643af6100214562e3))
* **pipeline:** see if env use 3.9 works ([a846959](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/a846959b4c02cfd376c30c365cac19d82e443e71))
* **plot.py:** add method to find best checkpoint ([aad97e6](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/aad97e6ff93f87c1bfee5f65a1b1082f5c2a1b0e))
* **plot.py:** linting fixes ([e7ecbe9](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/e7ecbe9e538b23e70c9c757cfd3cf087e6ff03ae))
* **RewardValueMetric:** fix reset size of posterior ([73d60f1](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/73d60f16e8a338762685c143f8b54229471978e5))
* **step metrics:** imagine indices out of range ([be94fe7](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/be94fe7532d665086d5b11da75e246848f3c7d8d))
* **tree search eval:** add check script ([f922948](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/f9229486fc26799591e632927fd4ecb3f290bc50))
* **tree search eval:** add exp name to track uniqueness ([a2f5afa](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/a2f5afa0d500d65bae8ac38eaf5d2a2b134963ed))
* **tree search eval:** add task handling ([12da454](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/12da454d2572408c93b37f81d56cfd0cdaf0b5df))
* **tree search eval:** big speed improvements ([36e4900](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/36e49009686a4a3d10050b192416cd76500ee3ec))
* **tree search eval:** big speed updates ([2fc3071](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/2fc3071390997251c4e1cbf9d0b17c202562ba1a))
* **tree search eval:** bug fixes for obs acc metric ([e7a399c](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/e7a399c743574fd3d83f79c4a9bac72687ccdf6e))
* **tree search eval:** default horizon node now empty ([25f6a64](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/25f6a6460d4f3a9f9118aaadcae37f44cbb012eb))
* **tree search eval:** fix skip and ImaginationAccuracy ([8eff800](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/8eff800f81e00112e021a8b13dcdcb6639ac6ae7))
* **tree search eval:** more speed ups ([03ad8b7](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/03ad8b72716a10628ef83beef372b1009f9b7675))
* **tree search eval:** more speed ups ([c467bef](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/c467bef19aedeffa67b56913c770281f610f1aac))
* **tree search eval:** plot scalar reward ([a0046a1](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/a0046a11a8dd4dd68ab45d92c39c1137c4aed07c))
* **tree search eval:** shift obs acc metric by one ([e304ace](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/e304ace6535613c0e77fe39e0fa23d29b601c394))
* **tree search eval:** some metric and process updates ([3b2c5e0](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/3b2c5e07443f1c6f970b3482fb1de14b3bd239c9))
* **tree search eval:** typo in skip method ([92fc803](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/92fc80359ba06fddfabdfc834ea829f9d03b7a08))
* **tree search eval:** typo in skip method ([16be2a5](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/16be2a5569d06040150370329b75b861bcf57cf9))
* **tree search eval:** update ckpt file typo ([b2e13fd](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/b2e13fdf1e3e0373fa04692df553c81981535463))
* **tree search eval:** update config and save paths ([7cc4c54](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/7cc4c541bcc4d16b77597fcfadb018fc8632ddaa))
* **tree search eval:** update for value bootstrapping ([106fd1d](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/106fd1dcd3ac2229648e4701965725ba2b3f120f))
* **tree search eval:** update skip method ([bb70821](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/bb7082175d48dc1587f852be6162e5d8c0d03d05))
* **tree search eval:** update work flow ([111302a](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/111302aff3111265ac04edad6e66a51d11ab1512))
* **tree search notebooks:** actually push them so I don't lose data again ([87c66f7](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/87c66f70ecababa86168b8ffe41aa74daaf18bbc))
* **tree search plots:** add avg diff imag reward plot ([d4c28fb](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/d4c28fbaef38236700e265586338f058bad41876))
* **tree search plots:** finish avg diff imag reward ([19b3bb3](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/19b3bb3d45895addf2828e70aee41971346d85f0))
* **tree search plots:** finish episode imagination reward plot ([9a6b30e](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/9a6b30e9f05b9c03f3ee121aa8cbb9dfd5d6ee7b))
* **tree search plots:** update avg imag reward plot ([d972275](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/d9722752fd013da51dbdccb27712dc8a9ea565f5))
* **tree search plots:** update half cheetah paths ([8882227](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/8882227901ebbb11a18b29b045ac4d44dbec05c1))
* **tree search plots:** update imag reward avg ([9c40a58](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/9c40a5892cefe53ba91aa3079cfb3c8591faa026))
* **tree search plots:** update plots ([8bd82e5](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/8bd82e5849770baacb1f6ca1fc124ee64f65a4b5))
* **tree search plots:** update plotting script ([8eae776](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/8eae776391ff3ed91e21b9bc3c9da87207709e95))
* **tree search plots:** update progress for new runs ([44ebcbf](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/44ebcbff925262a69ad4a26855ac74cac1a62e5c))
* **tree search plots:** update script ([e02b939](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/e02b939e0024c0e591da5dbaf4065731cd0916ee))
* **tree search:** change checkpoint location in script ([a27145d](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/a27145d6a03ba98a88c008d652977e8e361057cf))
* **Tree Search:** rename class to be compatible with John's branch ([46eec31](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/46eec316beb618627ca8927d941d676b2ec73254))
* **typo:** typo python version of pyproject.toml ([0e2314b](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/0e2314bbdbb56f341ed9d5a369cb2b5c0a738d4a))
* update black line length ([668d9cd](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/668d9cdf77da58ee53710c0bf63bd07efee9e2b3))


### Features

* **imagined traj acc:** add imagination trajectory accuracy metric ([da5c85e](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/da5c85e2c60cf73e42db2d18ec145ef610b3714e))
* **pyproject.toml:** add black formatter ([6abd30b](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/6abd30b889b95b79e05a669247db2bf1e4808daa))
* **tree search:** add imagination accuracy metric ([0896d96](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/0896d96dfa24aeff4702c8d6a3c7e2ffec8829ba))
* **tree search:** add tree search eval structure ([e6c4092](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/e6c4092fb20b430137241cfb5b99294c7871c411))
* **tree search:** finish updates, still needs testing ([bc0b416](https://git.act3-ace.com/stalwart/dreamer-vfd/commit/bc0b4169452f6d34571baa9efde71d2ac47f62b2))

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
