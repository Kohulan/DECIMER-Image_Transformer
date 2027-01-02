# Changelog

## [3.1.0](https://github.com/Kohulan/DECIMER-Image_Transformer/compare/v3.0.1...v3.1.0) (2027-01-02)


### Features

* **v3:** read an image again when one reading may not be enough ([415d840](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/415d8406c7cc2334a1d1d0e346c6ad4fa8930b90))


### Bug Fixes

* **v3:** keep drawings on dark or strongly coloured backgrounds ([c1388d0](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/c1388d01d6f9e11df3e1c120ad594d5a5893ff94))


### Documentation

* second_look=False differs from 3.0 on dark backgrounds ([082ce1f](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/082ce1fc0e2d01bcb2120279e775c550fbfd949d))

## [3.0.1](https://github.com/Kohulan/DECIMER-Image_Transformer/compare/v3.0.0...v3.0.1) (2026-12-31)


### Bug Fixes

* **coords:** use CoordGen when the generated layout overlaps ([eb8d591](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/eb8d5911fffdcbf576c0906ca0b04768bef2f9dd))

## [3.0.0](https://github.com/Kohulan/DECIMER-Image_Transformer/compare/v2.8.1...v3.0.0) (2026-12-29)


### ⚠ BREAKING CHANGES

* TensorFlow is no longer installed or used, and Python 3.11 or newer is required. The TensorFlow model definitions (DECIMER.config, DECIMER.Efficient_Net_encoder, DECIMER.Transformer_decoder, DECIMER.efficientnetv2) moved to training/decimer_v2_model and are not in the wheel. Importing DECIMER no longer sets CUDA_VISIBLE_DEVICES or TF_CPP_MIN_LOG_LEVEL. pre_process.decode_image() returns a numpy array.

### Features

* add the DECIMER 3 ONNX export tool (training/export_v3) ([c90de32](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/c90de3271c3caa894b7f4c4b3863325ec8442098))
* add the DECIMER 3 preprocessing and post-processing rules ([9081b87](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/9081b877178c629e9d43f4b651a6bfce7dae787f))
* add the model download and ONNX Runtime session layer ([9de9f57](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/9de9f57bb364747fd8b38004840050ea88591d90))
* add the optional non-commercial DECIMER 3 model (model="v3-nc") ([1df8a5f](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/1df8a5f412372c753d03f079866a5c6378027124))
* add the predict_SMILES options to the decimer command ([03f7280](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/03f7280439bd309663c982ba95eabda43c456c05))
* backend="torch" runs DECIMER 3 on an NVIDIA GPU when PyTorch finds one ([a6ebe75](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/a6ebe75dc8de30000d025fca1795f1c4237b053b))
* DECIMER 3 network and V3TorchModel for an optional PyTorch backend ([2659528](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/2659528ff6f0fd0d4cc980299d3e96de874e3a55))
* decode_with_block, the greedy decode with the forced coordinate block ([7ac74dd](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/7ac74dd62943cc3765fdedda1a0db23fa6539949))
* make DECIMER 3 the default model of predict_SMILES ([4ccd84b](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/4ccd84bec525b976da27b40af6389bc9c4150b6a))
* predict_SMILES(..., backend="torch") runs DECIMER 3 on PyTorch ([1183500](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/1183500ad5d6e22c211371a61c41e61b3cde91b1))
* predict_SMILES(..., coordinates=True) returns 2D atom coordinates ([5f253a7](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/5f253a7d0781fd9a864ab0c5ca79357ee333a3b6))
* remove the OpenCV dependency ([0a7b8d3](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/0a7b8d3d1556ef457973f0389860021ee25b4076))
* run the v2 models on ONNX Runtime, without TensorFlow ([d3687f2](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/d3687f2ee22e103ded2e837cf402a93ab7749b8a))
* ship the default DECIMER 3 model with the m7fix rules ([3bac63b](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/3bac63b4d7fb28a603b68e63116bcd3eb2285b3f))
* the default DECIMER 3 model is now DECIMER v3 open (twin 853k) ([ecb009b](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/ecb009b9d8afeaeeda2cc823f9b7d889acf91522))
* training/export_torch converts a DECIMER 3 checkpoint for the PyTorch backend ([5a257e8](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/5a257e862fb55519706dc337214bce2876f4a7ab))
* use DECIMER 3 for hand_drawn=True ([b88a6ab](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/b88a6ab30258b8457108c247c9555d1da708d780))
* v3-nc is the final non-commercial model W(0.25) ([d431ed5](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/d431ed53ebeb784a244c010e92013f65378b3b99))
* warn when a prediction is cut off at the maximum output length ([c7cdbc9](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/c7cdbc97b0c8ec698ace4e717d4145161264c51e))


### Bug Fixes

* do not start the TensorFlow runtime when DECIMER is imported ([76a598a](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/76a598ae0d41d791033084828667a2407fd467ca))
* download the model again when the zip file is incomplete ([8606c74](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/8606c74089fe3db0c0802d3501aa8bae3dac61f4))
* import DECIMER.config on Keras 3 (TensorFlow &gt;= 2.16) ([4be8795](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/4be87954ad578c19ee14c80bfd2370dc84a3e377))
* keep user environment variables, fix star import and image errors ([e91f37a](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/e91f37abed7dd650b4b4a9072eef66e5fd8189e6))
* keep working models on a failed download, check rules, guard the release ([8897592](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/8897592124e5e816a0eb2a417d569943b349e5fe))
* lay out again when RDKit puts a generated atom on top of another atom ([abbb5af](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/abbb5afff9c5f80e3e468e44fa654d55d3fc459e))
* the layout retry also reacts to crossing bonds; RDKit's layout if it stays unclean ([6b1c620](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/6b1c62015b9acf21557ece80618282282542c9d5))


### Performance Improvements

* vectorize the Gaussian resize weights ([9422075](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/9422075fd694224791d343eadbbc77863837f91a))


### Documentation

* animated DECIMER title logo as the README main image ([e141d0d](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/e141d0dd46d07f19260e1a4dddcdfbd3fbe28375))
* DECIMER 3 README with the how-it-works figure and the backends ([9db6dfc](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/9db6dfc664fdc379f7e70ec922fb9ecfb2c48133))
* DecimerResult in the API docs ([26c0bfc](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/26c0bfc038e6b805b3e23fafead03fdac061fee6))
* describe decimer 3.0 usage, options and the upgrade from 2.x ([7b35bf2](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/7b35bf232381d021103dbb6ffe0863599db107cb))
* mention backend="tf" in the package docstring ([4b8bb6a](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/4b8bb6a94e1ed1d24829093469ab0c5a30e64b1c))
* quote the package hand-drawn score (75.1 %) for DECIMER 3 ([4e8ea5a](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/4e8ea5abf66932ffbd5c40aeae8b083d5474e63b))
* README section on coordinates=True ([e17dee1](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/e17dee1f8aaeac5dcb023a503c83c94d4e4d84f1))


### Miscellaneous Chores

* set the version to 3.0.0 ([174b9dc](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/174b9dcf517e7f3b632efefd3f0eeaebd8e839f0))

## [2.8.1](https://github.com/Kohulan/DECIMER-Image_Transformer/compare/v2.7.3...v2.8.1) (2026-10-25)


### Features

* add confidence score for predictions ([6584b29](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/6584b292e6d2e771158587fab39cc7ae4b9b904c))
* add confidence score testing to Tests ([588b667](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/588b66768f2e792d05c373c8b4072bff2d76cf7e))
* add entry_points ([0cc241f](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/0cc241f0bb1caf28f1ff4528a5e285561a17730f))
* Add new theme for docs ([4d69afd](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/4d69afd0e07ad9cf0e9df6ce4fcd2cd4493ae74c))
* add release-please ([bbfdc80](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/bbfdc80079444b4416eebd4575fca0d45ad7cd26))
* automated-pypi-releases ([987e770](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/987e77058c333497ae1fdbcec55460a102477c6b))
* Create Bug_Report.yml ([ffb8540](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/ffb8540f201577544f1ee8319e4c311a517065f1))
* Create CODE_OF_CONDUCT.md ([605fdb4](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/605fdb4d8fb60e8dda89808e159440c0170fd592))
* Create ISSUES.md ([82ebb33](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/82ebb33bdf46713f09c06c20465cec114c08fbe5))
* improved DECIMER hand-drawn model ([03d508b](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/03d508b5f72c7f76c382bff49e7209c843b01b86))
* improved DECIMER hand-drawn model ([95d6049](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/95d6049f0b84fd4d4a1289fa0a0e3c742d56a990))
* New model and preprocessing ([782c5b9](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/782c5b98fbb15cdcacdd338263506f138f7addc3))
* Update config file and refactor code ([c46c852](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/c46c8520fc4bf44490af908160ccf00a075a62d9))
* Update for Keras 3 compatibility, python 3.12 compatibility and improve model download logic ([7cde9ae](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/7cde9ae1c593aad508f012a8cfd10ff4c7a2c7b1))
* Update repack to fit to 512 x 512 ([960904b](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/960904b2c5422d60d1f32733e7a4769d497052ee))


### Bug Fixes

* Add pyproject.toml with build-system requirements ([e98884c](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/e98884ccc9969383dd6dd804055916765b63939c))
* add pyyaml to requirements.txt ([d572ded](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/d572ded36c114fc3dc88f1c19893c1e81585979e))
* Add setuptools to tox conda_deps for build ([9655712](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/96557123a3a54c72272b28762c480374108841eb))
* check HEIC from path [#44](https://github.com/Kohulan/DECIMER-Image_Transformer/issues/44) ([40bb299](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/40bb29931df046d49935114888ae06058c3b3a0c))
* check model path ([aacbe3a](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/aacbe3ad0b7a2ac753a6ee9065364fefcedd7d84))
* confidence extraction ([6c95fee](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/6c95feece66642e75e1cd1befa6cbab4a57a19c4))
* delete model zipfile ([bab2193](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/bab2193d149e25b86ebda2cf4a38e0f5705b3903))
* Docs issues for building ([e715966](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/e7159666ea1d5aa0a91c16c3d7216ff7ca0d493a))
* docs requirements.txt ([ced96a3](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/ced96a3771cf359e30b4ed7d9767cf572e9e9d12))
* Don't download model if present ([57e809f](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/57e809f5fe0475fd79ceb1b88a0ee283184f4f1a))
* download and load the models on first use, not on import ([906c29c](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/906c29cfbec7754fc41dbdf4b54036622a080cc8))
* efficientnet imports ([70080f6](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/70080f65b451b368cec1415479b98c15065b0e22))
* efficientNet Model params ([7057fab](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/7057fab3af87b7220b54424061378ebf884cd47c))
* Fix uint8 overflow in increase_contrast for NumPy 2.x compatibility ([9f01ec5](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/9f01ec5104e270e8959ffdde4656a4655131a137))
* Fixed Benchmark/README example ([aaf4db2](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/aaf4db2ef8526b8faf69055afe69cb84838464ff))
* flake8 errors ([99eb533](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/99eb5332d7810017dfa8c27d08c9d9ed362498f1))
* get model module ([c145044](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/c1450448131c7b2856d36fd78c46c668d6ac45c9))
* Import efficient-net properly ([16b8e63](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/16b8e63c35b4dbcce752fb58df980f26d73e9b9e))
* Import modules according to TensorFlow versions ([65600ff](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/65600ffe06e0223fc36c5f17957e9b6e76f1d2a7))
* import pyheif ([6ecb4e4](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/6ecb4e4f2c5987c57d43f12955aa5fc56613dd2c))
* include hand-drawn README.md ([e55c377](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/e55c377af46409e84b0451614cf28d64e9d37f31))
* include model card README.md ([ad5ebeb](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/ad5ebeb6507fa7c90d0b256a88b1df5fb4ac5e87))
* installation issues ([a959a8b](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/a959a8b961fe81f6cebea47cf87fd81cd2f7913a))
* linter issue of unused import ([5f607e4](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/5f607e4cc50af2ebeaf03f8b316deb0a9e8c8393))
* linter issues ([839c0a2](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/839c0a2888e43d99ef8ef2b439ca591e99f4fbdf))
* linting issues ([40cffed](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/40cffedd493efef8b0929fdb21930cbd6b7c3d36))
* model size to check for download ([b66bca6](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/b66bca6c4c25abac42c1fb29aba1f3e5ac45f7a3))
* Modernize CI to use tox 4 with isolated builds ([4be4c37](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/4be4c37d50cda22c9fee863d1c080f72a47d603c))
* modify branch ([6a17ee3](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/6a17ee34454a4c486313af2b27ae2b6b9560096b))
* one extra token prediction [#104](https://github.com/Kohulan/DECIMER-Image_Transformer/issues/104) ([6e0e483](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/6e0e483285d9dbe2ed069e3a1c9e25d69dec6974))
* Prediction postprocessing ([063a50f](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/063a50fda830730f1f05975ce2bed53422187030))
* print original error ([504b394](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/504b394b16855ccb4630af340acfc78a771b2d8e))
* pyheif isuue for windows using pillow-heif ([49bae11](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/49bae11da90c5e908eff53e5b00f93e8826aa0bd))
* raise exception ([b2dad4d](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/b2dad4d3a8ab7bf54c9779d9a6091a82ba5056da))
* read the docs build error ([24ce5e1](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/24ce5e161f49d1abcd9b5078d41cdae208b01b3f))
* read the docs build error ([af8a779](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/af8a779a3f6c777fccd74cf022b2727465969f63))
* read the docs build error python ([8d3bcaf](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/8d3bcafec9263cac7814c52b09982675137cbd29))
* read the docs theme ([f6732e7](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/f6732e7927aa8f65d449af2a7bdb8e7dd35afe88))
* Readthedocs theme ([26c3ba0](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/26c3ba02ca2d4796a024dd783b0a5dc66352bbdb))
* remove duplicate efficientnet imports ([3896425](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/38964250c77839c4ea11bda591140bb22728bff9))
* **remove_transparent:** remove strict string check to support pathlib objects in remove_transparent function ([4a1c71b](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/4a1c71b3719826d2f750a79980729651177c1281))
* removed an unused import ([d1f660d](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/d1f660d3fcd46bc0d0dd51894eaf71e06edeeda5))
* Removes previous models ([fb9b858](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/fb9b85805e03083926b772807bb314e9752effc1))
* revert TF version ([0f99e12](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/0f99e121da86904ce41ec598cf720f8ce089bb87))
* revert to original way of importing ([7af54c9](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/7af54c9eb159a5d02d8e49d891673c3f8a591b38))
* set TensorFlow version to 2.10.0 ([1221cad](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/1221cad8310082b5cd22110e3a14c86804665ed5))
* start release version ([964599d](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/964599d9a380527c85c9f92aaf9f00979250876d))
* Test assertion ([aaf0a55](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/aaf0a55bb1acaa619b7462e53bcb1d14276708a1))
* Test expected results ([54dbbc8](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/54dbbc8cb42800599b4058adade27a7d58a7d32a))
* tests to work with python 3.12 ([41a5dc7](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/41a5dc73afd72c8a2eb16d20b9633c45ba5d3c31))
* typo Update Bug_Report.yml ([20efde3](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/20efde3840b8b9a8acc0a3b5c05ad2e766c1f2ce))
* Update Bug_Report.yml ([8a01bc4](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/8a01bc46c1f0cbb3999a07e4574fea9e4bc33d55))
* Update contrast setting ([f496307](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/f49630712011e62fed7fbc4247abe71943b6d2ef))
* Update DOI ([71acf86](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/71acf86e024422153d9358b1e47f8c4c48ba6d58))
* update EfficientNet import issue ([758a0f4](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/758a0f4a54a4063a7f22887b33f07763e9cac6ce))
* Update model links ([d95a26a](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/d95a26a0b2d7984c1e6eaac72bd87aa368b7e6c0))
* Update README with research group and project details ([12e0850](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/12e0850dfa6982f40e7d81f85fab94f8f4c76f6b))
* Update TensorFlow support for MacOS ([d4eb411](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/d4eb4113802956a096094018cdeb97808a7758df))
* update tensorflow version ([d0967b5](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/d0967b52397795ec4d2de4f5ba2d6d3bdbf7686b))
* Update TensorFlow, fix: Tests ([1d2b583](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/1d2b5830855dc80d24b3567280df0409c4c276c1))
* update tests ([1068c8a](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/1068c8ac92965c757ee94f561f9acef4cce61cee))
* Update to load functions from installation [#38](https://github.com/Kohulan/DECIMER-Image_Transformer/issues/38) ([960ffc6](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/960ffc6e0d10b72d48338b240336a23d3bf8b941))
* Update tox.ini ([7615d69](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/7615d69a1f227ef2b1864ac97e54191db9ca8ac9))
* Update TRC Logo ([3958dc6](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/3958dc6f18ac14c7ab6d39991757770e29658480))
* use checkpoints properly for predictions [#65](https://github.com/Kohulan/DECIMER-Image_Transformer/issues/65) and [#66](https://github.com/Kohulan/DECIMER-Image_Transformer/issues/66) ([f47ac99](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/f47ac99eaebfd16e45281d094884bdecc566f507))
* Verion bump ([c55769d](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/c55769dd69efa4fa41618e2b7a327b3e435e4755))
* Verion bump setup.py ([61049ef](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/61049ef0089e73b62f255708e3fb1c9088afc97e))
* Version bump ([7c5b765](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/7c5b76513d8fc13bccf71a9c1aa106a7f5a8167a))
* Version bump ([cf628d3](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/cf628d34a297e416f0c59cb11f901bc96d96e81e))
* version update ([56b18ed](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/56b18ed4f07ce120072a8cb8fc1fd53568c6d3aa))


### Reverts

* original implementation ([e1b946a](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/e1b946aa849e6a78448acd83f7b2e24e5e228f0b))


### Miscellaneous Chores

* release 2.8.1 instead of 2.7.3 ([5b0b36f](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/5b0b36f7355b0176c6ec6e31fa74abf29ba9fc45))

## [2.8.0](https://github.com/Kohulan/DECIMER-Image_Transformer/compare/v2.7.1...v2.8.0) (2025-12-02)


### Features

* Update for Keras 3 compatibility, python 3.12 compatibility and improve model download logic ([7cde9ae](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/7cde9ae1c593aad508f012a8cfd10ff4c7a2c7b1))


### Bug Fixes

* Add pyproject.toml with build-system requirements ([e98884c](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/e98884ccc9969383dd6dd804055916765b63939c))
* Add setuptools to tox conda_deps for build ([9655712](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/96557123a3a54c72272b28762c480374108841eb))
* Fix uint8 overflow in increase_contrast for NumPy 2.x compatibility ([9f01ec5](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/9f01ec5104e270e8959ffdde4656a4655131a137))
* include model card README.md ([ad5ebeb](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/ad5ebeb6507fa7c90d0b256a88b1df5fb4ac5e87))
* Modernize CI to use tox 4 with isolated builds ([4be4c37](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/4be4c37d50cda22c9fee863d1c080f72a47d603c))
* removed an unused import ([d1f660d](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/d1f660d3fcd46bc0d0dd51894eaf71e06edeeda5))
* tests to work with python 3.12 ([41a5dc7](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/41a5dc73afd72c8a2eb16d20b9633c45ba5d3c31))
* Update README with research group and project details ([12e0850](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/12e0850dfa6982f40e7d81f85fab94f8f4c76f6b))

## [2.7.1](https://github.com/Kohulan/DECIMER-Image_Transformer/compare/v2.7.0...v2.7.1) (2024-09-10)


### Bug Fixes

* include hand-drawn README.md ([e55c377](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/e55c377af46409e84b0451614cf28d64e9d37f31))
* **remove_transparent:** remove strict string check to support pathlib objects in remove_transparent function ([4a1c71b](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/4a1c71b3719826d2f750a79980729651177c1281))

## [2.7.0](https://github.com/Kohulan/DECIMER-Image_Transformer/compare/v2.6.0...v2.7.0) (2024-06-11)


### Features

* add entry_points ([0cc241f](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/0cc241f0bb1caf28f1ff4528a5e285561a17730f))


### Bug Fixes

* one extra token prediction [#104](https://github.com/Kohulan/DECIMER-Image_Transformer/issues/104) ([6e0e483](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/6e0e483285d9dbe2ed069e3a1c9e25d69dec6974))

## [2.6.0](https://github.com/Kohulan/DECIMER-Image_Transformer/compare/v2.5.0...v2.6.0) (2024-03-08)


### Features

* improved DECIMER hand-drawn model ([03d508b](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/03d508b5f72c7f76c382bff49e7209c843b01b86))
* improved DECIMER hand-drawn model ([95d6049](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/95d6049f0b84fd4d4a1289fa0a0e3c742d56a990))


### Bug Fixes

* get model module ([c145044](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/c1450448131c7b2856d36fd78c46c668d6ac45c9))
* read the docs build error ([24ce5e1](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/24ce5e161f49d1abcd9b5078d41cdae208b01b3f))
* read the docs build error ([af8a779](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/af8a779a3f6c777fccd74cf022b2727465969f63))
* read the docs build error python ([8d3bcaf](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/8d3bcafec9263cac7814c52b09982675137cbd29))
* update tests ([1068c8a](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/1068c8ac92965c757ee94f561f9acef4cce61cee))

## [2.5.0](https://github.com/Kohulan/DECIMER-Image_Transformer/compare/v2.4.0...v2.5.0) (2024-01-11)


### Features

* automated-pypi-releases ([987e770](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/987e77058c333497ae1fdbcec55460a102477c6b))


### Bug Fixes

* installation issues ([a959a8b](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/a959a8b961fe81f6cebea47cf87fd81cd2f7913a))

## [2.4.0](https://github.com/Kohulan/DECIMER-Image_Transformer/compare/v2.3.1...v2.4.0) (2023-08-30)


### Features

* add confidence score for predictions ([6584b29](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/6584b292e6d2e771158587fab39cc7ae4b9b904c))
* add confidence score testing to Tests ([588b667](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/588b66768f2e792d05c373c8b4072bff2d76cf7e))


### Bug Fixes

* add pyyaml to requirements.txt ([d572ded](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/d572ded36c114fc3dc88f1c19893c1e81585979e))
* confidence extraction ([6c95fee](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/6c95feece66642e75e1cd1befa6cbab4a57a19c4))
* efficientnet imports ([70080f6](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/70080f65b451b368cec1415479b98c15065b0e22))
* efficientNet Model params ([7057fab](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/7057fab3af87b7220b54424061378ebf884cd47c))
* Import modules according to TensorFlow versions ([65600ff](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/65600ffe06e0223fc36c5f17957e9b6e76f1d2a7))
* linter issue of unused import ([5f607e4](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/5f607e4cc50af2ebeaf03f8b316deb0a9e8c8393))
* linting issues ([40cffed](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/40cffedd493efef8b0929fdb21930cbd6b7c3d36))
* model size to check for download ([b66bca6](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/b66bca6c4c25abac42c1fb29aba1f3e5ac45f7a3))
* read the docs theme ([f6732e7](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/f6732e7927aa8f65d449af2a7bdb8e7dd35afe88))
* remove duplicate efficientnet imports ([3896425](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/38964250c77839c4ea11bda591140bb22728bff9))
* revert to original way of importing ([7af54c9](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/7af54c9eb159a5d02d8e49d891673c3f8a591b38))
* update EfficientNet import issue ([758a0f4](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/758a0f4a54a4063a7f22887b33f07763e9cac6ce))
* use checkpoints properly for predictions [#65](https://github.com/Kohulan/DECIMER-Image_Transformer/issues/65) and [#66](https://github.com/Kohulan/DECIMER-Image_Transformer/issues/66) ([f47ac99](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/f47ac99eaebfd16e45281d094884bdecc566f507))


### Reverts

* original implementation ([e1b946a](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/e1b946aa849e6a78448acd83f7b2e24e5e228f0b))

## [2.3.1](https://github.com/Kohulan/DECIMER-Image_Transformer/compare/v1.0.1...v2.3.1) (2023-07-04)


### Features

* Add new theme for docs ([4d69afd](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/4d69afd0e07ad9cf0e9df6ce4fcd2cd4493ae74c))
* add release-please ([bbfdc80](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/bbfdc80079444b4416eebd4575fca0d45ad7cd26))
* Create Bug_Report.yml ([ffb8540](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/ffb8540f201577544f1ee8319e4c311a517065f1))
* Create CODE_OF_CONDUCT.md ([605fdb4](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/605fdb4d8fb60e8dda89808e159440c0170fd592))
* Create ISSUES.md ([82ebb33](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/82ebb33bdf46713f09c06c20465cec114c08fbe5))
* New model and preprocessing ([782c5b9](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/782c5b98fbb15cdcacdd338263506f138f7addc3))
* Update config file and refactor code ([c46c852](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/c46c8520fc4bf44490af908160ccf00a075a62d9))
* Update repack to fit to 512 x 512 ([960904b](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/960904b2c5422d60d1f32733e7a4769d497052ee))


### Bug Fixes

* check HEIC from path [#44](https://github.com/Kohulan/DECIMER-Image_Transformer/issues/44) ([40bb299](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/40bb29931df046d49935114888ae06058c3b3a0c))
* check model path ([aacbe3a](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/aacbe3ad0b7a2ac753a6ee9065364fefcedd7d84))
* delete model zipfile ([bab2193](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/bab2193d149e25b86ebda2cf4a38e0f5705b3903))
* Docs issues for building ([e715966](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/e7159666ea1d5aa0a91c16c3d7216ff7ca0d493a))
* docs requirements.txt ([ced96a3](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/ced96a3771cf359e30b4ed7d9767cf572e9e9d12))
* Don't download model if present ([57e809f](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/57e809f5fe0475fd79ceb1b88a0ee283184f4f1a))
* Fixed Benchmark/README example ([aaf4db2](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/aaf4db2ef8526b8faf69055afe69cb84838464ff))
* flake8 errors ([99eb533](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/99eb5332d7810017dfa8c27d08c9d9ed362498f1))
* Import efficient-net properly ([16b8e63](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/16b8e63c35b4dbcce752fb58df980f26d73e9b9e))
* import pyheif ([6ecb4e4](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/6ecb4e4f2c5987c57d43f12955aa5fc56613dd2c))
* linter issues ([839c0a2](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/839c0a2888e43d99ef8ef2b439ca591e99f4fbdf))
* modify branch ([6a17ee3](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/6a17ee34454a4c486313af2b27ae2b6b9560096b))
* Prediction postprocessing ([063a50f](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/063a50fda830730f1f05975ce2bed53422187030))
* print original error ([504b394](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/504b394b16855ccb4630af340acfc78a771b2d8e))
* pyheif isuue for windows using pillow-heif ([49bae11](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/49bae11da90c5e908eff53e5b00f93e8826aa0bd))
* raise exception ([b2dad4d](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/b2dad4d3a8ab7bf54c9779d9a6091a82ba5056da))
* Readthedocs theme ([26c3ba0](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/26c3ba02ca2d4796a024dd783b0a5dc66352bbdb))
* Removes previous models ([fb9b858](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/fb9b85805e03083926b772807bb314e9752effc1))
* revert TF version ([0f99e12](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/0f99e121da86904ce41ec598cf720f8ce089bb87))
* set TensorFlow version to 2.10.0 ([1221cad](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/1221cad8310082b5cd22110e3a14c86804665ed5))
* start release version ([964599d](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/964599d9a380527c85c9f92aaf9f00979250876d))
* Test assertion ([aaf0a55](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/aaf0a55bb1acaa619b7462e53bcb1d14276708a1))
* Test expected results ([54dbbc8](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/54dbbc8cb42800599b4058adade27a7d58a7d32a))
* typo Update Bug_Report.yml ([20efde3](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/20efde3840b8b9a8acc0a3b5c05ad2e766c1f2ce))
* Update Bug_Report.yml ([8a01bc4](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/8a01bc46c1f0cbb3999a07e4574fea9e4bc33d55))
* Update contrast setting ([f496307](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/f49630712011e62fed7fbc4247abe71943b6d2ef))
* Update DOI ([71acf86](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/71acf86e024422153d9358b1e47f8c4c48ba6d58))
* Update model links ([d95a26a](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/d95a26a0b2d7984c1e6eaac72bd87aa368b7e6c0))
* Update TensorFlow support for MacOS ([d4eb411](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/d4eb4113802956a096094018cdeb97808a7758df))
* update tensorflow version ([d0967b5](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/d0967b52397795ec4d2de4f5ba2d6d3bdbf7686b))
* Update TensorFlow, fix: Tests ([1d2b583](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/1d2b5830855dc80d24b3567280df0409c4c276c1))
* Update to load functions from installation [#38](https://github.com/Kohulan/DECIMER-Image_Transformer/issues/38) ([960ffc6](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/960ffc6e0d10b72d48338b240336a23d3bf8b941))
* Update tox.ini ([7615d69](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/7615d69a1f227ef2b1864ac97e54191db9ca8ac9))
* Update TRC Logo ([3958dc6](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/3958dc6f18ac14c7ab6d39991757770e29658480))
* Verion bump ([c55769d](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/c55769dd69efa4fa41618e2b7a327b3e435e4755))
* Verion bump setup.py ([61049ef](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/61049ef0089e73b62f255708e3fb1c9088afc97e))
* version update ([56b18ed](https://github.com/Kohulan/DECIMER-Image_Transformer/commit/56b18ed4f07ce120072a8cb8fc1fd53568c6d3aa))
