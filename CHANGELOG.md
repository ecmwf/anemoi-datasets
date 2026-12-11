# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

Please add your functional changes to the appropriate section in the PR.
Keep it human-readable, your future self will thank you!

## [0.6.0](https://github.com/ecmwf/anemoi-datasets/compare/0.5.52...0.6.0) (2026-12-11)


### ⚠ BREAKING CHANGES

* anemoi-datasets now requires earthkit-data 1.x. Datasets built with it differ from those built on `main` only in:
    - the stored `order_by` and `remapping` attributes, which use earthkit
    1.0 component names (`time.valid_datetime`, `ensemble.member`,
    `{parameter.variable}_{labels.anemoi_levelist}`);
    - `units`, recorded where `main` recorded none, e.g. a GRIB message
    whose units only earthkit 1.0 decodes. Known remaining differences:
    fields from the `anemoi-dataset` source and xarray variables without a
    `units` attribute get `dimensionless`, `rescale` keeps the source units,
    and renamed forcings carry their template's `mars` and `grib` keys.

### Features

* Update to earthkit 1.0 API ([#825](https://github.com/ecmwf/anemoi-datasets/issues/825)) ([8bc6d19](https://github.com/ecmwf/anemoi-datasets/commit/8bc6d194ca85e25ebf8ff32a9409374108c62af6))


### Bug Fixes

* Add missing Projection for Dataset.origins(); small earthkit 1.x fixes ([#862](https://github.com/ecmwf/anemoi-datasets/issues/862)) ([a48658e](https://github.com/ecmwf/anemoi-datasets/commit/a48658ec2841d5061def1ee3c7a95978df015d77))
* **compare:** Tolerate platform rounding in grid coordinates ([#866](https://github.com/ecmwf/anemoi-datasets/issues/866)) ([cecafa4](https://github.com/ecmwf/anemoi-datasets/commit/cecafa4105f483f79ad754fd7ed5759c8e6cbe13))
* Fill_missing_dates closest and interpolate at the edges of a dataset ([#833](https://github.com/ecmwf/anemoi-datasets/issues/833)) ([beee606](https://github.com/ecmwf/anemoi-datasets/commit/beee606ded1678cfe6e72b0d664684846df04341))
* **planetary_computer:** Sign only the assets that are read ([#870](https://github.com/ecmwf/anemoi-datasets/issues/870)) ([c114b0d](https://github.com/ecmwf/anemoi-datasets/commit/c114b0dea20939108fd35cc192ceb704e48fc4b6))
* Raise when out of bounds ([#709](https://github.com/ecmwf/anemoi-datasets/issues/709)) ([e05e606](https://github.com/ecmwf/anemoi-datasets/commit/e05e606f054db9bf772ab644d04f42aa1a5cf9ce))
* Reopen zip stores in processes forked after they were opened ([#861](https://github.com/ecmwf/anemoi-datasets/issues/861)) ([6f53903](https://github.com/ecmwf/anemoi-datasets/commit/6f539036c443b7a3c86d51d92f06e30f4c8c1a02))

## [0.5.52](https://github.com/ecmwf/anemoi-datasets/compare/0.5.51...0.5.52) (2026-11-30)


### Features

* Read join members straight into the joined array ([#835](https://github.com/ecmwf/anemoi-datasets/issues/835)) ([4356872](https://github.com/ecmwf/anemoi-datasets/commit/4356872e5bfe687d8e03167db75634a92d2531be))

## [0.5.51](https://github.com/ecmwf/anemoi-datasets/compare/0.5.50...0.5.51) (2026-11-25)


### Bug Fixes

* **windows:** Select several windows with a stepped slice, a list or … ([#841](https://github.com/ecmwf/anemoi-datasets/issues/841)) ([7ec0c1e](https://github.com/ecmwf/anemoi-datasets/commit/7ec0c1e94bfc877955102fa5b27fe3bb7ed25d35))

## [0.5.50](https://github.com/ecmwf/anemoi-datasets/compare/0.5.49...0.5.50) (2026-11-05)


### Features

* **create:** Add output.compressor to choose the codec of the data array ([#817](https://github.com/ecmwf/anemoi-datasets/issues/817)) ([67310d6](https://github.com/ecmwf/anemoi-datasets/commit/67310d6fb291ea238caa0945747413d3ce61fe09))


### Bug Fixes

* **copy:** Make copy --nested work under zarr 3 and keep the data compressor ([#806](https://github.com/ecmwf/anemoi-datasets/issues/806)) ([28082e2](https://github.com/ecmwf/anemoi-datasets/commit/28082e2a5e7ef9ab1a44c98cd8c5a42229e67409))

## [0.5.49](https://github.com/ecmwf/anemoi-datasets/compare/0.5.48...0.5.49) (2026-11-02)


### Bug Fixes

* Ensure zarr-python 3 compatibility of open_zarr and tests ([#802](https://github.com/ecmwf/anemoi-datasets/issues/802)) ([34a41fa](https://github.com/ecmwf/anemoi-datasets/commit/34a41fa6e5bd7667d68afaa027e12a7abe598ec9))

## [0.5.48](https://github.com/ecmwf/anemoi-datasets/compare/0.5.47...0.5.48) (2026-10-29)


### Features

* Finalise in parallel for efficiency, impact mostly long hourly datasets ([#784](https://github.com/ecmwf/anemoi-datasets/issues/784)) ([ef87d54](https://github.com/ecmwf/anemoi-datasets/commit/ef87d54de8d69b0e121d21ee282014525a7bc7d1))
* Refactor task_size to support symlinked zarr stores and improve tqdm ([#798](https://github.com/ecmwf/anemoi-datasets/issues/798)) ([8133f69](https://github.com/ecmwf/anemoi-datasets/commit/8133f69b450bb7681569c4e3722414c9dd8c8ed1))


### Bug Fixes

* Add numpy array to statistics property. ([#766](https://github.com/ecmwf/anemoi-datasets/issues/766)) ([a1507f2](https://github.com/ecmwf/anemoi-datasets/commit/a1507f2804117b534e636e113d9ce4b9067c8070))
* **grib-index:** Support accumulation intervals with a basetime ([#805](https://github.com/ecmwf/anemoi-datasets/issues/805)) ([b7ddd18](https://github.com/ecmwf/anemoi-datasets/commit/b7ddd18f27ce738faaa41624152f4f0ba0cea87d))
* **grib-index:** Support accumulation intervals with a basetime ([#805](https://github.com/ecmwf/anemoi-datasets/issues/805)) ([97f2e29](https://github.com/ecmwf/anemoi-datasets/commit/97f2e29eba402ccdc212d66f69833cc9ade9efb0))
* **inspect:** Read the data array by item access so zarr 3 groups work ([#800](https://github.com/ecmwf/anemoi-datasets/issues/800)) ([ed29c10](https://github.com/ecmwf/anemoi-datasets/commit/ed29c1001c81bdcdd1f491501363c4d89d8a3ec0))
* Make odb source handle select wildcard correctly and make pivot robust to duplicates ([#759](https://github.com/ecmwf/anemoi-datasets/issues/759)) ([e147483](https://github.com/ecmwf/anemoi-datasets/commit/e147483b7cb33bc554aedb9cc6c88e2553015148))

## [0.5.47](https://github.com/ecmwf/anemoi-datasets/compare/0.5.46...0.5.47) (2026-10-22)


### Bug Fixes

* **copy:** List folders when copying a dataset over HTTP ([#796](https://github.com/ecmwf/anemoi-datasets/issues/796)) ([6bc8ff7](https://github.com/ecmwf/anemoi-datasets/commit/6bc8ff7526ff8968f8423816d51acc93d8d99342))
* **dependencies:** Lower-bound s3fs to fix problem with uv installing old version ([#801](https://github.com/ecmwf/anemoi-datasets/issues/801)) ([9df5ce8](https://github.com/ecmwf/anemoi-datasets/commit/9df5ce8f9481b8473a321045161d0c68b84ea995))

## [0.5.46](https://github.com/ecmwf/anemoi-datasets/compare/0.5.45...0.5.46) (2026-10-21)


### Features

* Introduce zarr_open as abstraction for zarr.open and add option to write zarr formats 2 and 3 ([#786](https://github.com/ecmwf/anemoi-datasets/issues/786)) ([00d0b05](https://github.com/ecmwf/anemoi-datasets/commit/00d0b05e1cb8ea2cf661fe5970930c48cc5dbeae))
* Test mars-requests against baseline ([#774](https://github.com/ecmwf/anemoi-datasets/issues/774)) ([f7e4a3e](https://github.com/ecmwf/anemoi-datasets/commit/f7e4a3e164191122c3889e7022080dd40a758ebd))


### Bug Fixes

* **deps:** Pin xarray to last version with zarr2 support ([#777](https://github.com/ecmwf/anemoi-datasets/issues/777)) ([86b1f31](https://github.com/ecmwf/anemoi-datasets/commit/86b1f31d8a70ebea5053ef237f4f7c3b8c8639ba))

## [0.5.45](https://github.com/ecmwf/anemoi-datasets/compare/0.5.44...0.5.45) (2026-09-24)


### Features

* Close issue 735 scda ([#772](https://github.com/ecmwf/anemoi-datasets/issues/772)) ([d7140d1](https://github.com/ecmwf/anemoi-datasets/commit/d7140d19d803037094395086a5b209c9945d799c))


### Performance Improvements

* Chunk along grid dimension by default ([#732](https://github.com/ecmwf/anemoi-datasets/issues/732)) ([12f7374](https://github.com/ecmwf/anemoi-datasets/commit/12f7374e897cd222ffca75288f80cacbeb637196))

## [0.5.44](https://github.com/ecmwf/anemoi-datasets/compare/0.5.43...0.5.44) (2026-09-14)


### Features

* Support sub-hourly steps for gridded datasets ([#734](https://github.com/ecmwf/anemoi-datasets/issues/734)) ([4c91da9](https://github.com/ecmwf/anemoi-datasets/commit/4c91da979c5084965c5dd27be83e761f1d822956))


### Bug Fixes

* Mismatch between shape and missing dates ([#753](https://github.com/ecmwf/anemoi-datasets/issues/753)) ([3c6bf07](https://github.com/ecmwf/anemoi-datasets/commit/3c6bf0714fb5c72613741873d98b4635689d964d))

## [0.5.43](https://github.com/ecmwf/anemoi-datasets/compare/0.5.42...0.5.43) (2026-09-07)


### Features

* Minimal fix to allow isocahedral resolution ([#751](https://github.com/ecmwf/anemoi-datasets/issues/751)) ([3803334](https://github.com/ecmwf/anemoi-datasets/commit/3803334ece1818f16c08fc60b792d00801c0cc04))
* Missing dates as NaNs ([#708](https://github.com/ecmwf/anemoi-datasets/issues/708)) ([7067a33](https://github.com/ecmwf/anemoi-datasets/commit/7067a33ef697238bd763d6bcfa63da0c106534f6))
* Support very large observations datasets ([#726](https://github.com/ecmwf/anemoi-datasets/issues/726)) ([85791a6](https://github.com/ecmwf/anemoi-datasets/commit/85791a68e13875150f326bf70cd82ceb41b0a8d3))


### Bug Fixes

* Resolve _compare_arrays logic bug ([#747](https://github.com/ecmwf/anemoi-datasets/issues/747)) ([4c3a20a](https://github.com/ecmwf/anemoi-datasets/commit/4c3a20aa796f600f6ce7d0a824b90d172aac0a69))


### Performance Improvements

* **cutout:** Push the grid index down to the source datasets ([#736](https://github.com/ecmwf/anemoi-datasets/issues/736)) ([2068e4d](https://github.com/ecmwf/anemoi-datasets/commit/2068e4d3b2980674e4a724a9a4b8f1f904281c9d))

## [0.5.42](https://github.com/ecmwf/anemoi-datasets/compare/0.5.41...0.5.42) (2026-08-13)


### Features

* Clarify-timezone-datetime ([#723](https://github.com/ecmwf/anemoi-datasets/issues/723)) ([05262c2](https://github.com/ecmwf/anemoi-datasets/commit/05262c2a87adc4d4f3d7c97c5d6508ccc317b4d6))
* Cut dependency of anemoi-registy on anemoi-datasets ([#696](https://github.com/ecmwf/anemoi-datasets/issues/696)) ([be8b64b](https://github.com/ecmwf/anemoi-datasets/commit/be8b64b8ac853564e5d390835f8eaaf3c8ea3609))
* **cutout:** User-provided pre-computed cutout masks ([#627](https://github.com/ecmwf/anemoi-datasets/issues/627)) ([448a96c](https://github.com/ecmwf/anemoi-datasets/commit/448a96c80d3b0e332d7e37812746d80c0ad48144))
* Fix timezone corner case ([#720](https://github.com/ecmwf/anemoi-datasets/issues/720)) ([87771c9](https://github.com/ecmwf/anemoi-datasets/commit/87771c9d7775e0b0124bcdc04b465e3525d6b848))


### Bug Fixes

* Fix issue 718 ([#724](https://github.com/ecmwf/anemoi-datasets/issues/724)) ([cffbe79](https://github.com/ecmwf/anemoi-datasets/commit/cffbe79f92fdda0bb7d9a96bbe3fd292036c6cd3))
* Repair tendency statistics across group boundaries ([#727](https://github.com/ecmwf/anemoi-datasets/issues/727)) ([6751b19](https://github.com/ecmwf/anemoi-datasets/commit/6751b19d64567307fa062cf7c7a950b3809d8551))


### Documentation

* Update usage doc ([#712](https://github.com/ecmwf/anemoi-datasets/issues/712)) ([e127d7f](https://github.com/ecmwf/anemoi-datasets/commit/e127d7f342a05ada2795666e9af3ae16c7fccac0))

## [0.5.41](https://github.com/ecmwf/anemoi-datasets/compare/0.5.40...0.5.41) (2026-07-27)


### Features

* Add consistency check for tabular ([#687](https://github.com/ecmwf/anemoi-datasets/issues/687)) ([2b4db63](https://github.com/ecmwf/anemoi-datasets/commit/2b4db63dc239972c456a2b876de01f6e804296d1))
* Broadcast-to-trajectories-in-open-dataset ([#717](https://github.com/ecmwf/anemoi-datasets/issues/717)) ([3a14296](https://github.com/ecmwf/anemoi-datasets/commit/3a14296cfdd26344453155ccecd24b16068b1eba))
* Create and ship py.typed ([#714](https://github.com/ecmwf/anemoi-datasets/issues/714)) ([63dba5f](https://github.com/ecmwf/anemoi-datasets/commit/63dba5f19e27ac53f9cc5d31cbda35baef8070aa))
* Deprecation warning for group by instead of silent ignore ([#682](https://github.com/ecmwf/anemoi-datasets/issues/682)) ([f997ea3](https://github.com/ecmwf/anemoi-datasets/commit/f997ea3ffa07d05064b35c49f1feee071b701adf))
* Do not mutate source_config in bufr ([#683](https://github.com/ecmwf/anemoi-datasets/issues/683)) ([9815ca5](https://github.com/ecmwf/anemoi-datasets/commit/9815ca5c2dc4d280405a73a179f35c2b176d6bd1))
* Improve memory for trajectories dataset building ([#693](https://github.com/ecmwf/anemoi-datasets/issues/693)) ([5ecabf0](https://github.com/ecmwf/anemoi-datasets/commit/5ecabf0aeb46b811c257e80e594b60aeab4ea341))
* Keep compatibility with zarr 3 ([#694](https://github.com/ecmwf/anemoi-datasets/issues/694)) ([e2f5f68](https://github.com/ecmwf/anemoi-datasets/commit/e2f5f6809c01694c46e0d9a8fff684902722f0bf))
* Remove validation of dates by default ([#691](https://github.com/ecmwf/anemoi-datasets/issues/691)) ([09d1903](https://github.com/ecmwf/anemoi-datasets/commit/09d19033e9a67cd8bbb1c64122909f6d0288e0ec))
* Use group_by 1 for trajectories by default ([#676](https://github.com/ecmwf/anemoi-datasets/issues/676)) ([6f6e964](https://github.com/ecmwf/anemoi-datasets/commit/6f6e964c14c78caa062726d670e1f3ab2b8aee0e))


### Bug Fixes

* **create:** Height coord standard name ([#707](https://github.com/ecmwf/anemoi-datasets/issues/707)) ([943672d](https://github.com/ecmwf/anemoi-datasets/commit/943672d7bdc21341bf42d99dee6dc6437931c403))
* Interpolate_frequency now preserves dtype ([#710](https://github.com/ecmwf/anemoi-datasets/issues/710)) ([9e5218a](https://github.com/ecmwf/anemoi-datasets/commit/9e5218ae80e44b54abac19d91c446b995913cb8f))
* Negative index support ([#703](https://github.com/ecmwf/anemoi-datasets/issues/703)) ([c1bbaa1](https://github.com/ecmwf/anemoi-datasets/commit/c1bbaa1a1a1448967e9af7c0626701a36906e1dd))
* Pass options as kwarg in usage/_open ([#690](https://github.com/ecmwf/anemoi-datasets/issues/690)) ([eff502e](https://github.com/ecmwf/anemoi-datasets/commit/eff502e46fd81f210e958866cc58e620894e19eb))
* Release rolling average assumption. ([#678](https://github.com/ecmwf/anemoi-datasets/issues/678)) ([a86df41](https://github.com/ecmwf/anemoi-datasets/commit/a86df41f5c0db5b1d2376743e9da1a2635e6495e))


### Documentation

* Replace "Coming soon" placeholders in CF data howto with actual content ([#702](https://github.com/ecmwf/anemoi-datasets/issues/702)) ([3091241](https://github.com/ecmwf/anemoi-datasets/commit/309124160d6f4b3e3c2e25d7961aa7b63e3ababa))

## [0.5.40](https://github.com/ecmwf/anemoi-datasets/compare/0.5.39...0.5.40) (2026-06-22)


### Features

* Add missing dependency, psutil ([#670](https://github.com/ecmwf/anemoi-datasets/issues/670)) ([e913047](https://github.com/ecmwf/anemoi-datasets/commit/e9130473a857ff45895bdd93959862b11201283a))
* Add window and cycle date column option to ODB source ([#662](https://github.com/ecmwf/anemoi-datasets/issues/662)) ([d388399](https://github.com/ecmwf/anemoi-datasets/commit/d388399d4a4531c2f47d0e3d0505e9e9ba577d3f))
* Extract constants and climatologies from a dataset for use in inference ([#628](https://github.com/ecmwf/anemoi-datasets/issues/628)) ([55af3ce](https://github.com/ecmwf/anemoi-datasets/commit/55af3ce31d8036a263992768053fdd3a0bf7f44f))
* **metadata:** Store GRIB paramId in `variables_metadata` ([#664](https://github.com/ecmwf/anemoi-datasets/issues/664)) ([f283884](https://github.com/ecmwf/anemoi-datasets/commit/f283884efa65318e2efeea6fb5e0159ff965d12d))
* Not resolution check for tabular ([#672](https://github.com/ecmwf/anemoi-datasets/issues/672)) ([8956a2a](https://github.com/ecmwf/anemoi-datasets/commit/8956a2a00e7c620ee1bc8404039796e93bc95b57))
* Option when checking variables compatibility ([#669](https://github.com/ecmwf/anemoi-datasets/issues/669)) ([1345ba9](https://github.com/ecmwf/anemoi-datasets/commit/1345ba992936f39f7b2a31304a655cb1e2d649fd))
* Support empty data for bufr ([#673](https://github.com/ecmwf/anemoi-datasets/issues/673)) ([ca78ec0](https://github.com/ecmwf/anemoi-datasets/commit/ca78ec0e02d3c835c393195d64d123e5f3faca17))
* Synthetic gridded dataset ([#637](https://github.com/ecmwf/anemoi-datasets/issues/637)) ([8cbfc01](https://github.com/ecmwf/anemoi-datasets/commit/8cbfc015d6f441113f2bd2dc213c9c2b95d0f187))


### Bug Fixes

* Netcdf level and unit metadata handling ([#663](https://github.com/ecmwf/anemoi-datasets/issues/663)) ([c636598](https://github.com/ecmwf/anemoi-datasets/commit/c6365988f513af9c1c49861577e20ab5cfe4a892))
* Update metadata specific ([#671](https://github.com/ecmwf/anemoi-datasets/issues/671)) ([ace93c6](https://github.com/ecmwf/anemoi-datasets/commit/ace93c6b4fd13f3a80985d0f2006eefac95b3c15))

## [0.5.39](https://github.com/ecmwf/anemoi-datasets/compare/0.5.38...0.5.39) (2026-06-11)


### Features

* Analyse-recipe command for workflow automation ([#659](https://github.com/ecmwf/anemoi-datasets/issues/659)) ([836b6ba](https://github.com/ecmwf/anemoi-datasets/commit/836b6bafac5e0ad970a4a7599542982615b62e77))
* Trajectories missing features 3 ([#655](https://github.com/ecmwf/anemoi-datasets/issues/655)) ([ecd9d85](https://github.com/ecmwf/anemoi-datasets/commit/ecd9d85e16e2be8e4a1e46afdb0f89aa2ba0840e))
* Trajectory select file ([#656](https://github.com/ecmwf/anemoi-datasets/issues/656)) ([5d507a1](https://github.com/ecmwf/anemoi-datasets/commit/5d507a119c7ce746a4513a254b775fe8fc81a304))

## [0.5.38](https://github.com/ecmwf/anemoi-datasets/compare/0.5.37...0.5.38) (2026-06-09)


### Features

* Add `create-test-recipe` workflow for test dataset creation and stabilize missing-date CI tests ([#639](https://github.com/ecmwf/anemoi-datasets/issues/639)) ([8b82da8](https://github.com/ecmwf/anemoi-datasets/commit/8b82da874c9589dadff38add6e840cf1a0a96c77))
* Missing features for trajectories ([#646](https://github.com/ecmwf/anemoi-datasets/issues/646)) ([62bdbb5](https://github.com/ecmwf/anemoi-datasets/commit/62bdbb50732021ade1c3faffef2ee4879a36cb2f))
* Renaming a dataset ([#640](https://github.com/ecmwf/anemoi-datasets/issues/640)) ([2ae6c89](https://github.com/ecmwf/anemoi-datasets/commit/2ae6c8990c1075a541eba0c06b5c627142d2d610))
* Trajectories datasets ([#618](https://github.com/ecmwf/anemoi-datasets/issues/618)) ([46fe4b9](https://github.com/ecmwf/anemoi-datasets/commit/46fe4b96586a9d0db3496808035803845c336035))
* Trajectories missing features 2 ([#652](https://github.com/ecmwf/anemoi-datasets/issues/652)) ([139ef75](https://github.com/ecmwf/anemoi-datasets/commit/139ef75ba50d21e56fe09c5b6499f64c4283987a))


### Bug Fixes

* Inspect failure when dataset is not finalised ([#648](https://github.com/ecmwf/anemoi-datasets/issues/648)) ([1d73c01](https://github.com/ecmwf/anemoi-datasets/commit/1d73c01bb235ae48c9b6681454406a4e338a8b5d))
* Missing-dates-efficiency ([#649](https://github.com/ecmwf/anemoi-datasets/issues/649)) ([a32e7d8](https://github.com/ecmwf/anemoi-datasets/commit/a32e7d80364e6274c2f19b36b1d27d5669b07005))
* Trajectory metadata ([#654](https://github.com/ecmwf/anemoi-datasets/issues/654)) ([fa92481](https://github.com/ecmwf/anemoi-datasets/commit/fa92481d08fb47cee7634ddefa06fda5c22446d4))

## [0.5.37](https://github.com/ecmwf/anemoi-datasets/compare/0.5.36...0.5.37) (2026-05-27)


### Features

* Add BUFR source ([#635](https://github.com/ecmwf/anemoi-datasets/issues/635)) ([07cbdd2](https://github.com/ecmwf/anemoi-datasets/commit/07cbdd2702b085f486b3931756663fa76f0277b2))
* Add units to datasets ([#577](https://github.com/ecmwf/anemoi-datasets/issues/577)) ([2545ad9](https://github.com/ecmwf/anemoi-datasets/commit/2545ad951e1d3ffbc525efd5e2ff6ab3baf4dc85))
* Datasets tendencies overwrite ([#633](https://github.com/ecmwf/anemoi-datasets/issues/633)) ([460bee4](https://github.com/ecmwf/anemoi-datasets/commit/460bee4516272efc680bbb4056909da5b5ae4fcb))
* Export json schema ([#630](https://github.com/ecmwf/anemoi-datasets/issues/630)) ([f40ad9f](https://github.com/ecmwf/anemoi-datasets/commit/f40ad9f29a829a24e364a4f79cf3c7dc01d404b0))
* Fetch multiple chunks in parallel when reading from s3 ([#617](https://github.com/ecmwf/anemoi-datasets/issues/617)) ([88e8c08](https://github.com/ecmwf/anemoi-datasets/commit/88e8c084c05e0042cb6c67250a81005e9a1c9c6d))
* Keep compatibility with zarr 3 ([#623](https://github.com/ecmwf/anemoi-datasets/issues/623)) ([7597d85](https://github.com/ecmwf/anemoi-datasets/commit/7597d85ec759aa8c21f87a30e706e767b7800697))
* Pydantic recipes ([#575](https://github.com/ecmwf/anemoi-datasets/issues/575)) ([0ded992](https://github.com/ecmwf/anemoi-datasets/commit/0ded992f6e23a62703ebbc6c194d4ea82a6c29b7))


### Bug Fixes

* Allow ODB source to work with multiple input files ([#634](https://github.com/ecmwf/anemoi-datasets/issues/634)) ([fbe30e2](https://github.com/ecmwf/anemoi-datasets/commit/fbe30e28bf2b409c0eb0b1a6261bc1346dbbd4a9))

## [0.5.36](https://github.com/ecmwf/anemoi-datasets/compare/0.5.35...0.5.36) (2026-04-22)


### Features

* Add CycleIntervalProvider and set_start_step_to_zero patch ([#564](https://github.com/ecmwf/anemoi-datasets/issues/564)) ([2c8824c](https://github.com/ecmwf/anemoi-datasets/commit/2c8824c255fc1de35aac81c5386c5389c08c004c))
* Add planetary-computer-multipart source, tests, and docs ([#610](https://github.com/ecmwf/anemoi-datasets/issues/610)) ([42117db](https://github.com/ecmwf/anemoi-datasets/commit/42117db776b367b4f5592ac8bd50116f4309634e))
* **create:** Add workaround for missing data at step zero ([#565](https://github.com/ecmwf/anemoi-datasets/issues/565)) ([9fd4733](https://github.com/ecmwf/anemoi-datasets/commit/9fd4733497f556fe1c870bfcad4e8da6650ce57b))
* Fetch files from ecfs if path starts with ec: or ectmp: ([#585](https://github.com/ecmwf/anemoi-datasets/issues/585)) ([9fb443a](https://github.com/ecmwf/anemoi-datasets/commit/9fb443a8f4e44b5ea27fbb89054e44df4e76648d))
* Fix issue 569 ([#574](https://github.com/ecmwf/anemoi-datasets/issues/574)) ([7f4e40a](https://github.com/ecmwf/anemoi-datasets/commit/7f4e40a00bc186725e82edbfde1d2b35f1356266))
* Fix typo with duplicates ([#580](https://github.com/ecmwf/anemoi-datasets/issues/580)) ([f33333e](https://github.com/ecmwf/anemoi-datasets/commit/f33333e3766001d053b776c1716b70ceb79f14e5))
* Make anemoi-datasets agnostic to Zarr version (Optional support Zarr3) ([#220](https://github.com/ecmwf/anemoi-datasets/issues/220)) ([ab8cd71](https://github.com/ecmwf/anemoi-datasets/commit/ab8cd71762f65c1b04d907c823a78944e3b52b2a))
* Observations feature branch ([#480](https://github.com/ecmwf/anemoi-datasets/issues/480)) ([92d5ac9](https://github.com/ecmwf/anemoi-datasets/commit/92d5ac95506f363ad5d9a8eec94b21cc0e11b692))
* Open datasets analytics ([#576](https://github.com/ecmwf/anemoi-datasets/issues/576)) ([561dbd2](https://github.com/ecmwf/anemoi-datasets/commit/561dbd28cdbfabe4927129bc1b8e151505835c7f))
* Remove https test ([#608](https://github.com/ecmwf/anemoi-datasets/issues/608)) ([048e419](https://github.com/ecmwf/anemoi-datasets/commit/048e419b87c00a598c7f0a504ad7b056b5f47d6b))


### Bug Fixes

* **create:** Repeated-dates ([#572](https://github.com/ecmwf/anemoi-datasets/issues/572)) ([b73d533](https://github.com/ecmwf/anemoi-datasets/commit/b73d533ee5dd351e8cc390255eff6642b497823f))
* Example accumulations section to user current accumulate API ([#601](https://github.com/ecmwf/anemoi-datasets/issues/601)) ([9434007](https://github.com/ecmwf/anemoi-datasets/commit/9434007e4587a3f3dec0d549a8ff12553fa6d1ed))
* Fix corner cases ([#594](https://github.com/ecmwf/anemoi-datasets/issues/594)) ([bdd31ff](https://github.com/ecmwf/anemoi-datasets/commit/bdd31ff0ba0671209cacec53871c6a563703156b))
* Fix race condition during build ([#593](https://github.com/ecmwf/anemoi-datasets/issues/593)) ([66e2070](https://github.com/ecmwf/anemoi-datasets/commit/66e2070ca985edd601d7af7d7645dd45bc36e125))
* Fix read ahead while building ([#611](https://github.com/ecmwf/anemoi-datasets/issues/611)) ([6d18e5e](https://github.com/ecmwf/anemoi-datasets/commit/6d18e5e2de9eb2374a3f39f5d9cd9700db53d832))
* Fix weatherbench test ([#609](https://github.com/ecmwf/anemoi-datasets/issues/609)) ([f434a15](https://github.com/ecmwf/anemoi-datasets/commit/f434a15c01e2cb995ac1326cefb053190d8fad75))
* **grib-index:** Support querying float values ([#520](https://github.com/ecmwf/anemoi-datasets/issues/520)) ([b089cd2](https://github.com/ecmwf/anemoi-datasets/commit/b089cd26fd0f3e3c58f39114c3b10b325bcbf4b3))
* Improve MARS request handling for forecast datasets ([#562](https://github.com/ecmwf/anemoi-datasets/issues/562)) ([f9efe39](https://github.com/ecmwf/anemoi-datasets/commit/f9efe396e4298035b20382799a937efa0b1bbdde))
* Make dataset naming function public ([#579](https://github.com/ecmwf/anemoi-datasets/issues/579)) ([b089bb0](https://github.com/ecmwf/anemoi-datasets/commit/b089bb09e071f37d44731a91a9f579f73abcdd8a))
* Netcdf date/time metadata type should be int ([#555](https://github.com/ecmwf/anemoi-datasets/issues/555)) ([9937fbe](https://github.com/ecmwf/anemoi-datasets/commit/9937fbe5ea16d4bf57d7a9cc6afeedc05be81b44))
* Propagate resolution metadata when using anemoi_dataset source ([#614](https://github.com/ecmwf/anemoi-datasets/issues/614)) ([784695c](https://github.com/ecmwf/anemoi-datasets/commit/784695c3522ac227524dff1a457d115f5e1d137e))
* Remove duplicate code ([#590](https://github.com/ecmwf/anemoi-datasets/issues/590)) ([8e54420](https://github.com/ecmwf/anemoi-datasets/commit/8e54420c20af9554121ae03fc556e7022864b8f7))
* Remove empty accumulators from accumulation computation ([#561](https://github.com/ecmwf/anemoi-datasets/issues/561)) ([3bc087d](https://github.com/ecmwf/anemoi-datasets/commit/3bc087d3e365fbf60b1e9b47350b039af61027de))
* Replace pydantic class Config with ConfigDict ([#592](https://github.com/ecmwf/anemoi-datasets/issues/592)) ([ce6b2ff](https://github.com/ecmwf/anemoi-datasets/commit/ce6b2ffdbab89f076909c6f69a51801846c60984))
* Rolling average regression ([#587](https://github.com/ecmwf/anemoi-datasets/issues/587)) ([04f5b0b](https://github.com/ecmwf/anemoi-datasets/commit/04f5b0b5254ef480ff3c942256ea4080c21f7186))


### Documentation

* Docs minor fixes update concat yaml ([#539](https://github.com/ecmwf/anemoi-datasets/issues/539)) ([dd73fda](https://github.com/ecmwf/anemoi-datasets/commit/dd73fdae7c49899d258412ab0126a9075a7c2c4f))

## [0.5.35](https://github.com/ecmwf/anemoi-datasets/compare/0.5.34...0.5.35) (2026-03-09)


### Features

* Accept only copy from *.zarr to *.zarr, no '/' are allowed ([#548](https://github.com/ecmwf/anemoi-datasets/issues/548)) ([d584e6e](https://github.com/ecmwf/anemoi-datasets/commit/d584e6ec6390cb7485ce51bc81f93814f4a12a13))
* **create:** Support FDB as base source for accumulate ([#550](https://github.com/ecmwf/anemoi-datasets/issues/550)) ([506e397](https://github.com/ecmwf/anemoi-datasets/commit/506e397a782fbe420d75a0185a95b1071511fd30))
* Fix corner case when using cutout ([#558](https://github.com/ecmwf/anemoi-datasets/issues/558)) ([a2594ab](https://github.com/ecmwf/anemoi-datasets/commit/a2594ab307eedab2626bf23e1bab1483c7c6f58c))


### Bug Fixes

* Update argument name in complement.py and bump anemoi-transform dep version ([#544](https://github.com/ecmwf/anemoi-datasets/issues/544)) ([d8ffa01](https://github.com/ecmwf/anemoi-datasets/commit/d8ffa01e9ceba8e43f800e47999d93230987ae10))


### Documentation

* Explain option `allow_nans` ([#547](https://github.com/ecmwf/anemoi-datasets/issues/547)) ([00396bb](https://github.com/ecmwf/anemoi-datasets/commit/00396bb40f003389c6827490539abe88e61867b6))
* Fix accumulation availability specification ([#551](https://github.com/ecmwf/anemoi-datasets/issues/551)) ([c26a9d8](https://github.com/ecmwf/anemoi-datasets/commit/c26a9d8d0e4e11990674440745b108206c86ac00))

## [0.5.34](https://github.com/ecmwf/anemoi-datasets/compare/0.5.33...0.5.34) (2026-02-17)


### Bug Fixes

* Bump anemoi-transform version ([#541](https://github.com/ecmwf/anemoi-datasets/issues/541)) ([09de1b2](https://github.com/ecmwf/anemoi-datasets/commit/09de1b260149c2534a9254997d76e0d8aa8191fe))
* Bump anemoi-transform version to 0.1.25 ([#543](https://github.com/ecmwf/anemoi-datasets/issues/543)) ([f66c269](https://github.com/ecmwf/anemoi-datasets/commit/f66c26958fd83f343b33cdfe7ad365175ee82e6c))
* Utils provenance update ([#533](https://github.com/ecmwf/anemoi-datasets/issues/533)) ([5a453bd](https://github.com/ecmwf/anemoi-datasets/commit/5a453bd65367a5fd92ed4000fa61d60fb985fb63))

## [0.5.33](https://github.com/ecmwf/anemoi-datasets/compare/0.5.32...0.5.33) (2026-02-09)


### Bug Fixes

* Expose kwarg in factory ([#531](https://github.com/ecmwf/anemoi-datasets/issues/531)) ([abfa553](https://github.com/ecmwf/anemoi-datasets/commit/abfa5537a1052bbdbbcf4a9eaecd6c0e1a3e5c1d))

## [0.5.32](https://github.com/ecmwf/anemoi-datasets/compare/0.5.31...0.5.32) (2026-02-06)


### Bug Fixes

* Filter out timespan as key for accumulator ([#516](https://github.com/ecmwf/anemoi-datasets/issues/516)) ([6fb7f2b](https://github.com/ecmwf/anemoi-datasets/commit/6fb7f2bcd0f788c4071d18c3953fb1bff715a8fd))
* **max_distance_km:** Add new max_distance_km argument to cutout ([#530](https://github.com/ecmwf/anemoi-datasets/issues/530)) ([a94f3bc](https://github.com/ecmwf/anemoi-datasets/commit/a94f3bcd9ff1783dad0e603384ef5157e398d0da))

## [0.5.31](https://github.com/ecmwf/anemoi-datasets/compare/0.5.30...0.5.31) (2026-02-05)


### Bug Fixes

* Use spatial.py (anemoi-transform) instead of grids.py ([#526](https://github.com/ecmwf/anemoi-datasets/issues/526)) ([719669e](https://github.com/ecmwf/anemoi-datasets/commit/719669ebb2a3738560d974c03fa16c3efb6219b0))

## [0.5.30](https://github.com/ecmwf/anemoi-datasets/compare/0.5.29...0.5.30) (2026-02-03)


### Features

* Add optional patch for accumulation when metadata is wrong ([#525](https://github.com/ecmwf/anemoi-datasets/issues/525)) ([8016551](https://github.com/ecmwf/anemoi-datasets/commit/8016551af7558ca299540f8da6e629ce2338e3c3))


### Documentation

* Correct typo of part to parts in incremental build [#518](https://github.com/ecmwf/anemoi-datasets/issues/518) ([#519](https://github.com/ecmwf/anemoi-datasets/issues/519)) ([78e8d75](https://github.com/ecmwf/anemoi-datasets/commit/78e8d75c9fa370a8b6c6ba2feaff437699e7bc90))

## [0.5.29](https://github.com/ecmwf/anemoi-datasets/compare/0.5.28...0.5.29) (2026-01-28)


### Features

* Abstracting accumulation ([#326](https://github.com/ecmwf/anemoi-datasets/issues/326)) ([57a2895](https://github.com/ecmwf/anemoi-datasets/commit/57a2895c30a7752c96dc2bf7d93de0262693dab6))
* Add id and location for point data ([#500](https://github.com/ecmwf/anemoi-datasets/issues/500)) ([8cf8a10](https://github.com/ecmwf/anemoi-datasets/commit/8cf8a10a8986d89d115fe87bcb9600f18c682d5e))
* Add xarray patches for changing time dimension and summing variables ([#494](https://github.com/ecmwf/anemoi-datasets/issues/494)) ([7c44d99](https://github.com/ecmwf/anemoi-datasets/commit/7c44d99329aba869022504d15e746f5ef25abd31))
* **apply mask:** Apply a boolean mask when opening a dataset ([#496](https://github.com/ecmwf/anemoi-datasets/issues/496)) ([820eb39](https://github.com/ecmwf/anemoi-datasets/commit/820eb39ce48124d274b5fe60c2c12235790fc456))


### Bug Fixes

* '--test' changes grid/number  ([#386](https://github.com/ecmwf/anemoi-datasets/issues/386)) ([71238c6](https://github.com/ecmwf/anemoi-datasets/commit/71238c69d307f2266e495f5c39f60d36fe9dcc76))
* Complement with max distance ([#469](https://github.com/ecmwf/anemoi-datasets/issues/469)) ([a8666fa](https://github.com/ecmwf/anemoi-datasets/commit/a8666fa26f97d32ccc43eb0a729c4773f5369523))
* Coordinate (multiple) indexing - check indices before comparison ([#506](https://github.com/ecmwf/anemoi-datasets/issues/506)) ([859ed19](https://github.com/ecmwf/anemoi-datasets/commit/859ed194a9a9e0171bd1260e9c6b45d304f9ca5b))
* Grids for masked datasets, field_shape thinning ([#504](https://github.com/ecmwf/anemoi-datasets/issues/504)) ([e7b8d58](https://github.com/ecmwf/anemoi-datasets/commit/e7b8d58adb83f9764b2df96280ab41e3facb6147))
* Issue [#477](https://github.com/ecmwf/anemoi-datasets/issues/477) ([#478](https://github.com/ecmwf/anemoi-datasets/issues/478)) ([42b9e27](https://github.com/ecmwf/anemoi-datasets/commit/42b9e27c621be292cea77358c738a6c90590a2a9))
* Pin min version of ruamel-yaml ([#514](https://github.com/ecmwf/anemoi-datasets/issues/514)) ([e6037b0](https://github.com/ecmwf/anemoi-datasets/commit/e6037b0fa759fb75dc28be79f419e1977010d222))
* Update README to reflect project maturity status ([#465](https://github.com/ecmwf/anemoi-datasets/issues/465)) ([ec8a15e](https://github.com/ecmwf/anemoi-datasets/commit/ec8a15eac36743502d8850070ce8f1d892a40ef0))


### Documentation

* Document the option to specify types when selecting a GRIB message ([#466](https://github.com/ecmwf/anemoi-datasets/issues/466)) ([8940839](https://github.com/ecmwf/anemoi-datasets/commit/8940839ed6f2b7f606e20465f45dbad0c68e2096))
* Fix interpolate to interpolation key in combining page ([#461](https://github.com/ecmwf/anemoi-datasets/issues/461)) ([990a5c3](https://github.com/ecmwf/anemoi-datasets/commit/990a5c3f54706aacd8252b832ad45b598c7252b2))

## [0.5.28](https://github.com/ecmwf/anemoi-datasets/compare/0.5.27...0.5.28) (2025-10-30)


### Features

* Added rolling average on read ([#448](https://github.com/ecmwf/anemoi-datasets/issues/448)) ([5cef720](https://github.com/ecmwf/anemoi-datasets/commit/5cef7207b7900190272d970bf44f35a7011e3708))
* Fix repeat dates ([#458](https://github.com/ecmwf/anemoi-datasets/issues/458)) ([16b5c83](https://github.com/ecmwf/anemoi-datasets/commit/16b5c836172a37c13b210b35baee1a5e97731e5d))
* Refactor dataset create ([#379](https://github.com/ecmwf/anemoi-datasets/issues/379)) ([c5408da](https://github.com/ecmwf/anemoi-datasets/commit/c5408dafd34c80bcb4b0cd9623dbebfe00959151))


### Bug Fixes

* Allow grib source to be used for constant data ([#428](https://github.com/ecmwf/anemoi-datasets/issues/428)) ([c1d7ff1](https://github.com/ecmwf/anemoi-datasets/commit/c1d7ff1035848e26d3034903577c267973985c07))
* Broken source imports ([#450](https://github.com/ecmwf/anemoi-datasets/issues/450)) ([#454](https://github.com/ecmwf/anemoi-datasets/issues/454)) ([d6ed174](https://github.com/ecmwf/anemoi-datasets/commit/d6ed174cf4f6da22464c050d3304b026fc0ae4a3))
* Ensure missing value indicator in not a valid value in accumulat… ([#316](https://github.com/ecmwf/anemoi-datasets/issues/316)) ([3541a1f](https://github.com/ecmwf/anemoi-datasets/commit/3541a1f7068b54ceeb35dff93c3f94b4b138cb9d))
* S3 access [#453](https://github.com/ecmwf/anemoi-datasets/issues/453) ([#459](https://github.com/ecmwf/anemoi-datasets/issues/459)) ([2d810e3](https://github.com/ecmwf/anemoi-datasets/commit/2d810e3775ace78ffe2c43cc9bac66d704c0754d))
* Xarray-zarr filters ([#457](https://github.com/ecmwf/anemoi-datasets/issues/457)) ([5f2973f](https://github.com/ecmwf/anemoi-datasets/commit/5f2973fb7d128a3f6de5ed538e39cc7421eeb5dc))


### Documentation

* Documentation updates ([#419](https://github.com/ecmwf/anemoi-datasets/issues/419)) ([4588175](https://github.com/ecmwf/anemoi-datasets/commit/458817533e805652527945eef4de781c62d3abf9))

## [0.5.27](https://github.com/ecmwf/anemoi-datasets/compare/0.5.26...0.5.27) (2025-10-06)


### Features

* Add 'model_level_number' to coordinate guesser (ecmwf/anemoi-datasets[#402](https://github.com/ecmwf/anemoi-datasets/issues/402)) ([#403](https://github.com/ecmwf/anemoi-datasets/issues/403)) ([fa0b7e8](https://github.com/ecmwf/anemoi-datasets/commit/fa0b7e809740d918cddb98596a9178181fe900d2))
* Extend xarray Variable.sel to handle scalar variables ([#381](https://github.com/ecmwf/anemoi-datasets/issues/381)) ([1306d62](https://github.com/ecmwf/anemoi-datasets/commit/1306d62d0c7e2be627460e35ba8a6780b0b26db7))
* Improve conftest types ([#395](https://github.com/ecmwf/anemoi-datasets/issues/395)) ([bd8143d](https://github.com/ecmwf/anemoi-datasets/commit/bd8143d4baf94a5243c023632e62838226ae8fd4))
* Remove python 3.9 from pyproject.toml. ([#392](https://github.com/ecmwf/anemoi-datasets/issues/392)) ([7f3a250](https://github.com/ecmwf/anemoi-datasets/commit/7f3a250cddf35bba7c83867933236587a1b48572))
* **sources:** Add FDB source ([#405](https://github.com/ecmwf/anemoi-datasets/issues/405)) ([9222d59](https://github.com/ecmwf/anemoi-datasets/commit/9222d59280cafaf99f1471a028069fd6043522c9))
* Validate dataset ([#330](https://github.com/ecmwf/anemoi-datasets/issues/330)) ([34d06df](https://github.com/ecmwf/anemoi-datasets/commit/34d06df5b8ea40568f1a413b30904a103d26acb9))


### Bug Fixes

* Allow multiple options to be provided to anemoi-datasets inspect ([#372](https://github.com/ecmwf/anemoi-datasets/issues/372)) ([dea680e](https://github.com/ecmwf/anemoi-datasets/commit/dea680e54a4daa43ce15400ff49adb2a29c39380))
* Anemoi inspect wrong message ([#429](https://github.com/ecmwf/anemoi-datasets/issues/429)) ([984ccef](https://github.com/ecmwf/anemoi-datasets/commit/984ccef5561245a2a64b6e9b3c0543764b817664))
* Better handling of xarray metadata ([#322](https://github.com/ecmwf/anemoi-datasets/issues/322)) ([4304cb4](https://github.com/ecmwf/anemoi-datasets/commit/4304cb40a6d6956492b5246a56f4af1a914d7cab))
* Cleaning _build when building datasets ([#413](https://github.com/ecmwf/anemoi-datasets/issues/413)) ([046a7eb](https://github.com/ecmwf/anemoi-datasets/commit/046a7eb992653df34ba1c7550e38489e3df4d227))
* Define the missing forwards_subclass_metadata_specific method in the ZipBase class ([#377](https://github.com/ecmwf/anemoi-datasets/issues/377)) ([2816314](https://github.com/ecmwf/anemoi-datasets/commit/28163143a76cec618e74a2b85d86a7d0d31168f5))
* Remove config_path in Config ([#431](https://github.com/ecmwf/anemoi-datasets/issues/431)) ([2bf674f](https://github.com/ecmwf/anemoi-datasets/commit/2bf674fd966ce2a0c19cb72185173c999ae1c6af))
* Remove-obsolete-code-and-rename ([#423](https://github.com/ecmwf/anemoi-datasets/issues/423)) ([ab3da59](https://github.com/ecmwf/anemoi-datasets/commit/ab3da591c9d7f809e21da8e354afff07b97cc490))
* Save_dataset ([#383](https://github.com/ecmwf/anemoi-datasets/issues/383)) ([05b8f51](https://github.com/ecmwf/anemoi-datasets/commit/05b8f51f1b7c60cc3bc2695ccc274c149af2b9cf))
* Support for sources with already opened datasets ([#417](https://github.com/ecmwf/anemoi-datasets/issues/417)) ([9bc2d17](https://github.com/ecmwf/anemoi-datasets/commit/9bc2d1736d457c09c042e8db45ac587c94e75218))


### Documentation

* Reference filters transform ([#389](https://github.com/ecmwf/anemoi-datasets/issues/389)) ([4e5d278](https://github.com/ecmwf/anemoi-datasets/commit/4e5d2785db5bb644d20a90e6cb1d3aa17e412718))

## [0.5.26](https://github.com/ecmwf/anemoi-datasets/compare/0.5.25...0.5.26) (2025-07-11)


### Features

* Add planetary planetary source ([#368](https://github.com/ecmwf/anemoi-datasets/issues/368)) ([c85337f](https://github.com/ecmwf/anemoi-datasets/commit/c85337f4b08381dc1e2e8ba71134c998c6258c2d))
* Extend xarray coordinate guesser to include pressure as a long_name ([#335](https://github.com/ecmwf/anemoi-datasets/issues/335)) ([bcbffaa](https://github.com/ecmwf/anemoi-datasets/commit/bcbffaa0b0ad011db5b1fd5879f9829f0d2e68af))
* Extented complement nearest functionality to support k&gt;1 ([#371](https://github.com/ecmwf/anemoi-datasets/issues/371)) ([a2c5f92](https://github.com/ecmwf/anemoi-datasets/commit/a2c5f921f57fce60bd3fe728c21dc5e5b7d3a4a1))
* Point data ([#358](https://github.com/ecmwf/anemoi-datasets/issues/358)) ([78c4f85](https://github.com/ecmwf/anemoi-datasets/commit/78c4f85bf9cd4d6cc7f17268c8c526da32158220))
* Relaxed compatibility check for horizontal grid. ([#339](https://github.com/ecmwf/anemoi-datasets/issues/339)) ([a7dc859](https://github.com/ecmwf/anemoi-datasets/commit/a7dc859b6ec2fb0bad2ed7b7b8ee3c76034a258b))
* Sort xarray coordinate with patch ([#356](https://github.com/ecmwf/anemoi-datasets/issues/356)) ([638cbdb](https://github.com/ecmwf/anemoi-datasets/commit/638cbdb013b94b87748654ae338e0d02e69c1900))
* Use pytest-xdist to run tests in parallel. ([#346](https://github.com/ecmwf/anemoi-datasets/issues/346)) ([1d656ee](https://github.com/ecmwf/anemoi-datasets/commit/1d656ee62c51ee0cbe043943581cef16b2f7d7db))


### Bug Fixes

* Deprecated filters in anemoi datasets ([#350](https://github.com/ecmwf/anemoi-datasets/issues/350)) ([d08c6f5](https://github.com/ecmwf/anemoi-datasets/commit/d08c6f55c3d983c930480bd777e74fd5a5bea6eb))
* **grib-index:** Match against filename, not full path ([#374](https://github.com/ecmwf/anemoi-datasets/issues/374)) ([e71a952](https://github.com/ecmwf/anemoi-datasets/commit/e71a95221493a703515d7a14a17f3dead06c8430))
* Missing method in xarray flavour ([#369](https://github.com/ecmwf/anemoi-datasets/issues/369)) ([d0b9588](https://github.com/ecmwf/anemoi-datasets/commit/d0b9588f0bff626ae751a74cf4cbbc373a2f67f4))
* Remove trailing slash from zarr paths.  ([#362](https://github.com/ecmwf/anemoi-datasets/issues/362)) ([9a9bfe5](https://github.com/ecmwf/anemoi-datasets/commit/9a9bfe50406d299f44f7cce7e3befcabef6fefaf))


### Documentation

* Fix pre-commit ([#367](https://github.com/ecmwf/anemoi-datasets/issues/367)) ([6e6ebe2](https://github.com/ecmwf/anemoi-datasets/commit/6e6ebe2e81fc735a2af422b8c222b0a2f229d8dc))
* Zarr dataset creation ([#365](https://github.com/ecmwf/anemoi-datasets/issues/365)) ([622c261](https://github.com/ecmwf/anemoi-datasets/commit/622c26156de44ae4eaa3359fef836741b1d81d67))

## [0.5.25](https://github.com/ecmwf/anemoi-datasets/compare/0.5.24...0.5.25) (2025-06-11)


### Features

* Integrating non-regular datasets in anemoi for observations. ([#306](https://github.com/ecmwf/anemoi-datasets/issues/306)) ([95a0fe4](https://github.com/ecmwf/anemoi-datasets/commit/95a0fe4bb10dc48469c0be0efad94f4d5e2a9fe8))


### Bug Fixes

* Incremental dataset build tasks called regardless of presence of debug flag in CLI code ([#294](https://github.com/ecmwf/anemoi-datasets/issues/294)) ([37afc0d](https://github.com/ecmwf/anemoi-datasets/commit/37afc0d6489f2d6c4b3ce3f9901c40e4cec5c4eb))
* Regression in accumulations [#354](https://github.com/ecmwf/anemoi-datasets/issues/354) ([#355](https://github.com/ecmwf/anemoi-datasets/issues/355)) ([f9769d7](https://github.com/ecmwf/anemoi-datasets/commit/f9769d7944738ecbedb6b3cc1f78cd26de36a73f))
* Remove 2 layers of build function ([#348](https://github.com/ecmwf/anemoi-datasets/issues/348)) ([7a904c4](https://github.com/ecmwf/anemoi-datasets/commit/7a904c451772089f120419a9d39bff746e0aeebb))

## [0.5.24](https://github.com/ecmwf/anemoi-datasets/compare/0.5.23...0.5.24) (2025-05-23)


### Features

* verify command ([#279](https://github.com/ecmwf/anemoi-datasets/issues/279)) ([aed36d2](https://github.com/ecmwf/anemoi-datasets/commit/aed36d2ea7a39ea1ae6bbd5f8d01ef0ce7523cde))


### Bug Fixes

* adapt to earthkit 0.14 (ignore_keys issue) ([#331](https://github.com/ecmwf/anemoi-datasets/issues/331)) ([fb3ab8d](https://github.com/ecmwf/anemoi-datasets/commit/fb3ab8d46b8e00c62d8d7cbb1d1afae0efea2054))

## [0.5.23](https://github.com/ecmwf/anemoi-datasets/compare/0.5.22...0.5.23) (2025-05-07)


### Features

* support accumulations that resets regularly (e.g. every 24h) ([#314](https://github.com/ecmwf/anemoi-datasets/issues/314)) ([0cd772b](https://github.com/ecmwf/anemoi-datasets/commit/0cd772b168ea6a3eb2113a9b3de0ddd9e964a6de))

## [0.5.22](https://github.com/ecmwf/anemoi-datasets/compare/0.5.21...0.5.22) (2025-05-05)


### Features

* add command line tool to check naming conventions ([#287](https://github.com/ecmwf/anemoi-datasets/issues/287)) ([38a81e2](https://github.com/ecmwf/anemoi-datasets/commit/38a81e2256e9eb043594698b1adb3bf5bd9a68ed))
* copy datasets from http(s) sources ([#307](https://github.com/ecmwf/anemoi-datasets/issues/307)) ([cedd9db](https://github.com/ecmwf/anemoi-datasets/commit/cedd9dbfca0ee2add889d86a3f37990d508b2af3))
* downloading zip files if needed ([#288](https://github.com/ecmwf/anemoi-datasets/issues/288)) ([3024099](https://github.com/ecmwf/anemoi-datasets/commit/30240999a380b6d9087e5203d356f6770361ffbb))
* optionally search for zarr files at various location if not found ([#281](https://github.com/ecmwf/anemoi-datasets/issues/281)) ([8bd174c](https://github.com/ecmwf/anemoi-datasets/commit/8bd174ca4457ee57fc111df91e02f6b515d84c0c))
* reset accumulations ([#300](https://github.com/ecmwf/anemoi-datasets/issues/300)) ([b12666a](https://github.com/ecmwf/anemoi-datasets/commit/b12666aab59af389b591d098e3a3b1ee9b9a3bcb))
* work on check ([#311](https://github.com/ecmwf/anemoi-datasets/issues/311)) ([c6a8db9](https://github.com/ecmwf/anemoi-datasets/commit/c6a8db9ccecf821cfce216907c83a7f60dd21c0d))


### Bug Fixes

* bug in complement ([#296](https://github.com/ecmwf/anemoi-datasets/issues/296)) ([4e57f7c](https://github.com/ecmwf/anemoi-datasets/commit/4e57f7c4c1a8eaee3300065248963e1382819b32))
* bugs affecting creation of datasets from xarray-zarr ([#299](https://github.com/ecmwf/anemoi-datasets/issues/299)) ([09fcb51](https://github.com/ecmwf/anemoi-datasets/commit/09fcb51e8d1934024441e60d1f01367c742feea8))
* fix copy ([#289](https://github.com/ecmwf/anemoi-datasets/issues/289)) ([a79759f](https://github.com/ecmwf/anemoi-datasets/commit/a79759fb7ca0d019f03768b56cc7e807fa21f3d4))
* Proper indent for parallel additions ([#303](https://github.com/ecmwf/anemoi-datasets/issues/303)) ([0643fb8](https://github.com/ecmwf/anemoi-datasets/commit/0643fb80b0b83b15c7a01f140788665dd0d2076a))


### Documentation

* update some docstrings ([#283](https://github.com/ecmwf/anemoi-datasets/issues/283)) ([d3fe801](https://github.com/ecmwf/anemoi-datasets/commit/d3fe801abac7da932d14f03a660e9469683f91a3))

## [0.5.21](https://github.com/ecmwf/anemoi-datasets/compare/0.5.20...0.5.21) (2025-04-08)


### Features

* more tests ([#277](https://github.com/ecmwf/anemoi-datasets/issues/277)) ([0ea7d46](https://github.com/ecmwf/anemoi-datasets/commit/0ea7d46a61aaa4381f8eb75b2623033bd404da5b))


### Bug Fixes

* grib-index command default ([#275](https://github.com/ecmwf/anemoi-datasets/issues/275)) ([04a37d8](https://github.com/ecmwf/anemoi-datasets/commit/04a37d8a046dc6b314e9f2376c69f1824cbfa43d))
* pin version of numcodecs ([#285](https://github.com/ecmwf/anemoi-datasets/issues/285)) ([d86f317](https://github.com/ecmwf/anemoi-datasets/commit/d86f317981a312438a19323d5d67e1b31f80cf23))
* update version of transform ([#284](https://github.com/ecmwf/anemoi-datasets/issues/284)) ([e72cdde](https://github.com/ecmwf/anemoi-datasets/commit/e72cddedd8160a27a9e63e2581f4fcc1a91cd8b6))


### Documentation

* some cleanup ([#276](https://github.com/ecmwf/anemoi-datasets/issues/276)) ([496b82a](https://github.com/ecmwf/anemoi-datasets/commit/496b82a5e10119c1fd27a58a85d5964fcad3c7bb))
* time interpolation example ([#274](https://github.com/ecmwf/anemoi-datasets/issues/274)) ([9d19bd6](https://github.com/ecmwf/anemoi-datasets/commit/9d19bd6bc3c8e0c25718a05d670357936ec99a8b))
* update documentation ([#271](https://github.com/ecmwf/anemoi-datasets/issues/271)) ([85ea386](https://github.com/ecmwf/anemoi-datasets/commit/85ea38690e7e8fab4dbac5c5b4d10eafdabde766))

## [0.5.20](https://github.com/ecmwf/anemoi-datasets/compare/0.5.19...0.5.20) (2025-03-31)


### Features

* interpolate nearest spatial ([#260](https://github.com/ecmwf/anemoi-datasets/issues/260)) ([e6c9af4](https://github.com/ecmwf/anemoi-datasets/commit/e6c9af48dca7292940a8b10f2804e9d456b6bccc))
* new data sources ([#258](https://github.com/ecmwf/anemoi-datasets/issues/258)) ([708c816](https://github.com/ecmwf/anemoi-datasets/commit/708c816b80ae30781f42442e0e9d8d70fed2371c))
* save opened anemoi_dataset ([#259](https://github.com/ecmwf/anemoi-datasets/issues/259)) ([4759dd9](https://github.com/ecmwf/anemoi-datasets/commit/4759dd9da67ece246e691eb6be4637ef6bc0b157))


### Bug Fixes

* Remove hardcoded indices and get pressure levels from keys directly ([#257](https://github.com/ecmwf/anemoi-datasets/issues/257)) ([777fbac](https://github.com/ecmwf/anemoi-datasets/commit/777fbac9fb09afd6e77ee13f8442ccbb3efb73f8))


### Documentation

* Add API Docs ([#255](https://github.com/ecmwf/anemoi-datasets/issues/255)) ([be13424](https://github.com/ecmwf/anemoi-datasets/commit/be1342400552f520b64f4f0fdb29d39ee51d81fe))

## [0.5.19](https://github.com/ecmwf/anemoi-datasets/compare/0.5.18...0.5.19) (2025-03-27)


### Features

* 24h accumulations for era5 ([#266](https://github.com/ecmwf/anemoi-datasets/issues/266)) ([33f7919](https://github.com/ecmwf/anemoi-datasets/commit/33f791961649de287f7900fb5c7b340ebc6fb32c))
* add environment variables in recipe ([#228](https://github.com/ecmwf/anemoi-datasets/issues/228)) ([6d898aa](https://github.com/ecmwf/anemoi-datasets/commit/6d898aa681b052bb3444614f643ab14eaf6fdc62))


### Bug Fixes

* broken references in recipes ([#269](https://github.com/ecmwf/anemoi-datasets/issues/269)) ([bbdf339](https://github.com/ecmwf/anemoi-datasets/commit/bbdf3393dfd07755fbc424079e0a9072d823362b))
* fix typo ([#268](https://github.com/ecmwf/anemoi-datasets/issues/268)) ([a12f58f](https://github.com/ecmwf/anemoi-datasets/commit/a12f58fb7e379b75baf8063a02f3938ff29303ba))
* swap meshgrid dimension ordering in xarray grid creation ([#249](https://github.com/ecmwf/anemoi-datasets/issues/249)) ([938f3c9](https://github.com/ecmwf/anemoi-datasets/commit/938f3c926e6d8083db5e00a515301f79bac5637d))


### Documentation

* add reference to anemoi contributing guidelines  ([#265](https://github.com/ecmwf/anemoi-datasets/issues/265)) ([7322e8a](https://github.com/ecmwf/anemoi-datasets/commit/7322e8a04b631e15c0d424f4cf73e6ee8b7bc199))

## [0.5.18](https://github.com/ecmwf/anemoi-datasets/compare/0.5.17...0.5.18) (2025-03-25)


### Features

* better error message ([#252](https://github.com/ecmwf/anemoi-datasets/issues/252)) ([e74cbe9](https://github.com/ecmwf/anemoi-datasets/commit/e74cbe9a6eac8a15c65c477f24106c97b4ce1b54))


### Bug Fixes

* modify execute function signature ([#253](https://github.com/ecmwf/anemoi-datasets/issues/253)) ([e4ad1a4](https://github.com/ecmwf/anemoi-datasets/commit/e4ad1a4244387853529d112996071f720d673b1a))

## [0.5.17](https://github.com/ecmwf/anemoi-datasets/compare/0.5.16...0.5.17) (2025-03-24)


### Features

* add coordinate standard_name for rotated pole grid ([#192](https://github.com/ecmwf/anemoi-datasets/issues/192)) ([5464347](https://github.com/ecmwf/anemoi-datasets/commit/5464347322b235e391e17c543d8031dd1b9a5ebf))
* better logging for group of dates ([#235](https://github.com/ecmwf/anemoi-datasets/issues/235)) ([d7fc616](https://github.com/ecmwf/anemoi-datasets/commit/d7fc61680e424f0dc87ab052ce972718f8e34379))
* fix to_index ([#225](https://github.com/ecmwf/anemoi-datasets/issues/225)) ([baefd70](https://github.com/ecmwf/anemoi-datasets/commit/baefd70150da1e4f08bdda483ebc7a268bf2abdf))
* plugin support ([#241](https://github.com/ecmwf/anemoi-datasets/issues/241)) ([376ef1c](https://github.com/ecmwf/anemoi-datasets/commit/376ef1c21a16dcee0d88abb82c96aef5ad63494d))
* support sub-hourly steps ([#188](https://github.com/ecmwf/anemoi-datasets/issues/188)) ([7f219e9](https://github.com/ecmwf/anemoi-datasets/commit/7f219e9e41befd732557e124e3f828fd2436c58d))
* update test breaking due to noaa external data change ([#204](https://github.com/ecmwf/anemoi-datasets/issues/204)) ([4b99ea6](https://github.com/ecmwf/anemoi-datasets/commit/4b99ea63ba30a8d6d5ddf5ac3ab01573f0e77802))


### Bug Fixes

* allow xarrays with single value dimensions ([#230](https://github.com/ecmwf/anemoi-datasets/issues/230)) ([ee9fbf8](https://github.com/ecmwf/anemoi-datasets/commit/ee9fbf89eadd9a00cbe6d176fe9a9530e05c9ea4))
* create forcings based on xarray-zarr template (again) ([#244](https://github.com/ecmwf/anemoi-datasets/issues/244)) ([84cb312](https://github.com/ecmwf/anemoi-datasets/commit/84cb3129663223ba5e21446a769b7b7490c36374))
* fix for bug [#237](https://github.com/ecmwf/anemoi-datasets/issues/237) ([#247](https://github.com/ecmwf/anemoi-datasets/issues/247)) ([de3cab8](https://github.com/ecmwf/anemoi-datasets/commit/de3cab83ac6b18606aeb94ae4ca14beb052c8c7b))
* Use set in computing statistics, faster and use less memory ([#209](https://github.com/ecmwf/anemoi-datasets/issues/209)) ([e93dbc1](https://github.com/ecmwf/anemoi-datasets/commit/e93dbc11759d2d8992b7e466eeade0883dd29f83))


### Documentation

* add animation ([#208](https://github.com/ecmwf/anemoi-datasets/issues/208)) ([2af2fd6](https://github.com/ecmwf/anemoi-datasets/commit/2af2fd6850279670214d9f2b2b83bddb18ebed45))
* Docathon 2025 ([#234](https://github.com/ecmwf/anemoi-datasets/issues/234)) ([fb68b95](https://github.com/ecmwf/anemoi-datasets/commit/fb68b959a666899d09d4c2cbc069b7f805df84c4))
* fix readthedocs ([#223](https://github.com/ecmwf/anemoi-datasets/issues/223)) ([ce1b44e](https://github.com/ecmwf/anemoi-datasets/commit/ce1b44e72742b6a80dcc03c0a47129eb4620ad04))
* update doc with eccc-fstd, cdsapi and regrid ([#201](https://github.com/ecmwf/anemoi-datasets/issues/201)) ([57a53fc](https://github.com/ecmwf/anemoi-datasets/commit/57a53fcfde19f00262dbc3418e2b6208c56f080e))
* update project name ([#246](https://github.com/ecmwf/anemoi-datasets/issues/246)) ([5ddd4d1](https://github.com/ecmwf/anemoi-datasets/commit/5ddd4d1a3d89f4b98ed2e9fe95944dfcf697e194))
* use new logo ([#211](https://github.com/ecmwf/anemoi-datasets/issues/211)) ([76ecf15](https://github.com/ecmwf/anemoi-datasets/commit/76ecf15bfcb6635e85845e5e51336a7991053f16))

## 0.5.16 (2025-02-04)

<!-- Release notes generated using configuration in .github/release.yml at main -->

## What's Changed
### Other Changes 🔗
* chore: synced file(s) with ecmwf-actions/reusable-workflows by @DeployDuck in https://github.com/ecmwf/anemoi-datasets/pull/186

## New Contributors
* @DeployDuck made their first contribution in https://github.com/ecmwf/anemoi-datasets/pull/186

**Full Changelog**: https://github.com/ecmwf/anemoi-datasets/compare/0.5.15...0.5.16

## [Unreleased](https://github.com/ecmwf/anemoi-datasets/compare/0.5.8...HEAD)

## Changed

- Fix metadata serialization handling of numpy.integer (#140)
- Fix negative variance for constant variables (#148)
- Fix cutout slicing of grid dimension (#145)
- Use cKDTree instead of KDTree
- Implement 'complement' feature
- Add ability to patch xarrays (#160)
- Add support of ECCC file formats (fstd)
- Add `use_cdsapi_dataset` option to mars and accumulations

### Added

- Call filters from anemoi-transform
- Make test optional when adls is not installed Pull request #110
- Add wz_to_w, orog_to_z, and sum filters (#149)

## [0.5.8](https://github.com/ecmwf/anemoi-datasets/compare/0.5.7...0.5.8) - 2024-10-26

### Changed

- Bugfix in `auto_adjust`
- Fixed precommit CI errors
- Improve tests
- More verbosity

### Added

- Add anemoi-transform link to documentation
- Various bug fixes
- Control compatibility check in xy/zip
- Add `merge` feature
- Add support for storing `supporting_arrays` in checkpoint files
- Allow naming of datasets components
- Contributors file (#105)

### Changed

- Upload with ssh (experimental)
- Remove upstream dependencies from downstream-ci workflow (temporary) (#83)
- ci: pin python versions to 3.9 ... 3.12 for checks (#93)
- Fix `__version__` import in init

## [0.5.7](https://github.com/ecmwf/anemoi-datasets/compare/0.5.6...0.5.7) - 2024-10-09

### Changed

- Add support to fill missing dates

## [Allow for unknown CF coordinates](https://github.com/ecmwf/anemoi-datasets/compare/0.5.5...0.5.6) - 2024-10-04

### Changed

- Add `variables_metadata` entry in the dataset metadata
- Update documentation

### Changed

- Add `variables_metadata` entry in the dataset metadata

### Changed

- Add `variables_metadata` entry in the dataset metadata

## [0.5.5](https://github.com/ecmwf/anemoi-datasets/compare/0.5.4...0.5.5) - 2024-10-04

### Changed

- Allow for unknown coordinates when parsing CF input

## [Add support for (semi-)constant fields](https://github.com/ecmwf/anemoi-datasets/compare/0.5.1...0.5.2) - 2024-10-03

### Changed

- Fix failing zarr lat/lon tests

## [Bug fixes](https://github.com/ecmwf/anemoi-datasets/compare/0.5.0...0.5.1) - 2024-10-01

### Added

- Adding the user recipe in the dataset PR #59.
- Add `repeated_dates` action in create.

### Changed

- Bug fix in create/rename

## [0.5.0 - Incremental builds and Rescaling](https://github.com/ecmwf/anemoi-datasets/compare/0.4.5...0.5.0) - 2024-09-25

### Added

- New `rescale` keyword in `open_dataset` to change units of variables #36
- Add support for constant fields when creating datasets
- Simplify imports

### Changed

- Added incremental building of datasets
- Add missing dependency for documentation building
- Fix failing test due to previous merge
- Bug fix when creating dataset from zarr
- Bug fix with area selection in cutout operation
- add paths-ignore to ci workflow
- call provenance less often

### Removed

- pytest for notebooks

## [0.4.5](https://github.com/ecmwf/anemoi-datasets/compare/0.4.4...0.4.5)

### Added

- New `interpolate_frequency` keyword in `open_dataset`
- CI workflow to update the changelog on release
- adds the reusable cd pypi workflow
- merge strategy for changelog in .gitattributes #25
- adds ci hpc config (#43)

### Changed

- update CI to reusable workflows for PRs and releases
- Support sub-hourly datasets.
- Change negative variance detection to make it less restrictive
- Fix cutout bug that left some global grid points in the lam part
- Fix bug in computing missing dates in cutout option

### Removed

## [0.4.4](https://github.com/ecmwf/anemoi-datasets/compare/0.4.0...0.4.4) Bug fixes

- Bug fix in accumulations() that did not work with webmars
- Bug fix when using hindcasts input (missing dates on leap years)

## [0.4.0](https://github.com/ecmwf/anemoi-datasets/compare/0.3.0...0.4.0) Minor Release

### Added

- earthkit-data replaces climetlab

### Removed

- climetlab

## [0.3.0](https://github.com/ecmwf/anemoi-datasets/compare/0.2.0...0.3.0) Minor Release

### Added

- hindcast source

### Changed

- updated documentation

## [0.2.0](https://github.com/ecmwf/anemoi-datasets/compare/0.1.0...0.2.0) Minor Release

### Added

- statistics tendencies

### Removed

- CubesFilter

## [0.1.0](https://github.com/ecmwf/anemoi-models/releases/tag/0.1.0) Initial Release

### Added

- Documentation
- Initial code release for anemoi-datasets: create datasets for data-driven weather-models
- open datasets
- combine datasets

## Git Diffs:
