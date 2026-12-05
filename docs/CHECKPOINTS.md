# Final model checkpoints

Checkpoint archives accompany release `v1.0.0`. From the repository root, run `python scripts/download_checkpoints.py --all`, or select the groups below. Use `--verify-only` to check an existing installation.

| Group | Models | Download size |
|:---|:---|---:|
| `forward` | 2 | 6.8 MiB |
| `inverse-support` | 5 | 45.1 MiB |
| `inverse-dense-id` | 12 | 327.0 MiB |
| `inverse-tc-ood` | 12 | 326.9 MiB |
| `inverse-ablations` | 18 | 426.9 MiB |

The forward group contains TIDE-HMS and TIDE. Inverse support contains the 128D encoder, sparse decoder, benchmark-specific endpoint surrogates and the fixed forward evaluator. Each main benchmark group contains TC-GEM, FM-TC, DDPM-TC and CVAE-TC at seeds 1, 2 and 42. The ablation group contains the three Table 2 variants on both benchmarks at those same three seeds. The full ablation reuses the main TC-GEM checkpoint.

These are FP32 inference states. Training optimizer/scheduler histories and runtime metadata are excluded. Ablation exports retain the exact original EMA parameter tensors. The TIDE-HMS model and inverse forward evaluator are separate models; use the checkpoint specified by each workflow.

The complete per-file sizes and SHA-256 hashes are in [checkpoints.json](checkpoints.json); each package also provides `checkpoints/CHECKPOINTS.csv`. No generated corpus or MD dataset is included in the assets.

| Checkpoint | Bytes | SHA-256 |
|:---|---:|:---|
| `forward/checkpoints/models.pt` | 4735027 | `b0fd31e41648f2021babf30cf662b433cf4819d4253f460127fa2f40e8454341` |
| `forward/checkpoints/tide/models.pt` | 3118378 | `2635c2aa0f1f2deebd8ea0bf0723e05cc97cccab5d8477aa5ae50f551b2793fb` |
| `inverse/checkpoints/decoder.pt` | 19480820 | `6cb2107b7704605fc26191ba8f6de1132fc4683833c106ca69f89716823a0fca` |
| `inverse/checkpoints/encoder.pt` | 7625960 | `fc1d3fd1337c59e067ed0ea012f271a75a7dd0292079df2b48f1f5f859e74e36` |
| `inverse/checkpoints/forward_evaluator.pt` | 4734962 | `cdca6a9293ee3700dfb110349498788db35ed06a558ca40c0fd97adea5449eb7` |
| `inverse/checkpoints/surrogate_dense_id.pt` | 9690834 | `9db5d005265d050933d6fb918dcd9256b47c51307c812c4119755a2548ca4fa4` |
| `inverse/checkpoints/surrogate_tc_ood.pt` | 9690758 | `28e90d3a8a56929087d83ecd3297cc33ba0107d12a7b8678036d73e7c1e907ea` |
| `inverse/checkpoints/models/dense_id/cvae_tc_seed1.pt` | 2705456 | `4a596d0ef190277c114a02ac033110993e3d9d9da4b4a537661b277a3e725101` |
| `inverse/checkpoints/models/dense_id/cvae_tc_seed2.pt` | 2705456 | `2126b2d3019140776959ba81d233280195bd66d575cf5d331f0d9856587f2e87` |
| `inverse/checkpoints/models/dense_id/cvae_tc_seed42.pt` | 2705482 | `bd75d387f16840f7e7aa04e11e7bcd0de64d14c19bcd429db9c3d84c1184ecc8` |
| `inverse/checkpoints/models/dense_id/ddpm_tc_seed1.pt` | 67493458 | `0a2b7eb11efaa809db2f04f5094829ac4810848551d7db44b20c5889a58e6530` |
| `inverse/checkpoints/models/dense_id/ddpm_tc_seed2.pt` | 67493458 | `60723aa1ecd91b5cfa5152817806abd94984b820ac70af353a9fd40da3958e5c` |
| `inverse/checkpoints/models/dense_id/ddpm_tc_seed42.pt` | 67493704 | `349599353d02c7e55fe917a248151769310209800b339c6b15f1c18ecd64ad2f` |
| `inverse/checkpoints/models/dense_id/fm_tc_seed1.pt` | 26258600 | `f0c824242ee5b52e114b2912d89c83bb0e74fa7bb8d82b41c4339eb1399623c8` |
| `inverse/checkpoints/models/dense_id/fm_tc_seed2.pt` | 26258600 | `14ecb5b0e439f3d237185fead8e72b0dacebcadf7b83feadf290ef4abae3db23` |
| `inverse/checkpoints/models/dense_id/fm_tc_seed42.pt` | 26258719 | `e3290326b31c1aa764839e53d4ece06b79e89717dc78cb343450d9179458f2e0` |
| `inverse/checkpoints/models/dense_id/tc_gem_seed1.pt` | 27202104 | `43407edec0fae5209d7ce5dc247185e0ff036c5217e229aebf350006686fa2eb` |
| `inverse/checkpoints/models/dense_id/tc_gem_seed2.pt` | 27202104 | `a41d98297ecfa54567c2e2243dcc2e4bfafaefd97984d673973e11185e020183` |
| `inverse/checkpoints/models/dense_id/tc_gem_seed42.pt` | 27202210 | `6f52bd279420faf01b092300a962a89026b648a426f0fed3e33c175902c0e6cd` |
| `inverse/checkpoints/models/tc_ood/cvae_tc_seed1.pt` | 2705456 | `1c5f8765e6a7a53587a2ae6f66e869534ce9f434589450f755ee04f5e09c970c` |
| `inverse/checkpoints/models/tc_ood/cvae_tc_seed2.pt` | 2705456 | `ebd720252408a79cde232bea5b101bd5e8bc7605a95e5535e57732415c680fd8` |
| `inverse/checkpoints/models/tc_ood/cvae_tc_seed42.pt` | 2705482 | `f1d24129dd7db2cfe626f74ce491bbd4239aa9d7de9bba4960947be521979f12` |
| `inverse/checkpoints/models/tc_ood/ddpm_tc_seed1.pt` | 67493458 | `bbb76eccf0448e7036450e97fe927676dffb3e6a95237a7684637bc7fff3bb07` |
| `inverse/checkpoints/models/tc_ood/ddpm_tc_seed2.pt` | 67493458 | `110fdaee16afe262490ebf5699d30df8e8ec470c07e3d6557bb80d6802878bbb` |
| `inverse/checkpoints/models/tc_ood/ddpm_tc_seed42.pt` | 67493704 | `461f76393ccb40e5cbbfa0a42e70426091525afdef78dd730d72941531c7fa8b` |
| `inverse/checkpoints/models/tc_ood/fm_tc_seed1.pt` | 26258600 | `0818822f6ac96f8dc12483f2574e96466e0269717d882cb808b59f744cb650e8` |
| `inverse/checkpoints/models/tc_ood/fm_tc_seed2.pt` | 26258600 | `8058b81e3cfc57ce08f250a872879e60fe4927b1d98847cd702b5386c4c47aab` |
| `inverse/checkpoints/models/tc_ood/fm_tc_seed42.pt` | 26258719 | `1890ce0982931bb955b859a642a130e57c95526e8e9f2993b9ddfa35d7e96823` |
| `inverse/checkpoints/models/tc_ood/tc_gem_seed1.pt` | 27202104 | `4f414e4d77993a3608484f6f7351c36aa89be83212e2da5c29e9ff84216d502a` |
| `inverse/checkpoints/models/tc_ood/tc_gem_seed2.pt` | 27202104 | `892f5360482b243ce6794ab2aaae8c551fd5b004cbd2938b7b18474e34005ec5` |
| `inverse/checkpoints/models/tc_ood/tc_gem_seed42.pt` | 27202210 | `2083bd14ee6046305043c4de495ad8419067efaddb1e5bc8bfce5a15acd40363` |
| `inverse/checkpoints/ablations/dense_id/no_backbone_seed1.pt` | 26267690 | `93c73c8a8d0b2bac9f01625684478b38acd26f311cb6a6c8bac35dc63c8ad281` |
| `inverse/checkpoints/ablations/dense_id/no_backbone_seed2.pt` | 26267690 | `ad879966ba2811687d2078336a3fac191805b137bdf529b9d791ee554d36525b` |
| `inverse/checkpoints/ablations/dense_id/no_backbone_seed42.pt` | 26267816 | `ee480c877fb1788a31deaeaf63795cb4ef5bf09ee2477d49a4afcff59e74dccd` |
| `inverse/checkpoints/ablations/dense_id/no_endpoint_seed1.pt` | 27202506 | `8886b8e6630406a40853b370013626ca4ccd727d129687545460d246349fc652` |
| `inverse/checkpoints/ablations/dense_id/no_endpoint_seed2.pt` | 27202506 | `3bde92bf5874452fc76c2c419b7033647cbdfcfa1eaffa2903db1fd2d644a50a` |
| `inverse/checkpoints/ablations/dense_id/no_endpoint_seed42.pt` | 27202612 | `51689518c0809e67a1798134a7609ab8ff40ed11bfac53dff9bf180eb4c2292f` |
| `inverse/checkpoints/ablations/dense_id/no_timestep_seed1.pt` | 27202506 | `444cb682de524efefc0a810403215c18f78785f57132f941f07ceaf570c1fd6a` |
| `inverse/checkpoints/ablations/dense_id/no_timestep_seed2.pt` | 27202506 | `5101668a62740adca7caeea8d4ed681b5e658ad879ad3999867073c2b1d3296d` |
| `inverse/checkpoints/ablations/dense_id/no_timestep_seed42.pt` | 27202612 | `ebe73e483d47803c34f82270fcbfbc9105087c79e8adbd80f72dc02ad59b9e83` |
| `inverse/checkpoints/ablations/tc_ood/no_backbone_seed1.pt` | 26267690 | `ad947be9e887d1ae6d1b8c1175352eed015ca2a0957ba5b85d1ebc7fddf10da0` |
| `inverse/checkpoints/ablations/tc_ood/no_backbone_seed2.pt` | 26267690 | `4aae23691a8a15e28048b5bee36c1ceb3e2dffd448436c05478c247ac043867b` |
| `inverse/checkpoints/ablations/tc_ood/no_backbone_seed42.pt` | 26267816 | `7119a36d8cb67d0d162c3e295b92dcb2e5e2b5e4ca035c0b618ff4b267e1adb2` |
| `inverse/checkpoints/ablations/tc_ood/no_endpoint_seed1.pt` | 27202506 | `a7ca447b55b548a231cca476557fb06a935ec7fb386f42c2a6f1b89482fee5bd` |
| `inverse/checkpoints/ablations/tc_ood/no_endpoint_seed2.pt` | 27202506 | `c309a61fab3a03d115d95cfc2fa9ba8df9e0009b6db5df4b557a3bbc6a43fff5` |
| `inverse/checkpoints/ablations/tc_ood/no_endpoint_seed42.pt` | 27202612 | `a125d70c9c28dd1cc448f856cf329d4ecc317a0cba66d90cf6579f692e693582` |
| `inverse/checkpoints/ablations/tc_ood/no_timestep_seed1.pt` | 27202506 | `40ea99782ed4ba922d0bd2f325d023a71b184a52fb08c2299dd05c0e2cae6ce1` |
| `inverse/checkpoints/ablations/tc_ood/no_timestep_seed2.pt` | 27202506 | `1acf2a9bc1087ed0a40ae0b1671163c32f4396a09aeac2b0d651d4b2d15da03a` |
| `inverse/checkpoints/ablations/tc_ood/no_timestep_seed42.pt` | 27202612 | `5fdf5af71570351ea41c88e94b24daea142b3e0ba432f9c02dd054644a9d6e9b` |
