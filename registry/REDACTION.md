# Public copies of frozen files

The files below were frozen before their runs. Their public copies differ from the frozen originals in three ways only:

- the names of external reviews are replaced by the labels *Reviewer A* and *Reviewer B*, and the names of review documents follow the labels;
- the absolute path of the original working folder is written as `/home/user/genesis`. Scripts read and write under this root, and the runner replaces it in a work copy only (`SUBSTITUTION.json` in each run folder);
- in the registry copy, local workstation descriptions are generic, and two notes about editing the manuscript text were removed.

No number, criterion, seed list, hypothesis or computation changed. In the Python files the only changed lines are the path strings.

The registry keeps the SHA-256 values of the frozen originals. The table maps each original to its public copy, and `rcpaper hashes` resolves registry values through `REDACTION.json`. `R29v5_hashes.json` pins the public copies, so the hash gate of `round29v5.py --run` passes on them. The author keeps the originals and can provide them on request.

| File | Original SHA-256 | Public SHA-256 | Cited in registry |
|---|---|---|---|
| `frozen/analysis/make_figures.py` | `7dcf30bed997949392d97623aaf8f6d07e61cc4db11aa2ced698f8ed2870786c` | `121ba2606aedf814ff8923bc74dd5b5c17310bb9f5d59b4edaf99cd9cc0924d9` | no |
| `frozen/analysis/make_tables.py` | `d475821a9716f3bc29e60b1587b2dfa79854c9eecbb52c8664a453c9971d87a0` | `8100c4e3ffa3fbc8111885ef78a6cd05d12d3211336c00b6dd48d1fd37240a82` | no |
| `frozen/analysis/round14_analyse.py` | `31f45910f8bdf53cdf3f51c2a3b559d0f78af2c8921ee9d261e5b54134db68af` | `fea972f20a359b175c0628164a12ce6fee1ea603f7b098ee8a33ac06decd7108` | no |
| `frozen/analysis/round16_analyse.py` | `11026540bec0502f21e06abfe128e591aa65805c0a58e367cd7ce75693c1ab60` | `a39640b7e9f0888657d133aa6165fc0e3d98fad4be10573e212ce4de1bf0b6d7` | no |
| `frozen/experiments/round12_confirm.py` | `5867c6296691f6b0dd6c3d2e4cf8c621d931f6b6d7d75b8dd2153155b1252787` | `56efd71a04583adf54825c7d1738cc490cee343a129e3f83cf895f42e002f982` | yes |
| `frozen/experiments/round13_mechanism.py` | `56401f35594c4e9af47ca3bab9fe091396afd1fe63a5cc0a605b8640fc57e19b` | `0cccb0054fcaea722a92748fbf136ecfe21c21861dab41b844c7186edc544142` | yes |
| `frozen/experiments/round14_tfm.py` | `f3adfb0699e20e9ed705015d08330f16c5cb49eb00f25eee177cb080e33368de` | `8954690d2d194439ea400c2ae4f986d79d68b8fd677172c0acd99c2fb9caa91c` | no |
| `frozen/experiments/round15_denoise.py` | `7943d7ab8d826013a33dad5bd09b95121f7f12fcf3947f913526963f94a78224` | `f7e7955a5b5af3ac83eb837d50494ba3f655192fefa4159d811874c0c57cad28` | no |
| `frozen/experiments/round16_sweep.py` | `8603296f0bbf92f14b843bc9e9216d24c14e55f5a3102c7477de789a3a838d70` | `69e47ed7cb2966359ee60780dfbc5e66533c912edb0013555e810533f285a1c8` | no |
| `frozen/protocols/R23_protocol.md` | `73101108c762d7b55379964f543e45f9f93874ff83927d937b27c70ae206fb4b` | `7bd4af9051948bf21f51fa02ae0dc9e49b8f6be5940237663daa236ae92a4008` | yes |
| `frozen/protocols/R28_protocol.md` | `733cdfbd318c9323580d657ebfb136cc30ebb8d5773a5ba220854b4ef3a77020` | `75768ac4c11a4e00452a28210400c26fe8adf0eb05689c17a516066702a88175` | yes |
| `frozen/protocols/R29_protocol.md` | `d9a60dc5aff65b34d4350b924bcb8be2b3c02f6eba1c5699e4081ade44f59cd1` | `5a4c532b9d23f2a2e6d79eb275abf8d588668b11e3f172096066e296e74d698b` | yes |
| `frozen/protocols/R29v5_hashes.json` | `9466eb81a72e7cfa55d44a9557d80662c1961047ef8ac2ca3b637298bf990705` | `5416a93847836b1d855f0f0622e5b3e86ff471e1b6e225aefda064ccccf90ac5` | yes |
| `frozen/protocols/R30_protocol.md` | `c99c625f05d1d4f66ae29243c66c826bc44a2e32521c342373a393b7ef2a598a` | `0edb4f2f2bef4cc1e078f81cb1d4514317eb364fcbd273bb3b7a23cf0c585fc0` | no |
| `registry/RESEARCH_REGISTRY.md` | `bfa704e0fdeeffe7dde1dadbefffb6910db126d5b34c13bbc74fa4b248c23c16` | `1f5e0b9d592e03d96d32671a7d5a7259549703d5b30a14e2a0bd4026cf2b3f13` | no |
