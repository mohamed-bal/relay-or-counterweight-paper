# Data

Only R30 (the unregistered Pythia-70M pilot) reads a data file: `r19_tokens.npy`, 100,073,472 tokens of `monology/pile-uncopyrighted` at revision `3be90335b66f24456a5d6659d9c8d208c0357119`, tokenized with the Pythia tokenizer, written as one 200 MB array. Its description is `r19_tokens.json`; both SHA-256 values are in `SHA256SUMS`.

The array is larger than GitHub allows in a repository, so it is not committed. To re-run R30, put `r19_tokens.npy` in this folder; `rcpaper run r30` copies it into the work folder and refuses to start if its SHA-256 differs from `SHA256SUMS`.
