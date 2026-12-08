# datasets/

Not committed (see `.gitignore`). Put user-provided data here, e.g. `datasets/DIV2K/train`, Set5, Set14, BSD100,
Urban100, game screenshots. Nothing is downloaded automatically and third-party datasets are never redistributed.
`tools/generate_synthetic.py` writes deterministic synthetic images to `datasets/synthetic`;
`raisr prepare` writes `datasets/prepared/<name>/{manifest.json,lr/*.npy}`.
