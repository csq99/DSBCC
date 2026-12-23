# DSBCC: Reproducible input-window audits for code models

This repository contains the code and compact aggregate outputs used in the manuscript

> **When Different Programs Look Identical: Input Truncation in Program Classification and Clone Detection**

The artifact audits exact token-input collisions, evaluates fixed-checkpoint window policies, and summarizes the CodeNet and BigCloneBench follow-up analyses. The new artifact files do not add model weights, private credentials, or large intermediate tensors. The repository also contains legacy files from earlier uploads. Verify the licensing and provenance of those files before redistribution.

## Repository layout

- `src/dsbcc/input_study/` contains the collision, window, overlap, and cost-analysis scripts.
- `src/dsbcc/codenet/` contains CodeNet cohort construction, bootstrap, and verification scripts.
- `src/dsbcc/bigclonebench/` contains the BigCloneBench preparation and audit scripts.
- `src/dsbcc/training/` contains the stable BigCloneBench training entry points.
- `results/` contains small aggregate CSV/JSON files and the verified generalization summary.
- `docs/` contains the window and holdout protocols.

## Environment

The experiments were run with Python 3.11, PyTorch, Transformers, NumPy, pandas, scikit-learn, and Tree-sitter. Install the lightweight analysis dependencies with

```bash
python -m venv .venv
source .venv/bin/activate       # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
```

The training scripts additionally require a CUDA-enabled PyTorch installation and local model checkpoints. Download the official POJ-104, Project CodeNet, and CodeXGLUE BigCloneBench files from their original sources, then configure local paths in a private environment file. The new artifact scripts intentionally contain no dataset paths that point to the authors' machines. Legacy scripts and files from earlier uploads are retained separately for continuity.

## Reproduction order

1. Prepare the official benchmark files and local checkpoints.
2. Run the dataset and input audit scripts in `src/dsbcc/input_study/`.
3. Run the CodeNet cohort and bootstrap scripts in `src/dsbcc/codenet/`.
4. Run the clone-pair audit in `src/dsbcc/bigclonebench/`.
5. Compare generated aggregate files with the checked-in files under `results/`.

The additional CodeNet cohort was sampled from the same Project CodeNet source and had been inspected during the project. It must be described as a reviewed same-source cohort, not as an untouched blind test. The 18,809-row diagnostic cohort and the 8,614-row additional cohort are separate and must not be merged.

## Citation and manuscript

Please cite the manuscript when using the artifact. The current author and funding statements remain subject to author confirmation.

## License

The original scripts are released under the MIT License. Third-party datasets, model checkpoints, and tokenizer files remain under their own licenses and terms.

