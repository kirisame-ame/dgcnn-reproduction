# DGCNN on ModelNet40

IF5152 reproducibility project, Track 3D-1 (Point Clouds). This project reproduces the 1,024-point ModelNet40 classification result for dynamic DGCNN and tests point permutation, rotation, and point dropout. The reproduced DGCNN reached **92.75% overall accuracy** and **89.63% mean class accuracy**, compared with **92.90%** and **90.20%** in the paper’s “Ours” row. [DGCNN paper, Table 2](https://arxiv.org/abs/1801.07829)

## Directory guide

```text
.
├── README.md
├── requirements.txt
├── notebooks/
│   ├── DGCNN_ModelNet40_Kaggle.ipynb   # Train and evaluate either model
│   └── DGCNN_TNet_Diagnostic.ipynb    # Replay and trace the TNet failure
└── artifacts/
    ├── DGCNN.ipynb                    # Executed baseline notebook
    ├── TNET.ipynb                     # Executed stabilized TNet notebook
    ├── baseline DGCNN/                # Saved baseline outputs
    └── tnet/                          # Saved stabilized TNet outputs
```

Inside each saved output directory, see `dgcnn_modelnet40/runs/<run_name>/` for the evaluation CSVs, epoch history, run record, training plot, and checkpoint.

## Run the experiments

1. Import the [training notebook](notebooks/DGCNN_ModelNet40_Kaggle.ipynb) into Kaggle and select **GPU T4 ×2**. The saved Kaggle runs used Python 3.13.16, PyTorch 2.11.0+cu130, and CUDA 13.0. Kaggle provides the notebook runtime and its packages. For a fresh compatible CUDA 13 environment, install the pinned direct dependencies with `python -m pip install -r requirements.txt`. The non-PyTorch pins are setup versions since the saved runs did not record those package versions.
2. Attach a Kaggle dataset containing the seven ModelNet40 HDF5 shards in one directory under `/kaggle/input`, or enable internet access for the notebook’s [ETH Zürich mirror](https://share.phys.ethz.ch/~gseg/Predator/data/modelnet40_ply_hdf5_2048/) fallback. The loader validates the shards and uses the first 1,024 XYZ points from each object. The split used here contains 9,840 training and 2,468 test objects.
3. Run all cells with `QUICK_RUN = True` to check the pipeline on subsets, or select one full run using the settings below. The full runs use seed 1, 250 epochs, batch size 32, and 20 neighbors per point. Evaluation uses the final epoch checkpoint.

| Run | Notebook settings |
| --- | --- |
| Paper reproduction | `QUICK_RUN = False`, `RUN_VARIANTS = ["baseline"]` |
| Feature TNet ablation | `QUICK_RUN = False`, `RUN_VARIANTS = ["tnet"]`, `TNET_LR = 0.001`, `TNET_ORTHOGONALITY_WEIGHT = 0.001` |

On Kaggle, the notebook writes checkpoints, epoch histories, evaluation summaries, plots, and run metadata under `/kaggle/working/dgcnn_modelnet40/runs/`. To resume after a runtime reset, restore the matching `baseline_last.pt` or `tnet_last.pt` to the printed run directory and rerun with the same settings. In Colab, the training notebook mounts Google Drive and stores outputs under `My Drive/dgcnn_modelnet40/`.

## Robustness results

Scores are overall test accuracy. Changes are in percentage points.

| Test condition | DGCNN | DGCNN + feature TNet | Change |
| --- | ---: | ---: | ---: |
| Clean, 1,024 points | 92.75% | 92.95% | +0.20 |
| Random Y-axis rotation | 66.86% | 66.05% | −0.81 |
| Random SO(3) rotation | 14.63% | 11.75% | −2.88 |
| Randomly retain 128 points | 8.83% | 11.39% | +2.55 |

Both models kept the same predicted label for all 128 objects in the permutation probe. The stabilized TNet configuration helped at 128 points in this single-seed comparison and reduced overall accuracy under both rotation tests. It learns a 64 × 64 transform after the first EdgeConv block. The experiment did not use a 3 × 3 input alignment transform or rotation augmentation.

## Numerical failure and recovery

The original TNet run used learning rate 0.1 for every parameter. In a diagnostic replay, the orthogonality penalty overflowed at batch 9 while classification loss was still finite. The [diagnostic notebook](notebooks/DGCNN_TNet_Diagnostic.ipynb) runs at most one epoch and logs per-batch loss components and gradient norms. On Kaggle, set `TNET_LR = 0.1` to replay the original settings and `TNET_LR = 0.001` to check the recovery. The lower rate passed the diagnostic and the subsequent full run logged finite loss in all 250 epochs.

## Saved runs

- **Baseline:** [Executed notebook](artifacts/DGCNN.ipynb), [evaluation summary](artifacts/baseline%20DGCNN/dgcnn_modelnet40/runs/full_baseline_seed1_250ep/evaluation_summary.csv).
- **Stabilized TNet:** [Executed notebook](artifacts/TNET.ipynb), [evaluation summary](artifacts/tnet/dgcnn_modelnet40/runs/full_tnet_seed1_250ep_tnetlr0.001_ortho0.001/evaluation_summary.csv).

[Course assignment](https://github.com/ghif/IF5152/blob/main/IF5152-Project-Assignment.md) · [Authors’ PyTorch implementation](https://github.com/WangYueFt/dgcnn/tree/master/pytorch)
