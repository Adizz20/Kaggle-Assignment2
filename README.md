# Dashcam crash detection

A PyTorch video classification pipeline for predicting whether a dashcam clip contains a crash. The model starts from a Kinetics-400 pretrained R(2+1)D-18 backbone and learns a binary classification head.

[Video loader](src/dataset.py) · [Model](src/models/r2plus1d.py) · [Training](src/train.py) · [Inference](src/predict.py)

## Why split by scene?

A crash clip and a non-crash clip can share the same background, road and camera. Placing them in different folds risks measuring scene recognition. The [split function](src/utils.py) uses GroupKFold on `group_id`, keeping related clips together across five folds. The evaluation metric is ROC-AUC.

## Prepare the data

Use the competition dataset separately. Each clip folder contains 30 JPEGs named frame_000.jpg through frame_029.jpg.

```text
crash_competition_data/
  train/<clip_id>/frame_000.jpg
  test/<clip_id>/frame_000.jpg
  train_labels.csv       (clip_id, label, group_id)
  sample_submission.csv  (clip_id, label)
```

The competition split has 3,000 training clips and 1,750 test clips. The submission check expects exactly 1,750 rows.

## Train and predict

Use a CUDA-capable machine with compatible PyTorch and torchvision builds. From the repository root in PowerShell, set the data path to your local directory.

```powershell
python -m pip install -r requirements.txt
$env:CRASH_DATA_DIR = 'D:\datasets\crash_competition_data'
python -m src.train
python -m src.predict
```

The first run may download pretrained weights. [Configuration](src/config.py) defaults to 16 sampled frames during training and 30 during validation and inference. Reduce the batch size if GPU memory is limited.

## Reading the outputs

| Artifact | Meaning |
| --- | --- |
| `checkpoints/fold_*_best.pth` | Best validation checkpoint saved for each fold |
| `outputs/oof_predictions.csv` | Held-out predictions, labels and fold assignments |
| `outputs/submission.csv` | Probabilities averaged across available folds and horizontal flip views |

Training evaluates existing fold checkpoints and skips retraining those folds. Set `CRASH_CHECKPOINT_DIR` and `CRASH_OUTPUT_DIR` to fresh directories for an independent experiment. Prediction can use fewer than five checkpoints, so check the fold count in the log.

For newly trained folds, the out-of-fold rows use the final validation pass, while the logged best fold score can refer to an earlier epoch. Run the training command again with all five saved checkpoints to evaluate the saved weights before comparing scores.
