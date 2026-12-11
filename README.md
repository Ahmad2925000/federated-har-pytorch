# Federated Learning for Human Activity Recognition (PyTorch)

A baseline **Federated Averaging (FedAvg)** experiment in PyTorch using the **UCI HAR (Human Activity Recognition Using Smartphones)** dataset, partitioning training subjects as independent clients and evaluating generalization on unseen test subjects.

## Setup & Partitioning
- **Framework:** PyTorch (Google Colab)
- **Dataset:** UCI HAR (`561` sensor features, `6` activity classes: `WALKING`, `WALKING_UPSTAIRS`, `WALKING_DOWNSTAIRS`, `SITTING`, `STANDING`, `LAYING`)
- **Client Split:** `21` training subjects mapped to unique FL clients (`DataLoader`s) with local-only training (raw data is never centralized)
- **Evaluation Split:** `9` held-out test subjects used to measure global model generalization to unseen users

## Model & Training
- **Architecture:** Feedforward MLP (`561 -> 128 -> 64 -> 6` with ReLU and Dropout)
- **Algorithm:** FedAvg (weighted averaging of client `state_dict` parameters by sample count)
- **Baseline Run:** `15` communication rounds, `2` local epochs per round, Adam (`lr=1e-3`), batch size `32`

## Results
Without sharing raw client data, global test accuracy on unseen subjects progressed from **59.11%** in Round 1 to **90.13%** at Round 15.

## Next Steps
- Benchmark against a centralized training baseline on the same subject split to quantify any privacy/federation trade-off
- Inspect per-class precision/recall and confusion patterns (e.g., static vs. dynamic activities) to spot systematic errors
- Explore targeted improvements (such as client-drift regularization or communication reduction) only if error or efficiency analysis shows a clear bottleneck
