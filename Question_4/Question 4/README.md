# Question 4 — Vanilla RNN and BPTT

Implement a basic RNN and backpropagation through time using NumPy, verify gradients
numerically, visualize hidden-state evolution, and classify spoken digits using prepared
MFCC sequences.

## Setup
```bash
python -m pip install -r requirements.txt
```
## Run
```bash
python vanilla_rnn.py
```
Place prepared MFCC arrays in `mfcc_data/*.npz` with keys `X_train`, `y_train`,
`X_test`, and `y_test`. Without them, the script runs a synthetic sequence demo only,
not real spoken-digit recognition. It saves a PyTorch RNN checkpoint and visualizations.

The included PNGs are illustrative previews, not actual model evaluation results.
