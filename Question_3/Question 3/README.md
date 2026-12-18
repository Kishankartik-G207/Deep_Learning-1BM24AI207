# Question 3 — Multi-kernel 1D CNN for AG News

Build a multi-kernel 1D CNN for AG News text classification, compare it with a mean-pooled
embedding baseline, and evaluate gated convolution through an ablation.

## Setup
```bash
python -m pip install -r requirements.txt
```
## Run
```bash
python deep_learning_lab_text_rnn.py
```
The script uses Hugging Face AG News and a DistilBERT tokenizer. Set `MAX_TRAIN=5000`
for a smaller demonstration. It saves model checkpoints and an ablation chart when run.

`Outputs/ablation_preview.png` is an illustrative preview, not measured model performance.
