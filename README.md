# CIFAR-10 CNN Classifier

Python and TensorFlow/Keras coursework comparing SGD and Adam for image classification on CIFAR-10. Submitted by Ouday Benabdessamad in June 2025.

## What the script does

- Downloads CIFAR-10 through Keras and normalizes pixel values to `[0, 1]`.
- One-hot encodes the ten class labels and displays one sample per class.
- Builds a convolutional network with five convolutional layers, pooling and dense layers.
- Trains separate models with SGD and Adam for 20 epochs each, using a batch size of 64.
- Plots training/validation accuracy and loss, and saves the generated figures.

## Run

Create a Python environment supported by your chosen TensorFlow release:

```sh
python -m venv .venv
# Activate .venv using your operating system's command.
python -m pip install -r requirements.txt
python train.py
```

Dependencies list the libraries used by the original script; they are not a reproduction lockfile. The first run downloads the dataset. Training both models can take substantial time. Matplotlib opens figures interactively, so close each window to continue the script.

## Evaluation limitations

The original script supplies CIFAR-10's test split as `validation_data` during training. The resulting curves are validation observations, not an independent final held-out evaluation. Random seeds are not fixed. No fresh training run or new accuracy claim is included in this import.

`train.py` preserves the submitted implementation under a descriptive filename. Coursework reports and student identifiers are excluded. The GitHub import is dated November 2026; it does not recreate the original development history.
