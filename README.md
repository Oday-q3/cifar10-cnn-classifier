# CIFAR-10 CNN Classifier

A convolutional neural network that classifies small colour images into 10 classes (airplane, car, bird, cat, deer, dog, frog, horse, ship, truck), built with Python and TensorFlow/Keras.

I built it for my Python and TensorFlow Programming module at Xiamen University Malaysia (June 2025). The goal was to compare two optimizers, SGD and Adam, on the same network.

## Results

Each model was trained for 20 epochs with a batch size of 64, then evaluated on the 10,000 CIFAR-10 test images.

| Optimizer | Test accuracy | Test loss |
| --- | --- | --- |
| SGD | 66% | 1.10 |
| Adam | **72%** | 0.89 |

Adam reached higher accuracy in the same number of epochs because it adapts the learning rate for each weight, while plain SGD uses one fixed rate.

## How it works

1. **Data:** loads CIFAR-10 through Keras (50,000 training and 10,000 test images, 32×32 pixels), scales pixels to `[0, 1]`, and one-hot encodes the labels.
2. **Model:** five `Conv2D` layers with ReLU and `same` padding, two max-pooling layers, then dense layers (128 → 64 → 10 with softmax).
3. **Training:** the same architecture is trained twice, once with SGD and once with Adam, using categorical cross-entropy.
4. **Evaluation:** plots training and validation accuracy/loss for both runs, then prints the final test accuracy and loss.

## Run it

```sh
python -m venv .venv
# activate .venv for your OS
pip install -r requirements.txt
python train.py
```

The first run downloads the dataset. Training both models takes a while on CPU. Each plot opens in a window: close it to continue.

## What I would improve

- The script uses the test set as `validation_data` during training. A cleaner setup holds out part of the training set for validation and touches the test set only once at the end.
- Random seeds are not fixed, so results vary slightly between runs.
- Data augmentation (flips, shifts), batch normalization and dropout should push accuracy well above 72%.
