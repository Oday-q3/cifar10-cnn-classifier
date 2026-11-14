


import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.utils import to_categorical
import matplotlib.pyplot as plt
import numpy as np

# 1. Data Preprocessing
from tensorflow.keras.datasets import cifar10

# Load CIFAR-10 data
(x_train, y_train), (x_test, y_test) = cifar10.load_data()
class_names = ['Airplane', 'Automobile', 'Bird', 'Cat', 'Deer',
               'Dog', 'Frog', 'Horse', 'Ship', 'Truck']

# Normalize pixel values
x_train = x_train.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0

# One-hot encode labels
y_train_cat = to_categorical(y_train, 10)
y_test_cat = to_categorical(y_test, 10)

# Display sample images (1 per class)
plt.figure(figsize=(10, 5))
shown_classes = []
for i in range(len(x_train)):
    label = y_train[i][0]
    if label not in shown_classes:
        plt.subplot(2, 5, len(shown_classes) + 1)
        plt.imshow(x_train[i])
        plt.title(class_names[label])
        plt.axis('off')
        shown_classes.append(label)
    if len(shown_classes) == 10:
        break
plt.tight_layout()
plt.savefig("sample_classes.png")
plt.show()

# 2. Model Creation ( CNN)
def create_model():
    model = models.Sequential()
    
    # convolutional layers
    model.add(layers.Conv2D(32, (3, 3), activation='relu', padding='same', input_shape=(32, 32, 3)))
    model.add(layers.MaxPooling2D((2, 2)))  # 1st pooling
    
    model.add(layers.Conv2D(64, (3, 3), activation='relu', padding='same'))
    model.add(layers.Conv2D(64, (5, 5), activation='relu', padding='same'))
    model.add(layers.Conv2D(128, (5, 5), activation='relu', padding='same'))
    model.add(layers.Conv2D(64, (3, 3), activation='relu', padding='same'))
    model.add(layers.MaxPooling2D((2, 2)))  # 2nd pooling
    
    # totally connected layers
    model.add(layers.Flatten())
    model.add(layers.Dense(128, activation='relu'))
    model.add(layers.Dense(64, activation='relu'))
    model.add(layers.Dense(10, activation='softmax'))
    
    return model

# Display final architecture of module
model = create_model()
model.summary()

# 3. Training the Model ( SGD Optimizer)
model_sgd = create_model()
model_sgd.compile(optimizer='SGD', loss='categorical_crossentropy', metrics=['accuracy'])

history_sgd = model_sgd.fit(x_train, y_train_cat, epochs=20, batch_size=64,
                            validation_data=(x_test, y_test_cat), verbose=2)

# Plot training ( validation accuracy and loss)
plt.figure(figsize=(10, 4))

plt.subplot(1, 2, 1)
plt.plot(history_sgd.history['accuracy'], label='Train')
plt.plot(history_sgd.history['val_accuracy'], label='Val')
plt.title('SGD - Accuracy')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(history_sgd.history['loss'], label='Train')
plt.plot(history_sgd.history['val_loss'], label='Val')
plt.title('SGD - Loss')
plt.legend()

plt.tight_layout()
plt.savefig("sgd_plot.png")
plt.show()

# 3. Training the Model ( Adam Optimizer )
model_adam = create_model()
model_adam.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

history_adam = model_adam.fit(x_train, y_train_cat, epochs=20, batch_size=64,
                              validation_data=(x_test, y_test_cat), verbose=2)

# Plot training ( validation accuracy and loss )
plt.figure(figsize=(10, 4))

plt.subplot(1, 2, 1)
plt.plot(history_adam.history['accuracy'], label='Train')
plt.plot(history_adam.history['val_accuracy'], label='Val')
plt.title('Adam - Accuracy')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(history_adam.history['loss'], label='Train')
plt.plot(history_adam.history['val_loss'], label='Val')
plt.title('Adam - Loss')
plt.legend()

plt.tight_layout()
plt.savefig("adam_plot.png")
plt.show()

# 4. Evaluation ( Test the Models)
loss_sgd, acc_sgd = model_sgd.evaluate(x_test, y_test_cat, verbose=0)
loss_adam, acc_adam = model_adam.evaluate(x_test, y_test_cat, verbose=0)

print("SGD - Test Accuracy:", acc_sgd, " | Loss:", loss_sgd)
print("Adam - Test Accuracy:", acc_adam, " | Loss:", loss_adam)
