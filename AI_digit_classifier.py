# import os
# import numpy as np
# import tensorflow as tf
# import matplotlib as plt
# import cv2

# mnist = tf.keras.dataset.mnist

# (x_train, y_train), (x_test, y_test) = mnist.load_data()

# x_train = tf.keras.utils.normalize(x_train, axis = 1)
# y_train = tf.keras.utils.normalize(y_train, axis = 1)

# model = tf.keras.models.Sequential()
# model.add(tf.keras.layers.Flatten(input_shape = (28,28)))
# model.add(tf.keras.layers.Dense(128, activation = 'relu'))
# model.add(tf.keras.layers.Dense(128, activation = 'relu'))
# model.add(tf.keras.layers.Dense(10, activation = 'softmax'))

# model.compile(optimize = 'adam', loss = 'sparse_categorical_crossentropy', metrics = ['accuracy'])
# model.fit(x_train, y_train, epochs = 3)
# model.save('self_written_digits.model')

import numpy as np
import tensorflow as tf
import os
import cv2
import matplotlib as plt

mnist = tf.keras.datasets.mnist
(x_train, y_train), (x_test, y_test) = mnist.load_data()

x_train = x_train.astype("float32") / 255.0
x_test  = x_test.astype("float32")  / 255.0

model = tf.keras.models.Sequential([
    tf.keras.layers.Flatten(input_shape=(28,28)),
    tf.keras.layers.Dense(128, activation='relu'),
    tf.keras.layers.Dense(128, activation='relu'),
    tf.keras.layers.Dense(10, activation='softmax'),
])

model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

model.fit(x_train, y_train, epochs=3, batch_size=128, validation_split=0.1)
# model.save('self_written_digits.keras')
