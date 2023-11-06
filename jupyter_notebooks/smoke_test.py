import os
import sys
from pathlib import Path
import numpy as np
import tensorflow as tf
from mnist import MNIST

def train(log_dir:Path, model_dir:Path, root_folder:Path, model):
  mnist_data = MNIST(root_folder)
  mnist_data.gz = False
  test_images, test_labels = mnist_data.load_testing()

  # Train - Data
  train_x = np.array(test_images)

  # Train - Labels
  train_y = np.array(test_labels)

  # normalize  
  train_x = train_x / 255

  # reshape images
  train_x = train_x.reshape(-1, 28, 28, 1)

  # reshape labels
  number_of_classes = 10
  train_y = tf.keras.utils.to_categorical(train_y, number_of_classes)

  result = model.fit(x=train_x, 
            y=train_y, 
            epochs=1,
            validation_data=(train_x, train_y))
  print(result)
  return result.history


out = Path("./bottle")
make_bottle = "shell"
log_dir = Path(out/"logs")
model_dir = Path(out/"model.h5")

# Read Dataset
try:  
    root_folder = os.environ['BOTTLE_PATH']
except KeyError: 
    print("No environment variable set for the bottle path")
    sys.exit(1)

root_folder = Path(root_folder)
model_location = Path(root_folder/"model.h5")

model = tf.keras.models.load_model(model_location)

# run training
history = train(log_dir, model_dir, root_folder, model)
print("training accuracy: {0:.3f}".format(history['accuracy'][0]))

