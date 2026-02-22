# teammates
# b63da12e-023e-11eb-9574-ea7484399335
# 30e9216c-30fd-4043-94d0-fd08f799e1d1
# 39719b5f-7f58-44e5-942f-77d3d8d4c12e


#!/usr/bin/env python3
import argparse
import datetime
import os
import re
import itertools
os.environ.setdefault("KERAS_BACKEND", "torch")  # Use PyTorch backend unless specified otherwise

import keras
import torch
import keras_tuner

import numpy as np

from uppercase_data import UppercaseData

# TODO: Set reasonable values for the hyperparameters, especially for
# `alphabet_size`, `batch_size`, `epochs`, and `window`.
# Also, you can set the number of threads to 0 to use all your CPU cores.
parser = argparse.ArgumentParser()
parser.add_argument("--alphabet_size", default=40, type=int, help="If given, use this many most frequent chars.")
parser.add_argument("--models", default=10, type=int, help="Number of models.")
parser.add_argument("--batch_size", default=64, type=int, help="Batch size.")
parser.add_argument("--epochs", default=30, type=int, help="Number of epochs.")
parser.add_argument("--seed", default=42, type=int, help="Random seed.")
parser.add_argument("--threads", default=6, type=int, help="Maximum number of threads to use.")
parser.add_argument("--window", default=6, type=int, help="Window size to use.")


class TorchTensorBoardCallback(keras.callbacks.Callback):
    def __init__(self, path):
        self._path = path
        self._writers = {}

    def writer(self, writer):
        if writer not in self._writers:
            import torch.utils.tensorboard
            self._writers[writer] = torch.utils.tensorboard.SummaryWriter(os.path.join(self._path, writer))
        return self._writers[writer]

    def add_logs(self, writer, logs, step):
        if logs:
            for key, value in logs.items():
                self.writer(writer).add_scalar(key, value, step)
            self.writer(writer).flush()

    def on_epoch_end(self, epoch, logs=None):
        if logs:
            if isinstance(getattr(self.model, "optimizer", None), keras.optimizers.Optimizer):
                logs = logs | {"learning_rate": keras.ops.convert_to_numpy(self.model.optimizer.learning_rate)}
            self.add_logs("train", {k: v for k, v in logs.items() if not k.startswith("val_")}, epoch + 1)
            self.add_logs("val", {k[4:]: v for k, v in logs.items() if k.startswith("val_")}, epoch + 1)


def main(args: argparse.Namespace) -> None:
    # Set the random seed and the number of threads.
    keras.utils.set_random_seed(args.seed)
    if args.threads:
        torch.set_num_threads(args.threads)
        torch.set_num_interop_threads(args.threads)

    # Create logdir name
    args.logdir = os.path.join("logs", "{}-{}-{}".format(
        os.path.basename(globals().get("__file__", "notebook")),
        datetime.datetime.now().strftime("%Y-%m-%d_%H%M%S"),
        ",".join(("{}={}".format(re.sub("(.)[^_]*_?", r"\1", k), v) for k, v in sorted(vars(args).items())))
    ))

    # Define function that filters first words
    def is_first_letter_of_word(index, text):
        if index == 0:
            return True
        previous_char = text[index - 1]
        if previous_char in " (.,;:!?-\n":
            return True
        return False

    # Load data
    uppercase_data = UppercaseData(args.window, args.alphabet_size)

    # Filter the train data
    train_text = uppercase_data.train.text
    filtered_indices = [i for i in range(len(train_text)) if is_first_letter_of_word(i, train_text)]
    filtered_windows = np.array([uppercase_data.train.data['windows'][i] for i in filtered_indices])
    filtered_labels = np.array([uppercase_data.train.data['labels'][i] for i in filtered_indices])

    # Now, use filtered_windows and filtered_labels for training
    train_data, train_labels = filtered_windows, filtered_labels

    # TODO: Implement a suitable model, optionally including regularization, select
    # good hyperparameters and train the model.
    #
    # The inputs are _windows_ of fixed size (`args.window` characters on the left,
    # the character in question, and `args.window` characters on the right), where
    # each character is represented by a "int32" index. To suitably represent
    # the characters, you can:
    # - Convert the character indices into _one-hot encoding_, which you can achieve by
    #   - suitable application of the `layers.CategoryEncoding` layer
    #   - when using Functional API, any `keras.ops` can be used as a Keras layer:
    #       inputs = keras.layers.Input(shape=[2 * args.window + 1], dtype="int32")
    #       encoded = keras.ops.one_hot(inputs, len(uppercase_data.train.alphabet))
    #   You can then flatten the one-hot encoded windows and follow with a dense layer.
    # - Alternatively, you can use `keras.layers.Embedding` (which is an efficient
    #   implementation of one-hot encoding followed by a Dense layer) and flatten afterwards

    # Create models
    models = []
    input_shape = [2 * args.window + 1]  # Total window size
    for model in range(args.models):
        keras.utils.set_random_seed(model)
        models.append(keras.Sequential([
        keras.layers.Input(shape=input_shape, dtype='int32'),
        keras.layers.Embedding(input_dim=args.alphabet_size, output_dim=128),
        keras.layers.Flatten(),
        keras.layers.Dense(256, activation='relu'),
        keras.layers.Dropout(0.5), 
        keras.layers.Dense(1, activation='sigmoid') 
        ]))

    
        # Compile the model 
        models[-1].compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

        # Fit the best model on the data
        print("Training model {}: ".format(model + 1), end="", flush=True)
        models[-1].fit(train_data, train_labels, epochs=args.epochs, validation_split=0.2, batch_size = args.batch_size)
        print("Done")


    # Create ensemble
    model_input = keras.Input(shape=train_data.shape[1:])
    model_outputs = [model_i(model_input) for model_i in models[0:model+1]]
    ensemble_output = keras.layers.Average()(model_outputs)

    ensemble = keras.Model(inputs=model_input, outputs=ensemble_output)

    ensemble.compile( 
        loss='binary_crossentropy', 
        metrics=['accuracy']
    )

    # Ensemble accuracy on the development set
    ensemble_accuracy = ensemble.evaluate(uppercase_data.dev.data["windows"], uppercase_data.dev.data["labels"])[1]
    print(f"Ensemble accuracy: {ensemble_accuracy}")

    # Predict and convert probabilities to binary decisions
    predictions = ensemble.predict(uppercase_data.test.data["windows"])  
    predictions = predictions.flatten() > 0.5


    # TODO: Generate correctly capitalized test set.
    # Use `uppercase_data.test.text` as input, capitalize suitable characters,
    # and write the result to predictions_file (which is
    # `uppercase_test.txt` in the `args.logdir` directory).

    # Assuming uppercase_data.test.text gives you the original text
    test_text = list(uppercase_data.test.text)  # Convert to list for mutable string

    # Filter words that can be capitalized
    def can_be_capitalized(index, full_text):
        if index == 0 or full_text[index - 1] in " (.,;:!?-\n":
            return True
        return False

    # Get text
    for i, window in enumerate(uppercase_data.test.data["windows"]):
        position = i  # The position in the original text corresponds to the center of the window
        if predictions[i] and can_be_capitalized(position, test_text):
            test_text[position] = test_text[position].upper()

    # Write the result to the file
    os.makedirs(args.logdir, exist_ok=True)
    with open(os.path.join(args.logdir, "uppercase_test.txt"), "w", encoding="utf-8") as predictions_file:
        predictions_file.write("".join(test_text))  
        


if __name__ == "__main__":
    args = parser.parse_args([] if "__file__" not in globals() else None)
    main(args)
