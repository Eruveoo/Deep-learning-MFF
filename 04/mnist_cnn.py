# teammates
# b63da12e-023e-11eb-9574-ea7484399335
# 30e9216c-30fd-4043-94d0-fd08f799e1d1
# 39719b5f-7f58-44e5-942f-77d3d8d4c12e

#!/usr/bin/env python3
import argparse
import os
os.environ.setdefault("KERAS_BACKEND", "torch")  # Use PyTorch backend unless specified otherwise

import keras
import torch

import re

from mnist import MNIST

parser = argparse.ArgumentParser()
# These arguments will be set appropriately by ReCodEx, even if you change them.
parser.add_argument("--batch_size", default=50, type=int, help="Batch size.")
parser.add_argument("--cnn", default=['F','H-100','D-0.5'], type=str, help="CNN architecture.")
parser.add_argument("--epochs", default=10, type=int, help="Number of epochs.")
parser.add_argument("--recodex", default=False, action="store_true", help="Evaluation in ReCodEx.")
parser.add_argument("--seed", default=42, type=int, help="Random seed.")
parser.add_argument("--threads", default=1, type=int, help="Maximum number of threads to use.")
# If you add more arguments, ReCodEx will keep them with your default values.


class Model(keras.Model):
    def __init__(self, args: argparse.Namespace) -> None:
        # TODO: Create the model. The template uses the functional API, but
        # feel free to use subclassing if you want.
        inputs = keras.Input(shape=[MNIST.H, MNIST.W, MNIST.C])
        hidden = keras.layers.Rescaling(1 / 255)(inputs)

        # TODO: Add CNN layers specified by `args.cnn`, which contains
        # a comma-separated list of the following layers:
        # - `C-filters-kernel_size-stride-padding`: Add a convolutional layer with ReLU
        #   activation and specified number of filters, kernel size, stride and padding.
        # - `CB-filters-kernel_size-stride-padding`: Same as `C`, but use batch normalization.
        #   In detail, start with a convolutional layer **without bias** and activation,
        #   then add a batch normalization layer, and finally the ReLU activation.
        # - `M-pool_size-stride`: Add max pooling with specified size and stride, using
        #   the default "valid" padding.
        # - `R-[layers]`: Add a residual connection. The `layers` contain a specification
        #   of at least one convolutional layer (but not a recursive residual connection `R`).
        #   The input to the `R` layer should be processed sequentially by `layers`, and the
        #   produced output (after the ReLU nonlinearity of the last layer) should be added
        #   to the input (of this `R` layer).
        # - `F`: Flatten inputs. Must appear exactly once in the architecture.
        # - `H-hidden_layer_size`: Add a dense layer with ReLU activation and the specified size.
        # - `D-dropout_rate`: Apply dropout with the given dropout rate.
        # You can assume the resulting network is valid; it is fine to crash if it is not.
        #

        x = hidden

        # Extract parsed arguments by using regex pattern
        for layer in re.findall(r'(?:R-\[.*?\]|[^,]+)', args.cnn):
            # Split each element of list into layer type and hyperparameters
            layer_type, *params = layer.split("-")
            print(params)

            if layer_type == "C":
                x = keras.layers.Conv2D(filters=int(params[0]), kernel_size=int(params[1]), strides=int(params[2]), padding=params[3], activation="relu")(x)

            elif layer_type == "CB":
                x = keras.layers.Conv2D(filters=int(params[0]), kernel_size=int(params[1]), strides=int(params[2]), padding=params[3], activation=None, use_bias=False)(x)
                x = keras.layers.BatchNormalization()(x)
                x = keras.layers.ReLU()(x)

            elif layer_type == "R":
                res_layers = layer[2:].strip('[]').split(',')
                rb_input = x
                for res_layer in res_layers:
                    res_layer_type, *params = res_layer.split("-")

                    if res_layer_type == "C":
                        x = keras.layers.Conv2D(filters=int(params[0]), kernel_size=int(params[1]), strides=int(params[2]), padding=params[3], activation="relu")(x)

                    if res_layer_type == "CB":
                        x = keras.layers.Conv2D(filters=int(params[0]), kernel_size=int(params[1]), strides=int(params[2]), padding=params[3], activation=None, use_bias=False)(x)
                        x = keras.layers.BatchNormalization()(x)
                        x = keras.layers.ReLU()(x)

                x = keras.layers.Add()([rb_input, x])

            elif layer_type == "M":
                x = keras.layers.MaxPooling2D(pool_size=int(params[0]), strides=int(params[1]), padding="valid")(x)

            elif layer_type == "F":
                x = keras.layers.Flatten()(x)

            elif layer_type == "H":
                x = keras.layers.Dense(units=int(params[0]), activation="relu")(x)

            else:
                x = keras.layers.Dropout(rate=float(params[0]))(x)
            
        # Produce the results in the variable `hidden`.
        hidden = x

        # Add the final output layer
        outputs = keras.layers.Dense(MNIST.LABELS, activation="softmax")(hidden)

        super().__init__(inputs=inputs, outputs=outputs)
        self.compile(
            optimizer=keras.optimizers.Adam(),
            loss=keras.losses.SparseCategoricalCrossentropy(),
            metrics=[keras.metrics.SparseCategoricalAccuracy(name="accuracy")],
        )


def main(args: argparse.Namespace) -> dict[str, float]:
    # Set the random seed and the number of threads.
    keras.utils.set_random_seed(args.seed)
    if args.threads:
        torch.set_num_threads(args.threads)
        torch.set_num_interop_threads(args.threads)

    # Load data
    mnist = MNIST()

    # Create the model and train it
    model = Model(args)

    logs = model.fit(
        mnist.train.data["images"], mnist.train.data["labels"],
        batch_size=args.batch_size, epochs=args.epochs,
        validation_data=(mnist.dev.data["images"], mnist.dev.data["labels"]),
    )

    # Return development metrics for ReCodEx to validate.
    return {metric: values[-1] for metric, values in logs.history.items() if metric.startswith("val_")}


if __name__ == "__main__":
    args = parser.parse_args([] if "__file__" not in globals() else None)
    main(args)
