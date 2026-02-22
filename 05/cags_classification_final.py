# teammates
# b63da12e-023e-11eb-9574-ea7484399335
# 30e9216c-30fd-4043-94d0-fd08f799e1d1
# 39719b5f-7f58-44e5-942f-77d3d8d4c12e

#!/usr/bin/env python3
import argparse
import datetime
import os
import re
os.environ.setdefault("KERAS_BACKEND", "torch")  # Use PyTorch backend unless specified otherwise

import keras
import numpy as np
import torch

# from keras.preprocessing.image import ImageDataGenerator

from cags_dataset import CAGS

# TODO: Define reasonable defaults and optionally more parameters.
# Also, you can set the number of threads to 0 to use all your CPU cores.
parser = argparse.ArgumentParser()
parser.add_argument("--batch_size", default=64, type=int, help="Batch size.")
parser.add_argument("--epochs", default=50, type=int, help="Number of epochs.")
parser.add_argument("--seed", default=42, type=int, help="Random seed.")
parser.add_argument("--threads", default=0, type=int, help="Maximum number of threads to use.")
parser.add_argument("--learning_rate", default=0.001, type=float, help="Learning rate.")
parser.add_argument("--learning_rate_ft", default=0.0001, type=float, help="Starting fine-tuning learning rate.")
parser.add_argument("--learning_rate_ft_final", default=0.00001, type=float, help="Final fine-tuning learning rate.")
parser.add_argument("--label_smoothing", default=0.1, type=float, help="Label smoothing.")
parser.add_argument("--dropout", default=0.1, type=float, help="Dropout regularization.")
parser.add_argument("--patience", default=5, type=int, help="Early stopping patience.")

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

    # FIXME: Do I also need to use the masks, or is in the cags_classification competition image and labels only?
    # Load the data. The individual examples are dictionaries with the keys:
    # - "image", a `[224, 224, 3]` tensor of `torch.uint8` values in [0-255] range,
    # - "mask", a `[224, 224, 1]` tensor of `torch.float32` values in [0-1] range,
    # - "label", a scalar of the correct class in `range(len(CAGS.LABELS))`.
    cags = CAGS()

    # Load the EfficientNetV2-B0 model. It assumes the input images are
    # represented in the [0-255] range.
    backbone = keras.applications.EfficientNetV2B0(include_top=False, weights="imagenet", pooling="avg", input_shape=(cags.H, cags.W, cags.C))

    # FIXME: Can I use keras.ops.cast instead of np.array?
    # # Create train, development, and test data
    # train_data = keras.ops.cast([entry["image"] for entry in cags.train])
    # train_labels = keras.ops.cast([entry["label"] for entry in cags.train])

    # dev_data = keras.ops.cast([entry["image"] for entry in cags.dev])
    # dev_labels = keras.ops.cast([entry["label"] for entry in cags.dev])

    # test_data = keras.ops.cast([entry["image"] for entry in cags.test])

    train_data = np.array([entry["image"] for entry in cags.train])
    train_labels = np.array([entry["label"] for entry in cags.train])
    train_labels_oh = keras.utils.to_categorical(train_labels, num_classes=None)

    dev_data = np.array([entry["image"] for entry in cags.dev])
    dev_labels = np.array([entry["label"] for entry in cags.dev])
    dev_labels_oh = keras.utils.to_categorical(dev_labels, num_classes=None)

    test_data = np.array([entry["image"] for entry in cags.test])

    # Create data augumentation layer
    data_augumentation = keras.Sequential([
        keras.layers.RandomFlip(mode="horizontal"),
        keras.layers.RandomRotation(factor=0.1),
        keras.layers.RandomZoom(height_factor=(-0.1, 0.1)),
        keras.layers.RandomContrast(factor=0.2),
        keras.layers.RandomBrightness(factor=0.2)
    ])

    # Freeze EfficientNetV2B0 weights
    backbone.trainable = False

    # Create the model 
    model = keras.Sequential([
        data_augumentation,
        backbone,
        keras.layers.Dropout(rate=args.dropout),
        keras.layers.Dense(len(cags.LABELS), activation="softmax", name="predictions"),
    ])

    # Compile model
    optimizer = keras.optimizers.Adam(learning_rate=args.learning_rate)

    model.compile(
        optimizer=optimizer,
        loss=keras.losses.CategoricalCrossentropy(label_smoothing=args.label_smoothing),
        metrics=[keras.metrics.CategoricalAccuracy(name="accuracy")],
    )

    # Create tensorflow callback
    tb_callback = TorchTensorBoardCallback(args.logdir)

    # Create early stopping callback
    early_stopping = keras.callbacks.EarlyStopping(monitor="val_loss", patience=args.patience)

    # Fit the model
    model.fit(
        train_data, train_labels_oh,
        batch_size=args.batch_size, epochs=args.epochs,
        validation_data=(dev_data, dev_labels_oh),
        callbacks=[tb_callback, early_stopping],
    )

    # # Fine-tune the model
    # backbone.trainable = True

    # # Create cosine learning rate decay
    # decay_steps = (args.epochs * len(train_data)) / args.batch_size

    # lr = keras.optimizers.schedules.CosineDecay(
    #     args.learning_rate,
    #     decay_steps,
    #     alpha=args.learning_rate_ft_final/args.learning_rate_ft,
    #     name="CosineDecay",
    # )


    # # Compile fine-tuned model
    # optimizer = keras.optimizers.Adam(learning_rate=lr)

    # model.compile(
    #     optimizer=optimizer,
    #     loss=keras.losses.CategoricalCrossentropy(label_smoothing=args.label_smoothing),
    #     metrics=[keras.metrics.CategoricalAccuracy(name="accuracy")],
    # )

    # # Create early stopping for fine-tuning
    # early_stopping_ft = keras.callbacks.EarlyStopping(monitor="val_loss", patience=args.patience)

    # # Fit fine-tuned model
    # model.fit(
    #     train_data, train_labels_oh,
    #     batch_size=args.batch_size, epochs=args.epochs,
    #     validation_data=(dev_data, dev_labels_oh),
    #     callbacks=[tb_callback, early_stopping_ft],
    # )


    # Generate test set annotations, but in `args.logdir` to allow parallel execution.
    os.makedirs(args.logdir, exist_ok=True)
    with open(os.path.join(args.logdir, "cags_classification.txt"), "w", encoding="utf-8") as predictions_file:
        # TODO: Predict the probabilities on the test set
        test_probabilities = model.predict(test_data)

        for probs in test_probabilities:
            print(np.argmax(probs), file=predictions_file)


if __name__ == "__main__":
    args = parser.parse_args([] if "__file__" not in globals() else None)
    main(args)
