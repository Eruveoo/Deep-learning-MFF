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


from keras.layers import Input, Concatenate, Conv2D, Activation, UpSampling2D, BatchNormalization
from keras.models import Model

from cags_dataset import CAGS


# TODO: Define reasonable defaults and optionally more parameters.
# Also, you can set the number of threads to 0 to use all your CPU cores.
parser = argparse.ArgumentParser()
parser.add_argument("--batch_size", default=16, type=int, help="Batch size.")
parser.add_argument("--epochs", default=15, type=int, help="Number of epochs.")
parser.add_argument("--seed", default=42, type=int, help="Random seed.")
parser.add_argument("--threads", default=None, type=int, help="Maximum number of threads to use.")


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

def process_output(output, target_size):
    height_factor = target_size[0] // output.shape[1]
    width_factor = target_size[1] // output.shape[2]
    
    x = Conv2D(filters=20, kernel_size=(3, 3), padding='same')(output)
    x = BatchNormalization()(x)
    x = Activation('relu')(x)
    x = keras.layers.Dropout(0.25)(x)
    x = UpSampling2D(size=(height_factor, width_factor))(x) 
    return x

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

    # Load the data. The individual examples are dictionaries with the keys:
    # - "image", a `[224, 224, 3]` tensor of `torch.uint8` values in [0-255] range,
    # - "mask", a `[224, 224, 1]` tensor of `torch.float32` values in [0-1] range,
    # - "label", a scalar of the correct class in `range(len(CAGS.LABELS))`.
    cags = CAGS()

    train_images = np.array([item['image'] for item in cags.train])
    train_masks = np.array([item['mask'] for item in cags.train])
    #print(train_masks[1])
    dev_images = np.array([item['image'] for item in cags.dev])
    dev_masks = np.array([item['mask'] for item in cags.dev])

    test_images = np.array([item['image'] for item in cags.test])


    input_tensor = Input(shape=(224, 224, 3))
    backbone = keras.applications.EfficientNetV2L(include_top=False, input_tensor=input_tensor)

    # Extract features of different resolution. Assuming 224x224 input images
    # (you can set this explicitly via `input_shape` of the above constructor),
    # the below model returns five outputs with resolution 7x7, 14x14, 28x28, 56x56, 112x112.
    backbone = keras.Model(
        inputs=backbone.input,
        outputs=[backbone.get_layer(layer).output for layer in [
            "top_activation", "block5e_add", "block3b_add", "block2b_add", "block1a_project_activation"]]
    )

    # just use the pre-trained model
    for layer in backbone.layers:
        layer.trainable = False


    inputs = backbone.input
    backbone_outputs = backbone.outputs
    # TODO: Create the model and train it

    print([output.shape[1] for output in backbone_outputs])
    processed_outputs = [process_output(output, target_size=(224, 224)) for output in backbone_outputs]
    concatenated = Concatenate(axis=-1)(processed_outputs)

    x = Conv2D(filters=64, kernel_size=(3, 3), padding='same')(concatenated) 
    x = BatchNormalization()(x) 
    x = Activation('relu')(x)
    x = Conv2D(filters=32, kernel_size=(3, 3), padding='same')(x) 
    x = Activation('relu')(x)
    x = Conv2D(filters=1, kernel_size=(1, 1), padding='same')(x)
    output = Activation('sigmoid')(x)
    model = Model(inputs=inputs, outputs=output)
    
    lr_schedule = keras.optimizers.schedules.ExponentialDecay(
        initial_learning_rate=1e-3,
        decay_steps=10000,
        decay_rate=0.9)
    # Compile the model
    model.compile(optimizer=keras.optimizers.AdamW(learning_rate=lr_schedule, weight_decay=1e-4), loss='binary_crossentropy', metrics=[CAGS.MaskIoUMetric(name="iou")])

    model.fit(train_images, train_masks, validation_data=(dev_images, dev_masks), epochs=args.epochs,
              batch_size=args.batch_size)


    # Generate test set annotations, but in `args.logdir` to allow parallel execution.
    os.makedirs(args.logdir, exist_ok=True)
    with open(os.path.join(args.logdir, "cags_segmentation.txt"), "w", encoding="utf-8") as predictions_file:
        # TODO: Predict the masks on the test set
        test_masks = model.predict(test_images)

        for mask in test_masks:
            zeros, ones, runs = 0, 0, []
            for pixel in np.reshape(mask >= 0.5, [-1]):
                if pixel:
                    if zeros or (not zeros and not ones):
                        runs.append(zeros)
                        zeros = 0
                    ones += 1
                else:
                    if ones:
                        runs.append(ones)
                        ones = 0
                    zeros += 1
            runs.append(zeros + ones)
            print(*runs, file=predictions_file)


if __name__ == "__main__":
    args = parser.parse_args([] if "__file__" not in globals() else None)
    main(args)
