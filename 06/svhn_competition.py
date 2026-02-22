# teammates
# b63da12e-023e-11eb-9574-ea7484399335
# 30e9216c-30fd-4043-94d0-fd08f799e1d1
# 39719b5f-7f58-44e5-942f-77d3d8d4c12e

#!/usr/bin/env python3
import argparse
import datetime
import os
import re
#import matplotlib.pyplot as plt
#import matplotlib.patches as patches
os.environ.setdefault("KERAS_BACKEND", "torch")  # Use PyTorch backend unless specified otherwise

import keras
import numpy as np
import torch

import bboxes_utils
from svhn_dataset import SVHN

# TODO: Define reasonable defaults and optionally more parameters.
# Also, you can set the number of threads to 0 to use all your CPU cores.
parser = argparse.ArgumentParser()
parser.add_argument("--batch_size", default=32, type=int, help="Batch size.")
parser.add_argument("--epochs", default=1, type=int, help="Number of epochs.")
parser.add_argument("--seed", default=42, type=int, help="Random seed.")
parser.add_argument("--threads", default=1, type=int, help="Maximum number of threads to use.")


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

    # Load the data. The individual examples are dictionaries with the keys:
    # - "image", a `[SIZE, SIZE, 3]` tensor of `torch.uint8` values in [0-255] range,
    # - "classes", a `[num_digits]` vector with classes of image digits,
    # - "bboxes", a `[num_digits, 4]` vector with bounding boxes of image digits.
    svhn = SVHN()

    def prepare_data(data, input_size=(224, 224), max_digits=5, num_classes=10):
        # Initialize arrays
        images = np.zeros((len(data), *input_size, 3), dtype='float32')
        classes = np.zeros((len(data), max_digits, num_classes+1), dtype='float32')
        bboxes = np.zeros((len(data), max_digits, 4), dtype='float32')  # Normalized [x, y, width, height]

        for i, item in enumerate(data):
            # Resize image
            image = keras.preprocessing.image.img_to_array(item['image'])  # Convert PIL image to numpy array
            original_size = image.shape[:2]  # Original size (height, width)
            image = keras.preprocessing.image.array_to_img(image, scale=False).resize(input_size)  # Resize image
            image = keras.preprocessing.image.img_to_array(image)
            images[i] = image  # Update the normalized image array

            num_digits = len(item['classes'])
            for j in range(max_digits):
                if j < num_digits:
                    # One-hot encode classes including "no object" as a class
                    classes[i, j] = keras.utils.to_categorical(item['classes'][j], num_classes=num_classes + 1)

                    # Scale bounding boxes to new resolution
                    top, left, bottom, right = item['bboxes'][j]
                    scale_x = input_size[1] / original_size[1]
                    scale_y = input_size[0] / original_size[0]
                    new_top = top * scale_y/ input_size[1]
                    new_left = left * scale_x/ input_size[1]
                    new_bottom = bottom * scale_y / input_size[1]
                    new_right = right * scale_x / input_size[1]
                    # Assign scaled bounding boxes directly
                    bboxes[i, j] = [new_top, new_left, new_bottom, new_right]
                else:
                    # Mark unused slots as "no object"
                    classes[i, j, -1] = 1  # Last index for "no object"

        return images, classes, bboxes

    def plot_train_images_with_bboxes(data, num_images=5):
        """
        Plots training images with bounding boxes.

        Parameters:
        - data: The dataset containing images and bounding boxes.
        - num_images: Number of images to plot.
        """
        fig, axs = plt.subplots(1, num_images, figsize=(15, 15))
        for i, ax in enumerate(axs.flat):
            if i < len(data):
                item = data[i]
                image = keras.preprocessing.image.img_to_array(item['image'])
                ax.imshow(image.astype('uint8'))
                ax.axis('off')

                for bbox in item['bboxes']:
                    # Bounding boxes are in the format [top, left, bottom, right]
                    top, left, bottom, right = bbox
                    width = right - left
                    height = bottom - top
                    rect = patches.Rectangle((left, top), width, height, linewidth=1, edgecolor='r', facecolor='none')
                    ax.add_patch(rect)
            else:
                ax.axis('off')

        plt.show()

    plot_train = False
    if plot_train:
        plot_train_images_with_bboxes(svhn.train, num_images=10)

    print(svhn.train[0]['bboxes'])
    # Prepare training data
    images_train, classes_train, bboxes_train = prepare_data(svhn.train, max_digits=5)

    # Prepare validation/test data
    images_val, classes_val, bboxes_val = prepare_data(svhn.dev, max_digits=5)

    images_test, _, _ = prepare_data(svhn.test, max_digits=1)

    def plot_test_images(images, num_images=5):
        fig, axs = plt.subplots(1, num_images, figsize=(15, 15))

        for i, ax in enumerate(axs.flat):
            if i < len(images):
                ax.imshow(images[i].astype('uint8'))
                ax.axis('off')  # Hide the axes ticks
            else:
                ax.axis('off')  # Hide the axes for plots without images

        plt.show()

    # Assuming images_test is loaded with the test images from your previous script
    plot = False
    if plot:
        plot_test_images(images_test, num_images=25)

    def iou_metric(y_true, y_pred):
        """
        Calculate the Intersection over Union (IoU) between the predicted and ground truth bounding boxes.

        Parameters:
        - y_true: the true bounding boxes.
        - y_pred: the predicted bounding boxes.

        Returns:
        - The IoU score.
        """
        # Unpack the bounding boxes
        true_boxes = torch.reshape(y_true, (-1, max_digits, 4))
        pred_boxes = torch.reshape(y_pred, (-1, max_digits, 4))

        zero_tensor = torch.zeros(1, device=y_true.device, dtype=y_true.dtype)

        # Calculate intersection
        x1 = torch.maximum(true_boxes[..., 0], pred_boxes[..., 0])
        y1 = torch.maximum(true_boxes[..., 1], pred_boxes[..., 1])
        x2 = torch.minimum(true_boxes[..., 2], pred_boxes[..., 2])
        y2 = torch.minimum(true_boxes[..., 3], pred_boxes[..., 3])

        intersection = torch.maximum(x2 - x1, zero_tensor) * torch.maximum(y2 - y1, zero_tensor)

        # Calculate union
        true_area = (true_boxes[..., 2] - true_boxes[..., 0]) * (true_boxes[..., 3] - true_boxes[..., 1])
        pred_area = (pred_boxes[..., 2] - pred_boxes[..., 0]) * (pred_boxes[..., 3] - pred_boxes[..., 1])

        union = true_area + pred_area - intersection

        # Compute the IoU and clip the values to prevent division by zero
        iou = intersection / torch.clamp(union, min=1e-8)

        return torch.mean(iou)


    # Load the EfficientNetV2-B0 model. It assumes the input images are
    # represented in the [0-255] range.
    backbone = keras.applications.EfficientNetV2B0(include_top=False)

    # Extract features of different resolution. Assuming 224x224 input images
    # (you can set this explicitly via `input_shape` of the above constructor),
    # the below model returns five outputs with resolution 7x7, 14x14, 28x28, 56x56, 112x112.
    #backbone = keras.Model(
    #    inputs=backbone.input,
    ###    outputs=backbone.get_layer("top_activation").output)#, "block5e_add", "block3b_add", "block2b_add", "block1a_project_activation"]]
    # Freeze the layers of the backbone model
    for layer in backbone.layers:
        layer.trainable = False

    # TODO: Create the model and train it
    def create_detection_model(backbone, num_classes, max_digits):
        x = backbone.output
        # Additional convolutional layers on top of the backbone
        x = keras.layers.Conv2D(256, (3, 3), activation='relu', padding='same')(x)
        x = keras.layers.BatchNormalization()(x)
        x = keras.layers.Conv2D(128, (3, 3), activation='relu', padding='same')(x)
        x = keras.layers.BatchNormalization()(x)
        x = keras.layers.GlobalAveragePooling2D()(x)

        # A more complex network for classification
        classification_branch = keras.layers.Dense(128, activation='relu')(x)
        classification_branch = keras.layers.Dropout(0.5)(classification_branch)  # Helps prevent overfitting
        classification_branch = keras.layers.Dense(max_digits * num_classes)(classification_branch)
        classification_branch = keras.layers.Reshape((max_digits, num_classes))(classification_branch)
        classification = keras.layers.Lambda(lambda x: keras.activations.softmax(x, axis=-1), name='digit_classification')(
            classification_branch)

        # A more complex network for bounding box prediction
        bbox_branch = keras.layers.Dense(512, activation='relu')(x)
        bbox_branch = keras.layers.Dropout(0.5)(bbox_branch)  # Helps prevent overfitting
        bbox_branch = keras.layers.Dense(max_digits * 4, activation='linear')(bbox_branch)  # Use linear activation for regression
        bounding_box = keras.layers.Reshape((max_digits, 4), name='bbox_regression')(bbox_branch)

        # Building the model
        model = keras.Model(inputs=backbone.input, outputs={
            'digit_classification': classification,
            'bbox_regression': bounding_box,
        })

        return model

    num_classes = 10  # for SVHN, 0-9 digits
    max_digits = 5
    model = create_detection_model(backbone, num_classes+1, max_digits)

    # Compile the model with a combined loss function
    model.compile(optimizer='adam',
                  loss={'digit_classification': 'categorical_crossentropy',
                        'bbox_regression': 'mse'},
                  loss_weights={'digit_classification': 1.0,  # Default weight
                                'bbox_regression': 2.0},  # Double weight
                  metrics={'digit_classification': 'accuracy',
                           'bbox_regression': iou_metric})

    history = model.fit(
        x=images_train,
        y={
            'digit_classification': classes_train,  # Classes/labels for digit classification
            'bbox_regression': bboxes_train,  # Bounding boxes for each digit
        },
        validation_data=(
            images_val,
            {
                'digit_classification': classes_val,  # Validation classes/labels for digit classification
                'bbox_regression': bboxes_val,  # Validation bounding boxes for each digit
            }
        ),
        epochs=args.epochs,  # Number of epochs to train for
        batch_size=args.batch_size  # Batch size for training
    )

    def adjust_predicted_bbox(predicted_bbox, original_size, target_size=(224, 224)):
        scale_x = original_size[1] / target_size[1]
        scale_y = original_size[0] / target_size[0]

        # Assuming predicted_bbox is in the format [top, left, bottom, right]
        top, left, bottom, right = predicted_bbox
        # Scale the bounding box coordinates back to the original image size
        adjusted_top = top * scale_y * target_size[1]
        adjusted_left = left * scale_x * target_size[1]
        adjusted_bottom = bottom * scale_y * target_size[1]
        adjusted_right = right * scale_x * target_size[1]

        return [adjusted_top, adjusted_left, adjusted_bottom, adjusted_right]

    # Generate test set annotations, but in `args.logdir` to allow parallel execution.
    os.makedirs(args.logdir, exist_ok=True)
    with open(os.path.join(args.logdir, "svhn_competition.txt"), "w", encoding="utf-8") as predictions_file:
        # TODO: Predict the digits and their bounding boxes on the test set.
        # Assume that for a single test image we get
        # - `predicted_classes`: a 1D array with the predicted digits,
        # - `predicted_bboxes`: a [len(predicted_classes), 4] array with bboxes;
        predictions = model.predict(images_test)
        num_predictions = predictions['digit_classification'].shape[0]
        for i in range(num_predictions):
            predicted_classes = predictions['digit_classification'][i]
            predicted_boxes = predictions['bbox_regression'][i]
            output = []
            for label, bbox in zip(predicted_classes, predicted_boxes):
                bbox = adjust_predicted_bbox(bbox, svhn.test[i]['image'].shape[:2])
                class_ = np.argmax(label)
                if class_ != 10:
                    output.extend([np.argmax(label)] + list(bbox))
            print(*output, file=predictions_file)


if __name__ == "__main__":
    args = parser.parse_args([] if "__file__" not in globals() else None)
    main(args)
