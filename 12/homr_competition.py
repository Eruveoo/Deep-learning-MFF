# teammates
# b63da12e-023e-11eb-9574-ea7484399335
# 30e9216c-30fd-4043-94d0-fd08f799e1d1

#!/usr/bin/env python3
import argparse
import datetime
import os
import re

import numpy as np
import torch
import torchvision
import torchaudio.models.decoder

from homr_dataset import HOMRDataset
from trainable_module import TrainableModule

# TODO: Define reasonable defaults and optionally more parameters.
# Also, you can set the number of threads to 0 to use all your CPU cores.
parser = argparse.ArgumentParser()
parser.add_argument("--batch_size", default=16, type=int, help="Batch size.")
parser.add_argument("--epochs", default=50, type=int, help="Number of epochs.")
parser.add_argument("--seed", default=42, type=int, help="Random seed.")
parser.add_argument("--threads", default=1, type=int, help="Maximum number of threads to use.")


class OMRModel(TrainableModule):

    def __init__(self, batch_size, homr, num_classes, hidden_size=256, target_height=70, target_width=1150):
        super(OMRModel, self).__init__()
        self.target_width = target_width
        self.batch_size = batch_size
        self.homr = homr
        # Define the CNN
        self.cnn = torch.nn.Sequential(
            torch.nn.Conv2d(1, 32, kernel_size=3, stride=1, padding=2),
            torch.nn.ReLU(),
            torch.nn.BatchNorm2d(32),
            torch.nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=2),
            torch.nn.ReLU(),
            torch.nn.BatchNorm2d(32),
            torch.nn.MaxPool2d(kernel_size=2),
            torch.nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=2),
            torch.nn.ReLU(),
            torch.nn.BatchNorm2d(64),
            torch.nn.MaxPool2d(kernel_size=2),
            torch.nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            torch.nn.ReLU(),
            torch.nn.BatchNorm2d(128),
            torch.nn.MaxPool2d(kernel_size=2),
            torch.nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1),
            torch.nn.ReLU(),
            torch.nn.BatchNorm2d(256),
            torch.nn.MaxPool2d(kernel_size=2),
        )

        # Calculate the flattened size after the final maxpooling layer
        with torch.no_grad():
            dummy_x = torch.zeros(1, 1, target_height, target_width)
            dummy_features = self.cnn(dummy_x)
            self.feature_height = dummy_features.size(2)
            self.seq_length = dummy_features.size(3)
            self.num_features_per_timestep = dummy_features.size(1) * self.feature_height

        # Define the RNN
        self.rnn = torch.nn.LSTM(
            input_size=self.num_features_per_timestep,
            hidden_size=hidden_size,
            bidirectional=True,
            num_layers=2,
            batch_first=True,
            dropout=0.5
        )

        # Define the output layer
        self.fc = torch.nn.Linear(hidden_size * 2, num_classes)

    def forward(self, x):
        x = x.type(torch.float32)
        features = self.cnn(x)
        features = features.permute(0, 3, 1, 2)
        features = features.flatten(start_dim=2)
        output, _ = self.rnn(features)
        output = self.fc(output)
        return output

    def compute_loss(self, y_pred: torch.Tensor, y_true: torch.Tensor, x_before) -> torch.Tensor:
        # Convert logits to log probabilities
        y_pred = torch.nn.functional.log_softmax(y_pred, dim=2)
        y_pred = y_pred.permute(1, 0, 2)

        input_lengths = torch.full((x_before.shape[0],), self.seq_length, dtype=torch.long)

        target_lengths = (y_true != 0).sum(dim=1)

        # Calculate loss
        ctc_loss = torch.nn.CTCLoss(blank=0, reduction='mean', zero_infinity=True)
        loss = ctc_loss(y_pred, y_true, input_lengths, target_lengths)
        return loss

    def ctc_decoding(self, y_pred: torch.Tensor, input_lengths: torch.Tensor) -> list[torch.Tensor]:
        y_pred = torch.nn.functional.log_softmax(y_pred, dim=2)
        y_pred = y_pred.to('cuda')
        input_lengths = input_lengths.to('cuda').type(torch.int32)  # Convert to torch.int32

        # Define the tokens (assuming '0' is the blank token as before)
        tokens = self.homr.MARKS

        # Initialize the CUDA CTC decoder with the specified tokens
        # Note that cuda_ctc_decoder has parameters like beam_size and blank_skip_threshold
        decoder = torchaudio.models.decoder.cuda_ctc_decoder(
            tokens=tokens
        )

        # Perform decoding on the GPU
        decoded_output = decoder(y_pred, input_lengths)
        return decoded_output

    def indices_to_tokens(self, indices):
        # Assuming the first token '0' is a blank and should not be decoded to a character
        token_list = self.homr.MARKS
        return [token_list[i] for i in indices]

    def compute_metrics(
        self, y_pred: torch.Tensor, y_true: torch.Tensor, x_before, training: bool
    ) -> dict[str, torch.Tensor]:

        input_lengths = torch.full((self.batch_size,), self.seq_length, dtype=torch.long).cpu()

        # Decoding the output
        predictions = self.ctc_decoding(y_pred, input_lengths)
        # Convert y_true from indices to tokens and remove padding zeros
        target_lengths = (y_true != 0).sum(dim=1)
        y_true_tokens = [self.indices_to_tokens(seq[:length]) for seq, length in zip(y_true, target_lengths)]


        predicted_str = ''.join(predictions[0][0].words)
        true_str = ''.join(y_true_tokens[0])

        log = False
        if log is True:
            print('\nPredicted:', predicted_str)
            print('     True:', true_str)

        # Extract only the words from predictions
        predicted_words = [hypothesis[0].words for hypothesis in predictions]

        # Update the metrics
        self.metrics["edit_distance"].update(predicted_words, y_true_tokens)

        return {key: metric.compute() for key, metric in self.metrics.items()}


def main(args: argparse.Namespace) -> None:
    # Set the random seed and the number of threads.
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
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
    # - "image", a `[HEIGHT, WIDTH, 1]` tensor of `torch.uint8` values in [0-255] range,
    # - "marks", a `[num_marks]` tensor with indices of marks on the image.
    homr = HOMRDataset(decode_on_demand=True)

    max_width = 0
    min_width = float('inf')
    max_height = 0
    min_height = float('inf')
    total_height = 0
    count = 0
    min_marks = float('inf')
    max_marks = 0
    total_marks = 0

    for example in homr.train:
        image = example['image']
        marks = example['marks']
        height, width, _ = image.shape

        # Update max and min values
        if width > max_width:
            max_width = width
        if width < min_width:
            min_width = width
        if height > max_height:
            max_height = height
        if height < min_height:
            min_height = height

        number_of_marks = len(marks)
        if number_of_marks < min_marks:
            min_marks = number_of_marks
        if number_of_marks > max_marks:
            max_marks = number_of_marks
        total_marks += number_of_marks

        # Sum heights for average calculation
        total_height += height
        count += 1

    average_height = total_height / count if count != 0 else 0
    average_marks = total_marks / count if count != 0 else 0

    print(f"Max Width: {max_width}")
    print(f"Min Width: {min_width}")
    print(f"Max Height: {max_height}")
    print(f"Min Height: {min_height}")
    print(f"Average Height: {average_height}")
    print(f"Max Marks: {max_marks}")
    print(f"Min Marks: {min_marks}")
    print(f"Average Marks: {average_marks}")

    target_height = 70
    max_width = 1150

    def prepare_single_example(example, target_height=target_height):
        # Assume 'example' is a dict with keys 'image' and 'tags'
        image = example['image']
        tags = example['marks']

        # Ensure the tensor is in the format (C, H, W)
        if image.shape[2] == 1:  # Assuming the last dimension is channels
            image = image.permute(2, 0, 1)  # Change to (C, H, W)

        # Calculate the new width to maintain the aspect ratio
        original_height = image.shape[1]
        original_width = image.shape[2]
        aspect_ratio = original_width / original_height
        target_width = int(target_height * aspect_ratio)

        # Resize the image to have a consistent height, adjusting width proportionally
        resize_transform = torchvision.transforms.Resize((target_height, target_width))
        image = resize_transform(image)

        # Check if image tensor and normalize
        if image.dtype == torch.float32:  # after conversion to float
            normalize = torchvision.transforms.Normalize(mean=[0.5], std=[0.5])
            image = normalize(image)  # Apply normalization directly to the image tensor

        # Convert tags to tensor
        tags_tensor = torch.tensor(tags, dtype=torch.long)

        image = image.squeeze(0)

        return image, tags_tensor

    total_max_width = 0

    def prepare_batch(data, total_max_width=total_max_width):
        images, tags = zip(*data)
        # Pad images to have the same width
        padded_images = [torch.nn.functional.pad(img, (0, max_width - img.shape[1])) for img in images]
        images = torch.stack([img.unsqueeze(0) for img in padded_images])  # Add channel dimension back for stacking

        tags = torch.nn.utils.rnn.pad_sequence(tags, batch_first=True, padding_value=0)  # Padding tags

        return images, tags

    train = homr.train.transform(prepare_single_example)
    dev = homr.dev.transform(prepare_single_example)

    train = torch.utils.data.DataLoader(train, batch_size=args.batch_size, collate_fn=prepare_batch, shuffle=True)
    dev = torch.utils.data.DataLoader(dev, batch_size=args.batch_size, collate_fn=prepare_batch)

    # TODO: Create the model and train it
    model = OMRModel(args.batch_size, homr, num_classes=len(homr.MARKS))

    # Define the optimizer
    optimizer = torch.optim.Adam(model.parameters())

    # Define the metrics
    edit_distance_metric = homr.EditDistanceMetric()

    # Configure the model
    model.configure(
        optimizer=optimizer,
        metrics={"edit_distance": edit_distance_metric},
        logdir=args.logdir
    )

    model.fit(train, dev=dev, epochs=args.epochs)

    # Generate test set annotations, but in `args.logdir` to allow parallel execution.
    os.makedirs(args.logdir, exist_ok=True)
    with open("homr_competition.txt", "w", encoding="utf-8") as predictions_file:
        # TODO: Predict the sequences of recognized marks.
        predictions = []
        for example in homr.test:
            image = example['image']
            if image.shape[2] == 1:
                image = image.permute(2, 0, 1)  # Change to (C, H, W)

            # Calculate the new width to maintain the aspect ratio
            original_height = image.shape[1]
            original_width = image.shape[2]
            aspect_ratio = original_width / original_height
            target_width = int(target_height * aspect_ratio)

            # Resize the image to have a consistent height, adjusting width proportionally
            resize_transform = torchvision.transforms.Resize((target_height, target_width))
            image = resize_transform(image)

            # Check if image tensor and normalize
            if image.dtype == torch.float32:  # after conversion to float
                normalize = torchvision.transforms.Normalize(mean=[0.5], std=[0.5])
                image = normalize(image)  # Apply normalization directly to the image tensor

            image = image.squeeze(0)

            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            image = image.to(device)

            # Padding the image
            padded_images = [torch.nn.functional.pad(image, (0, max_width - image.shape[1]))]

            # Stack the images and move them to the device
            images = torch.stack([img.unsqueeze(0) for img in padded_images]).to(device)

            # Forward pass
            output = model.forward(images)

            # Generate input_lengths tensor
            input_lengths = torch.full((model.batch_size,), model.seq_length, dtype=torch.long).cpu()

            # Decode predictions
            predictions_ = model.ctc_decoding(output, input_lengths)

            prediction = [word for word in predictions_[0][0].words]

            # Append predictions
            predictions.append(prediction)

        for sequence in predictions:
            print(" ".join(mark for mark in sequence), file=predictions_file)


if __name__ == "__main__":
    main(parser.parse_args([] if "__file__" not in globals() else None))
