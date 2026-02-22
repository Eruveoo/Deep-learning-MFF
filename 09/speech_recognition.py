# teammates
# b63da12e-023e-11eb-9574-ea7484399335
# 30e9216c-30fd-4043-94d0-fd08f799e1d1
# 39719b5f-7f58-44e5-942f-77d3d8d4c12e

#!/usr/bin/env python3
import argparse
import datetime
import os
import re

import numpy as np
import torch
import torchaudio.models.decoder
import torchmetrics

from common_voice_cs import CommonVoiceCs

# TODO: Define reasonable defaults and optionally more parameters.
# Also, you can set the number of threads to 0 to use all your CPU cores.
parser = argparse.ArgumentParser()
parser.add_argument("--batch_size", default=20, type=int, help="Batch size.")
parser.add_argument("--epochs", default=16, type=int, help="Number of epochs.")
parser.add_argument("--seed", default=42, type=int, help="Random seed.")
parser.add_argument("--threads", default=1, type=int, help="Maximum number of threads to use.")
parser.add_argument("--rnn", default="LSTM", choices=["LSTM", "GRU"], help="RNN layer type.")
parser.add_argument("--rnn_dim", default=600, type=int, help="RNN layer dimension.")
parser.add_argument("--hidden_size", default=600, type=int, help="Size of the hidden layer.")


class TrainableModule(torch.nn.Module):
    """A simple Keras-like module for training with raw PyTorch.

    The module provides fit/evaluate/predict methods, computes loss and metrics,
    and generates both TensorBoard and console logs. By default, it uses GPU
    if available, and CPU otherwise. Additionally, it offers a Keras-like
    initialization of the weights.

    The current implementation supports models with either single input or
    a tuple of inputs; however, only one output is currently supported.
    """
    from torch.utils.tensorboard import SummaryWriter as _SummaryWriter
    from time import time as _time
    from tqdm import tqdm as _tqdm

    def configure(self, *, optimizer=None, schedule=None, loss=None, metrics={}, logdir=None, device="auto"):
        """Configure the module process.

        - `optimizer` is the optimizer to use for training;
        - `schedule` is an optional learning rate scheduler used after every batch;
        - `loss` is the loss function to minimize;
        - `metrics` is a dictionary of additional metrics to compute;
        - `logdir` is an optional directory where TensorBoard logs should be written;
        - `device` is the device to use; when "auto", `cuda` is used when available, `cpu` otherwise.
        """
        self.optimizer = optimizer
        self.schedule = schedule
        self.loss, self.loss_metric = loss, torchmetrics.MeanMetric()
        self.metrics = torchmetrics.MetricCollection(metrics)
        self.logdir, self._writers = logdir, {}
        self.device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device)
        self.to(self.device)

    def load_weights(self, path, device="auto"):
        """Load the model weights from the given path."""
        self.device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device)
        self.load_state_dict(torch.load(path, map_location=self.device))

    def save_weights(self, path):
        """Save the model weights to the given path."""
        state_dict = self.state_dict()
        torch.save(state_dict, path)

    def fit(self, dataloader, epochs, dev=None, callbacks=[], verbose=1):
        """Train the model on the given dataset.

        - `dataloader` is the training dataset, each element a pair of inputs and an output;
          the inputs can be either a single tensor or a tuple of tensors;
        - `dev` is an optional development dataset;
        - `epochs` is the number of epochs to train;
        - `callbacks` is a list of callbacks to call after each epoch with
          arguments `self`, `epoch`, and `logs`;
        - `verbose` controls the verbosity: 0 for silent, 1 for persistent progress bar,
          2 for a progress bar only when writing to a console.
        """
        for epoch in range(epochs):
            self.train()
            self.loss_metric.reset()
            self.metrics.reset()
            start = self._time()
            epoch_message = f"Epoch={epoch+1}/{epochs}"
            data_and_progress = self._tqdm(
                dataloader, epoch_message, unit="batch", leave=False, disable=None if verbose == 2 else not verbose)
            for xs, y in data_and_progress:
                xs, y = tuple(x.to(self.device) for x in (xs if isinstance(xs, tuple) else (xs,))), y.to(self.device)
                logs = self.train_step(xs, y)
                message = [epoch_message] + [f"{k}={v:.{0<abs(v)<2e-4 and '3g' or '4f'}}" for k, v in logs.items()]
                data_and_progress.set_description(" ".join(message), refresh=False)
            if dev is not None:
                logs |= {"dev_" + k: v for k, v in self.evaluate(dev, verbose=0).items()}
            for callback in callbacks:
                callback(self, epoch, logs)
            self.add_logs("train", {k: v for k, v in logs.items() if not k.startswith("dev_")}, epoch + 1)
            self.add_logs("dev", {k[4:]: v for k, v in logs.items() if k.startswith("dev_")}, epoch + 1)
            verbose and print(epoch_message, "{:.1f}s".format(self._time() - start),
                              *[f"{k}={v:.{0<abs(v)<2e-4 and '3g' or '4f'}}" for k, v in logs.items()])
        return logs

    def train_step(self, xs, y):
        """An overridable method performing a single training step.

        A dictionary with the loss and metrics should be returned."""
        self.zero_grad()
        y_pred = self.forward(*xs)
        loss = self.compute_loss(y_pred, y, *xs)
        loss.backward()
        with torch.no_grad():
            self.optimizer.step()
            self.schedule is not None and self.schedule.step()
            self.loss_metric.update(loss)
            return {"loss": self.loss_metric.compute()} \
                | ({"lr": self.schedule.get_last_lr()[0]} if self.schedule else {}) \
                | self.compute_metrics(y_pred, y, *xs, training=True)

    def compute_loss(self, y_pred, y, *xs):
        """Compute the loss of the model given the inputs, predictions, and target outputs."""
        return self.loss(y_pred, y)

    def compute_metrics(self, y_pred, y, *xs, training):
        """Compute and return metrics given the inputs, predictions, and target outputs."""
        self.metrics.update(y_pred, y)
        return self.metrics.compute()

    def evaluate(self, dataloader, verbose=1):
        """An evaluation of the model on the given dataset.

        - `dataloader` is the dataset to evaluate on, each element a pair of inputs
          and an output, the inputs either a single tensor or a tuple of tensors;
        - `verbose` controls the verbosity: 0 for silent, 1 for a single message."""
        self.eval()
        self.loss_metric.reset()
        self.metrics.reset()
        for xs, y in dataloader:
            xs, y = tuple(x.to(self.device) for x in (xs if isinstance(xs, tuple) else (xs,))), y.to(self.device)
            logs = self.test_step(xs, y)
        verbose and print("Evaluation", *[f"{k}={v:.{0<abs(v)<2e-4 and '3g' or '4f'}}" for k, v in logs.items()])
        return logs

    def test_step(self, xs, y):
        """An overridable method performing a single evaluation step.

        A dictionary with the loss and metrics should be returned."""
        with torch.no_grad():
            y_pred = self.forward(*xs)
            self.loss_metric.update(self.compute_loss(y_pred, y, *xs))
            return {"loss": self.loss_metric.compute()} | self.compute_metrics(y_pred, y, *xs, training=False)

    def predict(self, dataloader, as_numpy=True):
        """Compute predictions for the given dataset.

        - `dataloader` is the dataset to predict on, each element either
          directly the input or a tuple whose first element is the input;
          the input can be either a single tensor or a tuple of tensors;
        - `as_numpy` is a flag controlling whether the output should be
          converted to a numpy array or kept as a PyTorch tensor.

        The method returns a Python list whose elements are predictions
        of the individual examples. Note that if the input was padded, so
        will be the predictions, which will then need to be trimmed."""
        self.eval()
        predictions = []
        for batch in dataloader:
            xs = batch[0] if isinstance(batch, tuple) else batch
            xs = tuple(x.to(self.device) for x in (xs if isinstance(xs, tuple) else (xs,)))
            predictions.extend(self.predict_step(xs, as_numpy=as_numpy))
        return predictions

    def predict_step(self, xs, as_numpy=True):
        """An overridable method performing a single prediction step."""
        with torch.no_grad():
            batch = self.forward(*xs)
            return batch.numpy(force=True) if as_numpy else batch

    def writer(self, writer):
        """Possibly create and return a TensorBoard writer for the given name."""
        if writer not in self._writers:
            self._writers[writer] = self._SummaryWriter(os.path.join(self.logdir, writer))
        return self._writers[writer]

    def add_logs(self, writer, logs, step):
        """Log the given dictionary to TensorBoard with a given name and step number."""
        if logs and self.logdir:
            for key, value in logs.items():
                self.writer(writer).add_scalar(key, value, step)
            self.writer(writer).flush()

    @staticmethod
    def keras_init(module):
        """Initialize weights using the Keras defaults."""
        if isinstance(module, (torch.nn.Linear, torch.nn.Conv1d, torch.nn.Conv2d, torch.nn.Conv3d,
                               torch.nn.ConvTranspose1d, torch.nn.ConvTranspose2d, torch.nn.ConvTranspose3d)):
            torch.nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        if isinstance(module, (torch.nn.Embedding, torch.nn.EmbeddingBag)):
            torch.nn.init.uniform_(module.weight, -0.05, 0.05)
        if isinstance(module, (torch.nn.RNNBase, torch.nn.RNNCellBase)):
            for name, parameter in module.named_parameters():
                "weight_ih" in name and torch.nn.init.xavier_uniform_(parameter)
                "weight_hh" in name and torch.nn.init.orthogonal_(parameter)
                "bias" in name and torch.nn.init.zeros_(parameter)
                if "bias" in name and isinstance(module, (torch.nn.LSTM, torch.nn.LSTMCell)):
                    parameter.data[module.hidden_size:module.hidden_size * 2] = 1


class Model(TrainableModule):
    def __init__(self, args: argparse.Namespace, train: CommonVoiceCs.Dataset) -> None:
        super().__init__()
        # TODO: Define the model.
        self.args = args
        self.hidden_size = args.hidden_size
        self.num_classes = len(CommonVoiceCs.LETTERS) + 1

        # GRU network
        self.lstm = torch.nn.LSTM(input_size=13, num_layers=4,
                          hidden_size=args.rnn_dim,
                          batch_first=True,
                          bidirectional=True)

        self.dropout = torch.nn.Dropout(p=0.3)

        # Output layer to transform GRU output to class logits
        self.fc = torch.nn.Linear(self.hidden_size, self.num_classes)

        # Initialize weights
        self.apply(self.keras_init)

    def forward(self, x):
        # TODO: Compute the output of the model.
        # Calculate non-zero lengths for variable-length sequence handling
        # Create a mask where true indicates non-zero vectors
        non_zero_mask = x.sum(dim=2) != 0  # Sum over the feature dimension, check for non-zero
        lengths = non_zero_mask.sum(dim=1).cpu()  # Sum over the sequence length dimension to count non-zero vectors

        #print(f'Lengths Tensor Shape: {lengths.shape}')  # Should print the shape of [batch_size]

        # Pack the batch of sequences
        packed_input = torch.nn.utils.rnn.pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False)

        # Run the GRU over the packed batch
        packed_output, _ = self.lstm(packed_input)

        # Unpack the sequence
        output, _ = torch.nn.utils.rnn.pad_packed_sequence(packed_output, batch_first=True)

        hidden = output[:, :, :args.rnn_dim] + output[:, :, args.rnn_dim:]

        hidden = self.dropout(hidden)

        # Apply the fully connected layer
        logits = self.fc(hidden)

        return logits

    def compute_loss(self, y_pred: torch.Tensor, y_true: torch.Tensor, x_before) -> torch.Tensor:
        # TODO: Compute the loss, most likely using the `torch.nn.CTCLoss` class.
        # Convert logits to log probabilities
        y_pred = torch.nn.functional.log_softmax(y_pred, dim=2)
        y_pred = y_pred.permute(1, 0, 2)

        # Calculate sequence lengths excluding padding in inputs (x_before) and targets (y_true)
        input_lengths = (x_before.sum(dim=2) != 0).sum(dim=1).cpu()
        target_lengths = (y_true != 9999).sum(dim=1)

        # Calculate loss
        ctc_loss = torch.nn.CTCLoss(blank=0, reduction='mean', zero_infinity=True)
        loss = ctc_loss(y_pred, y_true, input_lengths, target_lengths)
        return loss

    def ctc_decoding(self, y_pred: torch.Tensor, input_lengths: torch.Tensor) -> list[torch.Tensor]:
        # TODO: Compute predictions, either using manual CTC decoding, or you
        # can use:
        # - `torchaudio.models.decoder.ctc_decoder`, which is CPU-based decoding with
        #   rich functionality;
        # - `torchaudio.models.decoder.cuda_ctc_decoder`, which is faster GPU-based
        #   decoder with limited functionality.
        y_pred = torch.nn.functional.log_softmax(y_pred, dim=2)
        y_pred = y_pred.to('cuda')
        input_lengths = input_lengths.to('cuda').type(torch.int32)  # Convert to torch.int32

        # Define the tokens (assuming '0' is the blank token as before)
        tokens = ['0'] + CommonVoiceCs.LETTERS

        # Initialize the CUDA CTC decoder with the specified tokens
        # Note that cuda_ctc_decoder has parameters like beam_size and blank_skip_threshold
        decoder = torchaudio.models.decoder.cuda_ctc_decoder(
            tokens=tokens,
        )

        # Perform decoding on the GPU
        decoded_output = decoder(y_pred, input_lengths)
        return decoded_output

    def indices_to_tokens(self, indices):
        # Assuming the first token '0' is a blank and should not be decoded to a character
        token_list = ['0'] + CommonVoiceCs.LETTERS
        return [token_list[i] for i in indices]

    def compute_metrics(
        self, y_pred: torch.Tensor, y_true: torch.Tensor, x_before, training: bool
    ) -> dict[str, torch.Tensor]:
        # TODO: Compute predictions using the `ctc_decoding`. Consider computing it
        # only when `training==False` to speed up training.
        if not training:
            input_lengths = (x_before.sum(dim=2) != 0).sum(dim=1).cpu()

            # Decoding the output
            predictions = self.ctc_decoding(y_pred, input_lengths)
            # Convert y_true from indices to tokens and remove padding zeros
            target_lengths = (y_true != 9999).sum(dim=1)
            y_true_tokens = [self.indices_to_tokens(seq[:length]) for seq, length in zip(y_true, target_lengths)]


            #predicted_str = ''.join(predictions[0][0].words)
            #true_str = ''.join(y_true_tokens[0])

            #print('\nPredicted:', predicted_str, 'True:', true_str)

            # Extract only the words from predictions
            predicted_words = [hypothesis[0].words for hypothesis in predictions]

            # Update the metrics
            self.metrics["edit_distance"].update(predicted_words, y_true_tokens)

        return {key: metric.compute() for key, metric in self.metrics.items()}

    def predict_step(self, xs, as_numpy=True):
        with torch.no_grad():
            # Perform constrained decoding.
            batch = self.ctc_decoding(self.forward(*xs), *xs)
            if as_numpy:
                batch = [example.numpy(force=True) for example in batch]
            return batch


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

    # Load the data.
    common_voice = CommonVoiceCs()

    def prepare_single_example(example):
        # TODO: Prepare a single example. The structure of the inputs then has to be reflected
        # in the `forward`, `compute_loss`, and `compute_metrics` methods; right now, there are
        # just `...` instead of the input arguments in the definition of the mentioned methods.
        #
        # Note that `CommonVoiceCs.LETTERS` contains neither padding nor blank symbols, so you
        # need to address it.
        # Extract MFCC features directly from the example
        mfcc_features = example['mfccs']

        # Get the transcription and process it
        transcription = example['sentence'].lower().strip()

        letters = CommonVoiceCs.LETTERS
        letter_to_index = {letter: i + 1 for i, letter in
                           enumerate(letters)}  # Mapping characters to indices, starting from 1

        # Encode the transcription into a sequence of indices
        target_indices = [letter_to_index[char] for char in transcription if char in letter_to_index]

        # Convert lists to tensors
        target_indices_tensor = torch.tensor(target_indices, dtype=torch.long)

        return mfcc_features, target_indices_tensor

    train = common_voice.train.transform(prepare_single_example)
    dev = common_voice.dev.transform(prepare_single_example)
    test = common_voice.test.transform(prepare_single_example)

    def prepare_batch(data):
        # TODO: Construct a single batch from a list of individual examples.

        audios, labels = zip(*data)
        # Convert list of arrays or tensors to list of tensors
        audios = [audio.clone().detach() if isinstance(audio, torch.Tensor) else torch.tensor(audio) for audio in
                  audios]
        labels = [label.clone().detach() if isinstance(label, torch.Tensor) else torch.tensor(label) for label in
                  labels]

        padded_audios = torch.nn.utils.rnn.pad_sequence(audios, batch_first=True, padding_value=0)
        padded_labels = torch.nn.utils.rnn.pad_sequence(labels, batch_first=True, padding_value=9999)

        return padded_audios, padded_labels

    train = torch.utils.data.DataLoader(train, batch_size=args.batch_size, collate_fn=prepare_batch, shuffle=True)
    dev = torch.utils.data.DataLoader(dev, batch_size=args.batch_size, collate_fn=prepare_batch)

    # TODO: Create the model and train it
    model = Model(args, train)

    # Define the optimizer
    optimizer = torch.optim.Adam(model.parameters())

    # Define the metrics
    edit_distance_metric = CommonVoiceCs.EditDistanceMetric()

    # Configure the model
    model.configure(
        optimizer=optimizer,
        metrics={"edit_distance": edit_distance_metric},
        logdir=args.logdir
    )

    model.fit(train, dev=dev, epochs=args.epochs)

    # Generate test set annotations, but in `args.logdir` to allow parallel execution.
    os.makedirs(args.logdir, exist_ok=True)
    with open(os.path.join(args.logdir, "speech_recognition.txt"), "w", encoding="utf-8") as predictions_file:
        # TODO: Predict the CommonVoice sentences.
        predictions = []
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.to(device)
        for example in common_voice.test._data:
            mfccs = example['mfccs'].unsqueeze(0).to(device)  # Adding .to(device)
            prediction = model.forward(mfccs)
            input_lengths = (mfccs.sum(dim=2) != 0).sum(dim=1).cpu()

            # Decoding the output
            prediction = model.ctc_decoding(prediction, input_lengths)
            predictions.append(prediction[0][0].words)

        for sentence in predictions:
            print("".join(char for char in sentence), file=predictions_file)


if __name__ == "__main__":
    args = parser.parse_args([] if "__file__" not in globals() else None)
    main(args)
