# teammates
# b63da12e-023e-11eb-9574-ea7484399335
# 30e9216c-30fd-4043-94d0-fd08f799e1d1

#!/usr/bin/env python3
import argparse
import datetime
import os
import re
from typing import Any, Sequence

import numpy as np
import torch
import torchaudio
import torchmetrics

from morpho_dataset import MorphoDataset

parser = argparse.ArgumentParser()
# These arguments will be set appropriately by ReCodEx, even if you change them.
parser.add_argument("--batch_size", default=10, type=int, help="Batch size.")
parser.add_argument("--epochs", default=5, type=int, help="Number of epochs.")
parser.add_argument("--max_sentences", default=None, type=int, help="Maximum number of sentences to load.")
parser.add_argument("--recodex", default=False, action="store_true", help="Evaluation in ReCodEx.")
parser.add_argument("--rnn", default="LSTM", choices=["LSTM", "GRU"], help="RNN layer type.")
parser.add_argument("--rnn_dim", default=64, type=int, help="RNN layer dimension.")
parser.add_argument("--seed", default=42, type=int, help="Random seed.")
parser.add_argument("--threads", default=1, type=int, help="Maximum number of threads to use.")
parser.add_argument("--we_dim", default=128, type=int, help="Word embedding dimension.")
# If you add more arguments, ReCodEx will keep them with your default values.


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


# Torchmetric for computing mean edit distance, taken from `common_voice_cs`.
class EditDistanceMetric(torchmetrics.MeanMetric):
    def __init__(self, ignore_index: int | None = None):
        super().__init__()
        self._ignore_index = ignore_index

    def update(self, y_preds: Sequence[Sequence[Any]], y_trues: Sequence[Sequence[Any]]) -> None:
        edit_distances = []
        for y_pred, y_true in zip(y_preds, y_trues):
            if self._ignore_index is not None:
                y_true = [y for y in y_true if y != self._ignore_index]
                y_pred = [y for y in y_pred if y != self._ignore_index]
            edit_distances.append(torchaudio.functional.edit_distance(y_pred, y_true) / (len(y_true) or 1))
        return super().update(edit_distances)


class Model(TrainableModule):
    def __init__(self, args: argparse.Namespace, train: MorphoDataset.Dataset) -> None:
        super().__init__()
        # Create all needed layers.
        # TODO(tagger_we): Create a `torch.nn.Embedding` layer, embedding the form ids
        # from `train.forms.word_vocab` to dimensionality `args.we_dim`.
        self._word_embedding = torch.nn.Embedding(num_embeddings=len(train.forms.word_vocab), embedding_dim=args.we_dim)

        self.rnn_dim = args.rnn_dim
        # TODO(tagger_we): Create an RNN layer, either `torch.nn.LSTM` or `torch.nn.GRU` depending
        # on `args.rnn`. The layer should be bidirectional (`bidirectional=True`), summing
        # the outputs of forward and backward directions. The layer processes the word
        # embeddings generated by the `self._word_embedding` layer and produces output
        # of dimensionality `args.rnn_dim`. Finally, pass `batch_first=True` to the constructor.
        if args.rnn == "LSTM":
            rnn_class = torch.nn.LSTM
        elif args.rnn == "GRU":
            rnn_class = torch.nn.GRU
        else:
            raise ValueError("Unsupported RNN type")
        self._word_rnn = rnn_class(input_size=args.we_dim, hidden_size=args.rnn_dim,
                                   bidirectional=True, batch_first=True)

        # TODO(tagger_we): Create an output linear layer (`torch.nn.Linear`) processing the RNN output,
        # producing logits for tag prediction; `train.tags.word_vocab` is the tag vocabulary.
        num_tags = len(train.tags.word_vocab)
        self._output_layer = torch.nn.Linear(in_features=args.rnn_dim, out_features=num_tags)

        # Initialize the layers using the Keras-inspired initialization. You can try
        # removing this line to see how much worse the default PyTorch initialization is.
        self.apply(self.keras_init)

    def forward(self, form_ids: torch.Tensor) -> torch.Tensor:
        # TODO(tagger_we): Start by embedding the `form_ids` using the word embedding layer.
        hidden = self._word_embedding(form_ids)

        # TODO(tagger_we): Process the embedded forms through the RNN layer. Because the sentences
        # have different length, you have to use `torch.nn.utils.rnn.pack_padded_sequence`
        # to construct a variable-length `PackedSequence` from the input. You need to compute
        # the length of each sentence in the batch (by counting non-`MorphoDataset.PAD` tokens);
        # note that these lengths must be on CPU, so you might need to use the `.cpu()` method.
        # Finally, also pass `batch_first=True` and `enforce_sorted=False` to the call.
        lengths = (form_ids != MorphoDataset.PAD).sum(dim=1).cpu()

        packed = torch.nn.utils.rnn.pack_padded_sequence(hidden, lengths,
                                                         batch_first=True, enforce_sorted=False)

        # Pass the `PackedSequence` through the RNN.
        hidden, _ = self._word_rnn(packed)

        # TODO(tagger_we): Unpack the RNN output using the `torch.nn.utils.rnn.pad_packed_sequence` with
        # `batch_first=True` argument. Then sum the outputs of forward and backward directions.
        hidden, _ = torch.nn.utils.rnn.pad_packed_sequence(hidden, batch_first=True)
        hidden = hidden[:, :, :self.rnn_dim] + hidden[:, :, self.rnn_dim:]

        # TODO(tagger_we): Pass the RNN output through the output layer. Such an output has a shape
        # `[batch_size, sequence_length, num_tags]`, but the loss and the metric expect
        # the `num_tags` dimension to be in front (`[batch_size, num_tags, sequence_length]`),
        # so you need to reorder the dimension.
        hidden = self._output_layer(hidden)

        return hidden

    def compute_loss(self, y_pred: torch.Tensor, y_true: torch.Tensor, form_ids: torch.Tensor) -> torch.Tensor:
        # TODO: Compute the loss as the negative log-likelihood of the gold data `y_true`.
        # The computation must process the whole batch at once.
        # - Start by computing the log probabilities of the predictions using the `log_softmax` method.
        # - Compute the alphas according to the CTC algorithm.
        # - Then, you need to take the appropriate alpha for every batch example (using the corresponding
        #   lengths of `y_pred` and also `y_true`) and compute the loss from it.
        # - The losses of the individual examples should be divided by the length of the
        #   target sequence (excluding padding; use 1 if the target sequence is empty).
        #   - This is because we want to compute averages per logit; the `torch.nn.CTCLoss` does
        #     exactly the same when `reduction="mean"` (the default) is used.
        # - Finally, return the mean of the resulting losses.
        #
        # Several comments:
        # - You can add numbers represented in log space using `torch.logsumexp`/`torch.logaddexp`.
        # - With a slight abuse of notation, use `MorphoDataset.PAD` as the blank label in the CTC algorithm
        #   because `MorphoDataset.PAD` is never a valid output tag.
        # - During the computation, I use `-1e9` as the representation of negative infinity; using
        #   `-torch.inf` did not work for me because some operations were not well defined.
        # - During the loss computation, in some cases the target sequence cannot be produced at all.
        #   In that case return 0 as the loss (the same behaviour as passing `zero_infinity=True`
        #   to `torch.nn.CTCLoss`).
        # - During development, you can compare your outputs to the outputs of `torch.nn.CTCLoss`
        #   (with `reduction="none"` you can compare individual batch examples; in that case,
        #   the normalization by the target sequence lengths is not performed).  However, in ReCodEx,
        #   `torch.nn.CTCLoss` is not available.

        log_probs = torch.nn.functional.log_softmax(y_pred, dim=2)
        B, T, C = log_probs.shape
        input_length = (form_ids != MorphoDataset.PAD).sum(dim=1)
        target_lengths_pre = (y_true != MorphoDataset.PAD).sum(dim=1)
        # Replace zeros with ones to prevent division by zero errors
        target_lengths = torch.clamp(target_lengths_pre, min=1)

        M = target_lengths.max()
        log_alpha_minus = log_probs.new_full((B, M + 1, T), -1e9)
        log_alpha_star = log_alpha_minus.clone()

        log_alpha_minus[:, 0, 0] = log_probs[:, 0, MorphoDataset.PAD]
        batch_indices = torch.arange(B, device=log_probs.device)
        log_alpha_star[:, 1, 0] = log_probs[batch_indices, 0, y_true[batch_indices, 0]]

        precomputed_masks = [(y_true[:, s - 1] != y_true[:, s - 2]) for s in range(2, M + 1)]

        for t in range(1, T):
            # Vectorized operations for log_alpha_minus
            combined_tensor = torch.stack([log_alpha_minus[:, :, t - 1], log_alpha_star[:, :, t - 1]], dim=0)
            log_alpha_minus[:, :, t] = log_probs[:, t, MorphoDataset.PAD].unsqueeze(1) + torch.logsumexp(
                combined_tensor, dim=0)

            # Updating log_alpha_star with precomputed conditions
            tensors_to_stack = [log_alpha_star[:, 1:, t - 1], log_alpha_minus[:, :-1, t - 1]]

            # Loop through states to append conditional tensors
            tensors_to_stack_1 = []
            for s in range(1, M + 1):
                if s == 1:
                    tensor = torch.full((B,), -1e9)
                    tensors_to_stack_1.append(tensor)
                if s > 1:  # Since s starts from 1 and masks from 0
                    mask = precomputed_masks[s - 2]
                    conditional_tensor = torch.where(
                        mask,
                        log_alpha_star[:, s - 1, t - 1],
                        torch.tensor(-1e9, device=log_alpha_star.device)
                    )

                    tensors_to_stack_1.append(conditional_tensor)
            matrix_tensor = torch.stack(tensors_to_stack_1, dim=1)
            tensors_to_stack.append(matrix_tensor)
            combined_tensor = torch.stack(tensors_to_stack, dim=0)
            tensor = torch.full((B, M), -1e9)
            for j in range(M):
                tensor[:, j] = log_probs[torch.arange(B), t, y_true[torch.arange(B), j]]
            log_alpha_star[:, 1:, t] = torch.logsumexp(combined_tensor, dim=0) + tensor

        # Extract the final log probabilities
        last_indices = input_length - 1
        log_alpha_star_end = log_alpha_star[batch_indices, target_lengths_pre, last_indices]
        log_alpha_minus_end = log_alpha_minus[batch_indices, target_lengths_pre, last_indices]

        # Calculate the loss
        losses = torch.zeros((B,), device=log_probs.device)
        mask1 = (log_alpha_star_end == -1e9) & (log_alpha_minus_end == -1e9)
        combined_tensor = torch.stack([log_alpha_star_end[~mask1], log_alpha_minus_end[~mask1]], dim=1)
        loss = -torch.logsumexp(combined_tensor, dim=1)
        losses[~mask1] = loss / target_lengths[~mask1].float()

        # Return the mean loss
        mean_loss = losses.mean()
        return mean_loss


    def ctc_decoding(self, logits: torch.Tensor, form_ids: torch.Tensor) -> list[torch.Tensor]:
        # TODO: Implement greedy CTC decoding algorithm. The result should be a list of
        # decoded tag sequences, each sequence (batch example) with appropriate length
        # (i.e., at this point we do not pad the predictions in the batch to the same length).
        #
        # The greedy algorithm should, for every batch example:
        # - consider only the predictions corresponding to valid forms (i.e., not the padding ones);
        # - compute the most probable extended label for every one of them;
        # - remove repeated labels;
        # - finally remove the blank labels (which are `MorphoDataset.PAD` in our case).
        log_probs = torch.nn.functional.log_softmax(logits, dim=2)
        _, indices = torch.max(log_probs,
                               dim=2)  # Get the index with the highest probability per timestep for each sequence in the batch

        # Remove consecutive duplicates
        diff = torch.diff(indices, dim=1)
        diff = torch.cat([torch.ones((indices.size(0), 1), dtype=torch.bool, device=indices.device), diff != 0], dim=1)
        filtered_indices = indices * diff  # Apply mask

        # Remove blanks and convert to list of tensors
        pad_value = MorphoDataset.PAD
        decoded_sequences = [seq[seq != pad_value] for seq in filtered_indices]

        return decoded_sequences


    def compute_metrics(
        self, y_pred: torch.Tensor, y_true: torch.Tensor, form_ids: torch.Tensor, training: bool
    ) -> dict[str, torch.Tensor]:
        # TODO: Compute predictions using the `ctc_decoding`.
        predictions = self.ctc_decoding(y_pred, form_ids)

        self.metrics["edit_distance"].update(predictions, y_true)
        return self.metrics.compute()

    def predict_step(self, xs, as_numpy=True):
        with torch.no_grad():
            # Perform constrained decoding.
            batch = self.ctc_decoding(self.forward(*xs), *xs)
            if as_numpy:
                batch = [example.numpy(force=True) for example in batch]
            return batch


def main(args: argparse.Namespace) -> dict[str, float]:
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

    # Load the data
    morpho = MorphoDataset("czech_cnec", max_sentences=args.max_sentences)

    # Create the model and train
    model = Model(args, morpho.train)

    def prepare_tagging_data(example):
        # TODO(tagger_we): Construct a single example, each consisting of the following pair:
        forms = example['forms']
        tags = example['tags']
        # - a PyTorch tensor of integer ids of input forms as input,
        # - a PyTorch tensor of integer tag ids as targets.
        # To create the ids, use `word_vocab` of `morpho.train.forms` and `morpho.train.tags`.
        # TODO: However, compared to tagger_we, keep only the tags starting with "B-"
        # in the target sequence.
        form_ids = torch.tensor([morpho.train.forms.word_vocab.index(form) for form in forms], dtype=torch.long)
        tag_ids = [morpho.train.tags.word_vocab.index(tag) for tag in tags if tag.startswith("B-")]
        tag_ids = torch.tensor(tag_ids, dtype=torch.long)
        return form_ids, tag_ids
    train = morpho.train.transform(prepare_tagging_data)
    dev = morpho.dev.transform(prepare_tagging_data)

    def prepare_batch(data):
        # Construct a single batch, where `data` is a list of examples
        # generated by `prepare_tagging_data`.
        form_ids, tag_ids = zip(*data)
        # TODO(tagger_we): Combine `form_ids` into a single tensor, padding shorter
        # sequences to length of the longest sequence in the batch with zeros
        # using `torch.nn.utils.rnn.pad_sequence` with `batch_first=True` argument.
        form_ids = torch.nn.utils.rnn.pad_sequence(form_ids, batch_first=True, padding_value=MorphoDataset.PAD)
        # TODO(tagger_we): Process `tag_ids` analogously to `form_ids`.
        tag_ids = torch.nn.utils.rnn.pad_sequence(tag_ids, batch_first=True, padding_value=MorphoDataset.PAD)
        return form_ids, tag_ids
    train = torch.utils.data.DataLoader(train, batch_size=args.batch_size, collate_fn=prepare_batch, shuffle=True)
    dev = torch.utils.data.DataLoader(dev, batch_size=args.batch_size, collate_fn=prepare_batch)

    model.configure(
        # TODO(tagger_we): Create the optimizer by creating an instance of
        # `torch.optim.Adam` which will train the `model.parameters()`.
        optimizer=torch.optim.Adam(model.parameters()),
        # We compute the loss using `compute_loss` method, so no `loss` is passed here.
        metrics={
            # TODO: Create `EditDistanceMetric` evaluating CTC greedy decoding, passing
            # `ignore_index=morpho.PAD`.
            "edit_distance": EditDistanceMetric(ignore_index=morpho.PAD),
        },
        logdir=args.logdir,
    )

    logs = model.fit(train, dev=dev, epochs=args.epochs)

    # Return development metrics for ReCodEx to validate.
    return {metric: value for metric, value in logs.items() if metric.startswith("dev_")}


if __name__ == "__main__":
    args = parser.parse_args([] if "__file__" not in globals() else None)
    main(args)
