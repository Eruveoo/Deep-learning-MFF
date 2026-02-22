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
import torchmetrics
import transformers

from trainable_module import TrainableModule
from text_classification_dataset import TextClassificationDataset

# TODO: Define reasonable defaults and optionally more parameters.
# Also, you can set the number of threads to 0 to use all your CPU cores.
parser = argparse.ArgumentParser()
parser.add_argument("--batch_size", default=128, type=int, help="Batch size.")
parser.add_argument("--epochs", default=6, type=int, help="Number of epochs.")
parser.add_argument("--seed", default=42, type=int, help="Random seed.")
parser.add_argument("--threads", default=1, type=int, help="Maximum number of threads to use.")


class Model(TrainableModule):
    def __init__(self, args, eleczech, dataset):
        super().__init__()

        # TODO: Define the model. Note that
        # - the dimension of the EleCzech output is `eleczech.config.hidden_size`;
        # - the size of the vocabulary of the output labels is `len(dataset.label_vocab)`.
        super().__init__()
        self.eleczech = eleczech
        self.classifier = torch.nn.Linear(eleczech.config.hidden_size, 3)

        # In the previous assignments, we often used
        #   self.apply(self.keras_init)
        # If you use it here, be careful not to overwrite the already pre-trained `eleczech` model.

    # TODO: Implement the model computation.
    def forward(self, input_ids, attention_mask=None):
        outputs = self.eleczech(input_ids=input_ids, attention_mask=attention_mask)
        cls_output = outputs.last_hidden_state[:, 0, :]  # Shape: (batch_size, hidden_size)
        return self.classifier(cls_output)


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

    # Load the Electra Czech small lowercased
    tokenizer = transformers.AutoTokenizer.from_pretrained("ufal/eleczech-lc-small")
    eleczech = transformers.AutoModel.from_pretrained("ufal/eleczech-lc-small")

    # Load the data.
    facebook = TextClassificationDataset("czech_facebook")

    # Create the dataloaders
    def prepare_example(example):
        input_ids = torch.tensor(tokenizer.encode(example["document"], add_special_tokens=True), dtype=torch.long)

        # Map textual labels to numeric IDs
        label_map = {'n': 0, 'p': 1, '0': 2}
        label_id = label_map[example['label']]

        return input_ids, label_id

    def prepare_batch(data):
        input_ids, label_ids = zip(*data)

        input_ids = [torch.tensor(ids, dtype=torch.long) for ids in input_ids]
        label_ids = torch.tensor(label_ids)
        input_ids_padded = torch.nn.utils.rnn.pad_sequence(input_ids, batch_first=True,
                                                           padding_value=tokenizer.pad_token_id)

        return input_ids_padded, label_ids

    def create_dataloader(dataset, shuffle):
        return torch.utils.data.DataLoader(
            dataset.transform(prepare_example), args.batch_size, shuffle, collate_fn=prepare_batch)

    train = create_dataloader(facebook.train, shuffle=True)
    dev = create_dataloader(facebook.dev, shuffle=False)

    # Create the model
    model = Model(args, eleczech, facebook.train)

    for param in model.eleczech.parameters():
        param.requires_grad = True

    # TODO: Configure and train the model
    model.configure(
        optimizer=torch.optim.Adam(model.parameters(), lr=5e-5),
        loss=torch.nn.CrossEntropyLoss(),
        metrics=[torchmetrics.Accuracy(task='multiclass', num_classes=3)]
    )

    logs = model.fit(train, dev=dev, epochs=args.epochs)

    # Generate test set annotations, but in `args.logdir` to allow parallel execution.
    os.makedirs(args.logdir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)  # Ensure the model is on the appropriate device

    inverse_label_map = {0: 'n', 1: 'p', 2: '0'}

    with open(os.path.join(args.logdir, "sentiment_analysis.txt"), "w", encoding="utf-8") as predictions_file:
        # TODO: Predict the tags on the test set.
        predictions = []
        for document in facebook.test.data['documents']:
            input_ids = torch.tensor(tokenizer.encode(document, add_special_tokens=True), dtype=torch.long)
            input_ids = input_ids.unsqueeze(0).to(device)  # Move input_ids to the same device as the model
            output = model.forward(input_ids)
            predictions.append(output)

        for sentence in predictions:
            pred_label_idx = torch.argmax(sentence, dim=1)  # Assuming model output has shape [1, num_classes]
            predictions_file.write(inverse_label_map[pred_label_idx.item()] + "\n")


if __name__ == "__main__":
    args = parser.parse_args([] if "__file__" not in globals() else None)
    main(args)
