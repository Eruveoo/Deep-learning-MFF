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

from reading_comprehension_dataset import ReadingComprehensionDataset
from trainable_module import TrainableModule
from torch.utils.data import Dataset

# TODO: Define reasonable defaults and optionally more parameters.
# Also, you can set the number of threads to 0 to use all your CPU cores.
parser = argparse.ArgumentParser()
parser.add_argument("--batch_size", default=8, type=int, help="Batch size.")
parser.add_argument("--epochs", default=5, type=int, help="Number of epochs.")
parser.add_argument("--seed", default=42, type=int, help="Random seed.")
parser.add_argument("--threads", default=1, type=int, help="Maximum number of threads to use.")


class CustomQALoss(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, outputs, gold_outputs):
        start_logits, end_logits = outputs
        start_positions, end_positions = gold_outputs[:, 0], gold_outputs[:, 1]
        start_loss = torch.nn.functional.cross_entropy(start_logits, start_positions)
        end_loss = torch.nn.functional.cross_entropy(end_logits, end_positions)
        return (start_loss + end_loss) / 2


class ExactMatch(torchmetrics.Metric):
    def __init__(self):
        super(ExactMatch, self).__init__()
        self.add_state("correct", default=torch.tensor(0), dist_reduce_fx="sum")
        self.add_state("total", default=torch.tensor(0), dist_reduce_fx="sum")

    def update(self, outputs, gold_outputs):
        start_logits, end_logits = outputs
        start_positions, end_positions = gold_outputs[:, 0], gold_outputs[:, 1]
        start_preds = torch.argmax(start_logits, dim=-1)
        end_preds = torch.argmax(end_logits, dim=-1)

        # Exact match condition
        correct = torch.logical_and(start_preds == start_positions, end_preds == end_positions)
        self.correct += correct.sum()
        self.total += start_positions.numel()

    def compute(self):
        return self.correct.float() / self.total


class MyDataset(Dataset):
    def __init__(self, data, tokenizer):
        self.data = data
        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        example = self.data[index]
        input, output = self.prepare_example(example)
        return input, output

    def prepare_example(self, example):
        context, question, answer, start_char_index = example

        text = context + " [SEP] " + question
        encoded = torch.tensor(self.tokenizer.encode(text, add_special_tokens=True), dtype=torch.long)

        end_char_index = start_char_index + len(answer)

        tokens = self.tokenizer(text, return_offsets_mapping=True)

        start_token_index = None
        end_token_index = None

        for idx, (start, end) in enumerate(tokens["offset_mapping"]):
            if start <= start_char_index < end:
                start_token_index = idx
            if start < end_char_index <= end:
                end_token_index = idx
                break

        input = encoded
        output = torch.tensor([start_token_index, end_token_index])
        return input, output


class Model(TrainableModule):
    def __init__(self, args, robeczech, tokenizer):
        super().__init__()

        self.robeczech = robeczech
        self.tokenizer = tokenizer
        hidden_size = robeczech.config.hidden_size
        self.qa_outputs = torch.nn.Linear(hidden_size, 2)

    def forward(self, input_ids):
        attention_mask = (input_ids != self.tokenizer.pad_token_id).int()
        # Get the outputs from the transformer
        outputs = self.robeczech(input_ids=input_ids, attention_mask=attention_mask)

        # Get the sequence output from the transformer, shape: (batch_size, seq_length, hidden_size)
        sequence_output = outputs.last_hidden_state

        # Apply the linear layer to get logits for start and end positions
        logits = self.qa_outputs(sequence_output)  # Shape: (batch_size, seq_length, 2)

        # Split the logits into start and end logits
        start_logits, end_logits = logits.split(1, dim=-1)

        # Squeeze the unnecessary dimension out
        start_logits = start_logits.squeeze(-1)  # Shape: (batch_size, seq_length)
        end_logits = end_logits.squeeze(-1)  # Shape: (batch_size, seq_length)

        return start_logits, end_logits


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

    # Load the pre-trained RobeCzech model
    tokenizer = transformers.AutoTokenizer.from_pretrained("ufal/robeczech-base")
    robeczech = transformers.AutoModel.from_pretrained("ufal/robeczech-base")

    # Load the data
    dataset = ReadingComprehensionDataset()

    def get_data_from_paragraphs(paragraphs):
        data = []
        dlouhe = 0
        kratke = 0
        for paragraph in paragraphs:
            for qa_pair in paragraph['qas']:
                if torch.tensor(tokenizer.encode(paragraph['context'] + " [SEP] " + qa_pair['question'], add_special_tokens=True), dtype=torch.long).shape[0] < 512:
                    kratke += 1
                    data.append([paragraph['context'], qa_pair['question'], qa_pair['answers'][0]['text'],
                             qa_pair['answers'][0]['start']])
                else:
                    dlouhe += 1
        print('Dlouhe', dlouhe)
        print('Kratke', kratke)
        return data

    train_dataset = MyDataset(data=get_data_from_paragraphs(dataset.train.paragraphs), tokenizer=tokenizer)
    dev_dataset = MyDataset(data=get_data_from_paragraphs(dataset.dev.paragraphs), tokenizer=tokenizer)

    def prepare_batch(data):
        # Unpack data into separate lists of inputs and labels
        input_ids, label_ids = zip(*data)


        # Convert input_ids to tensors, preserving their long data type
        input_ids = [ids.clone().detach().to(dtype=torch.long) for ids in input_ids]

        # Reformat label_ids to ensure it is a list of tuples (if not already)
        label_ids = [label.clone().detach() for label in label_ids]

        # Convert label_ids to a single tensor
        label_ids = torch.stack(label_ids)  # This will create a tensor of shape [batch_size, 2]

        # Pad the sequence of input tensors to have the same length
        input_ids_padded = torch.nn.utils.rnn.pad_sequence(input_ids, batch_first=True,
                                                           padding_value=tokenizer.pad_token_id)

        return input_ids_padded, label_ids

    def create_dataloader(dataset, shuffle):
        return torch.utils.data.DataLoader(
            dataset, args.batch_size, shuffle, collate_fn=prepare_batch)

    train = create_dataloader(train_dataset, shuffle=True)
    dev = create_dataloader(dev_dataset, shuffle=False)

    model = Model(args, robeczech, tokenizer)

    for param in model.robeczech.parameters():
        param.requires_grad = True

    optimizer = torch.optim.Adam(model.parameters(), lr=5e-6)
    loss_fn = CustomQALoss()
    metrics = ExactMatch()

    # Example configuration if using a framework that supports this setup like PyTorch Lightning
    model.configure(optimizer=optimizer, loss=loss_fn, metrics=[metrics])

    logs = model.fit(train, dev=dev, epochs=args.epochs)

    data = []
    dlouhe = 0
    kratke = 0
    for paragraph in dataset.test.paragraphs:
        for qa_pair in paragraph['qas']:
            if torch.tensor(tokenizer.encode(paragraph['context'] + " [SEP] " + qa_pair['question'], add_special_tokens=True), dtype=torch.long).shape[0] < 512:
                data.append([paragraph['context'], qa_pair['question']])
                kratke += 1
            else:
                data.append('DLOUHE')
                dlouhe += 1
    print('Test')
    print('Kratke', kratke)
    print('Dlouhe', dlouhe)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)  # Ensure model is on the GPU

    os.makedirs(args.logdir, exist_ok=True)
    with open("reading_comprehension.txt", "w", encoding="utf-8") as predictions_file:
        predictions = []
        for example in data:
            if example == 'DLOUHE':
                predictions.append('DLOUHE')
            else:
                [context, question] = example
                text = context + " [SEP] " + question
                encoded = tokenizer.encode_plus(text, add_special_tokens=True, return_tensors='pt',
                                                return_offsets_mapping=True)

                # Ensure tensors are on the correct device
                input_ids = encoded['input_ids'].to(device)
                offset_mapping = encoded['offset_mapping'][0]  # Offset mapping doesn't need to be on GPU

                # Run model prediction
                model.eval()
                with torch.no_grad():
                    outputs = model(input_ids)
                    # Apply argmax to get the indices of the maximum values (most likely start and end positions)
                    start_logits, end_logits = outputs[0][0], outputs[1][0]
                    start_idx = torch.argmax(start_logits).item()  # Convert tensor to integer
                    end_idx = torch.argmax(end_logits).item()

                # Decode answer text
                start_char = offset_mapping[start_idx][0]
                end_char = offset_mapping[end_idx][1]
                answer_text = text[start_char:end_char]

                # Write answer to file
                predictions.append(answer_text)

        for answer in predictions:
            print(answer, file=predictions_file)


if __name__ == "__main__":
    args = parser.parse_args([] if "__file__" not in globals() else None)
    main(args)
