# teammates
# b63da12e-023e-11eb-9574-ea7484399335
# 30e9216c-30fd-4043-94d0-fd08f799e1d1
# 39719b5f-7f58-44e5-942f-77d3d8d4c12e

#!/usr/bin/env python3

import argparse

import numpy as np

parser = argparse.ArgumentParser()
# These arguments will be set appropriately by ReCodEx, even if you change them.
parser.add_argument("--data_path", default="numpy_entropy_data_1.txt", type=str, help="Data distribution path.")
parser.add_argument("--model_path", default="numpy_entropy_model_1.txt", type=str, help="Model distribution path.")
parser.add_argument("--recodex", default=False, action="store_true", help="Evaluation in ReCodEx.")
# If you add more arguments, ReCodEx will keep them with your default values.


def main(args: argparse.Namespace) -> tuple[float, float, float]:
    # TODO: Load data distribution, each line containing a datapoint -- a string.
        # TODO: Process the line, aggregating data with built-in Python
        # data structures (not NumPy, which is not suitable for incremental
        # addition and string mapping).
    with open(args.data_path, "r") as data:
        dat = []
        for line in data:
            line = line.rstrip("\n")
            dat.append(line)
            
    # TODO: Create a NumPy array containing the data distribution. The
    # NumPy array should contain only data, not any mapping. Alternatively,
    # the NumPy array might be created after loading the model distribution.
    data_distribution = np.array([[key, dat.count(key) / len(dat)] for key in set(dat)])

    # TODO: Load model distribution, each line `string \t probability`.
    with open(args.model_path, "r") as model:
        dat_mod = []
        print(model)
        for line in model:
            line = line.rstrip("\n")
            dat_mod.append(line)

    # TODO: Process the line, aggregating using Python data structures.
    # TODO: Create a NumPy array containing the model distribution.
    # make sure that there are all elements both in data_distribution and model_distribution!!
    model_distribution = np.array([tuple(line.split('\t')) for line in dat_mod])

    # if key not in either distribution - add it with probability zero
    keys = set(data_distribution[:, 0]) | set(model_distribution[:, 0])
    data_distribution_e = np.array([[key, float(next((prob for i, prob in data_distribution if i == key), 0))] for key in keys], dtype=object)
    model_distribution = np.array([[key, float(next((prob for j, prob in model_distribution if j == key), 0))] for key in keys], dtype=object)


    # TODO: Compute the entropy H(data distribution). You should not use
    # manual for/while cycles, but instead use the fact that most NumPy methods
    # operate on all elements (for example `*` is vector element-wise multiplication).
    entropy = -np.sum(data_distribution[:, 1].astype(float) * np.log(data_distribution[:, 1].astype(float)))

    # TODO: Compute cross-entropy H(data distribution, model distribution).
    # When some data distribution elements are missing in the model distribution,
    # return `np.inf`.

    # sort - not originally sorted, would not multiply the correct pairs
    sorted_indices = np.argsort(data_distribution_e[:, 0])
    data_distribution_e = data_distribution_e[sorted_indices]
    sorted_indices_model = np.argsort(model_distribution[:, 0])
    model_distribution= model_distribution[sorted_indices_model]

    crossentropy = -np.sum(data_distribution_e[:, 1].astype(float) * np.log(model_distribution[:, 1].astype(float)))
    # TODO: Compute KL-divergence D_KL(data distribution, model_distribution),
    # again using `np.inf` when needed.
    kl_divergence = crossentropy - entropy

    # Return the computed values for ReCodEx to validate.
    return entropy, crossentropy, kl_divergence


if __name__ == "__main__":
    args = parser.parse_args([] if "__file__" not in globals() else None)
    entropy, crossentropy, kl_divergence = main(args)
    print("Entropy: {:.2f} nats".format(entropy))
    print("Crossentropy: {:.2f} nats".format(crossentropy))
    print("KL divergence: {:.2f} nats".format(kl_divergence))
