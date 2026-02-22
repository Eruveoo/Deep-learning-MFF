# teammates
# b63da12e-023e-11eb-9574-ea7484399335
# 30e9216c-30fd-4043-94d0-fd08f799e1d1
# 39719b5f-7f58-44e5-942f-77d3d8d4c12e

#!/usr/bin/env python3
import argparse
from typing import Callable
import unittest

import numpy as np
import torch
from torchvision.ops import box_iou

# Bounding boxes and anchors are expected to be Numpy tensors,
# where the last dimension has size 4.

# For bounding boxes in pixel coordinates, the 4 values correspond to:
TOP: int = 0
LEFT: int = 1
BOTTOM: int = 2
RIGHT: int = 3


def bboxes_area(bboxes: np.ndarray) -> np.ndarray:
    """ Compute area of given set of bboxes.

    Each bbox is parametrized as a four-tuple (top, left, bottom, right).

    If the bboxes.shape is [..., 4], the output shape is bboxes.shape[:-1].
    """
    return np.maximum(bboxes[..., BOTTOM] - bboxes[..., TOP], 0) \
        * np.maximum(bboxes[..., RIGHT] - bboxes[..., LEFT], 0)


def bboxes_iou(xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """ Compute IoU of corresponding pairs from two sets of bboxes `xs` and `ys`.

    Each bbox is parametrized as a four-tuple (top, left, bottom, right).

    Note that broadcasting is supported, so passing inputs with
    `xs.shape=[num_xs, 1, 4]` and `ys.shape=[1, num_ys, 4]` produces an output
    with shape `[num_xs, num_ys]`, computing IoU for all pairs of bboxes from
    `xs` and `ys`. Formally, the output shape is `np.broadcast(xs, ys).shape[:-1]`.
    """
    intersections = np.stack([
        np.maximum(xs[..., TOP], ys[..., TOP]),
        np.maximum(xs[..., LEFT], ys[..., LEFT]),
        np.minimum(xs[..., BOTTOM], ys[..., BOTTOM]),
        np.minimum(xs[..., RIGHT], ys[..., RIGHT]),
    ], axis=-1)

    xs_area, ys_area, intersections_area = bboxes_area(xs), bboxes_area(ys), bboxes_area(intersections)

    return intersections_area / (xs_area + ys_area - intersections_area)


def bboxes_to_rcnn(anchors: np.ndarray, bboxes: np.ndarray) -> np.ndarray:
    """ Convert `bboxes` to a R-CNN-like representation relative to `anchors`.

    The `anchors` and `bboxes` are arrays of four-tuples (top, left, bottom, right);
    you can use the TOP, LEFT, BOTTOM, RIGHT constants as indices of the
    respective coordinates.

    The resulting representation of a single bbox is a four-tuple with:
    - (bbox_y_center - anchor_y_center) / anchor_height
    - (bbox_x_center - anchor_x_center) / anchor_width
    - log(bbox_height / anchor_height)
    - log(bbox_width / anchor_width)

    If the `anchors.shape` is `[anchors_len, 4]` and `bboxes.shape` is `[anchors_len, 4]`,
    the output shape is `[anchors_len, 4]`.
    """

    # TODO: Implement according to the docstring.
    # Constants for readability
    TOP, LEFT, BOTTOM, RIGHT = 0, 1, 2, 3

    # Calculate anchor and bbox centers
    anchor_centers_y = (anchors[:, TOP] + anchors[:, BOTTOM]) / 2
    anchor_centers_x = (anchors[:, LEFT] + anchors[:, RIGHT]) / 2
    bbox_centers_y = (bboxes[:, TOP] + bboxes[:, BOTTOM]) / 2
    bbox_centers_x = (bboxes[:, LEFT] + bboxes[:, RIGHT]) / 2

    # Calculate heights and widths
    anchor_heights = anchors[:, BOTTOM] - anchors[:, TOP]
    anchor_widths = anchors[:, RIGHT] - anchors[:, LEFT]
    bbox_heights = bboxes[:, BOTTOM] - bboxes[:, TOP]
    bbox_widths = bboxes[:, RIGHT] - bboxes[:, LEFT]

    # Calculate R-CNN-like representation
    rcnn_rep = np.zeros_like(bboxes)
    rcnn_rep[:, 0] = (bbox_centers_y - anchor_centers_y) / anchor_heights
    rcnn_rep[:, 1] = (bbox_centers_x - anchor_centers_x) / anchor_widths
    rcnn_rep[:, 2] = np.log(bbox_heights / anchor_heights)
    rcnn_rep[:, 3] = np.log(bbox_widths / anchor_widths)

    return rcnn_rep


def bboxes_from_rcnn(anchors: np.ndarray, rcnns: np.ndarray) -> np.ndarray:
    """ Convert R-CNN-like representation relative to `anchor` to a `bbox`.

    If the `anchors.shape` is `[anchors_len, 4]` and `rcnns.shape` is `[anchors_len, 4]`,
    the output shape is `[anchors_len, 4]`.
    """

    # TODO: Implement according to the docstring.
    # Constants for readability
    TOP, LEFT, BOTTOM, RIGHT = 0, 1, 2, 3

    # Calculate anchor centers and sizes
    anchor_centers_y = (anchors[:, TOP] + anchors[:, BOTTOM]) / 2
    anchor_centers_x = (anchors[:, LEFT] + anchors[:, RIGHT]) / 2
    anchor_heights = anchors[:, BOTTOM] - anchors[:, TOP]
    anchor_widths = anchors[:, RIGHT] - anchors[:, LEFT]

    # Reverse the R-CNN representation to get bbox properties
    bbox_centers_y = rcnns[:, 0] * anchor_heights + anchor_centers_y
    bbox_centers_x = rcnns[:, 1] * anchor_widths + anchor_centers_x
    bbox_heights = np.exp(rcnns[:, 2]) * anchor_heights
    bbox_widths = np.exp(rcnns[:, 3]) * anchor_widths

    # Convert centers and sizes back to bounding boxes
    bboxes = np.zeros_like(rcnns)
    bboxes[:, TOP] = bbox_centers_y - bbox_heights / 2
    bboxes[:, BOTTOM] = bbox_centers_y + bbox_heights / 2
    bboxes[:, LEFT] = bbox_centers_x - bbox_widths / 2
    bboxes[:, RIGHT] = bbox_centers_x + bbox_widths / 2

    return bboxes


def bboxes_training(
    anchors: np.ndarray, gold_classes: np.ndarray, gold_bboxes: np.ndarray, iou_threshold: float
) -> tuple[np.ndarray, np.ndarray]:
    """ Compute training data for object detection.

    Arguments:
    - `anchors` is an array of four-tuples (top, left, bottom, right)
    - `gold_classes` is an array of zero-based classes of the gold objects
    - `gold_bboxes` is an array of four-tuples (top, left, bottom, right)
      of the gold objects
    - `iou_threshold` is a given threshold

    Returns:
    - `anchor_classes` contains for every anchor either 0 for background
      (if no gold object is assigned) or `1 + gold_class` if a gold object
      with `gold_class` is assigned to it
    - `anchor_bboxes` contains for every anchor a four-tuple
      `(center_y, center_x, height, width)` representing the gold bbox of
      a chosen object using parametrization of R-CNN; zeros if no gold object
      was assigned to the anchor
    If the `anchors` shape is `[anchors_len, 4]`, the `anchor_classes` shape
    is `[anchors_len]` and the `anchor_bboxes` shape is `[anchors_len, 4]`.

    Algorithm:
    - First, for each gold object, assign it to an anchor with the largest IoU
      (the one with smaller index if there are several). In case several gold
      objects are assigned to a single anchor, use the gold object with smaller
      index.
    - For each unused anchor, find the gold object with the largest IoU
      (again the one with smaller index if there are several), and if the IoU
      is >= iou_threshold, assign the object to the anchor.
    """

    # TODO: First, for each gold object, assign it to an anchor with the
    # largest IoU (the one with smaller index if there are several). In case
    # several gold objects are assigned to a single anchor, use the gold object
    # with smaller index.

    # TODO: For each unused anchor, find the gold object with the largest IoU
    # (again the one with smaller index if there are several), and if the IoU
    # is >= threshold, assign the object to the anchor.

    anchors_tensor = torch.tensor(anchors, dtype=torch.float32)
    gold_bboxes_tensor = torch.tensor(gold_bboxes, dtype=torch.float32)
    gold_classes_tensor = torch.tensor(gold_classes, dtype=torch.int64)

    # Compute IoU between each anchor and gold_bbox
    ious = box_iou(anchors_tensor, gold_bboxes_tensor)
    print(ious)

    # Initialize anchor classes and bboxes
    anchor_classes = torch.zeros(len(anchors), dtype=torch.int64)
    anchor_bboxes = torch.zeros_like(anchors_tensor)

    # Keep track of which anchors have been assigned
    assigned_anchors = torch.zeros(len(anchors), dtype=torch.bool)

    # Assign each gold object to the anchor with the highest IoU, ensuring no anchor is assigned more than once
    for gold_idx in range(gold_bboxes_tensor.size(0)):
        ious_with_gold = ious[:, gold_idx]

        while True:
            iou, best_anchor_idx = ious_with_gold.max(0)
            if assigned_anchors[best_anchor_idx] or iou.item() == 0:
                # Break if the best anchor is already assigned or no valid iou exists
                break
            assigned_anchors[best_anchor_idx] = True  # Mark this anchor as assigned
            anchor_classes[best_anchor_idx] = 1 + gold_classes_tensor[gold_idx]
            anchor_bboxes[best_anchor_idx] = torch.tensor(
                bboxes_to_rcnn(anchors[best_anchor_idx:best_anchor_idx + 1], gold_bboxes[gold_idx:gold_idx + 1]))
            break  # Successfully assigned, break the loop

    # For each unused anchor, find the gold object with the largest IoU if it is >= threshold
    for anchor_idx in range(len(anchors)):
        if anchor_classes[anchor_idx] == 0:  # Unused anchor
            iou, best_gold_idx = ious[anchor_idx].max(0)
            if iou >= iou_threshold:
                anchor_classes[anchor_idx] = 1 + gold_classes_tensor[best_gold_idx]
                # Convert gold bbox to R-CNN parametrization using bboxes_to_rcnn
                anchor_bboxes[anchor_idx] = torch.tensor(bboxes_to_rcnn(anchors[anchor_idx:anchor_idx+1], gold_bboxes[best_gold_idx:best_gold_idx+1]))


    # Convert tensors back to numpy arrays for output
    return anchor_classes.numpy(), anchor_bboxes.numpy()

def main(args: argparse.Namespace) -> tuple[Callable, Callable, Callable]:
    return bboxes_to_rcnn, bboxes_from_rcnn, bboxes_training


class Tests(unittest.TestCase):
    def test_bboxes_to_from_rcnn(self):
        data = [
            [[0, 0, 10, 10], [0, 0, 10, 10], [0, 0, 0, 0]],
            [[0, 0, 10, 10], [5, 0, 15, 10], [.5, 0, 0, 0]],
            [[0, 0, 10, 10], [0, 5, 10, 15], [0, .5, 0, 0]],
            [[0, 0, 10, 10], [0, 0, 20, 30], [.5, 1, np.log(2), np.log(3)]],
            [[0, 9, 10, 19], [2, 10, 5, 16], [-0.15, -0.1, -1.20397, -0.51083]],
            [[5, 3, 15, 13], [7, 7, 10, 9], [-0.15, 0, -1.20397, -1.60944]],
            [[7, 6, 17, 16], [9, 10, 12, 13], [-0.15, 0.05, -1.20397, -1.20397]],
            [[5, 6, 15, 16], [7, 7, 10, 10], [-0.15, -0.25, -1.20397, -1.20397]],
            [[6, 3, 16, 13], [8, 5, 12, 8], [-0.1, -0.15, -0.91629, -1.20397]],
            [[5, 2, 15, 12], [9, 6, 12, 8], [0.05, 0, -1.20397, -1.60944]],
            [[2, 10, 12, 20], [6, 11, 8, 17], [0, -0.1, -1.60944, -0.51083]],
            [[10, 9, 20, 19], [12, 13, 17, 16], [-0.05, 0.05, -0.69315, -1.20397]],
            [[6, 7, 16, 17], [10, 11, 12, 14], [0, 0.05, -1.60944, -1.20397]],
            [[2, 2, 12, 12], [3, 5, 8, 8], [-0.15, -0.05, -0.69315, -1.20397]],
        ]
        # First run on individual anchors, and then on all together
        for anchors, bboxes, rcnns in [map(lambda x: [x], row) for row in data] + [zip(*data)]:
            anchors, bboxes, rcnns = [np.array(data, np.float32) for data in [anchors, bboxes, rcnns]]
            np.testing.assert_almost_equal(bboxes_to_rcnn(anchors, bboxes), rcnns, decimal=3)
            np.testing.assert_almost_equal(bboxes_from_rcnn(anchors, rcnns), bboxes, decimal=3)

    def test_bboxes_training(self):
        anchors = np.array([[0, 0, 10, 10], [0, 10, 10, 20], [10, 0, 20, 10], [10, 10, 20, 20]], np.float32)
        for gold_classes, gold_bboxes, anchor_classes, anchor_bboxes, iou in [
                [[1], [[14., 14, 16, 16]], [0, 0, 0, 2], [[0, 0, 0, 0]] * 3 + [[0, 0, np.log(.2), np.log(.2)]], 0.5],
                [[2], [[0., 0, 20, 20]], [3, 0, 0, 0], [[.5, .5, np.log(2), np.log(2)]] + [[0, 0, 0, 0]] * 3, 0.26],
                [[2], [[0., 0, 20, 20]], [3, 3, 3, 3],
                 [[y, x, np.log(2), np.log(2)] for y in [.5, -.5] for x in [.5, -.5]], 0.24],
                [[0, 1], [[3, 3, 20, 18], [10, 1, 18, 21]], [0, 0, 0, 1],
                 [[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [-0.35, -0.45, 0.53062, 0.40546]], 0.5],
                [[0, 1], [[3, 3, 20, 18], [10, 1, 18, 21]], [0, 0, 2, 1],
                 [[0, 0, 0, 0], [0, 0, 0, 0], [-0.1, 0.6, -0.22314, 0.69314], [-0.35, -0.45, 0.53062, 0.40546]], 0.3],
                [[0, 1], [[3, 3, 20, 18], [10, 1, 18, 21]], [0, 1, 2, 1],
                 [[0, 0, 0, 0], [0.65, -0.45, 0.53062, 0.40546], [-0.1, 0.6, -0.22314, 0.69314],
                  [-0.35, -0.45, 0.53062, 0.40546]], 0.17],
        ]:
            gold_classes, anchor_classes = np.array(gold_classes, np.int32), np.array(anchor_classes, np.int32)
            gold_bboxes, anchor_bboxes = np.array(gold_bboxes, np.float32), np.array(anchor_bboxes, np.float32)
            computed_classes, computed_bboxes = bboxes_training(anchors, gold_classes, gold_bboxes, iou)
            print("test",computed_classes, anchor_classes)
            np.testing.assert_almost_equal(computed_classes, anchor_classes, decimal=3)
            np.testing.assert_almost_equal(computed_bboxes, anchor_bboxes, decimal=3)


if __name__ == '__main__':
    unittest.main()
