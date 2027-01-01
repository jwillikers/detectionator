from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from picamera2.devices import Hailo

import detectionator as d

MODELS = Path(__file__).parent.parent / "models"


def test_read_label_file(tmp_path):
    label_file = tmp_path / "labels.txt"
    label_file.write_text("0  person\n12  stop sign  \n", encoding="utf-8")
    assert d.read_label_file(label_file) == {0: "person", 12: "stop sign"}


@pytest.mark.parametrize("name", ["coco_labels.txt", "coco_labels_yolov5.txt"])
def test_read_label_file_models(name):
    labels = d.read_label_file(MODELS / name)
    assert len(labels) == 80
    assert {"bird", "cat", "dog"} <= set(labels.values())


def test_yolo_class_filter():
    assert d.yolo_class_filter(np.array([[0.1, 0.9], [0.8, 0.2]])) == [1, 0]


def test_combine_detections():
    low = (0.4, (0, 0, 10, 10), "cat")
    high = (0.9, (5, 5, 15, 15), "dog")
    assert d.combine_detections(None, None) is None
    assert d.combine_detections(low, None) == low
    assert d.combine_detections(None, low) == low
    combined = (0.9, (0, 0, 15, 15), "dog")
    assert d.combine_detections(low, high) == combined
    assert d.combine_detections(high, low) == combined


def test_combine_duplicate_detections():
    detections = [
        (0.6, (0, 0, 100, 100), "cat"),
        (0.9, (1, 1, 100, 100), "dog"),
    ]
    assert d.combine_duplicate_detections(detections, 0.8) == [
        (0.9, (0, 0, 100, 100), "dog")
    ]


@pytest.mark.parametrize("detections", [[], [(0.6, (0, 0, 1, 1), "cat")]])
def test_combine_duplicate_detections_trivial(detections):
    assert d.combine_duplicate_detections(detections, 0.8) == detections


def test_combine_duplicate_detections_keeps_distinct_detections():
    detections = [
        (0.6, (0, 0, 10, 10), "cat"),
        (0.9, (50, 50, 60, 60), "dog"),
    ]
    assert d.combine_duplicate_detections(detections, 0.8) == detections


def test_sort_detections_by_confidence():
    detections = [(0.5, "b"), (0.9, "c"), (0.1, "a")]
    assert d.sort_detections_by_confidence(detections) == [
        (0.1, "a"),
        (0.5, "b"),
        (0.9, "c"),
    ]


@pytest.mark.parametrize(
    ("confidence", "index"), [(0.05, 0), (0.5, 1), (0.6, 2), (1.0, 3)]
)
def test_split_detections_based_on_confidence(confidence, index):
    detections = [(0.1, "a"), (0.5, "b"), (0.9, "c")]
    assert d.split_detections_based_on_confidence(detections, confidence) == (
        detections[:index],
        detections[index:],
    )


def test_to_string():
    rectangle = (1, 2, 3, 4)
    coordinates = "(x1: 1, y1: 2), (x2: 3, y2: 4)"
    assert d.rectangle_coordinates_to_string(rectangle) == coordinates
    assert (
        d.rectangle_coordinate_width_height_to_string(rectangle)
        == "x: 1, y: 2, width: 3, height: 4"
    )
    assert (
        d.detection_to_string((0.5, rectangle, "cat"))
        == f"Score: 0.5, Box: {coordinates}, Label: cat"
    )
    assert (
        d.detection_to_string((0.5, rectangle)) == f"Score: 0.5, Box: ({coordinates})"
    )


@pytest.mark.parametrize(
    ("job", "level", "message"),
    [
        (object(), "INFO", "Captured image 'cat.jpg'"),
        (None, "ERROR", "Failed to capture image 'cat.jpg'"),
    ],
)
def test_captured_file(caplog, job, level, message):
    caplog.set_level("INFO", logger="detectionator")
    d.captured_file("cat.jpg", [], job)
    assert caplog.records[0].levelname == level
    assert message in caplog.text


class FakeInterpreter:
    """A TensorFlow Lite interpreter which returns fixed outputs."""

    def __init__(self, outputs, dtype=np.uint8, size=(300, 300)):
        self.outputs = outputs
        self.dtype = dtype
        self.size = size
        self.input = None

    def get_input_details(self):
        width, height = self.size
        return [{"shape": (1, height, width, 3), "dtype": self.dtype, "index": 0}]

    def get_output_details(self):
        return [{"index": i} for i in range(len(self.outputs))]

    def set_tensor(self, _index, data):
        self.input = data

    def invoke(self):
        assert self.input is not None

    def get_tensor(self, index):
        return self.outputs[index]


def ssd_outputs(*detections):
    """Create MobileNet outputs from (score, class, (y_min, x_min, y_max, x_max)) tuples."""
    return [
        np.array([[box for _, _, box in detections]]),
        np.array([[class_id for _, class_id, _ in detections]]),
        np.array([[score for score, _, _ in detections]]),
        np.array([len(detections)]),
    ]


LABELS = {0: "person", 1: "cat"}
IMAGE = np.full((200, 400, 3), 255, dtype=np.uint8)


def test_inference_tensorflow_scales_boxes_to_the_image():
    interpreter = FakeInterpreter(ssd_outputs((0.75, 1, (0.1, 0.2, 0.5, 0.6))))
    [(score, box, label)] = d.inference(IMAGE, interpreter, LABELS, [], 0.5, False)
    assert score == 0.75
    assert box == pytest.approx([80, 20, 240, 100])
    assert label == "cat"
    assert interpreter.input.shape == (1, 300, 300, 3)


def test_inference_tensorflow_without_labels():
    interpreter = FakeInterpreter(ssd_outputs((0.75, 1, (0.0, 0.0, 1.0, 1.0))))
    [detection] = d.inference(IMAGE, interpreter, None, [], 0.5, False)
    assert len(detection) == 2


@pytest.mark.parametrize("score", [0.2, 0.5, 1.1])
def test_inference_tensorflow_ignores_scores_out_of_range(score):
    interpreter = FakeInterpreter(ssd_outputs((score, 1, (0.1, 0.2, 0.5, 0.6))))
    assert d.inference(IMAGE, interpreter, LABELS, [], 0.5, False) == []


def test_inference_tensorflow_only_returns_matches():
    outputs = ssd_outputs(
        (0.9, 0, (0.0, 0.0, 0.1, 0.1)), (0.8, 1, (0.5, 0.5, 0.9, 0.9))
    )
    detections = d.inference(
        IMAGE, FakeInterpreter(outputs), LABELS, ["cat"], 0.5, False
    )
    assert [detection[2] for detection in detections] == ["cat"]


def test_inference_tensorflow_normalizes_floating_point_input():
    interpreter = FakeInterpreter(ssd_outputs(), dtype=np.float32)
    assert d.inference(IMAGE, interpreter, LABELS, [], 0.5, False) == []
    assert interpreter.input.dtype == np.float32
    assert interpreter.input == pytest.approx(1.0)


def test_hailo_inference():
    # Each class has an array of detections in the form of y_min, x_min, y_max, x_max, score.
    output = [
        np.array([[0.0, 0.0, 1.0, 1.0, 0.9]]),
        np.array([[0.1, 0.2, 0.5, 0.6, 0.75], [0.1, 0.2, 0.5, 0.6, 0.3]]),
    ]
    hailo = Hailo(output=output, input_shape=(100, 200, 3))
    labels = ["person", "cat"]
    assert d.inference(IMAGE, hailo, labels, ["cat"], 0.5, False) == [
        (0.75, [40, 10, 120, 50], "cat")
    ]
    assert len(d.inference(IMAGE, hailo, labels, [], 0.5, False)) == 2


def test_draw_bounding_boxes(monkeypatch):
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    monkeypatch.setattr(
        d,
        "MappedArray",
        lambda _request, _name: nullcontext(SimpleNamespace(array=image)),
    )
    monkeypatch.setattr(d, "rectangles", [(10, 20, 30, 40)])
    d.draw_bounding_boxes(None, (2, 2), (100, 100), scale_factor=0)
    green = [0, 255, 0]
    assert image[40, 20].tolist() == green
    assert image[80, 60].tolist() == green
    assert not image[60, 40].any()
    assert not image[30, 10].any()
