"""Stub the modules which are only available on a Raspberry Pi so that detectionator can be imported anywhere."""

import enum
import logging
import sys
import types
from unittest.mock import MagicMock

import pytest


class Quality(enum.Enum):
    VERY_LOW = 0
    LOW = 1
    MEDIUM = 2
    HIGH = 3
    VERY_HIGH = 4


# This must be a real class since detectionator uses it with isinstance.
class Hailo:
    def __init__(self, model=None, output=None, input_shape=(640, 640, 3)):
        self.model = model
        self.output = output
        self.input_shape = input_shape

    def run(self, _image):
        return [self.output]

    def get_input_shape(self):
        return self.input_shape


def stub_module(name: str, **attributes):
    module = types.ModuleType(name)
    for key, value in attributes.items():
        setattr(module, key, value)
    sys.modules[name] = module
    parent, _, child = name.rpartition(".")
    if parent:
        setattr(sys.modules[parent], child, module)


stub_module("libcamera", controls=MagicMock(name="controls"))
stub_module("picamera2", MappedArray=MagicMock(), Picamera2=MagicMock())
stub_module("picamera2.devices", Hailo=Hailo)
stub_module("picamera2.encoders", H264Encoder=MagicMock(), Quality=Quality)
stub_module("picamera2.outputs", FfmpegOutput=MagicMock())
stub_module("tflite_runtime")
stub_module("tflite_runtime.interpreter", Interpreter=MagicMock())


@pytest.fixture(autouse=True)
def reset_detectionator():
    """Restore the global state modified by detectionator."""
    import detectionator

    handlers = detectionator.logger.handlers[:]
    level = detectionator.logger.level
    picamera2_level = logging.getLogger("picamera2").level
    yield
    detectionator.logger.handlers[:] = handlers
    detectionator.logger.setLevel(level)
    logging.getLogger("picamera2").setLevel(picamera2_level)
    detectionator.rectangles = []
