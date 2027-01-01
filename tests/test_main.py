"""Test the command-line interface and configuration files without a camera."""

import asyncio
import sys
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

import detectionator as d

ROOT = Path(__file__).parent.parent
LABELS = ROOT / "models" / "coco_labels.txt"
HAILO_LABELS = ROOT / "models" / "coco_labels_hailo.txt"


@pytest.fixture
def camera(monkeypatch, tmp_path):
    # Avoid picking up any configuration files belonging to the user.
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)

    camera = MagicMock()
    camera.sensor_resolution = (4608, 2592)
    camera.camera_controls = {"AfMode": None}
    camera.camera_properties = {"ScalerCropMaximum": (0, 0, 4608, 2592)}
    camera.create_still_configuration.side_effect = lambda **kwargs: kwargs
    camera.create_video_configuration.side_effect = lambda **kwargs: kwargs
    picamera2 = MagicMock()
    picamera2.return_value.__enter__.return_value = camera
    monkeypatch.setattr(d, "Picamera2", picamera2)

    monkeypatch.setattr(d.gps.aiogps, "aiogps", MagicMock())
    d.gps.aiogps.aiogps.return_value.__aenter__ = AsyncMock()
    d.gps.aiogps.aiogps.return_value.__aexit__ = AsyncMock(return_value=False)
    monkeypatch.setattr(d.time, "sleep", MagicMock())
    for name in (
        "detect_and_capture",
        "detect_and_record",
        "update_gps_exif_metadata",
        "update_gps_mp4_metadata",
    ):
        monkeypatch.setattr(d, name, AsyncMock())
    return camera


def run(monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", ["detectionator.py", *map(str, args)])
    asyncio.run(d.main())


REQUIRED = ("--model", "model.tflite", "--focal-detection-threshold", "0.25")


def test_still_defaults(monkeypatch, camera, tmp_path):
    run(monkeypatch, *REQUIRED)
    d.detect_and_record.assert_not_called()
    kwargs = d.detect_and_capture.call_args.kwargs
    assert kwargs["main_resolution"] == (4608, 2592)
    # The low resolution defaults to 1/8 of the sensor resolution.
    assert kwargs["scaler_crop_maximum_ratio"] == (8, 8)
    assert kwargs["detection_threshold"] == 0.5
    assert kwargs["focal_detection_threshold"] == 0.25
    assert kwargs["labels"] is None
    assert kwargs["match"] == []
    assert not kwargs["is_yolo"]
    assert (tmp_path / "Pictures").is_dir()


def test_video_defaults(monkeypatch, camera):
    run(monkeypatch, *REQUIRED, "--capture-mode", "video", "--encoder-quality", "low")
    d.detect_and_capture.assert_not_called()
    kwargs = d.detect_and_record.call_args.kwargs
    assert kwargs["main_resolution"] == (1920, 1080)
    assert kwargs["encoder_quality"] == d.Quality.LOW


def test_custom_options(monkeypatch, camera, tmp_path):
    run(
        monkeypatch,
        *("--model", "yolov5s-fp16.tflite", "--focal-detection-threshold", "0.25"),
        *("--output", tmp_path / "output"),
        *("--low-resolution-width", "640", "--low-resolution-height", "480"),
        *("--label", LABELS, "--match", "cat", "--match", "dog"),
    )
    kwargs = d.detect_and_capture.call_args.kwargs
    assert kwargs["is_yolo"]
    assert kwargs["match"] == ["cat", "dog"]
    assert kwargs["labels"][0] == "person"
    assert kwargs["scaler_crop_maximum_ratio"] == (4608 / 640, 2592 / 480)
    assert (tmp_path / "output").is_dir()


def test_burst_must_be_positive(monkeypatch, camera):
    run(monkeypatch, *REQUIRED, "--burst", "0")
    assert d.detect_and_capture.call_args.kwargs["burst"] == 1


@pytest.mark.parametrize(
    "args",
    [
        ("--detection-threshold", "0"),
        ("--detection-threshold", "1.5"),
        ("--detection-threshold", "0.2"),
        ("--focal-detection-threshold", "0"),
        ("--label", LABELS, "--match", "capybara"),
        ("--hailo", "--label", HAILO_LABELS, "--match", "capybara"),
        ("--capture-mode", "hologram"),
    ],
)
def test_invalid_options(monkeypatch, camera, args):
    with pytest.raises(SystemExit) as error:
        run(monkeypatch, *REQUIRED, *args)
    assert error.value.code != 0
    d.detect_and_capture.assert_not_called()


def test_invalid_log_level(monkeypatch, camera):
    with pytest.raises(ValueError, match="Invalid log level"):
        run(monkeypatch, *REQUIRED, "--log-level", "loud")


def test_model_is_required(monkeypatch, camera):
    with pytest.raises(SystemExit):
        run(monkeypatch)


def test_focal_detection_threshold_defaults_to_detection_threshold(monkeypatch, camera):
    run(monkeypatch, "--model", "model.tflite", "--detection-threshold", "0.4")
    assert d.detect_and_capture.call_args.kwargs["focal_detection_threshold"] == 0.4


def test_startup_capture(monkeypatch, camera):
    run(monkeypatch, *REQUIRED, "--startup-capture")
    assert camera.capture_file.call_count == 2


@pytest.mark.parametrize(
    "config",
    [
        "default-config.toml",
        "fast-and-close-config.toml",
        "furthest-config.toml",
        "hailo-config.toml",
        "slow-and-far-config.toml",
    ],
)
def test_config_files(monkeypatch, camera, tmp_path, config):
    labels = HAILO_LABELS if config.startswith("hailo") else LABELS
    run(
        monkeypatch,
        *("--config", ROOT / "config" / config),
        *("--label", labels, "--output", tmp_path),
    )
    kwargs = d.detect_and_capture.call_args.kwargs
    assert len(kwargs["match"]) == 10
    assert isinstance(kwargs["interpreter"], d.Hailo) == config.startswith("hailo")
