"""Test the detection loops with a fake camera."""

import asyncio
import datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

import detectionator as d

MAX_WINDOW = (0, 0, 4608, 2592)
CAT = (0.9, [10, 10, 20, 20], "cat")
MAYBE_CAT = (0.3, [10, 10, 20, 20], "cat")


class StopLoop(Exception):
    """Break out of the infinite detection loop."""


class Clock:
    """A clock which only advances when sleeping."""

    def __init__(self):
        self.time = datetime.datetime(2026, 1, 1)

    def now(self):
        return self.time

    def sleep(self, seconds):
        self.time += datetime.timedelta(seconds=seconds)


@pytest.fixture(autouse=True)
def clock(monkeypatch):
    clock = Clock()
    monkeypatch.setattr(d.time, "sleep", clock.sleep)
    monkeypatch.setattr(d, "datetime", SimpleNamespace(datetime=clock))
    return clock


@pytest.fixture
def picam2():
    camera = MagicMock()
    camera.camera_controls = {"ScalerCrop": (None, MAX_WINDOW, None)}
    camera.wait.return_value = True
    return camera


def af_windows(picam2):
    return [call.args[0]["AfWindows"] for call in picam2.set_controls.call_args_list]


def run(function, monkeypatch, picam2, results, **kwargs):
    """Run a detection loop until there are no more inference results."""
    monkeypatch.setattr(d, "inference", MagicMock(side_effect=[*results, StopLoop]))
    arguments = {
        "picam2": picam2,
        "interpreter": None,
        "labels": {1: "cat"},
        "match": ["cat"],
        "scaler_crop_maximum_ratio": (8, 8),
        "scaler_crop_maximum_offset": (0, 0),
        "main_resolution": (4608, 2592),
        "has_autofocus": True,
        "frame": 100,
        "gap": 0,
        "detection_threshold": 0.5,
        "focal_detection_threshold": 0.25,
        "is_yolo": False,
        "bounding_box_scale_factor": 1,
    }
    with pytest.raises(StopLoop):
        asyncio.run(function(**(arguments | kwargs)))


def capture(monkeypatch, picam2, results, **kwargs):
    arguments = {"gps_exif_metadata": {}, "burst": 1, "output_directory": "/pictures"}
    run(d.detect_and_capture, monkeypatch, picam2, results, **(arguments | kwargs))
    return [call.args[0] for call in picam2.capture_file.call_args_list]


def test_capture_nothing_detected(monkeypatch, picam2):
    assert capture(monkeypatch, picam2, [[], []]) == []
    picam2.autofocus_cycle.assert_not_called()


def test_capture_detection(monkeypatch, picam2):
    gps_metadata = {1: "N"}
    files = capture(monkeypatch, picam2, [[CAT]], gps_exif_metadata=gps_metadata)
    assert files == ["/pictures/cat-100.jpg"]
    assert picam2.capture_file.call_args.kwargs["exif_data"] == {"GPS": gps_metadata}
    # The box is scaled to the sensor size, doubled, and converted to a position and size.
    assert af_windows(picam2) == [[(40, 40, 160, 160)]]


def test_capture_numbers_frames_and_waits_for_the_gap(monkeypatch, picam2):
    sleep = AsyncMock()
    monkeypatch.setattr(asyncio, "sleep", sleep)
    assert capture(monkeypatch, picam2, [[CAT], [CAT]], gap=3) == [
        "/pictures/cat-100.jpg",
        "/pictures/cat-101.jpg",
    ]
    assert [call.args for call in sleep.await_args_list] == [(3,), (3,)]


def test_capture_burst(monkeypatch, picam2):
    assert capture(monkeypatch, picam2, [[CAT]], burst=3) == [
        "/pictures/cat-100.jpg",
        "/pictures/cat-101.jpg",
        "/pictures/cat-102.jpg",
    ]


def test_capture_without_labels(monkeypatch, picam2):
    files = capture(monkeypatch, picam2, [[CAT[:2]]], labels=None)
    assert files == ["/pictures/detection-100.jpg"]


def test_capture_without_autofocus(monkeypatch, picam2):
    assert len(capture(monkeypatch, picam2, [[CAT]], has_autofocus=False)) == 1
    picam2.autofocus_cycle.assert_not_called()


def test_capture_possible_detection_only_focuses(monkeypatch, picam2):
    assert capture(monkeypatch, picam2, [[MAYBE_CAT]]) == []
    assert af_windows(picam2) == [[(40, 40, 160, 160)]]
    picam2.autofocus_cycle.assert_called_once()


def test_capture_retries_failed_autofocus_with_the_full_window(monkeypatch, picam2):
    picam2.wait.return_value = False
    assert len(capture(monkeypatch, picam2, [[CAT]])) == 1
    assert af_windows(picam2)[-1] == [MAX_WINDOW]
    assert picam2.autofocus_cycle.call_count == 2


def test_capture_confident_detection_alongside_possible_detection(monkeypatch, picam2):
    assert len(capture(monkeypatch, picam2, [[CAT, MAYBE_CAT]])) == 1


@pytest.fixture
def ffmpeg_output(monkeypatch):
    mock = MagicMock()
    monkeypatch.setattr(d, "FfmpegOutput", mock)
    return mock


def record(monkeypatch, picam2, results, output_directory, **kwargs):
    encoder = SimpleNamespace(output=[], running=False)
    arguments = {
        "gps_mp4_metadata": {},
        "encoder": encoder,
        "encoder_quality": d.Quality.HIGH,
        "audio": False,
        "output_directory": output_directory,
    }
    run(d.detect_and_record, monkeypatch, picam2, results, **(arguments | kwargs))
    return encoder


# With 1/8 of a second between detections, stop after exceeding the minimum of six seconds.
# The minimum recording time is truncated to whole seconds.
UNTIL_STOPPED = [[]] * (7 * 8)


def test_record_detection(monkeypatch, picam2, ffmpeg_output, tmp_path):
    encoder = record(monkeypatch, picam2, [[CAT], *UNTIL_STOPPED], tmp_path)
    command = ffmpeg_output.call_args.args[0]
    assert command.endswith(f" {tmp_path}/cat-100.mp4")
    assert "location" not in command
    ffmpeg_output.return_value.start.assert_called_once()
    ffmpeg_output.return_value.stop.assert_called_once()
    picam2.start_encoder.assert_called_once_with(encoder, quality=d.Quality.HIGH)
    picam2.stop_encoder.assert_called_once_with(encoder)
    assert encoder.output == []


def test_record_continues_while_detecting(monkeypatch, picam2, ffmpeg_output, tmp_path):
    results = [[CAT], *UNTIL_STOPPED[1:], [CAT], *UNTIL_STOPPED]
    record(monkeypatch, picam2, results, tmp_path)
    ffmpeg_output.assert_called_once()


def test_record_leaves_a_running_encoder_alone(
    monkeypatch, picam2, ffmpeg_output, tmp_path
):
    stream = object()
    encoder = SimpleNamespace(output=stream, running=True)
    record(monkeypatch, picam2, [[CAT], *UNTIL_STOPPED], tmp_path, encoder=encoder)
    picam2.start_encoder.assert_not_called()
    picam2.stop_encoder.assert_not_called()
    assert encoder.output == [stream]


def test_record_gps_metadata(monkeypatch, picam2, ffmpeg_output, tmp_path):
    location = {"latitude": 44.5, "longitude": -75.25, "altitude": 100.0}
    results = [[CAT], *UNTIL_STOPPED]
    record(monkeypatch, picam2, results, tmp_path, gps_mp4_metadata=location)
    assert "location=-75.25+44.5+100.0" in ffmpeg_output.call_args.args[0]
    assert (tmp_path / "cat-100.mp4.xmp").read_text() == d.xmp_xml(100.0, 44.5, -75.25)


def test_record_gps_metadata_without_altitude(
    monkeypatch, picam2, ffmpeg_output, tmp_path
):
    location = {"latitude": 44.5, "longitude": -75.25}
    results = [[CAT], *UNTIL_STOPPED]
    record(monkeypatch, picam2, results, tmp_path, gps_mp4_metadata=location)
    assert "location=-75.25+44.5 " in ffmpeg_output.call_args.args[0]
    assert "GPSAltitude" not in (tmp_path / "cat-100.mp4.xmp").read_text()


def test_record_nothing_detected(monkeypatch, picam2, ffmpeg_output, tmp_path):
    record(monkeypatch, picam2, [[], [MAYBE_CAT]], tmp_path)
    ffmpeg_output.assert_not_called()


def test_capture_names_the_most_confident_detection_first(monkeypatch, picam2):
    dog = (0.6, [100, 100, 120, 120], "dog")
    assert capture(monkeypatch, picam2, [[dog, CAT]]) == ["/pictures/cat-dog-100.jpg"]
    assert len(af_windows(picam2)[0]) == 2
