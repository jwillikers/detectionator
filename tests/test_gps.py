import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import gps
import piexif
import pytest

import detectionator as d

GPS = piexif.GPSIFD


class StopLoop(BaseException):
    """Break out of an infinite loop without being caught as a regular exception."""


@pytest.fixture
def sleep(monkeypatch):
    mock = AsyncMock(side_effect=StopLoop)
    monkeypatch.setattr(asyncio, "sleep", mock)
    return mock


def make_gpsd(valid=gps.PACKET_SET | gps.MODE_SET, **fix):
    defaults = {
        "mode": gps.MODE_3D,
        "latitude": 44.5,
        "longitude": -75.25,
        "altitude": 100.0,
        "altHAE": 90.5,
        "speed": 10.0,
        "time": "2026-01-02T03:04:05.000Z",
    }
    gps_fix = gps.gpsfix()
    for name, value in (defaults | fix).items():
        # Catch any attributes which don't exist in the gpsd library.
        assert hasattr(gps_fix, name)
        setattr(gps_fix, name, value)
    return SimpleNamespace(
        read=AsyncMock(), valid=valid, satellites_used=7, fix=gps_fix
    )


def update(function, gpsd):
    metadata = {}
    with pytest.raises(StopLoop):
        asyncio.run(function(gpsd, metadata))
    return metadata


def test_update_gps_mp4_metadata(sleep):
    assert update(d.update_gps_mp4_metadata, make_gpsd()) == {
        "latitude": 44.5,
        "longitude": -75.25,
        "altitude": 100.0,
    }
    sleep.assert_awaited_once_with(600)


def test_update_gps_mp4_metadata_ignores_values_which_are_not_finite(sleep):
    gpsd = make_gpsd(altitude=gps.NaN)
    assert "altitude" not in update(d.update_gps_mp4_metadata, gpsd)


def test_update_gps_exif_metadata(sleep):
    metadata = update(d.update_gps_exif_metadata, make_gpsd())
    assert metadata == {
        GPS.GPSVersionID: (2, 3, 0, 0),
        GPS.GPSLatitudeRef: "N",
        GPS.GPSLatitude: ((44, 1), (30, 1), (0, 1)),
        GPS.GPSLongitudeRef: "W",
        GPS.GPSLongitude: ((75, 1), (15, 1), (0, 1)),
        GPS.GPSAltitudeRef: 0,
        GPS.GPSAltitude: (181, 2),
        GPS.GPSTimeStamp: ((3, 1), (4, 1), (5, 1)),
        GPS.GPSSatellites: "7",
        GPS.GPSMeasureMode: "3",
        GPS.GPSSpeedRef: "K",
        GPS.GPSSpeed: (36, 1),
        GPS.GPSProcessingMethod: b"GPS",
        GPS.GPSDateStamp: "2026:01:02",
    }
    sleep.assert_awaited_once_with(600)
    # Verify that piexif is able to serialize the values.
    assert (
        piexif.load(piexif.dump({"GPS": metadata}))["GPS"][GPS.GPSLatitudeRef] == b"N"
    )


def test_update_gps_exif_metadata_below_sea_level(sleep):
    metadata = update(d.update_gps_exif_metadata, make_gpsd(altHAE=-20.0))
    assert metadata[GPS.GPSAltitude] == (20, 1)
    assert metadata[GPS.GPSAltitudeRef] == 1


def test_update_gps_exif_metadata_values_which_are_not_finite(sleep):
    gpsd = make_gpsd(altHAE=gps.NaN, speed=gps.NaN, latitude=gps.NaN, longitude=gps.NaN)
    metadata = update(d.update_gps_exif_metadata, gpsd)
    assert metadata[GPS.GPSAltitude] == (0, 1)
    assert metadata[GPS.GPSSpeed] == (0, 1)
    assert GPS.GPSLatitude not in metadata
    assert GPS.GPSLongitude not in metadata


def test_update_gps_exif_metadata_near_zero_degrees(sleep):
    metadata = update(
        d.update_gps_exif_metadata, make_gpsd(latitude=0.5, longitude=0.5)
    )
    assert metadata[GPS.GPSLatitudeRef] == "N"
    assert metadata[GPS.GPSLongitudeRef] == "E"


@pytest.mark.parametrize(
    "function", [d.update_gps_mp4_metadata, d.update_gps_exif_metadata]
)
class TestUpdateGpsMetadata:
    @pytest.mark.parametrize(
        ("gpsd", "delay"),
        [
            (make_gpsd(valid=0), 0),
            (make_gpsd(valid=gps.PACKET_SET), 0),
            (make_gpsd(mode=gps.MODE_NO_FIX), 10),
            (make_gpsd(mode=0), 10),
        ],
    )
    def test_retries_without_a_fix(self, sleep, function, gpsd, delay):
        assert update(function, gpsd) == {}
        sleep.assert_awaited_once_with(delay)

    @pytest.mark.parametrize(
        ("exception", "message"),
        [
            (asyncio.IncompleteReadError(b"", 1), "Connection closed by server"),
            (TimeoutError(), "Timeout waiting for gpsd"),
            (RuntimeError("broken"), "Error: broken"),
        ],
    )
    def test_logs_errors(self, caplog, function, exception, message):
        caplog.set_level("INFO", logger="detectionator")
        gpsd = make_gpsd()
        gpsd.read.side_effect = exception
        asyncio.run(function(gpsd, {}))
        assert message in caplog.text
