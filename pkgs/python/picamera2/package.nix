{
  av,
  buildPythonPackage,
  fetchFromGitHub,
  ffmpeg-headless,
  hailort,
  jsonschema,
  lib,
  libarchive-c,
  libcamera,
  numpy,
  opencv4,
  openexr,
  pidng,
  piexif,
  pillow,
  setuptools,
  simplejpeg,
  tqdm,
  videodev2,
}:
buildPythonPackage rec {
  pname = "picamera2";
  version = "0.3.39";
  pyproject = true;

  src = fetchFromGitHub {
    owner = "raspberrypi";
    repo = "picamera2";
    tag = "v${version}";
    hash = "sha256-5O3wZTWCH1MVvZgSQPlM+9NYfPo5VP2bH2gBTFHNe7I=";
  };

  # Use the paths of the dependencies in the Nix store.
  # Displaying a preview with DRM requires pykms, which isn't in Nixpkgs, so make it optional.
  postPatch = ''
    substituteInPlace picamera2/__init__.py picamera2/picamera2.py \
      --replace-fail '"/usr/share/libcamera/' '"${libcamera}/share/libcamera/'
    substituteInPlace picamera2/outputs/ffmpegoutput.py \
      --replace-fail "['ffmpeg']" "['${lib.getExe ffmpeg-headless}']"
    substituteInPlace picamera2/previews/__init__.py \
      --replace-fail 'from .drm_preview import DrmPreview, list_devices' 'try:
        from .drm_preview import DrmPreview, list_devices
    except ModuleNotFoundError:
        DrmPreview = None
        list_devices = None'
  '';

  build-system = [ setuptools ];

  dependencies = [
    av
    hailort
    jsonschema
    libarchive-c
    libcamera
    numpy
    opencv4
    openexr
    pidng
    piexif
    pillow
    simplejpeg
    tqdm
    videodev2
  ];

  pythonImportsCheck = [
    "picamera2"
    "picamera2.devices"
    "picamera2.encoders"
    "picamera2.outputs"
  ];

  meta = {
    description = "Python interface to Raspberry Pi cameras based on libcamera";
    homepage = "https://github.com/raspberrypi/picamera2";
    license = lib.licenses.bsd2;
    platforms = [ "aarch64-linux" ];
  };
}
