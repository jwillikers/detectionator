# Raspberry Pi's fork of libcamera, which picamera2 is developed against.
{
  fetchFromGitHub,
  libcamera,
  python3Packages,
}:
(libcamera.override {
  inherit python3Packages;
  python3 = python3Packages.python;
  withTracing = false;
}).overrideAttrs
  (
    finalAttrs: prevAttrs: {
      pname = "libcamera-rpi";
      version = "0.8.0+rpt20261104";

      src = fetchFromGitHub {
        owner = "raspberrypi";
        repo = "libcamera";
        tag = "v${finalAttrs.version}";
        hash = "sha256-mw712B2f6nAOdoulJESYIf7+vbLGIafsMX4XXfOP4LI=";
      };

      mesonFlags = prevAttrs.mesonFlags ++ [
        "-Dcam=disabled"
        "-Dgstreamer=disabled"
        "-Dipas=rpi/vc4,rpi/pisp"
        "-Dlc-compliance=disabled"
        "-Dpipelines=rpi/vc4,rpi/pisp"
        "-Dtracing=disabled"
      ];

      meta = prevAttrs.meta // {
        changelog = "https://github.com/raspberrypi/libcamera/releases/tag/v${finalAttrs.version}";
        homepage = "https://github.com/raspberrypi/libcamera";
        # The pipelines depend on libpisp.
        platforms = [ "aarch64-linux" ];
      };
    }
  )
