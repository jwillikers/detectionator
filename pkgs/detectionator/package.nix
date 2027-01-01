{ lib, python3Packages }:
python3Packages.buildPythonApplication {
  pname = "detectionator";
  version = "0.0.1";
  pyproject = false;

  src = lib.fileset.toSource {
    root = ../..;
    fileset = lib.fileset.unions [
      ../../config
      ../../detectionator.py
      ../../exif_utils.py
      ../../models
      ../../pyproject.toml
      ../../tests
      ../../xmp_utils.py
    ];
  };

  dependencies = with python3Packages; [
    ai-edge-litert
    configargparse
    gps
    hailort
    numpy
    opencv4
    picamera2
    piexif
    python-dateutil
    sdnotify
  ];

  installPhase = ''
    runHook preInstall
    install -D --mode=0755 detectionator.py $out/bin/detectionator
    install -D --mode=0644 --target-directory=$out/${python3Packages.python.sitePackages} exif_utils.py xmp_utils.py
    install -D --mode=0644 --target-directory=$out/share/detectionator/models models/*
    runHook postInstall
  '';

  nativeCheckInputs = [ python3Packages.pytestCheckHook ];

  # The unit tests use stubs, so also verify that the program starts with the actual dependencies.
  postCheck = ''
    HOME=$(mktemp -d) $out/bin/detectionator --help > /dev/null
  '';

  meta = {
    description = "Raspberry Pi camera for taking pictures using object detection";
    homepage = "https://github.com/jwillikers/detectionator";
    license = lib.licenses.gpl3Only;
    mainProgram = "detectionator";
    platforms = [ "aarch64-linux" ];
  };
}
