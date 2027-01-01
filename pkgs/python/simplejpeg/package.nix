{
  buildPythonPackage,
  cmake,
  cython,
  fetchPypi,
  lib,
  libjpeg_turbo,
  numpy,
  setuptools,
}:
buildPythonPackage rec {
  pname = "simplejpeg";
  version = "1.10.1";
  pyproject = true;

  src = fetchPypi {
    inherit pname version;
    hash = "sha256-yAhuozUCY9/0jQSU5ssAfqKu37kklJTSXRAMIQxEet4=";
  };

  build-system = [
    cython
    numpy
    setuptools
  ];

  # The build checks for CMake even though it's only used to build the bundled version of libjpeg-turbo.
  nativeBuildInputs = [ cmake ];
  dontUseCmakeConfigure = true;

  # Use libjpeg-turbo from Nixpkgs instead of building the bundled version.
  env.SIMPLEJPEG_DYNAMIC_LINKING = "1";

  buildInputs = [ libjpeg_turbo ];

  dependencies = [ numpy ];

  pythonImportsCheck = [ "simplejpeg" ];

  meta = {
    description = "Fast JPEG encoding and decoding with libjpeg-turbo";
    homepage = "https://github.com/jfolz/simplejpeg";
    license = lib.licenses.mit;
  };
}
