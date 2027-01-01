{
  buildPythonPackage,
  fetchPypi,
  lib,
  numpy,
  setuptools,
}:
buildPythonPackage rec {
  pname = "pidng";
  version = "4.0.9";
  pyproject = true;

  src = fetchPypi {
    inherit pname version;
    hash = "sha256-Vg6wCAhvinFf2eGrmYgXp9TIUAp/Fhuc5q9asnUB+Cw=";
  };

  build-system = [ setuptools ];

  dependencies = [ numpy ];

  pythonImportsCheck = [ "pidng" ];

  meta = {
    description = "Create Adobe DNG raw files from Bayer data";
    homepage = "https://github.com/schoolpost/PiDNG";
    license = lib.licenses.mit;
  };
}
