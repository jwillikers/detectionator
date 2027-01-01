{
  buildPythonPackage,
  fetchPypi,
  lib,
  setuptools,
}:
buildPythonPackage rec {
  pname = "videodev2";
  version = "0.0.4";
  pyproject = true;

  src = fetchPypi {
    inherit pname version;
    hash = "sha256-w0unBJHRSMI6CMus2O+r60E8/1uqlDp1SKxKvR6xnio=";
  };

  build-system = [ setuptools ];

  pythonImportsCheck = [ "videodev2" ];

  meta = {
    description = "Python bindings for the Video4Linux2 userspace API";
    homepage = "https://pypi.org/project/videodev2/";
    license = lib.licenses.bsd2;
    platforms = lib.platforms.linux;
  };
}
