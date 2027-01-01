{
  argcomplete,
  buildPythonPackage,
  cmake,
  contextlib2,
  hailort,
  netaddr,
  netifaces,
  numpy,
  pybind11,
  setuptools,
  wheel,
}:
buildPythonPackage {
  pname = "hailort";
  inherit (hailort) version src;
  pyproject = true;

  sourceRoot = "${hailort.src.name}/hailort/libhailort/bindings/python/platform";

  # Use pybind11 from Nixpkgs, which is new enough for the current version of Python.
  postPatch = ''
    chmod -R u+w ../src
    substituteInPlace ../src/CMakeLists.txt \
      --replace-fail 'include(''${HAILO_EXTERNALS_CMAKE_SCRIPTS}/pybind11.cmake)' 'find_package(pybind11 CONFIG REQUIRED)'
    # These lambdas return tuples of different sizes, which are different types in pybind11 3.
    substituteInPlace ../src/pyhailort.cpp \
      --replace-fail '"shape", [](const hailo_vstream_info_t &self) {' '"shape", [](const hailo_vstream_info_t &self) -> py::tuple {' \
      --replace-fail '"shape", [](const hailo_stream_info_t &self) {' '"shape", [](const hailo_stream_info_t &self) -> py::tuple {' \
      --replace-fail '[](const hailo_vstream_info_t &vstream_info) { // __getstate__' '[](const hailo_vstream_info_t &vstream_info) -> py::tuple { // __getstate__'
  '';

  build-system = [
    setuptools
    wheel
  ];

  nativeBuildInputs = [ cmake ];

  # The build invokes CMake itself.
  dontUseCmakeConfigure = true;

  buildInputs = [ pybind11 ];

  env = {
    HAILORT_INCLUDE_DIR = "${hailort}/include";
    LIBHAILORT_PATH = "${hailort}/lib/libhailort.so";
  };

  dependencies = [
    argcomplete
    contextlib2
    netaddr
    netifaces
    numpy
  ];

  # This isn't actually used.
  pythonRemoveDeps = [ "future" ];

  pythonImportsCheck = [ "hailo_platform" ];

  meta = hailort.meta // {
    description = "Python bindings for HailoRT";
    mainProgram = "hailo";
  };
}
