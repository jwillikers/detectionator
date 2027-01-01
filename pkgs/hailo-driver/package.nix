# The PCIe driver for the Hailo-8 and Hailo-8L.
{
  fetchFromGitHub,
  kernel,
  lib,
  stdenv,
}:
stdenv.mkDerivation (finalAttrs: {
  pname = "hailo-driver";
  # This must match the version of hailort exactly.
  version = "4.24.0";

  src = fetchFromGitHub {
    owner = "hailo-ai";
    repo = "hailort-drivers";
    tag = "v${finalAttrs.version}";
    hash = "sha256-2yEKd6n/qReRXGIGMp3LjE0hM32qvaqOiIFxhT5h+yQ=";
  };

  nativeBuildInputs = kernel.moduleBuildDependencies;

  hardeningDisable = [ "pic" ];

  makeFlags = kernel.commonMakeFlags ++ [
    "-C"
    "${kernel.dev}/lib/modules/${kernel.modDirVersion}/build"
  ];

  preBuild = ''
    makeFlagsArray+=("M=$PWD/linux/pcie")
  '';

  buildFlags = [ "modules" ];

  installFlags = [ "INSTALL_MOD_PATH=${placeholder "out"}" ];
  installTargets = [ "modules_install" ];

  meta = {
    description = "PCIe driver for Hailo AI accelerators";
    homepage = "https://github.com/hailo-ai/hailort-drivers";
    license = lib.licenses.gpl2Only;
    platforms = lib.platforms.linux;
  };
})
