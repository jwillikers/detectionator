# The firmware for the Hailo-8 and Hailo-8L.
{
  fetchurl,
  lib,
  stdenvNoCC,
}:
stdenvNoCC.mkDerivation (finalAttrs: {
  pname = "hailo-firmware";
  # This must match the version of hailort exactly.
  version = "4.24.0";

  src = fetchurl {
    url = "https://hailo-hailort.s3.eu-west-2.amazonaws.com/Hailo8/${finalAttrs.version}/FW/hailo8_fw.${finalAttrs.version}.bin";
    hash = "sha256-Pr6yCZh7sOSENTviN3TTiTkI3oQGkBbE43NhyHHYQzo=";
  };

  dontUnpack = true;

  installPhase = ''
    runHook preInstall
    install -D --mode=0644 $src $out/lib/firmware/hailo/hailo8_fw.bin
    runHook postInstall
  '';

  meta = {
    description = "Firmware for the Hailo-8 and Hailo-8L AI accelerators";
    homepage = "https://github.com/hailo-ai/hailort-drivers";
    license = lib.licenses.unfree;
    platforms = lib.platforms.linux;
    sourceProvenance = [ lib.sourceTypes.binaryFirmware ];
  };
})
