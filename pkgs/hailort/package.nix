# Version 4 of HailoRT supports the Hailo-8 and Hailo-8L, which is used by the Raspberry Pi AI Kit.
# Version 5 only supports newer chips.
# The version must match the versions of hailo-driver and hailo-firmware exactly.
{
  buildPackages,
  cmake,
  fetchFromGitHub,
  fetchFromGitLab,
  lib,
  stdenv,
}:
let
  # The dependencies which the CMake build would otherwise download with FetchContent.
  # These are keyed by the name of the file in hailort/cmake/external, which pins the revision.
  externals = {
    cli11 = fetchFromGitHub {
      owner = "hailo-ai";
      repo = "CLI11";
      rev = "ae78ac41cf225706e83f57da45117e3e90d4a5b4";
      hash = "sha256-KGoPg8vIIq3Ue0VLrmz/rxWVkDJ+27XWJki+iJ0o7uw=";
    };
    dotwriter = fetchFromGitHub {
      owner = "hailo-ai";
      repo = "DotWriter";
      rev = "e5fa8f281adca10dd342b1d32e981499b8681daf";
      hash = "sha256-1cJ23AqM+9aYxGVM07nkkY77xClii4znVMCFbf+Sdio=";
    };
    eigen = fetchFromGitLab {
      owner = "libeigen";
      repo = "eigen";
      rev = "3147391d946bb4b6c68edd901f2add6ac1f31f8c";
      hash = "sha256-1/4xMetKMDOgZgzz3WMxfHUEpmdAm52RqZvz6i0mLEw=";
    };
    json = fetchFromGitHub {
      owner = "ArthurSonzogni";
      repo = "nlohmann_json_cmake_fetchcontent";
      rev = "391786c6c3abdd3eeb993a3154f1f2a4cfe137a0";
      hash = "sha256-5A18zFqbgDc99pqQUPcpwHi89WXb8YVR9VEwO18jH2I=";
    };
    protobuf = fetchFromGitHub {
      owner = "protocolbuffers";
      repo = "protobuf";
      rev = "f0dc78d7e6e331b8c6bb2d5283e06aa26883ca7c";
      hash = "sha256-VZQEFHq17UsTH5CZZOcJBKiScGV2xPJ/e6gkkVliRCU=";
    };
    readerwriterqueue = fetchFromGitHub {
      owner = "cameron314";
      repo = "readerwriterqueue";
      rev = "435e36540e306cac40fcfeab8cc0a22d48464509";
      hash = "sha256-dMHT21htCuMiu2sonYEPigmPFpk7a6OYMYXPCuTLA2o=";
    };
    spdlog = fetchFromGitHub {
      owner = "gabime";
      repo = "spdlog";
      rev = "27cb4c76708608465c413f6d0e6b8d99a4d84302";
      hash = "sha256-F7khXbMilbh5b+eKnzcB0fPPWQqUHqAYPWJb83OnUKQ=";
    };
    xxhash = fetchFromGitHub {
      owner = "Cyan4973";
      repo = "xxHash";
      rev = "bbb27a5efb85b92a0486cf361a8635715a53f6ba";
      hash = "sha256-kofPs01jb189LUjYHHt+KxDifZQWl0Hm779711mvWtI=";
    };
  };
in
stdenv.mkDerivation (finalAttrs: {
  pname = "hailort";
  version = "4.24.0";

  src = fetchFromGitHub {
    owner = "hailo-ai";
    repo = "hailort";
    tag = "v${finalAttrs.version}";
    hash = "sha256-NMjAtIyQkX/cJoI7JjB8KRWMJGG4Pzqw0hDXkyR6kQg=";
  };

  # Fail early if the revisions of the dependencies don't match the ones pinned upstream.
  # The dependencies must be writable, since protobuf is built in this directory.
  # The nested build of protobuf clears the environment and uses all of the CPU cores, neither of which work well with Nix.
  postPatch = ''
    substituteInPlace hailort/cmake/execute_cmake.cmake \
      --replace-fail 'if(CMAKE_HOST_UNIX)' 'if(FALSE)' \
      --replace-fail '-j''${cores_count}' '-j$ENV{NIX_BUILD_CORES}'
    substituteInPlace hailort/cmake/external/protobuf.cmake \
      --replace-fail '-DCMAKE_INSTALL_PREFIX=' '-DCMAKE_C_COMPILER=$ENV{CC_FOR_BUILD} -DCMAKE_CXX_COMPILER=$ENV{CXX_FOR_BUILD} -DCMAKE_INSTALL_LIBDIR=lib -DCMAKE_INSTALL_PREFIX='
  ''
  + lib.concatStrings (
    lib.mapAttrsToList (name: source: ''
      grep --quiet --fixed-strings '${source.rev}' hailort/cmake/external/${name}.cmake || {
        echo "The revision of ${name} doesn't match hailort/cmake/external/${name}.cmake." >&2
        exit 1
      }
      mkdir -p hailort/external
      cp -r --no-preserve=mode ${source} hailort/external/${name}-src
    '') externals
  );

  # The nested build of protobuf provides the compiler for protobuf files, which runs on the machine doing the build.
  depsBuildBuild = [ buildPackages.stdenv.cc ];

  nativeBuildInputs = [ cmake ];

  cmakeFlags = [ (lib.cmakeBool "FETCHCONTENT_FULLY_DISCONNECTED" true) ];

  # The bundled dependencies support versions of CMake which are too old for CMake 4.
  # This is set in the environment so that it also applies to the nested build of protobuf.
  env.CMAKE_POLICY_VERSION_MINIMUM = "3.5";

  meta = {
    description = "Runtime library and command-line utility for Hailo AI accelerators";
    homepage = "https://github.com/hailo-ai/hailort";
    license = with lib.licenses; [
      lgpl21Only
      mit
    ];
    mainProgram = "hailortcli";
    platforms = [
      "aarch64-linux"
      "x86_64-linux"
    ];
  };
})
