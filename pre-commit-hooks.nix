{ pkgs, treefmtEval, ... }:
{
  src = ./.;
  hooks = {
    check-added-large-files = {
      enable = true;
      excludes = [
        "\\.avif"
        "\\.bmp"
        "\\.gif"
        "\\.jpeg"
        "\\.jpg"
        "\\.png"
        "\\.svg"
        "\\.tflite"
        "\\.tiff"
        "\\.webp"
      ];
    };
    check-builtin-literals.enable = true;
    check-case-conflicts.enable = true;
    check-executables-have-shebangs.enable = true;

    # todo Not integrated with Nix?
    check-format = {
      enable = true;
      entry = "${treefmtEval.config.build.wrapper}/bin/treefmt --fail-on-change";
      # Concurrent instances of treefmt time out waiting for the lock on its cache.
      require_serial = true;
    };

    check-json.enable = true;
    check-python.enable = true;
    check-shebang-scripts-are-executable.enable = true;
    check-toml.enable = true;
    check-yaml.enable = true;
    deadnix.enable = true;
    detect-private-keys.enable = true;
    editorconfig-checker = {
      enable = true;
      excludes = [ "\\.tflite" ];
    };
    end-of-file-fixer = {
      enable = true;
      excludes = [ "\\.patch" ];
    };
    fix-byte-order-marker.enable = true;
    # todo Broken for 24.05 branch
    # flake-checker.enable = true;
    forbid-new-submodules.enable = true;
    # todo Enable lychee when asciidoc is supported.
    # See https://github.com/lycheeverse/lychee/issues/291
    # lychee.enable = true;
    mixed-line-endings.enable = true;
    nil.enable = true;
    python-debug-statements.enable = true;
    strip-location-metadata = {
      name = "Strip location metadata";
      description = "Strip geolocation metadata from image files";
      enable = true;
      entry = "${pkgs.exiftool}/bin/exiftool -duplicates -overwrite_original '-gps*='";
      package = pkgs.exiftool;
      types = [ "image" ];
    };
    trim-trailing-whitespace = {
      enable = true;
      excludes = [ "\\.patch" ];
    };
    yamllint.enable = true;
  };
}
