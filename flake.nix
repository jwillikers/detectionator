{
  description = "A Raspberry Pi camera for taking pictures using object detection";

  nixConfig = {
    extra-substituters = [ "https://nixos-raspberrypi.cachix.org" ];
    extra-trusted-public-keys = [
      "nixos-raspberrypi.cachix.org-1:4iMO9LXa8BqhU+Rpg6LQKiGa2lsNh/j2oiYLNOQ5sPI="
    ];
  };

  inputs = {
    deploy-rs = {
      url = "github:serokell/deploy-rs";
      inputs = {
        nixpkgs.follows = "nixpkgs";
        utils.follows = "flake-utils";
      };
    };
    flake-utils.url = "github:numtide/flake-utils";
    nix-update-scripts = {
      url = "github:jwillikers/nix-update-scripts";
      inputs = {
        flake-utils.follows = "flake-utils";
        nixpkgs.follows = "nixpkgs";
        pre-commit-hooks.follows = "pre-commit-hooks";
        treefmt-nix.follows = "treefmt-nix";
      };
    };
    # Don't override the nixpkgs input here.
    # Otherwise, the kernel won't be available in the binary cache.
    nixos-raspberrypi.url = "github:nvmd/nixos-raspberrypi/main";
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-26.11";
    pre-commit-hooks = {
      url = "github:cachix/pre-commit-hooks.nix";
      inputs.nixpkgs.follows = "nixpkgs";
    };
    treefmt-nix = {
      url = "github:numtide/treefmt-nix";
      inputs.nixpkgs.follows = "nixpkgs";
    };
  };

  outputs =
    {
      self,
      deploy-rs,
      flake-utils,
      nix-update-scripts,
      nixos-raspberrypi,
      nixpkgs,
      pre-commit-hooks,
      treefmt-nix,
    }@inputs:
    let
      inherit (nixpkgs) lib;
      overlays = import ./overlays { inherit inputs; };
      # The firmware for the Raspberry Pi AI Kit is proprietary.
      allowUnfreePredicate = package: lib.getName package == "hailo-firmware";
      mkRaspberryPiSystem =
        {
          # Support the Raspberry Pi AI Kit.
          # This requires building the kernel, since the binary cache doesn't provide what's needed to build the driver.
          hailo,
          # Cross-compile the kernel and HailoRT from an x86_64 machine.
          # Everything else is built for aarch64, which uses emulation for the few packages not in the binary cache.
          cross ? false,
        }:
        nixos-raspberrypi.lib.nixosSystem {
          inherit nixpkgs;
          specialArgs = {
            inherit cross hailo inputs;
            hostname = "detectionator";
            stateVersion = "26.11";
            username = "jordan";
          };
          modules = [
            ./nixos
            {
              nixpkgs = {
                config = { inherit allowUnfreePredicate; };
                overlays = lib.mkAfter ([ overlays.additions ] ++ lib.optional cross overlays.cross-hailort);
              };
            }
          ];
        };
    in
    flake-utils.lib.eachDefaultSystem (
      system:
      let
        pkgs = import nixpkgs {
          inherit system;
          config = { inherit allowUnfreePredicate; };
          overlays = [ overlays.additions ];
        };
        pre-commit = pre-commit-hooks.lib.${system}.run (
          import ./pre-commit-hooks.nix { inherit pkgs treefmtEval; }
        );
        # The unit tests provide stubs for the modules which require a Raspberry Pi in tests/conftest.py.
        python = pkgs.python3.withPackages (
          python3Packages: with python3Packages; [
            configargparse
            gps
            numpy
            opencv4
            piexif
            pytest
            python-dateutil
            sdnotify
          ]
        );
        treefmtEval = treefmt-nix.lib.evalModule pkgs ./treefmt.nix;
      in
      with pkgs;
      {
        apps = {
          inherit (nix-update-scripts.apps.${system}) update-nix-direnv update-nixos-release;
        };
        checks.pytest = runCommand "detectionator-pytest" { nativeBuildInputs = [ python ]; } ''
          cd ${
            lib.fileset.toSource {
              root = ./.;
              fileset = lib.fileset.unions [
                ./config
                (lib.fileset.fileFilter (file: file.hasExt "txt") ./models)
                ./detectionator.py
                ./exif_utils.py
                ./pyproject.toml
                ./tests
                ./xmp_utils.py
              ];
            }
          }
          PYTHONDONTWRITEBYTECODE=1 pytest -p no:cacheprovider
          touch $out
        '';
        devShells.default = mkShell {
          inherit (pre-commit) shellHook;
          nativeBuildInputs = [
            asciidoctor
            pkgs.deploy-rs
            fish
            just
            lychee
            python
            treefmtEval.config.build.wrapper
            uv
          ]
          # Make formatters available for IDE's.
          ++ (builtins.attrValues treefmtEval.config.build.programs)
          ++ pre-commit.enabledPackages;
        };
        formatter = treefmtEval.config.build.wrapper;
        packages = {
          inherit (pkgs) hailort;
          default = self.packages.${system}.detectionator-sd-image;
          detectionator-sd-image = self.nixosConfigurations.detectionator.config.system.build.sdImage;
          detectionator-sd-image-native =
            self.nixosConfigurations.detectionator-native.config.system.build.sdImage;
          detectionator-cpu-sd-image = self.nixosConfigurations.detectionator-cpu.config.system.build.sdImage;
          detectionator-cpu-sd-image-native =
            self.nixosConfigurations.detectionator-cpu-native.config.system.build.sdImage;
        }
        // lib.optionalAttrs (system == "aarch64-linux") { inherit (pkgs) detectionator; };
      }
    )
    // {
      inherit overlays;
      deploy = {
        # The image has no SSH keys, so connect as the regular user and prompt for its sudo password.
        interactiveSudo = true;
        nodes = lib.genAttrs [ "detectionator" "detectionator-cpu" ] (name: {
          hostname = "detectionator.local";
          profiles.system = {
            path = deploy-rs.lib.aarch64-linux.activate.nixos self.nixosConfigurations.${name};
            user = "root";
          };
        });
        sshUser = "jordan";
      };
      nixosConfigurations = {
        detectionator = mkRaspberryPiSystem {
          cross = true;
          hailo = true;
        };
        detectionator-native = mkRaspberryPiSystem { hailo = true; };
        # Use TensorFlow Lite on the CPU instead of the Raspberry Pi AI Kit.
        detectionator-cpu = mkRaspberryPiSystem {
          cross = true;
          hailo = false;
        };
        detectionator-cpu-native = mkRaspberryPiSystem { hailo = false; };
      };
    };
}
