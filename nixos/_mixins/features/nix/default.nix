{ inputs, username, ... }:
{
  nix = {
    channel.enable = false;
    gc = {
      automatic = true;
      dates = "Mon *-*-* 03:03:00";
      options = "--delete-older-than 30d";
    };
    nixPath = [ "nixpkgs=${inputs.nixpkgs}" ];
    settings = {
      auto-optimise-store = true;
      experimental-features = [
        "flakes"
        "nix-command"
      ];
      # Allow deploying unsigned packages which were built on another machine.
      trusted-users = [
        "root"
        username
      ];
    };
  };
}
