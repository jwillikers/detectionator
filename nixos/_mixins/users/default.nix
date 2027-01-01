{ pkgs, username, ... }:
{
  imports = [
    ./detectionator
    (./. + "/${username}")
  ];
  users.users.${username} = {
    extraGroups = [
      "dialout"
      "systemd-journal"
      "video"
      "wheel"
    ];
    isNormalUser = true;
    shell = pkgs.fish;
  };
}
