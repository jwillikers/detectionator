{
  hostname,
  lib,
  username,
  ...
}:
{
  networking = {
    dhcpcd.enable = false;
    firewall.enable = true;
    hostName = hostname;
    networkmanager = {
      enable = true;
      # Don't pull in insane dependencies through the NetworkManager plugins.
      plugins = lib.mkForce [ ];
      wifi = {
        backend = "iwd";
        powersave = false;
      };
    };
    nftables.enable = true;
  };
  # Advertise the hostname with mDNS, i.e. detectionator.local.
  services.avahi = {
    enable = true;
    nssmdns4 = true;
    settings.publish = {
      disable-publishing = false;
      publish-addresses = true;
    };
  };
  # Workaround https://github.com/NixOS/nixpkgs/issues/180175
  systemd.services.NetworkManager-wait-online.enable = false;
  users.users.${username}.extraGroups = [ "networkmanager" ];
}
