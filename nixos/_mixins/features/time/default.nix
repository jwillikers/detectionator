_: {
  # Use the GPS for time in addition to the default NTP servers.
  # gpsd connects to these sockets, which are named after its devices.
  # Set a large delay to allow the NMEA source to overlap with the other sources and avoid the falseticker status.
  services.chrony = {
    enable = true;
    extraConfig = ''
      refclock SOCK /run/chrony.ttyAMA0.sock refid GPS precision 1e-1 offset 0.9999
      refclock SOCK /run/chrony.pps1.sock refid PPS precision 1e-7
    '';
  };
  time.timeZone = "UTC";
}
