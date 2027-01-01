_: {
  services.gpsd = {
    enable = true;
    # The Raspberry Pi 5 has a built-in RTC which uses pps0.
    devices = [
      "/dev/ttyAMA0"
      "/dev/pps1"
    ];
    nowait = true;
  };
  systemd.services.gpsd = {
    # gpsd only connects to chrony's sockets when starting.
    after = [ "chronyd.service" ];
    wants = [ "chronyd.service" ];
  };
}
