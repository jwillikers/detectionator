{
  config,
  hailo,
  lib,
  pkgs,
  ...
}:
let
  user = config.users.users.detectionator;
  models = "${pkgs.detectionator}/share/detectionator/models";
  # Use the same config files as the Raspberry Pi OS installation, but with the paths for NixOS.
  baseConfig = if hailo then "hailo-config.toml" else "default-config.toml";
  settings =
    (lib.importTOML (../../../../config + "/${baseConfig}")).detectionator
    // {
      output = "${user.home}/Pictures";
    }
    // (
      if hailo then
        {
          label = "${models}/coco_labels_hailo.txt";
          model = "${pkgs.hailo-yolov8s}";
        }
      else
        {
          label = "${models}/coco_labels.txt";
          model = "${models}/mobilenet_v2.tflite";
        }
    );
in
{
  environment = {
    etc."detectionator/config.toml".source =
      (pkgs.formats.toml { }).generate "detectionator-config.toml"
        {
          detectionator = settings;
        };
    systemPackages = [ pkgs.detectionator ] ++ lib.optional hailo pkgs.hailort;
  };

  # Keep this in sync with etc/systemd/system/detectionator.service.
  systemd.services.detectionator = {
    description = "The Detectionator for capturing photographs using object detection";
    after = [
      "gpsd.service"
      "multi-user.target"
    ];
    wants = [ "gpsd.service" ];
    wantedBy = [ "multi-user.target" ];
    environment = {
      HAILORT_LOGGER_PATH = "/var/log/detectionator";
      LIBCAMERA_LOG_LEVELS = "INFO";
      PYTHONUNBUFFERED = "true";
    };
    restartTriggers = [ config.environment.etc."detectionator/config.toml".source ];
    serviceConfig = {
      Type = "notify";
      NotifyAccess = "main";
      ExecStartPre = "${lib.getExe' pkgs.coreutils "sleep"} 5";
      ExecStart = "${lib.getExe pkgs.detectionator} --systemd-notify";
      Restart = "on-failure";
      RestartSec = 10;
      TimeoutStartSec = "5min";
      KillMode = "process";
      LogsDirectory = "detectionator";
      User = "detectionator";
      Group = "detectionator";

      # Steal all of the CPU time.
      Nice = -19;
      CPUSchedulingPolicy = "fifo";
      CPUSchedulingPriority = 90;
      AmbientCapabilities = [
        "CAP_SYS_ADMIN"
        "CAP_SYS_NICE"
      ];
      IOSchedulingClass = "realtime";
      IOSchedulingPriority = 1;
    };
  };
}
