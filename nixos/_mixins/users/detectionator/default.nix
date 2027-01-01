_: {
  users.groups.detectionator.gid = 818;
  users.users.detectionator = {
    description = "Primary account taking photographs with object-detection";
    createHome = true;
    extraGroups = [
      "render"
      "systemd-journal"
      "video"
    ];
    group = "detectionator";
    home = "/home/detectionator";
    isSystemUser = true;
    uid = 818;
  };
}
