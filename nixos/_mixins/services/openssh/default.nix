_: {
  services.openssh = {
    enable = true;
    settings = {
      ClientAliveCountMax = 4;
      ClientAliveInterval = 90;
      # The image has no SSH keys, so the regular user must be able to log in with the default password.
      KbdInteractiveAuthentication = false;
      PasswordAuthentication = true;
      PermitRootLogin = "no";
    };
  };
}
