#!/usr/bin/env bash
# Share the duck's pictures folder over SMB so it can be browsed from a Mac/PC.
# Usage:  ./setup_samba.sh [folder]      (default ~/pictures)
# Then connect to  smb://<pi-hostname>.local/pictures  (Mac)  or  \\<pi-hostname>\pictures  (Windows).
set -euo pipefail

SHARE_USER="${SUDO_USER:-$USER}"
DIR="$(realpath -m "${1:-$HOME/pictures}")"
CONF=/etc/samba/smb.conf
NAME=pictures

mkdir -p "$DIR"

if ! command -v smbd >/dev/null; then
  echo "== Installing Samba"
  sudo apt-get update
  sudo DEBIAN_FRONTEND=noninteractive apt-get install -y samba
fi

if sudo grep -q "^\[$NAME\]" "$CONF"; then
  echo "== [$NAME] share already in $CONF, leaving it as is"
else
  sudo cp "$CONF" "$CONF.bak.$(date +%Y%m%d%H%M%S)"
  echo "== Adding [$NAME] share for $DIR to $CONF"
  sudo tee -a "$CONF" >/dev/null <<CONFEOF

[$NAME]
   comment = Duck pictures
   path = $DIR
   browseable = yes
   read only = no
   valid users = $SHARE_USER
   force user = $SHARE_USER
   create mask = 0644
   directory mask = 0755
CONFEOF
fi

sudo testparm -s >/dev/null

if sudo pdbedit -L 2>/dev/null | cut -d: -f1 | grep -qx "$SHARE_USER"; then
  echo "== Samba user $SHARE_USER already exists (change password with: sudo smbpasswd $SHARE_USER)"
else
  echo "== Set a Samba password for $SHARE_USER (can differ from the login password)"
  sudo smbpasswd -a "$SHARE_USER"
fi

sudo systemctl enable --now smbd >/dev/null 2>&1 || true
sudo systemctl restart smbd

HOST="$(hostname)"
echo
echo "Done. Connect as user $SHARE_USER to:"
echo "  Mac:     Finder > Go > Connect to Server > smb://$HOST.local/$NAME"
echo "  Windows: \\\\$HOST\\$NAME   (or \\\\$(hostname -I | awk '{print $1}')\\$NAME)"
