#!/usr/bin/env bash
# Add ReelStudio to the GNOME app grid and to ~/Desktop.
set -e
cd "$(dirname "$0")"
ROOT="$PWD"
FILE="$HOME/.local/share/applications/reelstudio.desktop"
mkdir -p "$(dirname "$FILE")"
cat > "$FILE" <<EOF
[Desktop Entry]
Type=Application
Name=ReelStudio
Comment=Agentic reel editor - watch every step, approve, post
Exec="$ROOT/launch.sh"
Icon=$ROOT/app/static/icon.svg
Terminal=false
Categories=AudioVideo;Video;
StartupNotify=false
EOF
chmod +x "$FILE" launch.sh stop.sh
update-desktop-database "$(dirname "$FILE")" 2>/dev/null || true
DESK="$(xdg-user-dir DESKTOP 2>/dev/null || echo "$HOME/Desktop")"
if [ -d "$DESK" ]; then
  cp "$FILE" "$DESK/ReelStudio.desktop"
  chmod +x "$DESK/ReelStudio.desktop"
  gio set "$DESK/ReelStudio.desktop" metadata::trusted true 2>/dev/null || true
fi
echo "Installed: search 'ReelStudio' in Activities, or use the desktop icon."
