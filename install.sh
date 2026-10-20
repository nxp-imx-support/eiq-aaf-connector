#!/bin/bash
# Copyright 2025-2026 NXP
# SPDX-License-Identifier: BSD-3-Clause

set -e

# Color definitions
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[38;5;117m'
MAGENTA='\033[0;35m'
CYAN='\033[0;36m'
BOLD='\033[1m'
RESET='\033[0m'

CHECK="✓"
CROSS="✗"
ARROW="→"
WARNING="⚠"

_strip_ansi() {
  sed -E 's/\x1B\[[0-9;]*[[:alpha:]]//g'
}

_repeat_unit() {
  local __var="$1" __count="$2" __unit="$3"
  if (( __count <= 0 )); then
    printf -v "$__var" "%s" ""
    return
  fi
  local out=""
  local i
  for (( i=0; i<__count; i++ )); do
    out+="$__unit"
  done
  printf -v "$__var" "%s" "$out"
}

_repeat_char() {
  local __var="$1" __count="$2" __char="$3"
  if (( __count <= 0 )); then
    printf -v "$__var" "%s" ""
    return
  fi
  local spaces
  printf -v spaces "%*s" "$__count" ""
  local ch="${__char:0:1}"
  local val
  val=$(printf "%s" "$spaces" | LC_ALL=C tr ' ' "$ch")
  printf -v "$__var" "%s" "$val"
}

_center_visible() {
  local text="$1" width="$2" pad="${3:- }"
  local vis stripped total_pad left right L R
  stripped="$(printf "%s" "$text" | _strip_ansi)"
  vis="${#stripped}"

    (( vis < 0 )) && vis=0
    (( width < vis )) && width="$vis"

    total_pad=$(( width - vis ))
    (( total_pad < 0 )) && total_pad=0

    left=$(( total_pad / 2 ))
    right=$(( total_pad - left ))

    _repeat_char L "$left" "$pad"
    _repeat_char R "$right" "$pad"

    echo -e -n "$L" "${BOLD}${text}${RESET}" "$R"
  }

header() {
  local title="$1"
  local min_width="80"
  local border_pad="═"

  if ! [[ "$min_width" =~ ^[0-9]+$ ]]; then
    printf "header: MIN_WIDTH must be an integer (got: %s)\n" "$min_width" >&2
    return 2
  fi

  local content
  content="${title}"

  local stripped visible inner_target outer_target
  stripped="$(printf "%s" "$content" | _strip_ansi)"
  visible="${#stripped}"

    outer_target=$(( visible + 2 + 2 ))
    if (( outer_target < min_width )); then
      outer_target="$min_width"
    fi

    local inner_width=$(( outer_target - 2 ))
    (( inner_width < 0 )) && inner_width=0

    local horiz
    _repeat_unit horiz "$inner_width" "$border_pad"

    printf "\n"
    echo -e "${BOLD}${CYAN}╔""$horiz""╗${RESET}"
    echo -e -n "${BOLD}${CYAN}║${RESET}  "

    local content_area=$(( inner_width - 4 ))
    (( content_area < 0 )) && content_area=0

    _center_visible "${content}" "$content_area" " "

    echo -e "${BOLD}${CYAN}║${RESET}"
    echo -e "${BOLD}${CYAN}╚""$horiz""╝${RESET}"
    printf "\n"
  }

section() {
  echo -e "\n${BOLD}${BLUE}${ARROW} $1${RESET}"
  local sec
  _repeat_unit sec 80 "─"
  echo -e "${BLUE}${sec}${RESET}"
}

success() {
  echo -e "  ${GREEN}${CHECK}${RESET} $1"
}

error() {
  echo -e "  ${RED}${CROSS}${RESET} $1"
}

info() {
  echo -e "    $1"
}

warning() {
  echo -e "  ${YELLOW}${WARNING}${RESET}  $1"
}

# Package information
PACKAGE_NAME="eIQ AAF Connector"
PACKAGE_VERSION="2.3"

# Display header
header "${PACKAGE_NAME} v${PACKAGE_VERSION} - Installation"

# Updating date and checking for internet connection
section "Checking Connector dependencies"

if curl -k -s --head --max-time 5 https://google.com >/dev/null; then
  success "Internet OK"
else
  error "No internet. Internet connection is required for the installation."
  exit 1
fi

# Fetch date from server
srv_date=$(curl -sI -k --max-time 5 https://google.com | awk -F'Date: ' '/^Date:/ {print $2}')

# Check internet + valid response
if [ -z "$srv_date" ]; then
  warning "Failed to get date. Installation might fail"
else

  # Try to set date
  old_date=$(date)
  if date -u -s "$srv_date" >/dev/null 2>&1; then
    hwclock --systohc
    success "System time updated successfully ($old_date -> $(date))"
  else
    warning "Failed to set system time. Installation might fail"
  fi
fi

if command -v uv >/dev/null 2>&1; then
  success "uv found"
else
  info "uv not found, installing it"
  curl -LsSf https://astral.sh/uv/install.sh | sh -s -- --quiet
  ln -s /root/.local/bin/uv /usr/bin/uv
  ln -s /root/.local/bin/uvx /usr/bin/uvx
  success "uv package manager installed"
fi

# Create Python virtual environment
section "Setting up eIQ AAF Connector environment"

info "Creating python venv (/usr/share/eiq/aaf-connector/venv)..."
uv venv --python python3.12 --system-site-packages "/usr/share/eiq/aaf-connector/venv"
source "/usr/share/eiq/aaf-connector/venv/bin/activate"

section "Installing dependencies in venv"
uv pip install --no-progress /usr/share/python-wheels/optimum_ara-1.1.1-py3-none-any.whl
uv pip install --no-progress /usr/share/python-wheels/eiq_aaf_connector-${PACKAGE_VERSION}-py3-none-any.whl
success "Python packages installed"

deactivate

# Create systemd service file
section "Creating systemd service..."
cat > /etc/systemd/system/eiq-aaf-connector.service << EOF
[Unit]
Description=eIQ AAF Connector Service
After=network.target ara2-device.target

[Service]
Type=simple
User=root
WorkingDirectory=/usr/share/eiq/aaf-connector
ExecStart=/usr/share/eiq/aaf-connector/venv/bin/connector --host 127.0.0.1 --port 8000
Restart=on-failure
RestartSec=5s
StandardOutput=journal
StandardError=journal

# Block systemctl start/restart until uvicorn actually binds port 8000 and
# serves /v1/models. Connector spends ~30s loading the model to the NPU
# before binding; without this gate, "active" returns instantly while curl
# still fails with "connection refused" for half a minute.
ExecStartPost=/bin/sh -c 'for i in \$(seq 1 120); do curl -sf http://127.0.0.1:8000/v1/models >/dev/null && exit 0; sleep 1; done; exit 1'
TimeoutStartSec=180

[Install]
WantedBy=multi-user.target
EOF

systemctl daemon-reload
success "Systemd service file created"

header "Installation completed successfully!"
info "eIQ AAF Connector is now running and will start automatically on boot."
info ""
info "Installation directory: /usr/share/eiq/aaf-connector"
info "  ├── venv/              # Python virtual environment"
info "  ├── install.sh         # Create and Install Connector Venv"
info "  ├── server_config.json # Configuration file"
info "  ├── LICENSE            # License file"
info "  └── SBOM.spdx.json     # Software Bill of Materials"
info ""
info "Useful commands:"
info "  - Check status: ${CYAN}systemctl status eiq-aaf-connector.service${RESET}"
info "  - View logs: ${CYAN}journalctl -u eiq-aaf-connector.service -f${RESET}"
info "  - Start service: ${CYAN}systemctl start eiq-aaf-connector.service${RESET}"
info "  - Stop service: ${CYAN}systemctl stop eiq-aaf-connector.service${RESET}"
info "  - Enable auto-start: ${CYAN}systemctl enable eiq-aaf-connector.service${RESET}"
info "  - Disable auto-start: ${CYAN}systemctl disable eiq-aaf-connector.service${RESET}"
