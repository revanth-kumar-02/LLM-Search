#!/usr/bin/env bash
# Read-only pre-deployment inspection script for the target HP Ubuntu Server.
# Makes zero modifications to disks, packages, firewall, or network config.
set -euo pipefail

echo "=== OS & Kernel ==="
lsb_release -a 2>/dev/null || cat /etc/os-release
uname -a

echo -e "\n=== CPU & Memory ==="
nproc
free -h

echo -e "\n=== Disk & /srv/data/llm-search ==="
df -h
ls -ld /srv /srv/data /srv/data/llm-search 2>/dev/null || echo "/srv/data/llm-search not created yet"

echo -e "\n=== Docker & Compose ==="
docker --version 2>/dev/null || echo "docker: NOT INSTALLED"
docker compose version 2>/dev/null || echo "docker compose: NOT INSTALLED"

echo -e "\n=== Listening Ports ==="
ss -tulnp 2>/dev/null || netstat -tulnp 2>/dev/null || true

echo -e "\n=== Network Interfaces & Firewall ==="
ip -brief addr
sudo ufw status verbose 2>/dev/null || echo "ufw: unavailable or requires sudo"

echo -e "\n=== Tailscale ==="
tailscale status 2>/dev/null || echo "tailscale: NOT INSTALLED or not running"
