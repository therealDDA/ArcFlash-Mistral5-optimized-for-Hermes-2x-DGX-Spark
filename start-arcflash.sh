#!/usr/bin/env bash
# Starts ArcFlash on two DGX Sparks. Options: ./start-arcflash.sh --help. First steps: arcflash/guide/INSTALL.md
exec bash "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)/arcflash/lib/boot.sh" start "$@"
