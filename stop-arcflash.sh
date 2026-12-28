#!/usr/bin/env bash
# Stops the ArcFlash pair that ./start-arcflash.sh started, and nothing else. Options: ./stop-arcflash.sh --help
exec bash "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)/arcflash/lib/boot.sh" stop "$@"
