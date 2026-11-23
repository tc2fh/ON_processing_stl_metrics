"""Stand-in for cloudflared in the web viewer's tunnel tests: with FAKE_CLOUDFLARED=ok it logs a quick tunnel address
the way cloudflared does and waits; with FAKE_CLOUDFLARED=429 it logs cloudflared's rate-limit message and ends.

Usage: python tests/fake_cloudflared.py tunnel --no-autoupdate --url http://127.0.0.1:PORT
"""

import os
import sys
import time

if __name__ == "__main__":
    print("INF Requesting new quick Tunnel on trycloudflare.com...", file=sys.stderr, flush=True)
    if os.environ.get("FAKE_CLOUDFLARED") == "429":
        print("quick tunnel provisioning failed with status 429", file=sys.stderr, flush=True)
        sys.exit(1)
    print("INF |  https://fake-quick-tunnel.trycloudflare.com  |", file=sys.stderr, flush=True)
    time.sleep(600)
