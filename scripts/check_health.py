"""Wait for or query the local FastAPI health endpoint without proxy interference."""

from __future__ import annotations

import argparse
import sys
import time

import httpx


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8000/api/health")
    parser.add_argument("--wait-seconds", type=int, default=0)
    args = parser.parse_args()

    deadline = time.time() + max(0, args.wait_seconds)
    with httpx.Client(trust_env=False, timeout=4.0) as client:
        while True:
            try:
                resp = client.get(args.url)
                if resp.status_code == 200:
                    print(f"HTTP {resp.status_code} {resp.text}")
                    return 0
                last_err = f"HTTP {resp.status_code}: {resp.text}"
            except Exception as exc:
                last_err = str(exc)

            if time.time() >= deadline:
                print(f"Health check failed: {last_err}", file=sys.stderr)
                return 1
            time.sleep(0.5)


if __name__ == "__main__":
    raise SystemExit(main())

