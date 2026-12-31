"""Backward-compatible entry point for Iron Man Air Guitar Studio."""

from core.application import AirGuitarStudio


def main() -> int:
    studio = AirGuitarStudio()
    return studio.run()


if __name__ == "__main__":
    raise SystemExit(main())
