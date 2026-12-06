"""Compatibility entry point for the Skill evolution CLI."""

from .skills.cli import main


if __name__ == "__main__":
    raise SystemExit(main())
