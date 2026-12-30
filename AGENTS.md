# For AI agents

To run this program for a user, read [skills/x5splat/SKILL.md](skills/x5splat/SKILL.md) and follow it from step 1.

To change the code: run `python -m pytest tests` (with an NVIDIA card, this also runs `tests/test_card.py`), `ruff check x5splat tests` and `ruff format x5splat tests`. A new default needs a new test result and a change in `tests/test_defaults.py`.
