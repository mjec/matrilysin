"""usage: matrilysin COMMAND [ARGS...]

Cut podcast ad breaks out at the cue sounds that mark them.

Commands:
  fetch   cut each show's new episodes and write the feeds to serve
  trial   try the cuts on a sample of each show's episodes, and review them
  plot    plot cue match scores against time for one episode
  cue     cut a cue clip from a few times the cue is heard
  repeats find audio that plays more than once, such as ads, and clip it

Run matrilysin COMMAND --help for each command's options.
"""

import sys
from collections.abc import Callable, Sequence

from matrilysin import cue, fetch, plot, repeats, trial

COMMANDS: dict[str, Callable[[Sequence[str]], None]] = {
    "fetch": fetch.main,
    "trial": trial.main,
    "plot": plot.main,
    "cue": cue.main,
    "repeats": repeats.main,
}


def main(argv: Sequence[str] | None = None) -> None:
    args = list(sys.argv[1:] if argv is None else argv)
    if args and args[0] in ("help", "-h", "--help"):
        print(__doc__, end="")
        sys.exit(0)
    if not args:
        print(__doc__, end="", file=sys.stderr)
        sys.exit(2)
    command, *rest = args
    if command not in COMMANDS:
        print(f"matrilysin: unknown command {command!r}\n\n{__doc__}", end="", file=sys.stderr)
        sys.exit(2)
    COMMANDS[command](rest)
