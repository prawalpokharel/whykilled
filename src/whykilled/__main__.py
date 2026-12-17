"""`python -m whykilled` is the same as the `whykilled` command."""

import sys

from .cli import main

sys.exit(main())
