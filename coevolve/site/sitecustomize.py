"""Make the writer's temporary pip installs available after the interpreter's own packages."""
import os
import site
import sys

if area := os.environ.get("COHERE_PACKAGES"):
    sys.path.extend(site.getsitepackages([area]))
