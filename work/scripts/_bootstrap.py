"""Bootstrap sys.path for isolated (python -I) runs from any cwd."""
import sys

for extra in ("/opt/pointwise-env/site-packages", "/workspace", "/workspace/work/scripts"):
    if extra not in sys.path:
        sys.path.insert(0, extra)
