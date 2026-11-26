"""Put code/ and solutions/ on the import path, as the solution scripts do."""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "code"), os.path.join(ROOT, "solutions")]
