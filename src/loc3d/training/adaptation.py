"""Compatibility path for the modular pretraining API."""

import sys
from loc3d.pretraining import api as _api

sys.modules[__name__] = _api
