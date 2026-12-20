"""TimesFM-Picker: seismic P- and S-phase picking with the frozen time-series foundation model TimesFM 3.0."""

from timesfm_picker.config import PickerConfig
from timesfm_picker.model.picker import TimesFMPicker

__all__ = ["PickerConfig", "TimesFMPicker"]
__version__ = "1.0.0"
