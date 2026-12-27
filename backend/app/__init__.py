"""Keep optional local runtime telemetry disabled during OCR and indexing."""
try:
    import onnxruntime as _ort
except (ImportError, OSError):
    # Text-only installations can run without the visual runtime.
    pass
else:
    _ort.disable_telemetry_events()
