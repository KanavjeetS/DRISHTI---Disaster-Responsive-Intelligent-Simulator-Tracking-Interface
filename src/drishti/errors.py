"""Exception hierarchy. Every error the CLI reports to a user derives from DrishtiError."""


class DrishtiError(Exception):
    """Base class for expected, user-facing failures."""


class ConfigError(DrishtiError):
    """Invalid configuration file, flag or threshold."""


class ImageReadError(DrishtiError):
    """An image file exists but cannot be decoded."""


class DetectorUnavailableError(DrishtiError):
    """The real detector backend (ultralytics) or its weights are missing."""


class AnnotationFormatError(DrishtiError):
    """A YOLO or COCO annotation file is malformed."""
