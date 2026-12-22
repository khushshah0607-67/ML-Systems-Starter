class MLSystemError(Exception):
    """Base Error"""

class ModelNotReadyError(MLSystemError):
    """When inference is attempted before model artifact is loaded"""

class InvalidPayloadError(MLSystemError):
    """When input features fail domain validation"""