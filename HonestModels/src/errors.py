

class InvalidModelError(Exception):
    """Custom exception for invalid model configurations."""
    def __init__(self, message):
        self.message = message
        super().__init__(self.message)
