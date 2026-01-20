# Copyright 2025 NXP
#
# NXP Confidential and Proprietary. This software is owned or controlled by NXP
# and may only be used strictly in accordance with the applicable license terms.
# By expressly accepting such terms or by downloading, installing, activating
# and/or otherwise using the software, you are agreeing that you have read, and
# that you agree to comply with and are bound by, such license terms.
# If you do not agree to be bound by the applicable license terms, then you may
# not retain, install, activate or otherwise use the software.
#

from abc import ABC, abstractmethod
from typing import List

class EmbeddingEngine(ABC):
    """Abstract base class for embedding engines."""
    
    @abstractmethod
    def get_embedding(self, text: str) -> List[float]:
        """
        Get the embedding for the given text.
        
        Args:
            text: The text to get the embedding for.
            
        Returns:
            The embedding of the text as a list of floats.
        """
        pass
