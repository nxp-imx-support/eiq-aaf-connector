from .TextLlm import TextLlm
from .Llm import Llm

from ..config.LoggerConfig import get_logger

logger = get_logger(__name__)

class LlmFactory:
    __typesMapping: dict[str, type[Llm]] = {
        # Currently only supports text model
        "text": TextLlm
    }

    @staticmethod
    def create(type: str, params : dict) -> Llm | None:
        creator = LlmFactory.__typesMapping[type]
        if creator:
            try:
                return creator(**params)
            except Exception as e:
                logger.error(f'''Error instantiating object for model
                             with params {params} and error {e}.
                             ''')
                return None
        return None
