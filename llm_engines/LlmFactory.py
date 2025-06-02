from .TextLlm import TextLlm
from .Llm import Llm

class LlmFactory:
    typesMapping: dict[str, type[Llm]] = {
        # Currently only supports text model
        "text": TextLlm
    }

    def create(self, type: str, params : dict) -> Llm | None:
        creator = self.typesMapping.get(type)
        if creator:
            try:
                return creator(**params)
            except Exception as e:
                print(f'''Error instantiating object for model
                          with params {params} and error {e}.
                       ''')
                return None
        return None

