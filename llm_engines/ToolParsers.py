from abc import ABC, abstractmethod
from typing import override
from models.models import *
from models.models import ChatMessage
import json

class ToolParser(ABC):

    @abstractmethod
    def parse_request(self, request: ChatRequest) -> ChatRequest:
        pass
    
    @abstractmethod
    def parse_response(self, response: str) -> ChatMessage:
        pass

class NonNativeParser(ToolParser):

    @override
    def parse_request(self, request: ChatRequest) -> ChatRequest:
        if request.tools:
            if not request.messages[0].content:
                request.messages[0].content = ""

            request.messages[0].content += f'''
                You can call the following tools: {request.model_dump(include={'tools'})}
                If you decide a tool call is needed, respond only with a JSON in the following format:
                ''' + '\'{"name": "<function_name>", "arguments": {"<argument1_name>": "<argument1_value>", "<argument2_name>":"<argument2_value>"}}\'' + '''
                Replacing the values within <> with the name of the parameters of the function you want to call.
                If you decide a tool call is not needed, respond in plain text directly to the user, without calling any tools or writing code.
                Limit yourself to three tool calls maximum.          
                '''

        return request
    
    @override
    def parse_response(self, response: str) -> ChatMessage:
        try:
            tool_call = json.loads(response.replace("\\", ""))
            # tool_call['arguments'] = str(tool_call['arguments'])
            response = ChatMessage(role="assistant", content="", tool_calls = [{"function" : tool_call}])
        except ValueError as e:
            print("Didn't find tool call. Falling back to response")
            print(e)
            response = ChatMessage(role = "assistant", content = response)

        print('--------------------------------------------')
        print(response)
        print('--------------------------------------------')
        
        return response

class ToolParserFactory:
    typesMapping: dict[str, type[ToolParser]] = {
        "non-native": NonNativeParser
    }

    def create(self, type: str) -> ToolParser | None:
        creator = self.typesMapping.get(type)
        if creator:
            try:
                return creator()
            except Exception as e:
                print(f'''Error instantiating object for model
                          with error {e}.
                       ''')
                return None
        return None
