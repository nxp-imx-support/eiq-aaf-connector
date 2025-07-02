from abc import ABC, abstractmethod
from typing import override
from models.models import *
from models.models import ChatMessage
import json
import re

class ToolParser(ABC):

    @abstractmethod
    def parse_request(self, request: ChatRequest) -> ChatRequest:
        pass
    
    def parse_response(self, response: str) -> ChatMessage:
        try:
            tool_call = json.loads(response.replace("\\", ""))
            parsed_response = ChatMessage(role="assistant", content="", tool_calls = [{"function" : tool_call}])
        except ValueError as e:
            print("Didn't find tool call. Falling back to chat response")
            print(e)
            parsed_response = ChatMessage(role = "assistant", content = response)

        #TODO: This is currently here for debugging, convert to logging before release
        print('--------------------------------------------')
        print(response)
        print('--------------------------------------------')
        
        return parsed_response

class NonNativeParser(ToolParser):

    SYS_PROMPT_ADDON = """\nYou are an expert in composing functions. You are given a question and a set of possible functions. Based on the question, you will need to make one or more function/tool calls to achieve the purpose.
If none of the functions can be used, point it out. If the given question lacks the parameters required by the function, also point it out.
You should only return the function calls in your response, if you decide to respond with a function call.

If you decide to invoke any of the function(s), you MUST put it in the format of {"name": "function_name", "arguments": {"argument1_name": "argument1_value", "argument2_name":"argument2_value"...}}
You SHOULD NOT include any other text in the response.

If you decide a tool call is not needed for the task, respond to the user query in plain language.

At each turn, you should try your best to complete the tasks requested by the user within the current turn.
You will receive the result of a tool call via your message from the user in the current turn, in the following format:

In case of an error, you will see something like:
tool: {"status": "error", "error_message": "ERROR_MESSAGE"}

In case of success, you will see something like:
tool: {"status": "success", "result": "FUNCTION_OUTPUT"}

Analyze the tool result and present it to the user in a user friendly way, in order to help solve their task.
Here is a list of functions in JSON format that you can invoke.
"""

    @override
    def parse_request(self, request: ChatRequest) -> ChatRequest:
        if request.tools:
            if not request.messages[0].content:
                request.messages[0].content = ""

            request.messages[0].content += self.SYS_PROMPT_ADDON + f'\n{request.model_dump(include={'tools'})}\n'
            request.tools = []

        return request
    
class NativeToolParser(ToolParser):

    #NOTE: These tags depend on the model. Qwen uses these, but other models
    #      might need different tags.
    tool_start_tag = "<tool_call>"
    tool_end_tag   = "</tool_call>"

    @override
    def parse_request(self, request: ChatRequest) -> ChatRequest:
        return request
    
    @override
    def parse_response(self, response: str) -> ChatMessage:
        tool_call = re.search(fr"{self.tool_start_tag}(.*?){self.tool_end_tag}",
                                response,
                                re.DOTALL)

        if tool_call:
            response = tool_call.group(1)

        return super().parse_response(response)

class ToolParserFactory:
    __typesMapping: dict[str, type[ToolParser]] = {
        "non-native": NonNativeParser,
        "native":     NativeToolParser
    }

    def create(self, type: str) -> ToolParser | None:
        try:
            creator = self.__typesMapping[type]
            return creator()
        except KeyError:
            return None
        except Exception as e:
            print(f"Error instantiating ToolParser for model with error {e}.")
            return None
