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

            # request.messages[0].content += f'''
            #     You can call the following tools: {request.model_dump(include={'tools'})}
            #     If you decide a tool call is needed, respond only with a JSON in the following format and nothing else:
            #     ''' + '{"name": "<function_name>", "arguments": {"<argument1_name>": "<argument1_value>", "<argument2_name>":"<argument2_value>"}}' + '''
            #     Replacing the values within <> with the name of the parameters of the function you want to call.
            #     If you decide a tool call is not needed, use the information from the "tool: <content>" messages to provide an user-friendly response to the user.
            #     Limit yourself to three tool calls maximum.          
            #     '''
            request.messages[0].content += self.SYS_PROMPT_ADDON + f'\n{request.model_dump(include={'tools'})}\n'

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
    __typesMapping: dict[str, type[ToolParser]] = {
        "non-native": NonNativeParser
    }

    def create(self, type: str) -> ToolParser | None:
        creator = self.__typesMapping[type]
        if creator:
            try:
                return creator()
            except Exception as e:
                print(f'''Error instantiating object for model
                          with error {e}.
                       ''')
                return None
        return None
