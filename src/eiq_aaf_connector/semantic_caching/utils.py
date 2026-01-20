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

from typing import List
from ..model_manager.ModelManager import ChatMessage

def extract_prompt_from_messages(messages: list[ChatMessage]) -> str:
    """
    Extract a cacheable prompt from the messages list.
    Concatenates all user messages.
    """
    user_messages = [
        msg.content for msg in messages
        if msg.role == "user" and isinstance(msg.content, str)
    ]
    return " ".join(user_messages)

def contains_tool_response(messages: List[ChatMessage]) -> bool:
    """
    Check if messages contain tool execution responses.
    
    Detects tool responses across multiple frameworks:
    - Google-ADK/LiteLLM: role='tool'
    - Smolagents: role='user' with 'Observation:' or 'Execution logs:' content
    
    Args:
        messages: List of ChatMessage objects
        
    Returns:
        True if any message contains a tool response, False otherwise
    """
    for msg in messages:
        # Get the role as string (handle both string and enum)
        role = str(msg.role).lower() if hasattr(msg.role, 'value') else msg.role.lower()
        
        # 1. Google-ADK/LiteLLM format: role='tool'
        if 'tool' in role:
            return True
        
        # 2. Smolagents format: Check content for tool execution patterns
        if isinstance(msg.content, str):
            content_lower = msg.content.lower()
            
            # Smolagents tool execution results come as user messages with "Observation:"
            if role == 'user' and ('observation:' in content_lower or 'execution logs:' in content_lower):
                return True
    
    return False
