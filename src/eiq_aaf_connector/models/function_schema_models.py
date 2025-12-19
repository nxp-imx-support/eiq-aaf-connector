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

from pydantic import BaseModel, Field
from typing import Dict, Any, List, Optional, Literal
import json

from .models import Tool


class PropertySchema(BaseModel):
    """Represents a JSON Schema property definition"""
    type: Optional[str] = None
    enum: Optional[List[Any]] = None
    items: Optional[Dict[str, Any]] = None
    properties: Optional[Dict[str, 'PropertySchema']] = None
    required: Optional[List[str]] = None

    default: Optional[Any] = None
    description: Optional[str] = None
    title: Optional[str] = None
    
    class Config:
        extra = "allow"  # Allow additional JSON Schema keywords


class ArgumentsSchema(BaseModel):
    """Represents the arguments/parameters schema of a function"""
    type: Literal["object"] = "object"
    properties: Dict[str, PropertySchema]
    required: Optional[List[str]] = None


class FunctionSchema(BaseModel):
    """Represents a single function's complete schema definition"""
    type: Literal["object"] = "object"
    properties: Dict[str, Any]
    required: List[str] = ["name", "arguments"]
    
    @classmethod
    def create(cls, name: str, arguments_schema: ArgumentsSchema):
        """Factory method to create a function schema"""
        return cls(
            properties={
                "name": {
                    "type": "string",
                    "enum": [name]
                },
                "arguments": arguments_schema.model_dump(exclude_none=True)
            }
        )
class FunctionSchemaCollection(BaseModel):
    """Collection of function schemas with oneOf"""
    oneOf: List[FunctionSchema]  # Better type safety!

    @classmethod
    def from_function_schemas(cls, schemas: List[FunctionSchema]):
        """Create collection from list of FunctionSchema objects"""
        return cls(oneOf=schemas)
    
    @staticmethod
    def _add_safety_constraints_to_property(prop_def: Dict[str, Any]) -> Dict[str, Any]:
        """
        Add safety constraints to array properties with enum items to prevent infinite loops.
        
        Args:
            prop_def: Property definition dictionary
            
        Returns:
            Modified property definition with safety constraints
        """
        if prop_def.get("type") == "array":
            items = prop_def.get("items", {})
            if "enum" in items:
                # Add maxItems if not present (prevent infinite loops)
                if "maxItems" not in prop_def:
                    prop_def["maxItems"] = len(items["enum"])
                
                # Add uniqueItems to prevent duplicates
                if "uniqueItems" not in prop_def:
                    prop_def["uniqueItems"] = True
        
        # Recursively handle nested objects
        if prop_def.get("type") == "object" and "properties" in prop_def:
            for nested_prop_name, nested_prop_def in prop_def["properties"].items():
                prop_def["properties"][nested_prop_name] = FunctionSchemaCollection._add_safety_constraints_to_property(nested_prop_def)
        
        return prop_def
    
    @classmethod
    def from_openai_format(cls, openai_functions: List[Tool]) -> 'FunctionSchemaCollection':
        """
        Convert OpenAI function format to FunctionSchemaCollection
        """
        function_schemas = []
        
        for func_def in openai_functions:
            func_info = func_def.function
            name = func_info.name
            parameters = func_info.parameters
            
            # Convert parameters properties to PropertySchema objects
            properties_dict = {}
            arguments_schema = None
            if parameters:
                try:
                    if parameters["properties"]:
                        for prop_name, prop_def in parameters["properties"].items():
                            # Add safety constraints for arrays with enum items
                            enhanced_prop_def = cls._add_safety_constraints_to_property(prop_def.copy())
                            properties_dict[prop_name] = PropertySchema(**enhanced_prop_def)
                except KeyError:
                    continue
                
                # Create ArgumentsSchema
                try:
                    arguments_schema = ArgumentsSchema(
                        properties=properties_dict,
                        required=parameters["required"]
                    )
                except KeyError:
                    arguments_schema = ArgumentsSchema(
                        properties=properties_dict,
                        required=list(properties_dict.keys())
                    )
            
            if arguments_schema is not None:
                # Create FunctionSchema
                function_schema = FunctionSchema.create(
                    name=name,
                    arguments_schema=arguments_schema
                )
                
                function_schemas.append(function_schema)
        
        return cls(oneOf=function_schemas)
    
    def to_json_schema(self) -> str:
        """Serialize to JSON Schema string"""
        # We need to manually serialize each FunctionSchema to dict
        schema_dict = {
            "oneOf": [schema.model_dump(exclude_none=True) for schema in self.oneOf]
        }
        return json.dumps(schema_dict, indent=2)