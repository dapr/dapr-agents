#
# Copyright 2026 The Dapr Authors
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#

import logging
from inspect import Parameter, signature
from typing import (
    Annotated,
    Any,
    Callable,
    Dict,
    NotRequired,
    Optional,
    Required,
    Type,
    Union,
    Unpack,
    get_args,
    get_origin,
    get_type_hints,
)

from mcp.types import Tool as MCPTool
from pydantic import BaseModel, ConfigDict, Field, create_model

from dapr_agents.tool.utils.function_calling import validate_and_format_tool
from dapr_agents.types import ToolError
from dapr_agents.types.tools import GeminiFunctionDefinition, OAIFunctionDefinition

logger = logging.getLogger(__name__)


def _extras_model(value_type: Any) -> Type[BaseModel]:
    """Base model that accepts extra keys and validates their values as ``value_type``."""

    class ExtrasModel(BaseModel):
        model_config = ConfigDict(extra="allow")
        __pydantic_extra__: Dict[str, value_type]

    return ExtrasModel


def _typed_dict_fields(typed_dict: Any) -> Dict[str, Any]:
    """Model fields for the keys that ``**kwargs: Unpack[typed_dict]`` declares."""
    fields: Dict[str, Any] = {}
    for key, hint in get_type_hints(typed_dict, include_extras=True).items():
        required = key in typed_dict.__required_keys__
        metadata: tuple = ()
        # Models reject these qualifiers, and `from __future__ import annotations`
        # hides them from __required_keys__
        while (origin := get_origin(hint)) in (Annotated, Required, NotRequired):
            hint, *extra = get_args(hint)
            metadata = (*extra, *metadata)
            if origin is not Annotated:
                required = origin is Required
        # A key that is left out stays out: None is dropped before the call
        fields[key] = (
            Annotated[(hint, *metadata)] if metadata else hint,
            Field(...)
            if required
            else Field(
                default=None, json_schema_extra=lambda s: s.pop("default", None)
            ),
        )
    return fields


class ToolHelper:
    """
    Utility class for common operations related to agent tools, such as validating docstrings,
    formatting tools for specific APIs, and inferring Pydantic schemas from function signatures.
    """

    @staticmethod
    def check_docstring(func: Callable) -> None:
        """
        Ensures a function has a docstring, raising an error if missing.

        Args:
            func (Callable): The function to verify.

        Raises:
            ToolError: Raised if the function lacks a docstring.
        """
        if not func.__doc__:
            raise ToolError(
                f"Function '{func.__name__}' must have a docstring for documentation."
            )

    @staticmethod
    def format_tool(
        tool: Union[Dict[str, Any], Callable],
        tool_format: str = "openai",
        use_deprecated: bool = False,
    ) -> dict:
        """
        Validates and formats a tool for a specific API format.

        Args:
            tool (Union[Dict[str, Any], Callable]): The tool to format.
            tool_format (str): Format type, e.g., 'openai'.
            use_deprecated (bool): Set to use a deprecated format.

        Returns:
            dict: A formatted representation of the tool.
        """
        from dapr_agents.tool.base import AgentTool

        if callable(tool) and not isinstance(tool, AgentTool):
            tool = AgentTool.from_func(tool)
        elif isinstance(tool, dict):
            return validate_and_format_tool(tool, tool_format, use_deprecated)
        if not isinstance(tool, AgentTool):
            raise TypeError(f"Unsupported tool type: {type(tool).__name__}")
        # Treat 'dapr' like OpenAI-style function tools; Dapr client will convert
        fmt = tool_format if tool_format != "dapr" else "openai"
        return tool.to_function_call(format_type=fmt, use_deprecated=use_deprecated)

    @staticmethod
    def infer_func_schema(
        func: Callable, name: Optional[str] = None
    ) -> Type[BaseModel]:
        """
        Generates a Pydantic schema based on the function's signature and type hints.

        ``*args`` and ``**kwargs`` do not become fields. A function that takes
        ``**kwargs`` gets a model that allows extra keys, so arguments it does not
        name still reach it. With ``**kwargs: int`` each extra value must be an int.
        ``**kwargs: Unpack[SomeTypedDict]`` declares its keys, so they become fields
        and any other key is ignored.

        Every key the LLM sends is passed to a ``**kwargs`` function, whatever its
        name. If the function hands ``kwargs`` on, for example to an HTTP or database
        client, name the accepted keys with ``Unpack[SomeTypedDict]`` or an explicit
        ``args_model``.

        Args:
            func (Callable): The function from which to derive the schema.
            name (Optional[str]): An optional name for the generated Pydantic model.

        Returns:
            Type[BaseModel]: A Pydantic model representing the function's parameters.
        """
        sig = signature(func)
        try:
            # include_extras keeps Annotated metadata such as Field(description=...)
            type_hints = get_type_hints(func, include_extras=True)
        except Exception:
            type_hints = {}
        fields: Dict[str, Any] = {}
        has_type_hints = False
        base: Type[BaseModel] = BaseModel

        for param_name, param in sig.parameters.items():
            # *args/**kwargs are not tool arguments; as fields they would be
            # required string params the model has no way to fill meaningfully
            if param.kind == Parameter.VAR_POSITIONAL:
                continue
            if param.kind == Parameter.VAR_KEYWORD:
                extras_type = type_hints.get(param_name, Any)
                if get_origin(extras_type) is Unpack:
                    fields.update(_typed_dict_fields(get_args(extras_type)[0]))
                    has_type_hints = True
                else:
                    base = _extras_model(extras_type)
                continue
            field_type = type_hints.get(
                param_name,
                param.annotation if param.annotation != Parameter.empty else str,
            )
            has_type_hints = has_type_hints or param.annotation != Parameter.empty
            fields[param_name] = (
                field_type,
                Field(default=param.default)
                if param.default != Parameter.empty
                else Field(...),
            )

        model_name = name or f"{func.__name__}Model"
        if fields and not has_type_hints:
            logger.warning(
                f"No type hints provided for function '{func.__name__}'. Defaulting to 'str'."
            )
        return create_model(
            model_name, __base__=base, __module__=func.__module__, **fields
        )

    @staticmethod
    def mcp_to_openai(mcp_tool: MCPTool) -> OAIFunctionDefinition:
        """
        Convert an MCPTool to an OAIFunctionDefinition (OpenAI format).

        Args:
            mcp_tool (MCPTool): The MCP tool object to convert.

        Returns:
            OAIFunctionDefinition: An OpenAI function definition object.
        """
        return OAIFunctionDefinition(
            name=mcp_tool.name,
            description=mcp_tool.description or "",
            parameters=getattr(mcp_tool, "inputSchema", {}) or {},
        )

    @staticmethod
    def mcp_to_gemini(mcp_tool: MCPTool) -> GeminiFunctionDefinition:
        """
        Convert an MCPTool to a GeminiFunctionDefinition (Gemini format).

        Args:
            mcp_tool (MCPTool): The MCP tool object to convert.

        Returns:
            GeminiFunctionDefinition: A Gemini function definition object.
        """
        return GeminiFunctionDefinition(
            name=mcp_tool.name,
            description=mcp_tool.description or "",
            parameters=getattr(mcp_tool, "inputSchema", {}) or {},
        )

    @staticmethod
    def mcp_tools_to_openai(mcp_tools: list) -> list:
        """
        Convert a list of MCPTool objects to OAIFunctionDefinition list.

        Args:
            mcp_tools (List[MCPTool]): List of MCP tool objects to convert.

        Returns:
            List[OAIFunctionDefinition]: List of OpenAI function definition objects.
        """
        return [ToolHelper.mcp_to_openai(tool) for tool in mcp_tools]

    @staticmethod
    def mcp_tools_to_gemini(mcp_tools: list) -> list:
        """
        Convert a list of MCPTool objects to GeminiFunctionDefinition list.

        Args:
            mcp_tools (List[MCPTool]): List of MCP tool objects to convert.

        Returns:
            List[GeminiFunctionDefinition]: List of Gemini function definition objects.
        """
        return [ToolHelper.mcp_to_gemini(tool) for tool in mcp_tools]
