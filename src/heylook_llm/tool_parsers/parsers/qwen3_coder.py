"""Parse Qwen3-Coder XML `<function=...><parameter=...>` tool calls."""

import ast
import json
import re
from typing import Any, Optional

_function_regex = re.compile(
    r"<function=(.*?)</function>(?:\s*</tool_call>)?\s*", re.DOTALL
)
_parameter_regex = re.compile(r"<parameter=(.*?)(</parameter>|\Z)", re.DOTALL)

_string_types = {"string", "str", "text", "varchar", "char", "enum"}
_bool_types = {"boolean", "bool", "binary"}
_obj_types = {"object", "array", "arr"}


def _get_root_schema(func_name: str, tools: Optional[Any]) -> Optional[dict]:
    if tools is None:
        return None
    for tool in tools:
        if not isinstance(tool, dict):
            continue
        function = tool.get("function") if isinstance(tool.get("function"), dict) else tool
        if function.get("name") == func_name:
            params = function.get("parameters")
            return params if isinstance(params, dict) else None
    return None


def _get_arguments_config(func_name: str, tools: Optional[Any]) -> dict:
    root_schema = _get_root_schema(func_name, tools)
    if not isinstance(root_schema, dict):
        return {}
    props = root_schema.get("properties")
    return props if isinstance(props, dict) else {}


def _convert_param_value(
    param_value: str,
    param_name: str,
    param_config: dict,
    root_schema: Optional[dict] = None,
) -> Any:
    from heylook_llm.tool_calling import SchemaParamCodec

    param = param_config.get(param_name)
    if param is False:
        return param_value
    if (
        isinstance(param, dict)
        and isinstance(param.get("type"), str)
        and param["type"].strip().lower() in _string_types
    ):
        if param_value.lower() == "null" and param.get("nullable") is True:
            return None
        return param_value

    schema_types = (
        SchemaParamCodec.schema_types(param, root_schema)
        if isinstance(param, dict)
        else None
    )
    if schema_types == SchemaParamCodec.STRING_ONLY:
        if (
            isinstance(param, dict)
            and param_value.lower() == "null"
            and param.get("nullable") is True
        ):
            return None
        return param_value

    if param_value.lower() == "null":
        if schema_types is None or "null" in schema_types or "string" not in schema_types:
            return None

    if param_name not in param_config:
        return param_value
    param = param_config[param_name]

    is_union_or_ref = isinstance(param, dict) and (
        isinstance(param.get("type"), list)
        or "anyOf" in param
        or "oneOf" in param
        or "$ref" in param
        or "allOf" in param
    )
    if is_union_or_ref:
        if (
            schema_types is not None
            and "null" in schema_types
            and param_value.strip().lower() in ("null", "none")
            and "string" not in schema_types
        ):
            return None
        decoded = SchemaParamCodec.decode_value(param_value, param, root_schema)
        if isinstance(decoded, str) and schema_types is not None and (
            "object" in schema_types or "array" in schema_types
        ):
            try:
                return ast.literal_eval(param_value)
            except (ValueError, SyntaxError):
                return decoded
        return decoded

    if isinstance(param, dict) and "type" in param:
        param_type = str(param["type"]).strip().lower()
    else:
        try:
            value = json.loads(
                param_value,
                strict=False,
                parse_float=SchemaParamCodec.parse_finite_float,
                parse_constant=SchemaParamCodec.parse_finite_float,
            )
        except (json.JSONDecodeError, ValueError):
            return param_value
        return value if isinstance(value, (dict, list)) else param_value
    if param_type in _string_types:
        return param_value
    elif (
        param_type.startswith("int")
        or param_type.startswith("uint")
        or param_type.startswith("long")
        or param_type.startswith("short")
        or param_type.startswith("unsigned")
    ):
        try:
            return int(param_value)
        except ValueError:
            float_val = float(param_value)
            if float_val.is_integer():
                return int(float_val)
            raise
    elif param_type.startswith("num") or param_type.startswith("float"):
        float_param_value = float(param_value)
        int_param_value = int(float_param_value)
        return (
            float_param_value
            if (float_param_value - int_param_value) != 0
            else int_param_value
        )
    elif param_type in _bool_types:
        return param_value.lower() == "true"
    else:
        if (
            param_type in _obj_types
            or param_type.startswith("dict")
            or param_type.startswith("list")
        ):
            try:
                return json.loads(
                    param_value,
                    strict=False,
                    parse_float=SchemaParamCodec.parse_finite_float,
                    parse_constant=SchemaParamCodec.parse_finite_float,
                )
            except (json.JSONDecodeError, ValueError):
                return ast.literal_eval(param_value)

        return ast.literal_eval(param_value)


def _parse_xml_function_call(function_call_str: str, tools: Optional[Any]):
    end_index = function_call_str.index(">")
    function_name = function_call_str[:end_index]
    root_schema = _get_root_schema(function_name, tools)
    param_config = _get_arguments_config(function_name, tools)
    parameters = function_call_str[end_index + 1 :]
    param_dict = {}
    for match_text, closer in _parameter_regex.findall(parameters):
        if (idx := match_text.find(">")) == -1:
            continue
        param_name = match_text[:idx]
        param_value = match_text[idx + 1 :]
        if param_value.startswith("\n"):
            param_value = param_value[1:]
        if param_value.endswith("\n"):
            param_value = param_value[:-1]

        try:
            param_dict[param_name] = _convert_param_value(
                param_value, param_name, param_config, root_schema=root_schema
            )
        except (ValueError, SyntaxError, TypeError):
            if closer:
                raise
    return dict(name=function_name, arguments=param_dict)


tool_call_start = "<tool_call>"
tool_call_end = "</tool_call>"


def parse_tool_call(
    model_output: str,
    tools: Optional[Any] = None,
):
    matches = _function_regex.findall(model_output)
    if not matches:
        raise ValueError("No function provided.")
    calls = [_parse_xml_function_call(match, tools) for match in matches]
    return calls[0] if len(calls) == 1 else calls
