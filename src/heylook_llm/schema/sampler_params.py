# src/heylook_llm/schema/sampler_params.py
"""The stored sampler bag: a document's or a preset's `params`.

Validated where it is written (conversation and preset routes), so
the store holds only what a generation can send. Until v2.0.184 any JSON
object was stored: an unknown key sat there doing nothing, and a value of the
wrong type (`top_p: "high"`) was accepted and then failed every generation on
that document.

The keys are the request's own sampler fields (`samplers.REQUEST_SAMPLER_FIELDS`)
and each one's type and range are `ChatRequest`'s field, so a field added or
re-ranged there is accepted here with no second copy. Whether a MODEL can use a
key (a thinking control, a depth its template offers) is not judged here: the
store is model-agnostic and a document can change model. The page removes what
the selected model cannot use and says so; the generate route still drops it
at send for any other client.
"""

from typing import Annotated, Any

from pydantic import AfterValidator, ConfigDict, TypeAdapter, ValidationError, WithJsonSchema, create_model

from heylook_llm.config import ChatRequest
from heylook_llm.samplers import REQUEST_SAMPLER_FIELDS

def make_params_bag(model_cls: Any, fields: tuple[str, ...] | list[str], name: str) -> tuple[Any, Any]:
    """Build a strict extra='forbid' Pydantic bag model and Annotated validator
    from ``model_cls.model_fields`` for ``fields``. Reusable across ChatRequest
    (``SamplerParams``) and future SpeechRequest (``VoiceParams``)."""
    bag_fields: dict[str, Any] = {
        k: (model_cls.model_fields[k].annotation, model_cls.model_fields[k])
        for k in fields
    }
    bag_model = create_model(name, __config__=ConfigDict(extra="forbid"), **bag_fields)

    def _validate_bag(value: dict[str, Any]) -> dict[str, Any]:
        try:
            bag = bag_model.model_validate(value)
        except ValidationError as e:
            # One line per problem, naming the key: the message reaches a person
            # (the page's status line) as well as a program.
            problems = []
            for err in e.errors():
                key = ".".join(str(p) for p in err["loc"])
                problems.append(
                    f"unknown key {key!r}" if err["type"] == "extra_forbidden"
                    else f"{key}: {err['msg']}"
                )
            raise ValueError("; ".join(problems)) from None
        # A null is the same as absent (the model's own default), so it is not
        # stored; the coerced values are (an int temperature comes back a float).
        return bag.model_dump(exclude_none=True)

    annotated = Annotated[
        dict[str, Any],
        AfterValidator(_validate_bag),
        WithJsonSchema(bag_model.model_json_schema()),
    ]
    return bag_model, annotated


_Bag, SamplerParams = make_params_bag(ChatRequest, REQUEST_SAMPLER_FIELDS, "SamplerParams")


def validate_params_patch(value: dict[str, Any]) -> dict[str, Any]:
    """Validate a partial params write: a value sets its key, null clears it.

    Same bag, same messages, as a whole write -- except that the nulls survive,
    because here they are instructions rather than absent settings.
    """
    known = _Bag.model_fields
    unknown = [k for k in value if k not in known]
    if unknown:
        raise ValueError("; ".join(f"unknown key {k!r}" for k in unknown))
    checked = TypeAdapter(SamplerParams).validate_python(
        {k: v for k, v in value.items() if v is not None})
    return {**{k: None for k, v in value.items() if v is None}, **checked}


SamplerParamsPatch = Annotated[
    dict[str, Any],
    AfterValidator(validate_params_patch),
    WithJsonSchema({
        "type": "object",
        "description": "Sampler keys to change. A value sets the key, null clears it, "
                       "and a key left out keeps its stored value.",
    }),
]
