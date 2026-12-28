"""Reject ambiguous evidence before any dictionary can shadow an earlier value."""

import json


def unique_fields(pairs):
    fields = {}
    for key, value in pairs:
        if key in fields:
            raise ValueError(f"duplicate JSON field {key!r}")
        fields[key] = value
    return fields


def parse(text):
    return json.loads(text, object_pairs_hook=unique_fields)
