"""Validate the observed Open-GT structure; not an official scoring tool."""
import json
import math
import re


class FormatError(ValueError):
    pass


def _pairs(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise FormatError(f"Duplicate key: {key}")
        obj[key] = value
    return obj


def _constant(value):
    raise FormatError(f"Invalid JSON constant: {value}")


def parse_response(content):
    if not isinstance(content, str) or not content.strip():
        raise FormatError("Empty model response")
    text = content.strip()
    fence = re.fullmatch(r"```(?:json)?\s*\n?(.*?)\s*```", text, re.DOTALL | re.IGNORECASE)
    if fence:
        text = fence.group(1)
    try:
        return json.loads(text, object_pairs_hook=_pairs, parse_constant=_constant)
    except json.JSONDecodeError as exc:
        raise FormatError(f"Invalid JSON: line {exc.lineno}, column {exc.colno}") from exc


def fields(obj, expected, path):
    if not isinstance(obj, dict):
        raise FormatError(f"{path}: expected object")
    if set(obj) != set(expected):
        raise FormatError(f"{path}: missing {sorted(set(expected)-set(obj))}; "
                          f"unexpected {sorted(set(obj)-set(expected))}")


def parse_model_response(content):
    """Accept one missing final root brace only; caller must require finish=stop."""
    try:
        return parse_response(content), []
    except FormatError as original:
        text = content.strip()
        if not (text.startswith('{') and text.endswith('}')):
            raise original
        try:
            result = parse_response(text + '}')
            fields(result, ('components', 'pins', 'nets'), 'root')
            if not all(isinstance(value, dict) for value in result.values()):
                raise original
        except FormatError:
            raise original
        return result, ['Added one missing final JSON brace after finish_reason=stop']


def identifier(value, path):
    if not isinstance(value, str) or not value or value != value.strip():
        raise FormatError(f"{path}: expected nonempty identifier")
    if any(c in value for c in ",()"):
        raise FormatError(f"{path}: reserved delimiter in identifier")


def coordinate(value, maximum, path):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise FormatError(f"{path}: expected pixel number")
    if not math.isfinite(value) or value != int(value):
        raise FormatError(f"{path}: expected finite integer coordinate")
    if value < 0 or (maximum is not None and value > maximum):
        raise FormatError(f"{path}: outside image bounds")
    return int(value)


def point(value, width, height, path):
    fields(value, ("x", "y"), path)
    return {"x": coordinate(value["x"], width, path+".x"),
            "y": coordinate(value["y"], height, path+".y")}


def validate_result(obj, width=None, height=None):
    """Return a canonical copy. Never guess coordinates, missing text or pin IDs."""
    fields(obj, ("components", "pins", "nets"), "root")
    for key in obj:
        if not isinstance(obj[key], dict):
            raise FormatError(f"{key}: expected object")
    out = {"components": {}, "pins": {}, "nets": {}}
    for cid, c in obj["components"].items():
        path = f"components.{cid}"
        identifier(cid, path)
        fields(c, ("Name", "type", "value", "bbox"), path)
        for key in ("Name", "value"):
            if c[key] is not None and not isinstance(c[key], str):
                raise FormatError(f"{path}.{key}: expected string or null")
        identifier(c["type"], path+".type")
        if not isinstance(c["bbox"], list) or len(c["bbox"]) != 4:
            raise FormatError(f"{path}.bbox: expected four coordinates")
        bbox = [coordinate(v, width if i % 2 == 0 else height, path+".bbox")
                for i, v in enumerate(c["bbox"])]
        if bbox[0] >= bbox[2] or bbox[1] >= bbox[3]:
            raise FormatError(f"{path}.bbox: expected x1<x2 and y1<y2")
        out["components"][cid] = dict(c, bbox=bbox)
    if set(obj["pins"]) != set(obj["components"]):
        raise FormatError("pins component keys must match components")
    refs = set()
    for cid, pins in obj["pins"].items():
        if not isinstance(pins, dict):
            raise FormatError(f"pins.{cid}: expected object")
        out["pins"][cid] = {}
        for pid, pin in pins.items():
            path = f"pins.{cid}.{pid}"
            if not isinstance(pid, str) or not pid.startswith("pin_") or not pid[4:]:
                raise FormatError(f"{path}: expected pin_<number>")
            identifier(pid[4:], path)
            fields(pin, ("pinname", "point"), path)
            if not isinstance(pin["pinname"], str):
                raise FormatError(f"{path}.pinname: expected string")
            ref = f"{cid}.{pid[4:]}"
            if ref in refs:
                raise FormatError(f"Ambiguous pin reference: {ref}")
            refs.add(ref)
            out["pins"][cid][pid] = {
                "pinname": pin["pinname"],
                "point": point(pin["point"], width, height, path+".point")}
    for nid, net in obj["nets"].items():
        path = f"nets.{nid}"
        identifier(nid, path)
        fields(net, ("hyperGraph", "edges"), path)
        graph = net["hyperGraph"]
        if not isinstance(graph, str) or not graph.startswith("(") or not graph.endswith(")"):
            raise FormatError(f"{path}.hyperGraph: expected '(component.number,...)'")
        pins = [p.strip() for p in graph[1:-1].split(",")]
        if any(not p for p in pins) or len(pins) != len(set(pins)):
            raise FormatError(f"{path}: empty or duplicate pin references")
        for ref in pins:
            if ref not in refs:
                raise FormatError(f"{path}: unknown pin reference {ref}")
        if not isinstance(net["edges"], dict):
            raise FormatError(f"{path}.edges: expected object")
        edges = {}
        for eid, segment in net["edges"].items():
            if not re.fullmatch(r"edge_[1-9][0-9]*", eid):
                raise FormatError(f"{path}: expected edge_<positive integer>")
            if not isinstance(segment, list) or len(segment) != 2:
                raise FormatError(f"{path}.{eid}: expected exactly two points")
            edges[eid] = [point(p, width, height, path+"."+eid) for p in segment]
        out["nets"][nid] = {"hyperGraph": "("+",".join(pins)+")", "edges": edges}
    return out
