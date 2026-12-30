"""MaterialX provider: move materials between shading models with MaterialX's own translations.

The library describes each translation as a node: standard_surface_to_gltf_pbr takes the inputs of one
shader and returns those of the other. This adapter wires these nodes in itself. The library's own
ShaderTranslator (1.39.6) mixes up materials that share a node graph, loses the wires between two
translations in a row, and drops bump and normal maps on the way to OpenPBR.
"""
import json
import os
import sys
import xml.etree.ElementTree as ET

import MaterialX as mx

PROVIDER = "materialx"
MODELS = {"gltf-pbr": "gltf_pbr", "openpbr": "open_pbr_surface",
          "usd-preview-surface": "UsdPreviewSurface", "standard-surface": "standard_surface"}
TITLES = {"gltf_pbr": "glTF PBR", "open_pbr_surface": "OpenPBR",
          "UsdPreviewSurface": "USD Preview Surface", "standard_surface": "Standard Surface"}
# Which translations lead from one model to another. Nothing leads out of glTF PBR or USD Preview Surface.
ROUTES = {("standard_surface", "gltf_pbr"): ["gltf_pbr"],
          ("standard_surface", "UsdPreviewSurface"): ["UsdPreviewSurface"],
          ("standard_surface", "open_pbr_surface"): ["open_pbr_surface"],
          ("open_pbr_surface", "standard_surface"): ["standard_surface"],
          ("open_pbr_surface", "gltf_pbr"): ["standard_surface", "gltf_pbr"],
          ("open_pbr_surface", "UsdPreviewSurface"): ["standard_surface", "UsdPreviewSurface"]}
# Directions mean the same in these models, but the translations have no input for them.
SAME = {("standard_surface", "open_pbr_surface"): {
            "normal": "geometry_normal", "tangent": "geometry_tangent", "coat_normal": "geometry_coat_normal"},
        ("open_pbr_surface", "standard_surface"): {
            "geometry_normal": "normal", "geometry_tangent": "tangent", "geometry_coat_normal": "coat_normal"},
        ("standard_surface", "gltf_pbr"): {"coat_normal": "clearcoat_normal"}}
# A part of the look that is switched off needs no warning when its details are left out.
SWITCHES = ("subsurface", "coat", "sheen", "fuzz", "transmission", "thin_film")
XINCLUDE = "{http://www.w3.org/2001/XInclude}include"
MOST_LINKS = 5


class Unsupported(LookupError):
    """The requested operation is not registered here."""


class Rejected(ValueError):
    """The material cannot be converted; the message says why and `fix` what to do."""

    def __init__(self, message, fix):
        super().__init__(message)
        self.fix = fix


_library = None


def library():
    global _library
    if _library is None:
        _library = mx.createDocument()
        mx.loadLibraries(mx.getDefaultDataLibraryFolders(), mx.getDefaultDataSearchPath(), _library)
    return _library


# ---------------------------------------------------------------- reading


def read(path):
    try:
        root = ET.parse(path).getroot()
    except (ET.ParseError, ValueError, LookupError) as error:
        raise Rejected(f"this is not a readable MaterialX file: {error}", "export the material as .mtlx again") from None
    if root.tag != "materialx":
        raise Rejected("this is not a MaterialX file", "export the material as .mtlx")
    if root.find(f".//{XINCLUDE}") is not None:
        raise Rejected("this material includes another .mtlx file, which does not travel with it",
                       "export it as one .mtlx file")
    doc = mx.createDocument()
    mx.readFromXmlFile(doc, os.path.abspath(path))      # also updates files from older versions
    newest = tuple(mx.getVersionIntegers()[:2])
    if doc.getVersionIntegers() > newest:
        raise Rejected(f"this file is in MaterialX {doc.getVersionString()}, and this tool reads up to {newest[0]}.{newest[1]}",
                       f"export it as MaterialX {newest[0]}.{newest[1]}")
    doc.setDataLibrary(library())
    valid, problem = doc.validate()
    if not valid:
        raise Rejected(f"the material has a mistake in it: {' '.join(problem.split())}", "fix or export the .mtlx again")
    return doc


def shaders(doc):
    """Every surface shader written in the file, also inside node graphs."""
    return [e for e in doc.traverseTree() if e.isA(mx.Node) and e.getType() == "surfaceshader"]


def combines(node):
    """Whether a node only mixes or passes on other shaders, which are converted themselves."""
    return any(i.getType() == "surfaceshader" for i in node.getInputs())


# ---------------------------------------------------------------- converting


def reach(definition):
    """{output: the inputs of a translation that have a say in it}"""
    graph = definition.getImplementation()
    known = {}

    def inputs_of(node):
        if node.getName() not in known:
            known[node.getName()] = set()
            for port in node.getInputs():
                if port.getInterfaceName():
                    known[node.getName()].add(port.getInterfaceName())
                elif port.getNodeName():
                    known[node.getName()] |= inputs_of(graph.getNode(port.getNodeName()))
        return known[node.getName()]

    return {o.getName(): inputs_of(graph.getNode(o.getNodeName())) for o in graph.getOutputs()}


def wires(port):
    """What an input holds: a value or a connection, without the hints for editors."""
    return {a: port.getAttribute(a) for a in port.getAttributeNames() if a not in ("name", "type")}


def tangent_normal(port, scope):
    """The normal map picture behind a normal input, None if there is none.

    USD Preview Surface takes the picture's own colours. The other models take the result of a normalmap node.
    """
    graph = None
    if "nodegraph" in port:
        graph = scope.getChild(port["nodegraph"])
        outputs = graph.getOutputs() if graph is not None else []
        out = next((o for o in outputs if o.getName() == port.get("output", o.getName())), None)
        node = graph.getNode(out.getNodeName()) if out is not None and out.getNodeName() else None
    else:
        node = scope.getChild(port["nodename"]) if "nodename" in port else None
    if node is None or node.getCategory() != "normalmap":
        return None
    picture, scale = node.getInput("in"), node.getInput("scale")
    if picture is None or not picture.getNodeName():
        return None
    if scale is not None and not (scale.getValueString() and same_value(scale.getValueString(), "1")
                                  or same_value(scale.getValueString(), "1, 1")):
        return None
    source = {a: v for a, v in wires(picture).items() if a in ("nodename", "output", "channels")}
    if graph is None:
        return source
    extra = graph.addOutput(graph.createValidChildName("normal_picture"), "vector3")
    for attribute, value in source.items():
        extra.setAttribute(attribute, value)
    return {"nodegraph": graph.getName(), "output": extra.getName()}


def same_value(a, b):
    try:
        return [float(v) for v in a.split(",")] == [float(v) for v in b.split(",")]
    except ValueError:
        return a.strip() == b.strip()


def connected(port):
    return any(port.hasAttribute(a) for a in ("nodename", "nodegraph", "interfacename", "output"))


def matters(port, node, definition):
    """Whether an input changes the look: it differs from the default, and its part of the look is switched on."""
    name = port.getName()
    default = definition.getActiveInput(name)
    if not connected(port) and default is not None and same_value(port.getValueString(), default.getValueString()):
        return False
    for part in SWITCHES:
        # OpenPBR calls the switch coat_weight, Standard Surface coat. A thin film is off at no thickness.
        for switch in (part, f"{part}_weight", f"{part}_thickness"):
            standard = definition.getActiveInput(switch) if name.startswith(part) else None
            if standard is not None:
                own = node.getInput(switch) or standard
                return connected(own) or not same_value(own.getValueString(), "0")
    return True


def convert(node, target):
    """Turn one shader into the target model. Returns the inputs that matter and have no place in it."""
    scope, model, definition = node.getParent(), node.getCategory(), node.getNodeDef()
    wanted = [i.getName() for i in node.getInputs() if matters(i, node, definition)]
    # {input: (type, what it holds, the original inputs behind it, the one it is the counterpart of)}
    held = {i.getName(): (i.getType(), wires(i), {i.getName()}, i.getName()) for i in node.getInputs()}
    dropped = set()
    for step in ROUTES[(model, target)]:
        rule = library().getNodeDef(f"ND_{model}_to_{step}")
        name = scope.createValidChildName(f"{node.getName()}_to_{step}")
        made = scope.addNode(rule.getNodeString(), name, "multioutput")
        scope.setChildIndex(name, scope.getChildIndex(node.getName()))
        behind = {}
        for port in rule.getActiveInputs():
            kind, value, origin, own = held.get(port.getName(), (port.getType(), None, set(), None))
            if port.getName() == "normal" and step == "UsdPreviewSurface":
                value = tangent_normal(value, scope) if value else None
            elif value is None:
                # The translation's own default can differ from the shader's. Say what the shader does.
                default = definition.getActiveInput(port.getName())
                if (default is not None and default.getValueString()
                        and not same_value(default.getValueString(), port.getValueString())):
                    value = {"value": default.getValueString()}
            if value is not None:
                behind[port.getName()] = origin, own
                put(made, port.getName(), kind, value)
        result = {}
        for out, sources in reach(rule).items():
            known = [behind.get(s, (set(), None)) for s in sources]
            origins, own = set().union(*(k[0] for k in known)), known[0][1] if len(known) == 1 else None
            result[out.removesuffix("_out")] = (rule.getActiveOutput(out).getType(), {"nodename": name, "output": out}, origins, own)
        same = SAME.get((model, step), {})
        result.update({same[name]: held[name] for name in same if name in held})
        # Say so when an input's own counterpart is left out, even if it also tints another one.
        dropped.update(own for name, (*_, own) in held.items() if name not in behind and name not in same)
        held, model = result, step
        definition = next(d for d in library().getMatchingNodeDefs(step) if d.getDefaultVersion())
    for port in node.getInputs():
        node.removeInput(port.getName())
    for attribute in ("version", "nodedef"):        # they name the old model
        node.removeAttribute(attribute)
    node.setCategory(target)
    for port, (kind, value, *_) in held.items():
        put(node, port, kind, value)
    kept = set().union(*(origins for _, _, origins, _ in held.values()))
    return [name for name in wanted if name in dropped or name not in kept]


def put(node, name, kind, value):
    port = node.addInput(name, kind)
    for attribute, text in value.items():
        port.setAttribute(attribute, text)


def linked_pictures(doc):
    found = {i.getValueString() for i in doc.traverseTree() if i.isA(mx.Input) and i.getType() == "filename"}
    return sorted(f for f in found if f and not os.path.isabs(f))


def shading_model(inputs, s, out_dir):
    doc = read(inputs["material"]["path"])
    target = MODELS[s["model"]]
    found = [n for n in shaders(doc) if not combines(n)]
    if not found:
        raise Rejected("this file holds no material with a surface", "export a material with its surface shader")
    warnings, converted = [], 0
    for node in found:
        model = node.getCategory()
        if model == target or own_definition(doc, node):
            continue
        if (model, target) not in ROUTES:
            known = TITLES.get(model, model)
            ways = [k for k, v in MODELS.items() if (model, v) in ROUTES]
            raise Rejected(f"{node.getName()} uses {known}, which cannot be converted to {TITLES[target]}",
                           f"choose {' or '.join(ways)}" if ways else
                           "start from the material in Standard Surface or OpenPBR, which hold more of the look")
        lost = convert(node, target)
        converted += 1
        if lost:
            warnings.append(f"{node.getName()}: {TITLES[target]} has no place for {', '.join(lost)}, so the look can differ.")
    if not converted:
        warnings.append(f"Every material already uses {TITLES[target]}, so nothing was converted.")
    valid, problem = doc.validate()
    if not valid:
        raise ValueError(f"the converted material is not valid: {' '.join(problem.split())}")
    links = linked_pictures(doc)
    if links:
        shown = ", ".join(links[:MOST_LINKS]) + (f" and {len(links) - MOST_LINKS} more" if len(links) > MOST_LINKS else "")
        warnings.append(f"The material links to pictures ({shown}). Keep the result in the folder of the original.")
    out = os.path.join(out_dir, "material.mtlx")
    mx.writeToXmlFile(doc, out)
    props = {"materials": len(doc.getMaterialNodes()), "converted": converted, "shading_model": s["model"]}
    return {"material": {"path": out, "format": "mtlx", "props": {**props, **({"warnings": warnings} if warnings else {})}}}


def own_definition(doc, node):
    """A shader that this file builds from others in a node graph, which are converted there."""
    definition = node.getNodeDef()
    graph = definition.getImplementation() if definition is not None else None
    return graph is not None and graph.getName() in {g.getName() for g in doc.getChildren() if g.isA(mx.NodeGraph)}


HANDLERS = {"material.convert.shading-model": shading_model}


def invoke(params):
    cap = params["capability"].split("@")[0]
    if cap not in HANDLERS:
        raise Unsupported(cap)
    return {"outputs": HANDLERS[cap](params["inputs"], params.get("settings") or {}, params["output_dir"])}


def describe(_params):
    return {"provider": PROVIDER, "upstream_version": mx.getVersionString(), "bindings": [f"{k}@1" for k in HANDLERS]}


METHODS = {"describe": describe, "invoke": invoke}


def _error(request_id, code, message, fix):
    return {"jsonrpc": "2.0", "id": request_id,
            "error": {"code": -32000, "message": message,
                      "data": {"code": code, "message": message, "fix": fix}}}


def main():
    for line in sys.stdin:
        if not line.strip():
            continue
        rid = None
        try:
            req = json.loads(line)
            if not isinstance(req, dict):
                raise ValueError("expected a request object")
            rid = req.get("id")
            method = METHODS.get(req.get("method"))
            if method is None:
                resp = _error(rid, "protocol.unknown-method", "unknown method", "use describe or invoke")
            else:
                resp = {"jsonrpc": "2.0", "id": rid, "result": method(req.get("params") or {})}
        except Unsupported as exc:
            resp = _error(rid, "provider.unsupported", f"materialx does not implement {exc}", "check machine.yaml bindings")
        except Rejected as exc:
            resp = _error(rid, "provider.failed", str(exc), exc.fix)
        except Exception as exc:
            resp = _error(rid, "provider.failed", f"{type(exc).__name__}: {exc}", "check that the input is a valid MaterialX file")
        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
