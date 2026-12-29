"""vnu provider: speaks provider-protocol@1 and checks SVG files with the Nu Html Checker."""
import json
import os
import subprocess
import sys
from xml.parsers import expat

import jdk4py

PROVIDER = "vnu"
UPSTREAM_VERSION = "26.12.22"
SVG_NAMESPACE = "http://www.w3.org/2000/svg"
ENTITY_BOMB = 43    # expat's XML_ERROR_AMPLIFICATION_LIMIT_BREACH


def _parse(data):
    """Return the root element's name and, for broken XML, what is wrong with it."""
    root = []

    def start(name, _attributes):
        root.append(name)
        parser.StartElementHandler = None

    parser = expat.ParserCreate(namespace_separator=" ")
    parser.StartElementHandler = start
    problem = None
    try:
        parser.Parse(data, True)
    except expat.ExpatError as exc:
        if exc.code == ENTITY_BOMB:
            raise ValueError("this SVG uses entities that expand to an enormous size, so it was not checked")
        problem = expat.ErrorString(exc.code)
    return (root[0] if root else None), problem


def _check(data):
    """Run the checker on the bytes of one SVG and return its messages."""
    # The file goes in through stdin and the archive is named relative to its folder,
    # because Java cannot open every non-English path on Windows.
    # Deeply nested groups need the larger stack.
    command = [str(jdk4py.JAVA), "-Xss512m", "-XX:TieredStopAtLevel=1", "-XX:+UseSerialGC",
               "-Duser.language=en", "-jar", "vnu.jar",
               "--svg", "--format", "json", "--stdout", "--exit-zero-always", "-"]
    done = subprocess.run(command, input=data, capture_output=True, cwd=os.environ["CW_BIN_DIR"])
    try:
        messages = json.loads(done.stdout.decode("utf-8"))["messages"]
    except (ValueError, KeyError):
        detail = done.stderr.decode("utf-8", "replace").strip()[:500]
        raise RuntimeError(f"the checker stopped without a report (exit {done.returncode}): {detail}")
    for message in messages:
        if message["type"] not in ("error", "info"):    # the checker itself failed, not the file
            raise RuntimeError(f"the checker could not finish: {message.get('message', '')}")
    return messages


def _finding(message):
    """One problem in our words. A position is left out when the checker gives none."""
    found = {"severity": "error" if message["type"] == "error" else "warning",
             "message": message["message"]}
    if "lastLine" in message:
        found["line"] = message.get("firstLine", message["lastLine"])
        if "firstColumn" in message:
            found["column"] = message["firstColumn"]
        found["end_line"] = message["lastLine"]
        if "lastColumn" in message:
            found["end_column"] = message["lastColumn"]
    if message.get("extract"):
        found["extract"] = message["extract"]
    return found


def validate(vector, out_dir):
    with open(vector, "rb") as f:
        data = f.read()
    if data.startswith(b"\x1f\x8b"):
        raise ValueError("this SVG is compressed (SVGZ); unpack it first")
    root, problem = _parse(data)
    messages = _check(data)
    findings = [_finding(m) for m in messages]

    # Two common mistakes get a message that does not say what to do. Say it.
    errors = [f for f in findings if f["severity"] == "error"]
    if problem:
        for message, found in zip(messages, findings):
            if message.get("subType") == "fatal":
                found["message"] = f"The file is broken from here on ({problem}). {found['message']}"
    if root and root != f"{SVG_NAMESPACE} svg" and errors:
        name = root.split(" ")[-1]
        errors[0]["message"] = (
            f'The <svg> tag needs xmlns="{SVG_NAMESPACE}", or programs will not read this file as an SVG.'
            if name == "svg" else f"The file starts with <{name}>, not <svg>, so it is not an SVG.")

    counts = {"valid": not errors, "errors": len(errors), "warnings": len(findings) - len(errors)}
    path = os.path.join(out_dir, "report.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump({**counts, "findings": findings}, f, ensure_ascii=False, indent=2)
    return {"report": {"path": path, "format": "json", "props": {**counts, "bytes": os.path.getsize(path)}}}


def invoke(params):
    capability = params["capability"].split("@")[0]
    if capability != "vector.svg.validate":
        raise LookupError(capability)
    return {"outputs": validate(params["inputs"]["vector"]["path"], params["output_dir"])}


def describe(_params):
    return {"provider": PROVIDER, "upstream_version": UPSTREAM_VERSION, "bindings": ["vector.svg.validate@1"]}


METHODS = {"describe": describe, "invoke": invoke}


def _error(code, message, fix):
    return {"error": {"code": -32000, "message": message, "data": {"code": code, "message": message, "fix": fix}}}


def main():
    for line in sys.stdin:
        if not line.strip():
            continue
        request = json.loads(line)
        method = METHODS.get(request.get("method"))
        try:
            if method is None:
                reply = _error("protocol.unknown-method", f"unknown method {request.get('method')!r}",
                               "use describe or invoke")
            else:
                reply = {"result": method(request.get("params") or {})}
        except LookupError as exc:
            reply = _error("provider.unsupported", f"{PROVIDER} does not implement {exc}",
                           "check the bindings in machine.yaml")
        except Exception as exc:
            reply = _error("provider.failed", str(exc), "check that the input is an uncompressed SVG file")
        sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": request.get("id"), **reply}) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
