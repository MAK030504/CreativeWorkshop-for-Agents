"""Provider tests for the MaterialX adapter, run inside its own isolated environment.

    .cw/envs/materialx/bin/python -I providers/materialx/tests/test_adapter.py
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

import MaterialX as mx

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
ADAPTER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "adapter.py")
SAMPLE = os.path.join(ROOT, "conformance", "fixtures", "material", "sample.mtlx")
CATEGORY = {"gltf-pbr": "gltf_pbr", "openpbr": "open_pbr_surface",
            "usd-preview-surface": "UsdPreviewSurface", "standard-surface": "standard_surface"}
LIBRARY = mx.createDocument()
mx.loadLibraries(mx.getDefaultDataLibraryFolders(), mx.getDefaultDataSearchPath(), LIBRARY)
PICTURES = """<nodegraph name="NG">
  <image name="colour" type="color3"><input name="file" type="filename" value="maps/colour.png" colorspace="srgb_texture"/></image>
  <image name="paint" type="color3"><input name="file" type="filename" value="maps/paint.png"/></image>
  <image name="relief" type="vector3"><input name="file" type="filename" value="maps/normal.png"/></image>
  <normalmap name="bumps" type="vector3"><input name="in" type="vector3" nodename="relief"/></normalmap>
  <output name="one" type="color3" nodename="colour"/><output name="two" type="color3" nodename="paint"/>
  <output name="bump" type="vector3" nodename="bumps"/>
</nodegraph>"""


def material(name, inputs="", shader="standard_surface", more=""):
    return (f'<{shader} name="S{name}" type="surfaceshader" {more}>{inputs}</{shader}><surfacematerial name="{name}" type="material">'
            f'<input name="surfaceshader" type="surfaceshader" nodename="S{name}"/></surfacematerial>')


def number(name, value, kind="float"):
    return f'<input name="{name}" type="{kind}" value="{value}"/>'


def picture(name, output, kind="color3"):
    return f'<input name="{name}" type="{kind}" nodegraph="NG" output="{output}"/>'


class ShadingModelTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def call(self, request):
        out = subprocess.run([sys.executable, "-I", "-X", "utf8", ADAPTER], input=json.dumps({"id": 1, **request}) + "\n",
                             capture_output=True, text=True, encoding="utf-8").stdout
        return json.loads(out)

    def ask(self, body, model, version="1.39"):
        path = body
        if not os.path.isabs(body):
            path = os.path.join(self.tmp, "in.mtlx")
            with open(path, "w", encoding="utf-8") as f:
                f.write(f'<?xml version="1.0"?><materialx version="{version}" colorspace="lin_rec709">{body}</materialx>')
        return self.call({"method": "invoke", "params": {
            "capability": "material.convert.shading-model@1", "inputs": {"material": {"path": path, "format": "mtlx"}},
            "settings": {"model": model}, "output_dir": self.tmp}})

    def convert(self, body, model, version="1.39"):
        answer = self.ask(body, model, version)
        self.assertIn("result", answer, answer)
        made = answer["result"]["outputs"]["material"]
        doc = mx.createDocument()
        mx.readFromXmlFile(doc, made["path"])
        doc.setDataLibrary(LIBRARY)
        self.assertEqual(doc.validate(), (True, ""))
        for node in doc.getMaterialNodes():
            for shader in mx.getShaderNodes(node):
                self.assertEqual(shader.getCategory(), CATEGORY[model])
        self.check_wires(doc)
        return doc, made["props"]

    def check_wires(self, doc):
        """MaterialX calls a file valid when a wire from a node with many outputs does not say which one."""
        for port in (e for e in doc.traverseTree() if e.isA(mx.Input) and e.getNodeName()):
            source = port.getParent().getParent().getChild(port.getNodeName())
            if source.getType() == "multioutput":
                output = source.getNodeDef().getActiveOutput(port.getOutputString())
                self.assertIsNotNone(output, port)
                self.assertEqual(output.getType(), port.getType())

    def fails(self, body, model, *words, version="1.39"):
        error = self.ask(body, model, version)["error"]
        self.assertTrue(error["data"]["fix"])
        for word in words:
            self.assertIn(word, error["message"] + " " + error["data"]["fix"])

    # ------------------------------------------------------------------ the conversions

    def test_every_route_keeps_the_materials_and_their_names(self):
        for shader, models in {"standard_surface": ["gltf-pbr", "openpbr", "usd-preview-surface"],
                               "open_pbr_surface": ["standard-surface", "gltf-pbr", "usd-preview-surface"]}.items():
            for model in models:
                with self.subTest(shader, model=model):
                    body = material("Red", number("base_color", "1, 0, 0", "color3"), shader) + material("Plain", "", shader)
                    doc, props = self.convert(body, model)
                    self.assertEqual([m.getName() for m in doc.getMaterialNodes()], ["Red", "Plain"])
                    self.assertEqual((props["materials"], props["converted"]), (2, 2))
                    self.assertNotIn("warnings", props)

    def test_the_sample_is_converted_by_default_settings(self):
        _, props = self.convert(SAMPLE, "gltf-pbr")
        self.assertEqual((props["materials"], props["shading_model"]), (2, "gltf-pbr"))

    def test_materials_that_share_pictures_keep_their_own(self):
        doc, _ = self.convert(PICTURES + material("A", picture("base_color", "one"))
                              + material("B", picture("base_color", "two")), "gltf-pbr")
        for name, output in (("A", "one"), ("B", "two")):
            step = doc.getNode(doc.getNode(f"S{name}").getInput("base_color").getNodeName())
            self.assertEqual(step.getInput("base_color").getOutputString(), output)

    def test_an_unset_input_keeps_the_look_it_had(self):
        # MaterialX's translation to OpenPBR assumes a base of 0.8 where the shader uses 1, and for glTF a black coat.
        body = material("M", number("base_color", "0.9, 0.6, 0.3", "color3") + number("coat", 1))
        doc, _ = self.convert(body, "openpbr")
        self.assertEqual(float(doc.getNode("SM_to_open_pbr_surface").getInput("base").getValueString()), 1)
        doc, _ = self.convert(body, "gltf-pbr")
        self.assertEqual(doc.getNode("SM_to_gltf_pbr").getInput("coat_color").getValueString(), "1, 1, 1")
        # version 1.0.0 of the shader had other defaults
        doc, _ = self.convert(material("M", more='version="1.0.0"'), "gltf-pbr")
        self.assertEqual(float(doc.getNode("SM_to_gltf_pbr").getInput("base").getValueString()), 0.8)

    def test_normal_maps_survive(self):
        body = PICTURES + material("M", picture("normal", "bump", "vector3"))
        doc, props = self.convert(body, "openpbr")
        self.assertEqual(doc.getNode("SM").getInput("geometry_normal").getOutputString(), "bump")
        self.assertEqual(len(props["warnings"]), 1)         # only the one about pictures
        doc, _ = self.convert(body, "gltf-pbr")
        self.assertEqual(doc.getNode("SM_to_gltf_pbr").getInput("normal").getOutputString(), "bump")
        # USD Preview Surface turns the picture into a direction itself, so it gets the picture
        doc, _ = self.convert(body, "usd-preview-surface")
        port = doc.getNode("SM_to_UsdPreviewSurface").getInput("normal")
        self.assertEqual(doc.getNodeGraph("NG").getOutput(port.getOutputString()).getNodeName(), "relief")
        body = PICTURES + material("M", picture("geometry_normal", "bump", "vector3"), "open_pbr_surface")
        doc, _ = self.convert(body, "gltf-pbr")
        self.assertEqual(doc.getNode("SM_to_gltf_pbr").getInput("normal").getOutputString(), "bump")

    def test_a_normal_that_usd_cannot_hold_is_left_out_with_a_warning(self):
        body = PICTURES.replace('nodename="relief"/>', 'nodename="relief"/><input name="scale" type="float" value="0.5"/>')
        doc, props = self.convert(body + material("M", picture("normal", "bump", "vector3")), "usd-preview-surface")
        self.assertIsNone(doc.getNode("SM_to_UsdPreviewSurface").getInput("normal"))
        self.assertIn("normal", props["warnings"][0])

    def test_mixed_shaders_and_pictures_outside_a_graph(self):
        body = ('<image name="top" type="color3"><input name="file" type="filename" value="top.png"/></image>'
                '<standard_surface name="A" type="surfaceshader"><input name="base_color" type="color3" nodename="top"/></standard_surface>'
                '<standard_surface name="B" type="surfaceshader"/>'
                + material("M", '<input name="fg" type="surfaceshader" nodename="A"/><input name="bg" type="surfaceshader" nodename="B"/>'
                                '<input name="mix" type="float" value="0.3"/>', "mix"))
        answer = self.ask(body, "openpbr")["result"]["outputs"]["material"]
        doc = mx.createDocument()
        mx.readFromXmlFile(doc, answer["path"])
        doc.setDataLibrary(LIBRARY)
        self.check_wires(doc)
        self.assertEqual([doc.getNode(n).getCategory() for n in ("A", "B", "SM")], ["open_pbr_surface", "open_pbr_surface", "mix"])

    # ------------------------------------------------------------------ what people are told

    def test_what_the_new_model_cannot_hold_is_named(self):
        _, props = self.convert(material("Wax", number("subsurface", 0.4)), "gltf-pbr")
        self.assertEqual(props["warnings"], ["SWax: glTF PBR has no place for subsurface, so the look can differ."])
        _, props = self.convert(material("Wax", number("subsurface_weight", 0.4), "open_pbr_surface"), "gltf-pbr")
        self.assertIn("subsurface_weight", props["warnings"][0])

    def test_unused_and_unchanged_inputs_are_not_reported(self):
        body = material("M", number("subsurface", 0) + number("subsurface_color", "1, 0, 0", "color3")
                        + number("diffuse_roughness", "0.0"))
        _, props = self.convert(body, "gltf-pbr")
        self.assertNotIn("warnings", props)

    def test_linked_pictures_stay_linked_and_are_mentioned(self):
        doc, props = self.convert(PICTURES + material("M", picture("base_color", "one")), "gltf-pbr")
        self.assertEqual(doc.getNodeGraph("NG").getNode("colour").getInput("file").getValueString(), "maps/colour.png")
        self.assertIn("maps/colour.png", props["warnings"][0])

    def test_a_material_already_in_the_model_is_returned_as_it_is(self):
        doc, props = self.convert(SAMPLE, "standard-surface")
        self.assertEqual(props["converted"], 0)
        self.assertIn("nothing was converted", props["warnings"][0])
        self.assertEqual(len(doc.getNodes()), 4)

    def test_no_way_out_of_the_small_models(self):
        self.fails(material("M", "", "gltf_pbr"), "openpbr", "SM", "glTF PBR", "OpenPBR")
        self.fails(material("M", "", "UsdPreviewSurface"), "standard-surface", "USD Preview Surface")
        self.fails(material("M", "", "disney_principled"), "gltf-pbr", "disney_principled")

    def test_files_that_cannot_be_read(self):
        self.fails('<xi:include xmlns:xi="http://www.w3.org/2001/XInclude" href="other.mtlx"/>' + material("M"), "gltf-pbr", "one .mtlx")
        self.fails(material("M", '<input name="base" type="color3" value="1, 1, 1"/>'), "gltf-pbr", "mistake")
        self.fails(material("M"), "gltf-pbr", "2.0", "1.39", version="2.0")
        self.fails('<nodegraph name="NG"/>', "gltf-pbr", "no material")
        self.fails("<broken", "gltf-pbr", "readable")

    def test_describe_and_unknown_capability(self):
        self.assertEqual(self.call({"method": "describe"})["result"]["bindings"], ["material.convert.shading-model@1"])
        answer = self.call({"method": "invoke", "params": {"capability": "material.other@1"}})
        self.assertEqual(answer["error"]["data"]["code"], "provider.unsupported")


if __name__ == "__main__":
    unittest.main()
