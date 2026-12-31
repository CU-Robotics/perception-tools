"""Blender model of the LED plate and the hall around it. All materials are grey, see
render_plates.py. Dimensions and their sources are in geometry.py."""

import math

import bmesh  # type: ignore
import bpy  # type: ignore
import numpy as np
from mathutils import Matrix, Vector  # type: ignore

from synthetic.plate import geometry as g

MM = 0.001
LEAN = math.radians(90 - g.LEAN_DEG)  # plate slope from horizontal

# brackets, distances from the wall and heights [D]
NOTCH_Z, NOTCH_TANGENT, FILLET, LEG_END_Z = 40.0, 33.5, 3.5, 8.7
LEG_ANGLE = math.radians(112)
SCREW_FROM_WALL = 27.0

# looks [V]
WINDOW_TINT, WINDOW_HAZE = 0.25, 0.032
ROOM = ((-1, 0.8), (-0.1, 0.8), (0.35, 1.6), (0.8, 24))  # sine of elevation, brightness
LED_LIGHT, ROOM_LIGHT, KEY_LIGHT = (1, 0, 0, 1), (0, 1, 0, 1), (0, 0, 1, 1)


class Nodes:
    """small helper to wire up shader trees"""

    def __init__(self, tree):
        self.tree = tree
        tree.nodes.clear()

    def add(self, kind, **inputs):
        node = self.tree.nodes.new("ShaderNode" + kind)
        for name, value in inputs.items():
            self.plug(value, node.inputs[name.replace("_", " ")])
        return node

    def plug(self, value, socket):
        if isinstance(value, bpy.types.NodeSocket):
            self.tree.links.new(value, socket)
        else:
            socket.default_value = value

    def math(self, operation, a, b):
        node = self.tree.nodes.new("ShaderNodeMath")
        node.operation = operation
        self.plug(a, node.inputs[0])
        self.plug(b, node.inputs[1])
        return node.outputs[0]

    def join(self, kind, a, b, fac=None):
        node = self.tree.nodes.new("ShaderNode" + kind)
        first = 0
        if fac is not None:
            self.plug(fac, node.inputs[0])
            first = 1
        self.plug(a, node.inputs[first])
        self.plug(b, node.inputs[first + 1])
        return node.outputs[0]


def material(name):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    return m, Nodes(m.node_tree)


def grey(name, value, roughness, metallic=0.0):
    m, n = material(name)
    bsdf = n.add("BsdfPrincipled", Roughness=roughness, Metallic=metallic)
    bsdf.inputs["Base Color"].default_value = (value, value, value, 1)
    n.add("OutputMaterial", Surface=bsdf.outputs[0])
    return m


def window_material():
    m, n = material("smoked window")
    tint, haze = WINDOW_TINT, WINDOW_HAZE
    through = n.add("BsdfTransparent", Color=(tint, tint, tint, 1)).outputs[0]
    sheen = n.add("BsdfDiffuse", Color=(haze, haze, haze, 1)).outputs[0]
    gloss = n.add("BsdfGlossy", Color=(1, 1, 1, 1), Roughness=0.12).outputs[0]
    base = n.join("AddShader", through, sheen)
    fresnel = n.add("Fresnel", IOR=1.49).outputs[0]
    n.add("OutputMaterial", Surface=n.join("MixShader", base, gloss, fresnel))
    return m


class GlowLayer:
    """see-through sheet that adds a light map to whatever is behind it"""

    def __init__(self, name, z, parent, boost=1.0):
        self.material, n = material(name)
        self.texture = n.tree.nodes.new("ShaderNodeTexImage")
        self.texture.extension = "EXTEND"
        # light cast on the frame, relative to what the camera sees
        self.cast = n.tree.nodes.new("ShaderNodeValue").outputs[0]
        camera = n.add("LightPath").outputs["Is Camera Ray"]
        cast = n.math("MULTIPLY", self.cast, n.math("SUBTRACT", 1, camera))
        front = n.math("SUBTRACT", 1, n.add("NewGeometry").outputs["Backfacing"])
        level = n.math("MULTIPLY", self.texture.outputs["Color"], boost)
        level = n.math("MULTIPLY", level, n.math("MULTIPLY", front, n.math("ADD", cast, camera)))
        light = n.add("Emission", Color=LED_LIGHT, Strength=level).outputs[0]
        clear = n.add("BsdfTransparent").outputs[0]
        n.add("OutputMaterial", Surface=n.join("AddShader", light, clear))

        points = g.octagon(g.LIP_W - 0.05, g.LIP_H - 0.05, g.LIP_C, z)
        self.object = face(name, points, self.material, parent)
        uv = self.object.data.uv_layers.new(name="uv")
        for loop, (x, y, _) in zip(uv.data, points):
            loop.uv = x / (2 * g.LIP_W) + 0.5, y / (2 * g.LIP_H) + 0.5

    def show(self, image, cast):
        self.texture.image = image
        self.cast.default_value = cast


def add_object(name, bm, mat, parent):
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    mesh.materials.append(mat)
    ob = bpy.data.objects.new(name, mesh)
    ob.parent = parent
    bpy.context.scene.collection.objects.link(ob)
    return ob


def face(name, points, mat, parent):
    bm = bmesh.new()
    bm.faces.new([bm.verts.new(Vector(p) * MM) for p in points])
    return add_object(name, bm, mat, parent)


def loft(name, loops, mat, parent):
    """closed solid through a series of outlines"""
    bm = bmesh.new()
    rings = [[bm.verts.new(Vector(p) * MM) for p in loop] for loop in loops]
    n = len(rings[0])
    for a, b in zip(rings, rings[1:]):
        for i in range(n):
            j = (i + 1) % n
            bm.faces.new((a[i], a[j], b[j], b[i]))
    bm.faces.new(list(reversed(rings[0])))
    bm.faces.new(rings[-1])
    return add_object(name, bm, mat, parent)


def round_edges(ob, width, segments):
    mod = ob.modifiers.new("Bevel", "BEVEL")
    mod.width, mod.segments = width * MM, segments
    mod.limit_method, mod.angle_limit = "ANGLE", math.radians(20)
    mod.harden_normals = True
    for p in ob.data.polygons:
        p.use_smooth = True


def cylinder(name, radius, depth, mat, parent, location):
    bm = bmesh.new()
    r = radius * MM
    bmesh.ops.create_cone(bm, cap_ends=True, segments=24, radius1=r, radius2=r, depth=depth * MM)
    ob = add_object(name, bm, mat, parent)
    ob.location = Vector(location) * MM
    return ob


def empty(name, parent=None):
    ob = bpy.data.objects.new(name, None)
    ob.parent = parent
    bpy.context.scene.collection.objects.link(ob)
    return ob


class Plate:
    """`frame` is the object frame that poses refer to"""

    def __init__(self):
        self.images = {}
        self.frame = empty("object_frame")

        # drawing coordinates: mounting wall at y=0, plate towards -y, z up
        up = Vector((0, math.cos(LEAN), math.sin(LEAN)))
        out = Vector((0, -math.sin(LEAN), math.cos(LEAN)))
        foot = Vector((0, -g.WALL_TO_FRONT, g.PLATE_T * math.cos(LEAN)))
        T_drawing_face = (
            Matrix.Translation((foot + up * g.PLATE_L / 2) * MM)
            @ Matrix((Vector((1, 0, 0)), up, out)).transposed().to_4x4()
        )
        front = empty("plate_front", self.frame)
        front.matrix_local = Matrix.Translation((0, 0, -g.LED_Z * MM))
        drawing = empty("drawing", front)
        drawing.matrix_local = T_drawing_face.inverted()

        self.build_face(front)
        self.build_brackets(drawing)
        bpy.context.view_layer.update()

    def build_face(self, parent):
        self.plastic = grey("black plastic", 0.012, 0.42)
        board = grey("led board", 0.006, 0.6)
        w, h = g.PLATE_W / 2 - g.SIDE_BUMP, g.PLATE_L / 2
        shell = loft(
            "shell",
            [
                g.octagon(w, h, g.CORNER, -g.PLATE_T, g.SIDE_BUMP),
                g.octagon(w, h, g.CORNER, -g.BEVEL_DEPTH, g.SIDE_BUMP),
                g.octagon(w - 4.2, h - g.BEVEL_IN, g.CORNER - 1, 0),
                g.octagon(g.OPEN_W, g.OPEN_H, g.OPEN_C, 0),
                g.octagon(g.LIP_W, g.LIP_H, g.LIP_C, g.WINDOW_Z - 0.3),
                g.octagon(g.LIP_W, g.LIP_H, g.LIP_C, g.FLOOR_Z),
            ],
            self.plastic,
            parent,
        )
        round_edges(shell, 0.5, 3)

        lip = g.LIP_W - 0.05, g.LIP_H - 0.05, g.LIP_C
        face("board", g.octagon(*lip, g.FLOOR_Z + 0.1), board, parent)
        face("window", g.octagon(*lip, g.WINDOW_Z), window_material(), parent)
        self.direct = GlowLayer("led light", g.LED_Z, parent, boost=1 / WINDOW_TINT)
        self.scatter = GlowLayer("cover scatter", g.LED_Z + g.SCATTER_Z, parent)

    def build_brackets(self, parent):
        steel = grey("black steel", 0.02, 0.3, metallic=0.8)
        slope = math.tan(LEAN)

        def behind_face(z, setback):
            """distance from the wall of a line `setback` behind the plate's front"""
            rise = z - g.PLATE_T * math.cos(LEAN)
            return g.WALL_TO_FRONT - setback / math.sin(LEAN) - rise / slope

        turn = math.pi - LEG_ANGLE
        corner = NOTCH_TANGENT + FILLET * math.tan(turn / 2)
        leg = corner + (NOTCH_Z - LEG_END_Z) / math.tan(turn)
        fillet = [
            (NOTCH_TANGENT + FILLET * math.sin(a), NOTCH_Z - FILLET * (1 - math.cos(a)))
            for a in (turn * i / 8 for i in range(9))
        ]
        # sunk into the shell, and behind its front bevel as in the photos
        front, back = g.BEVEL_DEPTH + 0.5, g.PLATE_T - 1
        top = g.PLATE_L * math.sin(LEAN) - 4
        profile = [(0, g.BRACKET_TOP), (0, NOTCH_Z), *fillet, (leg, LEG_END_Z)]
        profile += [(behind_face(LEG_END_Z, back), LEG_END_Z), (behind_face(top, back), top)]
        profile += [(behind_face(top, front), top)]
        profile += [(behind_face(g.BRACKET_TOP, front), g.BRACKET_TOP)]

        for x in (-g.BRACKET_SPACING / 2, g.BRACKET_SPACING / 2):
            bm = bmesh.new()
            sides = [
                [bm.verts.new(Vector((x + s * g.BRACKET_W / 2, -d, z)) * MM) for d, z in profile]
                for s in (-1, 1)
            ]
            bm.faces.new(sides[0])
            bm.faces.new(list(reversed(sides[1])))
            for i in range(len(profile)):
                j = (i + 1) % len(profile)
                bm.faces.new((sides[0][j], sides[0][i], sides[1][i], sides[1][j]))
            bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
            round_edges(add_object("bracket", bm, self.plastic, parent), 0.4, 2)
            screw = x, -SCREW_FROM_WALL, g.BRACKET_TOP
            cylinder("washer", 4.5, 0.8, steel, parent, Vector(screw) + Vector((0, 0, 0.4)))
            cylinder("screw", 3.5, 4, steel, parent, Vector(screw) + Vector((0, 0, 2.8)))

    def light_maps(self, icon, team):
        if (icon, team) not in self.images:
            layers = g.glow_layers(icon, team)
            images = []
            for kind, layer in zip(("direct", "scatter"), layers):
                h, w = layer.shape
                image = bpy.data.images.new(
                    f"{icon} {team} {kind}", w, h, float_buffer=True, is_data=True
                )
                rgba = np.dstack([layer] * 3 + [np.ones_like(layer)])
                image.pixels.foreach_set(rgba.astype("f4").ravel())
                image.update()
                images.append(image)
            share = float(layers[1].sum() / (layers[0].sum() + layers[1].sum()))
            self.images[icon, team] = (*images, share)
        return self.images[icon, team]

    def show(self, icon, team):
        """team None switches the LEDs off"""
        for layer in (self.direct, self.scatter):
            layer.object.hide_render = team is None
        if team is not None:
            direct, scatter, share = self.light_maps(icon, team)
            # the rim looks evenly lit in the footage, so the scatter sheet casts all the light
            self.direct.show(direct, 0)
            self.scatter.show(scatter, 1 / share)


class Room:
    """hall with strip lights overhead, pale walls and a grey floor, plus one directional light"""

    def __init__(self):
        scene = bpy.context.scene
        scene.world = bpy.data.worlds.new("hall")
        scene.world.use_nodes = True
        # rebuilt for every plate; the default size takes longer than the render itself
        scene.world.cycles.sampling_method = "MANUAL"
        scene.world.cycles.sample_map_resolution = 128
        n = Nodes(scene.world.node_tree)
        direction = n.add("SeparateXYZ", Vector=n.add("NewGeometry").outputs["Incoming"])
        height = n.math("ADD", n.math("MULTIPLY", direction.outputs["Z"], -0.5), 0.5)
        ramp = n.add("ValToRGB", Fac=height)
        self.stops = ramp.color_ramp.elements
        while len(self.stops) < len(ROOM):
            self.stops.new(0.5)
        for stop, (elevation, _) in zip(self.stops, ROOM):
            stop.position = (elevation + 1) / 2
        self.scale = max(v for _, v in ROOM) * 2
        level = n.math("MULTIPLY", ramp.outputs[0], self.scale)
        sky = n.add("Background", Color=ROOM_LIGHT, Strength=level)
        n.add("OutputWorld", Surface=sky.outputs[0])

        sun = bpy.data.lights.new("key", "SUN")
        sun.color, sun.angle = KEY_LIGHT[:3], math.radians(20)
        self.key = bpy.data.objects.new("key", sun)
        scene.collection.objects.link(self.key)

    def set(self, ceiling, walls, key_azimuth_deg, key_elevation_deg, key_level, facing):
        """key light direction is relative to where the plate faces"""
        gains = (1, 1, walls, ceiling)
        for stop, (_, value), gain in zip(self.stops, ROOM, gains):
            stop.color = (value * gain / self.scale,) * 3 + (1,)

        azimuth = math.atan2(facing.y, facing.x) + math.radians(key_azimuth_deg)
        elevation = math.radians(key_elevation_deg)
        towards = Vector(
            (
                math.cos(elevation) * math.cos(azimuth),
                math.cos(elevation) * math.sin(azimuth),
                math.sin(elevation),
            )
        )
        self.key.rotation_mode = "QUATERNION"
        self.key.rotation_quaternion = towards.to_track_quat("Z", "Y")
        # a white surface facing the light reflects strength / pi; the floor is a third of white
        self.key.data.energy = 3 * math.pi * key_level
