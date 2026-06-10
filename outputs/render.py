import bpy
import math
from mathutils import Vector

OUTPUT_PATH = '/Users/xuyangliu/Desktop/pj3/pj3/outputs/render.png'
ASSET_LIBRARY = {'GothicBed_01': '/Users/xuyangliu/Desktop/pj3/pj3/assets/polyhaven/models/furniture/GothicBed_01/GothicBed_01_1k.blend', 'ClassicNightstand_01': '/Users/xuyangliu/Desktop/pj3/pj3/assets/polyhaven/models/furniture/ClassicNightstand_01/ClassicNightstand_01_1k.blend', 'ornate_mirror_01': '/Users/xuyangliu/Desktop/pj3/pj3/assets/polyhaven/models/furniture/ornate_mirror_01/ornate_mirror_01_1k.blend', 'wooden_bookshelf_worn': '/Users/xuyangliu/Desktop/pj3/pj3/assets/polyhaven/models/furniture/wooden_bookshelf_worn/wooden_bookshelf_worn_1k.blend', 'modern_arm_chair_01': '/Users/xuyangliu/Desktop/pj3/pj3/assets/polyhaven/models/furniture/modern_arm_chair_01/modern_arm_chair_01_1k.blend'}
SCENE_TYPE = 'bedroom'
ANIMATE = False

def clean_scene():
    bpy.ops.object.select_all(action='SELECT')
    bpy.ops.object.delete()

# ── Procedural texture node helpers ──────────────────────────────

def add_wood_texture(node_tree, bsdf, color):
    '''Procedural wood grain using Wave Texture + ColorRamp.'''
    nodes = node_tree.nodes
    links = node_tree.links
    tex_coord = nodes.new('ShaderNodeTexCoord')
    tex_coord.location = (-800, 200)
    mapping = nodes.new('ShaderNodeMapping')
    mapping.location = (-600, 200)
    mapping.inputs['Scale'].default_value = (4.0, 4.0, 4.0)
    wave = nodes.new('ShaderNodeTexWave')
    wave.location = (-400, 200)
    wave.wave_type = 'BANDS'
    wave.bands_direction = 'Z'
    wave.inputs['Scale'].default_value = 3.5
    wave.inputs['Distortion'].default_value = 0.15
    wave.inputs['Detail'].default_value = 2.0
    ramp = nodes.new('ShaderNodeValToRGB')
    ramp.location = (-200, 200)
    ramp.color_ramp.elements[0].color = (color[0] * 0.55, color[1] * 0.4, color[2] * 0.3, 1)
    ramp.color_ramp.elements[1].color = (color[0] * 0.85, color[1] * 0.7, color[2] * 0.55, 1)
    ramp.color_ramp.elements[0].position = 0.35
    links.new(tex_coord.outputs['Object'], mapping.inputs['Vector'])
    links.new(mapping.outputs['Vector'], wave.inputs['Vector'])
    links.new(wave.outputs['Fac'], ramp.inputs['Fac'])
    links.new(ramp.outputs['Color'], bsdf.inputs['Base Color'])

def add_marble_texture(node_tree, bsdf, color):
    '''Procedural marble using Noise + Voronoi textures.'''
    nodes = node_tree.nodes
    links = node_tree.links
    tex_coord = nodes.new('ShaderNodeTexCoord')
    tex_coord.location = (-800, -100)
    mapping = nodes.new('ShaderNodeMapping')
    mapping.location = (-600, -100)
    mapping.inputs['Scale'].default_value = (3.0, 3.0, 3.0)
    noise = nodes.new('ShaderNodeTexNoise')
    noise.location = (-400, -100)
    noise.inputs['Scale'].default_value = 4.5
    noise.inputs['Detail'].default_value = 6.0
    noise.inputs['Roughness'].default_value = 0.4
    voronoi = nodes.new('ShaderNodeTexVoronoi')
    voronoi.location = (-400, -300)
    voronoi.feature = 'F1'
    voronoi.inputs['Scale'].default_value = 8.0
    mix = nodes.new('ShaderNodeMix')
    mix.location = (-200, -100)
    mix.data_type = 'RGBA'
    mix.inputs['Factor'].default_value = 0.35
    ramp = nodes.new('ShaderNodeValToRGB')
    ramp.location = (0, -100)
    ramp.color_ramp.elements[0].color = (0.88, 0.88, 0.86, 1)
    ramp.color_ramp.elements[1].color = (color[0] * 0.4, color[1] * 0.4, color[2] * 0.45, 1)
    ramp.color_ramp.elements[0].position = 0.55
    links.new(tex_coord.outputs['Object'], mapping.inputs['Vector'])
    links.new(mapping.outputs['Vector'], noise.inputs['Vector'])
    links.new(mapping.outputs['Vector'], voronoi.inputs['Vector'])
    links.new(noise.outputs['Fac'], mix.inputs['A'])
    links.new(voronoi.outputs['Distance'], mix.inputs['B'])
    links.new(mix.outputs['Result'], ramp.inputs['Fac'])
    links.new(ramp.outputs['Color'], bsdf.inputs['Base Color'])

def add_checkerboard_texture(node_tree, bsdf, color):
    '''Checkerboard pattern using Checker Texture.'''
    nodes = node_tree.nodes
    links = node_tree.links
    tex_coord = nodes.new('ShaderNodeTexCoord')
    tex_coord.location = (-600, 400)
    mapping = nodes.new('ShaderNodeMapping')
    mapping.location = (-400, 400)
    mapping.inputs['Scale'].default_value = (8.0, 8.0, 8.0)
    checker = nodes.new('ShaderNodeTexChecker')
    checker.location = (-200, 400)
    checker.inputs['Scale'].default_value = 8.0
    mix_rgb = nodes.new('ShaderNodeMix')
    mix_rgb.location = (0, 400)
    mix_rgb.data_type = 'RGBA'
    mix_rgb.inputs['A'].default_value = (0.05, 0.05, 0.05, 1)
    mix_rgb.inputs['B'].default_value = (*color[:3], 1)
    links.new(tex_coord.outputs['UV'], mapping.inputs['Vector'])
    links.new(mapping.outputs['Vector'], checker.inputs['Vector'])
    links.new(checker.outputs['Fac'], mix_rgb.inputs['Factor'])
    links.new(mix_rgb.outputs['Result'], bsdf.inputs['Base Color'])

def make_textured_material(name, color, kind='matte', texture='solid'):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get('Principled BSDF')
    if not bsdf:
        return mat
    # Base color
    if bsdf.inputs.get('Base Color'):
        bsdf.inputs['Base Color'].default_value = color
    # Roughness
    if bsdf.inputs.get('Roughness'):
        bsdf.inputs['Roughness'].default_value = 0.55
    # Procedural textures
    if texture == 'wood':
        add_wood_texture(mat.node_tree, bsdf, color)
    elif texture == 'marble':
        add_marble_texture(mat.node_tree, bsdf, color)
    elif texture == 'checkerboard':
        add_checkerboard_texture(mat.node_tree, bsdf, color)
    # Material kind overrides
    if kind == 'metal':
        if bsdf.inputs.get('Metallic'):
            bsdf.inputs['Metallic'].default_value = 0.85
        if bsdf.inputs.get('Roughness'):
            bsdf.inputs['Roughness'].default_value = 0.28
    elif kind == 'glass':
        if bsdf.inputs.get('Alpha'):
            bsdf.inputs['Alpha'].default_value = 0.38
        if bsdf.inputs.get('Roughness'):
            bsdf.inputs['Roughness'].default_value = 0.05
        mat.blend_method = 'BLEND'
    elif kind == 'emissive':
        if bsdf.inputs.get('Emission Strength'):
            bsdf.inputs['Emission Strength'].default_value = 1.2
        if bsdf.inputs.get('Emission Color'):
            bsdf.inputs['Emission Color'].default_value = color
    return mat

# ── Shared helpers ───────────────────────────────────────────────

def make_material(name, color, kind='matte'):
    '''Backward-compatible alias for make_textured_material.'''
    return make_textured_material(name, color, kind, 'solid')

def finish_object(obj, bevel=0.03, smooth=True):
    if bevel > 0:
        modifier = obj.modifiers.new(name='small_realistic_bevel', type='BEVEL')
        modifier.width = bevel
        modifier.segments = 3
        modifier.affect = 'EDGES'
        obj.modifiers.new(name='weighted_normals', type='WEIGHTED_NORMAL')
    if smooth and hasattr(obj.data, 'polygons'):
        for poly in obj.data.polygons:
            poly.use_smooth = True

def import_blend_asset(asset_key, location=(0, 0, 0), target_size=1.0, rotation_z=0.0):
    path = ASSET_LIBRARY.get(asset_key)
    if not path:
        return []
    before = set(bpy.data.objects)
    try:
        with bpy.data.libraries.load(path, link=False) as (data_from, data_to):
            data_to.objects = [name for name in data_from.objects]
    except Exception as exc:
        print(f'Could not import asset {asset_key}: {exc}')
        return []

    imported = [obj for obj in bpy.data.objects if obj not in before]
    imported = [obj for obj in imported if obj is not None]
    for obj in imported:
        if obj.name not in bpy.context.collection.objects:
            bpy.context.collection.objects.link(obj)
    if not imported:
        return []

    depsgraph = bpy.context.evaluated_depsgraph_get()
    corners = []
    for obj in imported:
        if obj.type in {'MESH', 'CURVE', 'SURFACE', 'FONT'}:
            evaluated = obj.evaluated_get(depsgraph)
            for corner in evaluated.bound_box:
                corners.append(evaluated.matrix_world @ Vector(corner))
    if not corners:
        return imported

    min_corner = Vector((min(v.x for v in corners), min(v.y for v in corners), min(v.z for v in corners)))
    max_corner = Vector((max(v.x for v in corners), max(v.y for v in corners), max(v.z for v in corners)))
    center = (min_corner + max_corner) * 0.5
    anchor = Vector((center.x, center.y, min_corner.z))
    max_dim = max((max_corner - min_corner).x, (max_corner - min_corner).y, (max_corner - min_corner).z, 0.001)
    scale = target_size / max_dim
    cos_r = math.cos(rotation_z)
    sin_r = math.sin(rotation_z)
    target = Vector(location)

    for obj in imported:
        relative = (obj.location - anchor) * scale
        rotated = Vector((relative.x * cos_r - relative.y * sin_r, relative.x * sin_r + relative.y * cos_r, relative.z))
        obj.location = target + rotated
        obj.scale = obj.scale * scale
        obj.rotation_euler.z += rotation_z
        obj.name = f'polyhaven_{asset_key}_' + obj.name
        if obj.type == 'MESH':
            finish_object(obj, 0.01, True)
    return imported

def look_at(obj, target):
    direction = Vector(target) - obj.location
    obj.rotation_euler = direction.to_track_quat('-Z', 'Y').to_euler()

def add_label(text):
    bpy.ops.object.text_add(location=(-3.2, 3.1, 0.03), rotation=(math.radians(90), 0, math.radians(0)))
    label = bpy.context.object
    label.name = 'scene_label'
    label.data.body = text[:48]
    label.data.align_x = 'LEFT'
    label.data.size = 0.28
    label.data.extrude = 0.01
    label.data.materials.append(make_material('label_mat', (0.08, 0.08, 0.08, 1), 'matte'))

def build_common_walls(wall_mat, trim_mat):
    '''Shared back + side walls with baseboard; used by indoor scenes.'''
    bpy.ops.mesh.primitive_cube_add(size=1, location=(0, 3.2, 1.75))
    back = bpy.context.object
    back.name = 'back_wall'
    back.dimensions = (7.0, 0.08, 3.6)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    back.data.materials.append(wall_mat)
    finish_object(back, 0.005, False)

    bpy.ops.mesh.primitive_cube_add(size=1, location=(-3.5, 0.2, 1.75))
    left = bpy.context.object
    left.name = 'left_wall'
    left.dimensions = (0.08, 6.2, 3.6)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    left.data.materials.append(wall_mat)
    finish_object(left, 0.005, False)

    bpy.ops.mesh.primitive_cube_add(size=1, location=(3.5, 0.2, 1.75))
    right = bpy.context.object
    right.name = 'right_wall'
    right.dimensions = (0.08, 6.2, 3.6)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    right.data.materials.append(wall_mat)
    finish_object(right, 0.005, False)

    bpy.ops.mesh.primitive_cube_add(size=1, location=(0, 3.13, 0.22))
    baseboard = bpy.context.object
    baseboard.name = 'back_baseboard'
    baseboard.dimensions = (6.8, 0.08, 0.18)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    baseboard.data.materials.append(trim_mat)
    finish_object(baseboard, 0.015, False)

def build_wooden_floor():
    '''Warm wooden floor shared by indoor scenes.'''
    floor_mat = make_textured_material('warm_wood_floor', (0.62, 0.48, 0.34, 1), 'matte', 'wood')
    bpy.ops.mesh.primitive_cube_add(size=1, location=(0, 0.2, -0.03))
    floor = bpy.context.object
    floor.name = 'room_floor'
    floor.dimensions = (7.0, 6.2, 0.06)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    floor.data.materials.append(floor_mat)
    finish_object(floor, 0.005, False)
    for i in range(9):
        y = -2.55 + i * 0.68
        bpy.ops.mesh.primitive_cube_add(size=1, location=(0, y, 0.012))
        seam = bpy.context.object
        seam.name = 'floor_plank_seam'
        seam.dimensions = (6.85, 0.018, 0.012)
        bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
        seam.data.materials.append(make_material('floor_seam_mat', (0.30, 0.22, 0.16, 1), 'matte'))

# ── Scene environments ───────────────────────────────────────────

def add_bedroom():
    '''Original bedroom: bed, nightstand, lamp, curtains, dresser, wall art.'''
    wall_mat = make_material('soft_bedroom_walls', (0.76, 0.78, 0.74, 1), 'matte')
    trim_mat = make_material('dark_baseboard', (0.18, 0.16, 0.14, 1), 'matte')
    window_mat = make_material('cool_window_glow', (0.45, 0.68, 0.95, 1), 'emissive')
    rug_mat = make_material('muted_woven_rug', (0.54, 0.47, 0.42, 1), 'matte')
    frame_mat = make_material('painted_window_frame', (0.92, 0.92, 0.88, 1), 'matte')
    shade_mat = make_material('linen_lamp_shade', (0.95, 0.88, 0.72, 1), 'emissive')
    dark_wood_mat = make_material('dark_wood_furniture', (0.26, 0.17, 0.10, 1), 'matte')
    bed_frame_mat = make_material('walnut_bed_frame', (0.32, 0.20, 0.12, 1), 'matte')
    mattress_mat = make_material('soft_white_mattress', (0.88, 0.88, 0.84, 1), 'matte')
    blanket_mat = make_material('textured_blue_blanket', (0.28, 0.38, 0.58, 1), 'matte')
    pillow_mat = make_material('linen_pillow', (0.94, 0.92, 0.86, 1), 'matte')
    curtain_mat = make_material('heavy_gray_curtain', (0.42, 0.43, 0.46, 1), 'matte')
    art_mat = make_material('warm_wall_art', (0.78, 0.46, 0.30, 1), 'matte')

    build_wooden_floor()
    build_common_walls(wall_mat, trim_mat)

    bpy.ops.mesh.primitive_cube_add(size=1, location=(-2.15, 3.11, 2.15))
    window = bpy.context.object
    window.name = 'back_wall_window'
    window.dimensions = (1.25, 0.05, 0.8)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    window.data.materials.append(window_mat)
    finish_object(window, 0.02, False)

    for loc, dims in [
        ((-2.15, 3.07, 2.58), (1.45, 0.06, 0.08)),
        ((-2.15, 3.07, 1.72), (1.45, 0.06, 0.08)),
        ((-2.88, 3.07, 2.15), (0.08, 0.06, 0.92)),
        ((-1.42, 3.07, 2.15), (0.08, 0.06, 0.92)),
        ((-2.15, 3.06, 2.15), (0.06, 0.06, 0.86)),
    ]:
        bpy.ops.mesh.primitive_cube_add(size=1, location=loc)
        frame = bpy.context.object
        frame.name = 'window_frame'
        frame.dimensions = dims
        bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
        frame.data.materials.append(frame_mat)
        finish_object(frame, 0.012, False)

    for x in [-2.95, -1.35]:
        bpy.ops.mesh.primitive_cube_add(size=1, location=(x, 3.04, 1.72))
        curtain = bpy.context.object
        curtain.name = 'soft_window_curtain'
        curtain.dimensions = (0.38, 0.06, 1.7)
        bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
        curtain.data.materials.append(curtain_mat)
        finish_object(curtain, 0.05, False)

    bpy.ops.mesh.primitive_cube_add(size=1, location=(0.0, 0.55, 0.035))
    rug = bpy.context.object
    rug.name = 'low_pile_area_rug'
    rug.dimensions = (3.8, 2.6, 0.04)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    rug.data.materials.append(rug_mat)
    finish_object(rug, 0.06, False)

    bpy.ops.mesh.primitive_cube_add(size=1, location=(-2.05, 1.85, 0.35))
    bed_frame = bpy.context.object
    bed_frame.name = 'bed_wooden_frame'
    bed_frame.dimensions = (2.35, 2.4, 0.34)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    bed_frame.data.materials.append(bed_frame_mat)
    finish_object(bed_frame, 0.05, False)

    bpy.ops.mesh.primitive_cube_add(size=1, location=(-2.05, 1.65, 0.68))
    mattress = bpy.context.object
    mattress.name = 'bed_mattress'
    mattress.dimensions = (2.15, 2.05, 0.28)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    mattress.data.materials.append(mattress_mat)
    finish_object(mattress, 0.08, False)

    bpy.ops.mesh.primitive_cube_add(size=1, location=(-2.05, 1.15, 0.88))
    blanket = bpy.context.object
    blanket.name = 'folded_blue_blanket'
    blanket.dimensions = (2.0, 1.1, 0.12)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    blanket.data.materials.append(blanket_mat)
    finish_object(blanket, 0.09, False)

    for x in [-2.48, -1.62]:
        bpy.ops.mesh.primitive_cube_add(size=1, location=(x, 2.38, 0.92))
        pillow = bpy.context.object
        pillow.name = 'soft_bed_pillow'
        pillow.dimensions = (0.72, 0.36, 0.18)
        bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
        pillow.data.materials.append(pillow_mat)
        finish_object(pillow, 0.12, False)

    bpy.ops.mesh.primitive_cube_add(size=1, location=(-2.05, 2.98, 1.15))
    headboard = bpy.context.object
    headboard.name = 'bed_headboard'
    headboard.dimensions = (2.45, 0.12, 1.25)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    headboard.data.materials.append(bed_frame_mat)
    finish_object(headboard, 0.04, False)

    bpy.ops.mesh.primitive_cube_add(size=1, location=(-0.45, 2.45, 0.42))
    nightstand = bpy.context.object
    nightstand.name = 'bedside_nightstand'
    nightstand.dimensions = (0.62, 0.48, 0.72)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    nightstand.data.materials.append(dark_wood_mat)
    finish_object(nightstand, 0.035, False)

    bpy.ops.mesh.primitive_cylinder_add(vertices=32, radius=0.12, depth=0.42, location=(-0.45, 2.44, 0.98))
    lamp_stem = bpy.context.object
    lamp_stem.name = 'bedside_lamp_stem'
    lamp_stem.data.materials.append(dark_wood_mat)
    finish_object(lamp_stem, 0.01, True)

    bpy.ops.mesh.primitive_cone_add(vertices=48, radius1=0.28, radius2=0.18, depth=0.34, location=(-0.45, 2.44, 1.33))
    lamp_shade = bpy.context.object
    lamp_shade.name = 'warm_bedside_lamp_shade'
    lamp_shade.data.materials.append(shade_mat)
    finish_object(lamp_shade, 0.02, True)

    bpy.ops.mesh.primitive_cube_add(size=1, location=(1.75, 3.08, 2.03))
    wall_art = bpy.context.object
    wall_art.name = 'framed_wall_art'
    wall_art.dimensions = (1.05, 0.06, 0.7)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    wall_art.data.materials.append(art_mat)
    finish_object(wall_art, 0.025, False)

    bpy.ops.mesh.primitive_cube_add(size=1, location=(2.55, 2.45, 0.55))
    dresser = bpy.context.object
    dresser.name = 'bedroom_dresser'
    dresser.dimensions = (1.3, 0.35, 1.1)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    dresser.data.materials.append(dark_wood_mat)
    finish_object(dresser, 0.035, False)

    imported_bed = import_blend_asset('GothicBed_01', location=(-2.05, 1.58, 0.02), target_size=2.65, rotation_z=0.0)
    if imported_bed:
        for obj in [bed_frame, headboard]:
            obj.hide_render = True
            obj.hide_viewport = True

    imported_nightstand = import_blend_asset('ClassicNightstand_01', location=(-0.35, 2.22, 0.35), target_size=0.85, rotation_z=math.radians(0))
    if imported_nightstand:
        nightstand.hide_render = True
        nightstand.hide_viewport = True

    import_blend_asset('ornate_mirror_01', location=(1.65, 3.03, 1.65), target_size=1.15, rotation_z=0.0)
    import_blend_asset('wooden_bookshelf_worn', location=(2.75, 2.12, 0.92), target_size=1.75, rotation_z=math.radians(-90))
    import_blend_asset('modern_arm_chair_01', location=(2.55, 0.55, 0.38), target_size=0.82, rotation_z=math.radians(-55))

    bpy.ops.mesh.primitive_cylinder_add(vertices=48, radius=0.34, depth=0.08, location=(0, -1.25, 3.35))
    ceiling_light = bpy.context.object
    ceiling_light.name = 'round_ceiling_light'
    ceiling_light.data.materials.append(shade_mat)
    finish_object(ceiling_light, 0.015, True)

def add_living_room():
    '''Living room: sofa area, coffee table, TV stand, armchair.'''
    wall_mat = make_material('warm_living_walls', (0.82, 0.80, 0.76, 1), 'matte')
    trim_mat = make_material('white_baseboard', (0.88, 0.87, 0.85, 1), 'matte')
    rug_mat = make_material('soft_living_rug', (0.48, 0.42, 0.38, 1), 'matte')
    sofa_mat = make_material('gray_sofa_fabric', (0.38, 0.39, 0.42, 1), 'matte')
    table_mat = make_material('oak_coffee_table', (0.45, 0.30, 0.18, 1), 'matte')
    tv_mat = make_material('dark_tv_screen', (0.05, 0.05, 0.06, 1), 'matte')
    stand_mat = make_material('white_tv_stand', (0.85, 0.84, 0.82, 1), 'matte')

    build_wooden_floor()
    build_common_walls(wall_mat, trim_mat)

    bpy.ops.mesh.primitive_cube_add(size=1, location=(0.0, 0.55, 0.035))
    rug = bpy.context.object
    rug.name = 'living_room_rug'
    rug.dimensions = (4.2, 3.0, 0.04)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    rug.data.materials.append(rug_mat)
    finish_object(rug, 0.06, False)

    bpy.ops.mesh.primitive_cube_add(size=1, location=(0.5, 1.4, 0.38))
    sofa = bpy.context.object
    sofa.name = 'three_seat_sofa'
    sofa.dimensions = (2.8, 0.9, 0.78)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    sofa.data.materials.append(sofa_mat)
    finish_object(sofa, 0.08, False)

    bpy.ops.mesh.primitive_cube_add(size=1, location=(0.5, 0.85, 0.32))
    table = bpy.context.object
    table.name = 'coffee_table'
    table.dimensions = (1.4, 0.8, 0.28)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    table.data.materials.append(table_mat)
    finish_object(table, 0.04, False)

    bpy.ops.mesh.primitive_cube_add(size=1, location=(0.5, 3.05, 0.42))
    tv_stand = bpy.context.object
    tv_stand.name = 'tv_media_stand'
    tv_stand.dimensions = (2.2, 0.35, 0.55)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    tv_stand.data.materials.append(stand_mat)
    finish_object(tv_stand, 0.03, False)

    bpy.ops.mesh.primitive_cube_add(size=1, location=(0.5, 3.0, 0.78))
    tv = bpy.context.object
    tv.name = 'flat_screen_tv'
    tv.dimensions = (1.8, 0.06, 1.05)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    tv.data.materials.append(tv_mat)
    finish_object(tv, 0.01, False)

    import_blend_asset('modern_arm_chair_01', location=(2.35, 0.85, 0.35), target_size=0.9, rotation_z=math.radians(-35))
    import_blend_asset('Sofa_01', location=(0.5, 1.4, 0.02), target_size=3.2, rotation_z=math.radians(0))
    import_blend_asset('CoffeeTable_01', location=(0.5, 0.82, 0.02), target_size=1.55, rotation_z=math.radians(0))

def add_kitchen():
    '''Kitchen: counters, stove, sink area, upper cabinets.'''
    wall_mat = make_material('clean_kitchen_walls', (0.90, 0.89, 0.86, 1), 'matte')
    trim_mat = make_material('tile_baseboard', (0.72, 0.70, 0.68, 1), 'matte')
    counter_mat = make_textured_material('marble_counter', (0.85, 0.83, 0.80, 1), 'matte', 'marble')
    cabinet_mat = make_textured_material('wood_cabinet', (0.38, 0.25, 0.15, 1), 'matte', 'wood')
    stove_mat = make_material('steel_stove', (0.25, 0.25, 0.27, 1), 'metal')
    floor_mat = make_textured_material('tile_kitchen_floor', (0.72, 0.68, 0.64, 1), 'matte', 'checkerboard')

    bpy.ops.mesh.primitive_cube_add(size=1, location=(0, 0.2, -0.03))
    floor = bpy.context.object
    floor.name = 'kitchen_floor'
    floor.dimensions = (7.0, 6.2, 0.06)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    floor.data.materials.append(floor_mat)
    finish_object(floor, 0.005, False)

    build_common_walls(wall_mat, trim_mat)

    for idx, side in enumerate([(-1.8, 'left'), (1.8, 'right')]):
        cx = side[0]
        bpy.ops.mesh.primitive_cube_add(size=1, location=(cx, 2.2, 0.48))
        counter = bpy.context.object
        counter.name = 'lower_counter_' + side[1]
        counter.dimensions = (1.5, 0.55, 0.96)
        bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
        counter.data.materials.append(counter_mat)
        finish_object(counter, 0.03, False)

        bpy.ops.mesh.primitive_cube_add(size=1, location=(cx, 2.2, 1.05))
        upper = bpy.context.object
        upper.name = 'upper_cabinet_' + side[1]
        upper.dimensions = (1.5, 0.45, 0.65)
        bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
        upper.data.materials.append(cabinet_mat)
        finish_object(upper, 0.03, False)

    bpy.ops.mesh.primitive_cube_add(size=1, location=(0.0, 2.2, 0.48))
    stove_counter = bpy.context.object
    stove_counter.name = 'stove_counter'
    stove_counter.dimensions = (0.9, 0.55, 0.96)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    stove_counter.data.materials.append(counter_mat)
    finish_object(stove_counter, 0.03, False)

    for i in range(4):
        bpy.ops.mesh.primitive_cylinder_add(vertices=16, radius=0.08, depth=0.04, location=(0.0 + (i - 1.5) * 0.22, 2.2, 0.97))
        burner = bpy.context.object
        burner.name = 'stove_burner_' + str(i)
        burner.data.materials.append(stove_mat)
        finish_object(burner, 0.005, True)

    bpy.ops.mesh.primitive_cube_add(size=1, location=(0.5, 1.2, 0.42))
    island = bpy.context.object
    island.name = 'kitchen_island'
    island.dimensions = (1.6, 0.8, 0.82)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    island.data.materials.append(counter_mat)
    finish_object(island, 0.04, False)

def add_study():
    '''Study / home office: desk, bookshelf, office chair.'''
    wall_mat = make_material('quiet_study_walls', (0.72, 0.74, 0.71, 1), 'matte')
    trim_mat = make_material('dark_baseboard', (0.18, 0.16, 0.14, 1), 'matte')
    desk_mat = make_textured_material('walnut_desk', (0.35, 0.22, 0.12, 1), 'matte', 'wood')
    shelf_mat = make_textured_material('oak_bookshelf', (0.42, 0.28, 0.16, 1), 'matte', 'wood')
    chair_mat = make_material('black_office_chair', (0.08, 0.08, 0.09, 1), 'matte')
    lamp_mat = make_material('warm_desk_lamp', (0.95, 0.88, 0.72, 1), 'emissive')

    build_wooden_floor()
    build_common_walls(wall_mat, trim_mat)

    bpy.ops.mesh.primitive_cube_add(size=1, location=(0.5, 1.8, 0.42))
    desk = bpy.context.object
    desk.name = 'study_desk'
    desk.dimensions = (1.8, 0.7, 0.06)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    desk.data.materials.append(desk_mat)
    finish_object(desk, 0.02, True)

    for lx in [-0.3, 1.3]:
        bpy.ops.mesh.primitive_cylinder_add(vertices=24, radius=0.04, depth=0.82, location=(lx, 1.8, 0.01))
        leg = bpy.context.object
        leg.name = 'desk_leg'
        leg.data.materials.append(desk_mat)
        finish_object(leg, 0.01, True)

    bpy.ops.mesh.primitive_cylinder_add(vertices=32, radius=0.1, depth=0.32, location=(0.52, 1.82, 0.52))
    lamp = bpy.context.object
    lamp.name = 'desk_lamp_stem'
    lamp.data.materials.append(chair_mat)
    finish_object(lamp, 0.01, True)
    bpy.ops.mesh.primitive_cone_add(vertices=32, radius1=0.18, radius2=0.12, depth=0.22, location=(0.52, 1.82, 0.74))
    lamp_shade = bpy.context.object
    lamp_shade.name = 'desk_lamp_shade'
    lamp_shade.data.materials.append(lamp_mat)
    finish_object(lamp_shade, 0.02, True)

    bpy.ops.mesh.primitive_cube_add(size=1, location=(-2.1, 2.82, 1.2))
    shelf = bpy.context.object
    shelf.name = 'tall_bookshelf'
    shelf.dimensions = (1.6, 0.3, 2.4)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    shelf.data.materials.append(shelf_mat)
    finish_object(shelf, 0.03, False)

    for row in range(4):
        bpy.ops.mesh.primitive_cube_add(size=1, location=(-2.1, 2.72, 0.22 + row * 0.58))
        shelf_board = bpy.context.object
        shelf_board.name = 'bookshelf_shelf_' + str(row)
        shelf_board.dimensions = (1.45, 0.28, 0.04)
        bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
        shelf_board.data.materials.append(shelf_mat)
        finish_object(shelf_board, 0.01, False)

    import_blend_asset('wooden_bookshelf_worn', location=(-2.1, 2.72, 0.02), target_size=2.2, rotation_z=math.radians(-90))
    import_blend_asset('WoodenChair_01', location=(0.3, 1.0, 0.02), target_size=0.95, rotation_z=math.radians(15))

def add_outdoor():
    '''Outdoor garden/park: ground plane, sky, trees, grass hints.'''
    ground_mat = make_material('grass_ground', (0.22, 0.55, 0.18, 1), 'matte')
    trunk_mat = make_textured_material('bark_material', (0.35, 0.22, 0.12, 1), 'matte', 'wood')
    leaf_mat = make_material('leaf_green', (0.12, 0.48, 0.15, 1), 'matte')
    rock_mat = make_material('gray_rock', (0.42, 0.44, 0.46, 1), 'matte')

    bpy.ops.mesh.primitive_cube_add(size=1, location=(0, 0.2, -0.05))
    ground = bpy.context.object
    ground.name = 'outdoor_ground'
    ground.dimensions = (12.0, 12.0, 0.08)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    ground.data.materials.append(ground_mat)
    finish_object(ground, 0.005, False)

    tree_positions = [(-2.5, 2.2), (2.8, 2.5), (2.2, -2.0), (-1.8, -2.8)]
    for tx, ty in tree_positions:
        th = 0.8 + abs(tx * 0.15)
        bpy.ops.mesh.primitive_cylinder_add(vertices=24, radius=0.18, depth=th, location=(tx, ty, th * 0.5))
        trunk = bpy.context.object
        trunk.name = 'tree_trunk'
        trunk.data.materials.append(trunk_mat)
        finish_object(trunk, 0.01, True)
        bpy.ops.mesh.primitive_uv_sphere_add(segments=32, ring_count=16, radius=0.65, location=(tx, ty, th + 0.35))
        crown = bpy.context.object
        crown.name = 'tree_crown'
        crown.scale = (1.0, 1.0, 0.75)
        crown.data.materials.append(leaf_mat)
        finish_object(crown, 0.005, True)

    for i in range(8):
        rx = -3.5 + i * 1.0
        ry = -3.0 + i * 0.85
        bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=2, radius=0.12 + (i % 3) * 0.08, location=(rx, ry, 0.06))
        rock = bpy.context.object
        rock.name = 'small_rock'
        rock.data.materials.append(rock_mat)
        finish_object(rock, 0.005, False)

    bpy.ops.mesh.primitive_cylinder_add(vertices=48, radius=0.34, depth=0.08, location=(0, -1.25, 5.5))
    sky_light = bpy.context.object
    sky_light.name = 'sky_light_disk'
    sky_light.data.materials.append(make_material('sky_light_mat', (0.62, 0.78, 0.95, 1), 'emissive'))

def add_scene_environment():
    '''Dispatch to the correct scene builder.'''
    env_builders = {
        'bedroom': add_bedroom,
        'living_room': add_living_room,
        'kitchen': add_kitchen,
        'study': add_study,
        'outdoor': add_outdoor,
    }
    builder = env_builders.get(SCENE_TYPE, add_bedroom)
    builder()

def add_plane():
    add_scene_environment()

# ── Main render setup ────────────────────────────────────────────

clean_scene()
bpy.context.scene.render.engine = 'CYCLES'
bpy.context.scene.cycles.device = 'CPU'
bpy.context.scene.cycles.samples = 48
bpy.context.scene.cycles.use_denoising = True
bpy.context.scene.cycles.max_bounces = 6
bpy.context.scene.cycles.diffuse_bounces = 3
bpy.context.scene.cycles.glossy_bounces = 3
bpy.context.scene.render.resolution_x = 1024
bpy.context.scene.render.resolution_y = 768
if hasattr(bpy.context.scene, 'eevee'):
    bpy.context.scene.eevee.taa_render_samples = 64
bpy.context.scene.view_settings.view_transform = 'Filmic'
bpy.context.scene.view_settings.look = 'Medium High Contrast'
bpy.context.scene.view_settings.exposure = 0
bpy.context.scene.view_settings.gamma = 1
bpy.context.scene.world = bpy.data.worlds.new('World') if bpy.context.scene.world is None else bpy.context.scene.world
bpy.context.scene.world.color = (0.45, 0.47, 0.5)

add_plane()
bpy.ops.mesh.primitive_cube_add(size=1, location=(-1.25, 0.05, 0.95))
obj = bpy.context.object
obj.name = 'robot_body'
obj.scale = (0.7, 0.42, 1.05)
obj.data.materials.append(make_textured_material('robot_body_mat', (0.05, 0.25, 0.9, 1), 'matte', 'solid'))
finish_object(obj, 0.035, False)
bpy.ops.mesh.primitive_cube_add(size=1, location=(-1.25, 0.05, 1.85))
obj = bpy.context.object
obj.name = 'robot_head'
obj.scale = (0.52, 0.4, 0.43)
obj.data.materials.append(make_textured_material('robot_head_mat', (0.05, 0.25, 0.9, 1), 'matte', 'solid'))
finish_object(obj, 0.035, False)
bpy.ops.mesh.primitive_uv_sphere_add(segments=48, ring_count=24, radius=0.6, location=(-1.48, -0.28, 1.92))
obj = bpy.context.object
obj.name = 'robot_left_eye'
obj.scale = (0.16, 0.16, 0.16)
obj.data.materials.append(make_textured_material('robot_left_eye_mat', (0.92, 0.92, 0.9, 1), 'matte', 'solid'))
finish_object(obj, 0.035, True)
bpy.ops.mesh.primitive_uv_sphere_add(segments=48, ring_count=24, radius=0.6, location=(-1.02, -0.28, 1.92))
obj = bpy.context.object
obj.name = 'robot_right_eye'
obj.scale = (0.16, 0.16, 0.16)
obj.data.materials.append(make_textured_material('robot_right_eye_mat', (0.92, 0.92, 0.9, 1), 'matte', 'solid'))
finish_object(obj, 0.035, True)
bpy.ops.mesh.primitive_cylinder_add(vertices=48, radius=0.5, depth=1.2, location=(-1.46, 0.05, 0.35))
obj = bpy.context.object
obj.name = 'robot_left_leg'
obj.scale = (0.22, 0.22, 0.58)
obj.data.materials.append(make_textured_material('robot_left_leg_mat', (0.05, 0.25, 0.9, 1), 'matte', 'solid'))
finish_object(obj, 0.035, True)
bpy.ops.mesh.primitive_cylinder_add(vertices=48, radius=0.5, depth=1.2, location=(-1.04, 0.05, 0.35))
obj = bpy.context.object
obj.name = 'robot_right_leg'
obj.scale = (0.22, 0.22, 0.58)
obj.data.materials.append(make_textured_material('robot_right_leg_mat', (0.05, 0.25, 0.9, 1), 'matte', 'solid'))
finish_object(obj, 0.035, True)
bpy.ops.mesh.primitive_cylinder_add(vertices=48, radius=0.5, depth=1.2, location=(1.05, 0.15, 0.8))
obj = bpy.context.object
obj.name = 'red_cylinder'
obj.scale = (0.7, 0.7, 1.2)
obj.data.materials.append(make_textured_material('red_cylinder_mat', (0.9, 0.05, 0.04, 1), 'matte', 'solid'))
finish_object(obj, 0.035, True)
bpy.ops.mesh.primitive_torus_add(major_radius=0.55, minor_radius=0.16, location=(0.05, 1.25, 0.22))
obj = bpy.context.object
obj.name = 'gold_ring'
obj.scale = (1.15, 1.15, 0.24)
obj.data.materials.append(make_textured_material('gold_ring_mat', (1.0, 0.68, 0.12, 1), 'metal', 'solid'))
finish_object(obj, 0.035, True)

bpy.ops.object.light_add(type='AREA', location=(0, -1.2, 3.2))
light = bpy.context.object
light.name = 'large_softbox'
light.data.energy = 520
light.data.size = 6

bpy.ops.object.camera_add(location=(4.1, -5.4, 2.7))
camera = bpy.context.object
look_at(camera, (0.0, 0.15, 1.0))
camera.data.lens = 42
camera.data.dof.use_dof = True
camera.data.dof.focus_distance = 6.0
camera.data.dof.aperture_fstop = 6.5
bpy.context.scene.camera = camera



bpy.context.scene.render.filepath = OUTPUT_PATH
bpy.ops.wm.save_as_mainfile(filepath=OUTPUT_PATH.replace('.png', '.blend'))
bpy.ops.render.render(write_still=True)