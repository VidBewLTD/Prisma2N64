import bpy

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.context.scene.render.fps = 60
bpy.ops.import_scene.gltf(filepath=r"C:\Users\Bluey\Downloads\PrismaToN64\work\Adorabat\model.gltf",
                          bone_heuristic='TEMPERANCE')
print("OBJECTS", len(bpy.data.objects), [o.name for o in bpy.data.objects if o.type == 'ARMATURE'])
print("ACTIONS", len(bpy.data.actions))
for a in list(bpy.data.actions)[:25]:
    print("  ACT", repr(a.name), "fcurves", len(a.fcurves) if hasattr(a, 'fcurves') else -1)
print("first/last names:", [a.name for a in list(bpy.data.actions)[:3]], [a.name for a in list(bpy.data.actions)[-3:]])
