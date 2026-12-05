import bpy

print("=== BLEND:", bpy.data.filepath)
print("objects:", [(o.name, o.type) for o in bpy.data.objects if o.type in ('ARMATURE', 'MESH')][:8], "...")
arms = [o for o in bpy.data.objects if o.type == 'ARMATURE']
for a in arms:
    print("ARMATURE", repr(a.name), "props:", {k: a[k] for k in a.keys() if not k.startswith('_')})
print("\n=== ACTIONS:", len(bpy.data.actions))
for act in sorted(bpy.data.actions, key=lambda x: x.name):
    props = {k: act[k] for k in act.keys() if k.startswith('n64')}
    ncurves = len(act.fcurves) if hasattr(act, 'fcurves') else -1
    print(f"  {act.name!r:70} frange={tuple(round(x,1) for x in act.frame_range)} curves={ncurves} {props}")
