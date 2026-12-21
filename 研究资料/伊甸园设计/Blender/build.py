import bpy
from pathlib import Path
from math import pi

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "河湾里-三视图.blend"
# From the upper left, in pixels: center X, hair top Y, sole bottom Y.
PLATES = {
    "A-adam": [(311,16,1008), (761,17,1005), (1212,16,1006)],
    "A-eve":  [(294,17,1004), (749,19,1004), (1219,18,1004)],
    "B-adam": [(307,16,1007), (754,19,1007), (1222,16,1007)],
    "B-eve":  [(274,20,1004), (746,21,1004), (1251,21,1004)],
    "C-adam": [(306,17,1007), (762,21,1005), (1212,18,1006)],
    "C-eve":  [(293,17,1003), (744,17,1003), (1221,19,1004)],
}
VIEWS = [("正面", 0), ("右侧", pi/2), ("背面", pi)]

def build():
    if not bpy.app.background:
        raise RuntimeError("请按《对位.md》在独立的 Blender 后台进程中重建。")
    bpy.ops.wm.read_factory_settings(use_empty=True)
    for index, (key, anchors) in enumerate(PLATES.items()):
        name, height = ("亚当", 1.82) if key.endswith("adam") else ("夏娃", 1.71)
        label = f"{key[0]} · {name}"
        scene = bpy.context.scene if index == 0 else bpy.data.scenes.new(label)
        scene.name = label
        scene.unit_settings.system = 'METRIC'
        image = bpy.data.images.load(str(ROOT.parent / "图版" / (key + ".png")))
        w, h = image.size
        assert (w, h) == (1536, 1024)
        image.pack()
        image.filepath_raw = "//../图版/" + key + ".png"
        for (view, angle), (x, top, foot) in zip(VIEWS, anchors):
            obj = bpy.data.objects.new(f"{label} · {view}", None)
            scene.collection.objects.link(obj)
            obj.empty_display_type = 'IMAGE'
            obj.data = image
            obj.rotation_euler = (pi/2, 0, angle)
            obj.empty_display_size = w * height / (foot - top)
            obj.empty_image_offset = (-x/w, foot/h - 1)
            obj.empty_image_depth = 'BACK'
            obj.empty_image_side = 'FRONT'
            obj.show_empty_image_only_axis_aligned = True
            obj.show_empty_image_orthographic = True
            obj.show_empty_image_perspective = False
            obj.hide_select = True

    bpy.context.preferences.view.smooth_view = 0
    area = next(a for a in bpy.context.screen.areas if a.type == 'VIEW_3D')
    region = next(r for r in area.regions if r.type == 'WINDOW')
    with bpy.context.temp_override(area=area, region=region):
        bpy.ops.view3d.view_axis(type='FRONT')
        view = area.spaces.active.region_3d
        view.view_perspective = 'ORTHO'
        view.view_location = (0, 0, .91)
        view.view_distance = 3.85
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(filepath=str(OUT))

if __name__ == "__main__":
    build()
