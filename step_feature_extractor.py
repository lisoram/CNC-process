import sys, os, json

# 👉 EDIT THIS PATH to where FreeCAD is installed on your system
FREECAD_PATH = r'C:\Program Files\FreeCAD 1.0\bin'
sys.path.append(FREECAD_PATH)

import FreeCAD
import Part

def extract_features(step_file):
    shape = Part.Shape()
    shape.read(step_file)

    features = []
    for i, face in enumerate(shape.Faces, start=1):
        surf_type = None
        try:
            surf_type = face.Surface.SurfaceType
        except Exception:
            pass

        center = face.CenterOfMass
        bbox = face.BoundBox

        if surf_type == "Cylinder":
            features.append({
                "id": f"F{i}",
                "type": "hole",
                "center": [center.x, center.y, center.z],
                "radius_est": max(bbox.XLength, bbox.YLength) / 2,
                "bbox": [bbox.XMin, bbox.YMin, bbox.ZMin, bbox.XMax, bbox.YMax, bbox.ZMax]
            })
        elif surf_type == "Plane":
            features.append({
                "id": f"F{i}",
                "type": "planar_face",
                "center": [center.x, center.y, center.z],
                "bbox": [bbox.XMin, bbox.YMin, bbox.ZMin, bbox.XMax, bbox.YMax, bbox.ZMax]
            })
        else:
            features.append({
                "id": f"F{i}",
                "type": "other",
                "center": [center.x, center.y, center.z],
                "bbox": [bbox.XMin, bbox.YMin, bbox.ZMin, bbox.XMax, bbox.YMax, bbox.ZMax]
            })

    return features

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Extract machining features from a STEP file using FreeCAD")
    parser.add_argument("step_file", help='Path to the Step file')
    args = parser.parse_args()

    feats = extract_features(args.step_file)
    print(json.dumps(feats, indent=2))