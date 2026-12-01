"""Download the CWFood model and extract its ordered labels"""

import ast
import hashlib
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "backend/food_recognition/weights/cwfood309"
SOURCE = (
    "https://raw.githubusercontent.com/frotms/Chinese-and-Western-Food-Classification/"
    "91a91addeaa0c89b984494d323fc0527aa04786f"
)
FILES = {
    "model/CWFood_model.pth": "c01f3cdb477fa547bf15403ec70d5a8c62407a090b5d54fdc3bd3ffc4709b797",
    "inference.py": "2c0845940604489b33202724f49bedaef2e67660e6c914a81216d9b5e4d516e4",
}

#download CNN weights and save dish names for photo recognition
def main():
    TARGET.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=TARGET) as temporary:
        staging = Path(temporary)
        for remote, checksum in FILES.items():
            destination = staging / Path(remote).name
            subprocess.run(["curl", "-fsSL", f"{SOURCE}/{remote}", "-o", str(destination)], check=True)
            if hashlib.sha256(destination.read_bytes()).hexdigest() != checksum:
                raise ValueError(f"Checksum mismatch for {remote}")
        tree = ast.parse((staging / "inference.py").read_text(encoding="utf-8"))
        labels = next(
            ast.literal_eval(node.value)
            for node in tree.body
            if isinstance(node, ast.Assign)
            and any(isinstance(target, ast.Name) and target.id == "CLASSES" for target in node.targets)
        )
        if len(labels) != 309:
            raise ValueError("Expected 309 labels.")
        (staging / "labels.json").write_text(json.dumps(labels, indent=2) + "\n", encoding="utf-8")
        (staging / "labels.json").replace(TARGET / "labels.json")
        (staging / "CWFood_model.pth").replace(TARGET / "model.pth")
    print(f"Installed CWFood assets in {TARGET.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
