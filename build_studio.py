"""Build a self-contained demo with the same model and code as FastAPI."""
from pathlib import Path
import json
root=Path(__file__).parent
read=lambda path:(root/path).read_text(encoding="utf-8")
html=read("studio/layout.html")
for marker,source in {"/*__CSS__*/":"studio/style.css","/*__ENGINE__*/":"engine/core.js",
    "/*__SCENE__*/":"studio/scene.js","/*__APP__*/":"studio/app.js"}.items():
    html=html.replace(marker,read(source))
for marker,source in [("__KNOWLEDGE__","data/playbooks.json"),("__WEIGHTS__","data/model.json")]:
    html=html.replace(marker,json.dumps(json.loads(read(source)),ensure_ascii=False).replace("</","<\\/"))
(root/"OwnAlpha.html").write_text(html,encoding="utf-8")
