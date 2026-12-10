from pathlib import Path
from PyInstaller.utils.hooks import collect_data_files, collect_submodules

root = Path(SPECPATH).parent
datas = [
    (str(root / "configs" / "allowed_space.yaml"), "configs"),
    (str(root / "configs" / "execution_profile.example.yaml"), "configs"),
    (str(root / "configs" / "policies"), "configs/policies"),
    (str(root / "scripts"), "scripts"),
    (str(root / "research_agent" / "assets" / "desktop"), "research_agent/assets/desktop"),
    (str(root / "execution_core"), "execution_core"),
    (str(root / "research_agent" / "personal_data_loader.py"), "research_agent"),
]
datas += collect_data_files("webview")
hidden = collect_submodules("research_agent", filter=lambda name: name != "research_agent.local_app")
hidden += collect_submodules("execution_core") + collect_submodules("langgraph.checkpoint.sqlite")
hidden += ["sklearn.ensemble", "sklearn.linear_model", "sklearn.metrics", "sklearn.preprocessing",
           "sklearn.model_selection", "sklearn.impute", "sklearn.pipeline", "sklearn.compose",
           "pyarrow", "joblib", "kaggle.api.kaggle_api_extended", "dacon_submit_api"]
a = Analysis([str(root / "installer" / "personal_launcher.py")], pathex=[str(root)],
             binaries=[], datas=datas, hiddenimports=hidden,
             hookspath=[], runtime_hooks=[], excludes=["tkinter", "PyQt5", "PyQt6", "PySide2", "PySide6", "matplotlib.tests"])
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name="ResearchAgentPersonal",
          debug=False, strip=False, upx=False, console=False,
          icon=str(root / "research_agent" / "assets" / "desktop" / "app.ico"))
coll = COLLECT(exe, a.binaries, a.datas, strip=False, upx=False, name="ResearchAgentPersonal")
