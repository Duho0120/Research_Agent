# PyInstaller build spec for the standalone Windows build.
#
# Run from the repo root:
#   pyinstaller installer/research_agent.spec
#
# Output: dist/ResearchAgent/ResearchAgent.exe (onedir -- faster startup
# than onefile, at the cost of shipping a folder instead of a single file;
# see the packaging plan discussion for the tradeoff).

from pathlib import Path

block_cipher = None
repo_root = Path.cwd()

datas = [
    (str(repo_root / "configs" / "allowed_space.yaml"), "configs"),
    (str(repo_root / "configs" / "execution_profile.example.yaml"), "configs"),
    (str(repo_root / "configs" / "policies"), "configs/policies"),
]

# The Q&A button (research_agent/qa_bot.py) is silently disabled when this
# file is missing -- fine for a dev checkout, but it must be present for a
# real release build. qa_webhook_url.txt (the one-way fallback this
# replaced, research_agent/qa_notify.py) is bundled too when present, at no
# real cost, so reverting to it needs no rebuild-time changes here.
for _qa_file in ("qa_bot_config.json", "qa_webhook_url.txt"):
    _path = repo_root / "installer" / _qa_file
    if _path.exists():
        datas.append((str(_path), "installer"))

a = Analysis(
    ["launcher.py"],
    pathex=[str(repo_root)],
    binaries=[],
    datas=datas,
    hiddenimports=[],
    hookspath=[],
    runtime_hooks=[],
    excludes=[],
    cipher=block_cipher,
    noarchive=False,
)
pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="ResearchAgent",
    debug=False,
    strip=False,
    upx=False,
    console=True,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=False,
    name="ResearchAgent",
)
