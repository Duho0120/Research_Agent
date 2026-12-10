from pathlib import Path
from PIL import Image, ImageDraw


root = Path(__file__).resolve().parents[1] / "research_agent" / "assets" / "desktop"
image = Image.new("RGBA", (256, 256), (0, 0, 0, 0))
draw = ImageDraw.Draw(image)
draw.rounded_rectangle((4, 4, 252, 252), radius=48, fill="#147e68")
draw.line([(100, 53), (156, 53)], fill="#ecfff9", width=12)
draw.line([(109, 55), (109, 112), (70, 185), (70, 197), (186, 197), (186, 185), (147, 112), (147, 55)], fill="#ecfff9", width=12, joint="curve")
draw.line([(91, 160), (165, 160)], fill="#9be0bd", width=10)
image.save(root / "app.png")
image.save(root / "app.ico", sizes=[(16,16),(24,24),(32,32),(48,48),(64,64),(128,128),(256,256)])
