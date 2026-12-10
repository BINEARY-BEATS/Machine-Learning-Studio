"""Generate crisp multi-resolution Windows .ico and .png icons for Machine Learning Studio."""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
ICONS_DIR = ROOT / "ml_studio" / "assets" / "icons"


def _find_bold_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        r"C:\Windows\Fonts\segoeuib.ttf",
        r"C:\Windows\Fonts\segoeui.ttf",
        r"C:\Windows\Fonts\arialbd.ttf",
        r"C:\Windows\Fonts\calibrib.ttf",
    )
    for fp in candidates:
        if Path(fp).exists():
            return ImageFont.truetype(fp, size=size)
    return ImageFont.load_default()


def render_app_icon(canvas_size: int = 1024) -> Image.Image:
    """Render a crisp 1024x1024 master emblem with teal gradient and geometric node mark."""
    img = Image.new("RGBA", (canvas_size, canvas_size), (0, 0, 0, 0))
    pad = int(canvas_size * 0.06)
    box = (pad, pad, canvas_size - pad, canvas_size - pad)
    radius = int(canvas_size * 0.22)

    # Smooth vertical-diagonal dark-teal -> bright-teal card gradient
    grad = Image.new("RGBA", (canvas_size, canvas_size), (0, 0, 0, 0))
    gd = ImageDraw.Draw(grad)
    top_rgb = (13, 30, 34)
    bot_rgb = (17, 74, 72)
    for y in range(canvas_size):
        t = y / max(canvas_size - 1, 1)
        r = int(top_rgb[0] + (bot_rgb[0] - top_rgb[0]) * t)
        g = int(top_rgb[1] + (bot_rgb[1] - top_rgb[1]) * t)
        b = int(top_rgb[2] + (bot_rgb[2] - top_rgb[2]) * t)
        gd.line([(0, y), (canvas_size, y)], fill=(r, g, b, 255))

    mask = Image.new("L", (canvas_size, canvas_size), 0)
    md = ImageDraw.Draw(mask)
    md.rounded_rectangle(box, radius=radius, fill=255)
    img.paste(grad, (0, 0), mask)

    draw = ImageDraw.Draw(img)
    stroke_w = max(8, canvas_size // 48)
    draw.rounded_rectangle(box, radius=radius, outline=(45, 212, 191, 255), width=stroke_w)

    # Top-left teal accent badge + crisp bold ML monogram
    inner_r = int(canvas_size * 0.14)
    badge = Image.new("RGBA", (canvas_size, canvas_size), (0, 0, 0, 0))
    bd = ImageDraw.Draw(badge)
    b_pad = int(canvas_size * 0.14)
    b_box = (b_pad, b_pad, canvas_size - b_pad, canvas_size - b_pad)
    for y in range(b_pad, canvas_size - b_pad):
        t = (y - b_pad) / max((canvas_size - 2 * b_pad), 1)
        r = int(45 + (13 - 45) * t)
        g = int(212 + (148 - 212) * t)
        b = int(191 + (136 - 191) * t)
        bd.line([(b_pad, y), (canvas_size - b_pad, y)], fill=(r, g, b, 255))
    b_mask = Image.new("L", (canvas_size, canvas_size), 0)
    ImageDraw.Draw(b_mask).rounded_rectangle(b_box, radius=inner_r, fill=255)
    img.paste(badge, (0, 0), b_mask)

    draw = ImageDraw.Draw(img)
    font = _find_bold_font(int(canvas_size * 0.36))
    text = "ML"
    tb = draw.textbbox((0, 0), text, font=font)
    tw, th = tb[2] - tb[0], tb[3] - tb[1]
    tx = (canvas_size - tw) / 2 - tb[0]
    ty = (canvas_size - th) / 2 - tb[1] - int(canvas_size * 0.01)
    draw.text((tx, ty), text, fill=(6, 28, 25, 255), font=font)
    return img


def main() -> None:
    ICONS_DIR.mkdir(parents=True, exist_ok=True)
    master = render_app_icon(1024)
    png_out = ICONS_DIR / "app_icon.png"
    ico_out = ICONS_DIR / "app_icon.ico"
    master.resize((512, 512), Image.Resampling.LANCZOS).save(png_out, format="PNG")
    sizes = [(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)]
    master.save(ico_out, format="ICO", sizes=sizes)
    print(f"Generated {png_out} and {ico_out} ({len(sizes)} icon sizes)")


if __name__ == "__main__":
    main()
