"""Build the `open-fonts-v0` benchmark & training pool from local open-licence CJK fonts.

Every font family is assigned wholly to `train`, `val`, or `test` (`group_id = font_family`)
so evaluation measures style generalisation across unseen typefaces rather than font memorisation.
Only open-licence fonts (SIL OFL 1.1, CC0 1.0, Apache-2.0, IPA Font License 1.0) are included.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

#: Diverse 120-character CJK evaluation/training sample spanning simple to complex structures.
HAN_CHARS = (
    "一丁七丈三上下不與丑且世丘丙丞丟並中串丸丹主乃久之乎乏乘乙九乞也亂"
    "乾事二于云互五井亞亡交亥亦享京亭亮人仁今介仕他仗付仙代令以仲件任份"
    "企伊伍伏伐休伯伴伸似但位低住佐佑體何余佛作你佩佳使來例侍供依侯侵便"
    "促俄俊俗保信修俱個倍倒候倚借倡倦倫值假偏做停健側偵偶偷傑備催傲傳傷"
    "傾僅像僑僧價儀億儒儘優元兄充兆先光克免兒兔黨入內全兩八公六共關興兵"
    "其具典兼冀冊再冒寫軍農冠冬冰冷准涼凌凍凝凡鳳憑凱出函刀分切刊刑列初"
    "判別利刪刮到制刷券刺刻則削前剔剛剝剩剪副割創劃劇劍力功加助努劫勁勇"
    "勉動勘務勝勞勢勤勸勺勻勾勿包匆化北匙匠匡匪匯匹區醫十千升午半卑卒卓"
)

#: Small Seal block sample codepoints (U+3D000+) for Sealie.
SEAL_CODEPOINTS = [0x3D000 + i * 37 for i in range(60)]


@dataclass(frozen=True)
class FontSpec:
    group_id: str
    path: Path
    style: str
    licence: str
    attribution: str
    split: str
    is_seal_block: bool = False


def discover_fonts(atlas_root: Path, han2ids_root: Path) -> list[FontSpec]:
    home = Path.home()
    candidates = [
        # ming/modern (4 distinct open families -> train / val / test split by family)
        FontSpec(
            "font:noto-serif-cjk",
            Path("/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc"),
            "ming/modern",
            "SIL OFL 1.1",
            "Noto Serif CJK (Adobe / Google)",
            "train",
        ),
        FontSpec(
            "font:jigmo",
            han2ids_root / "cache/fonts/jigmo/Jigmo.ttf",
            "ming/modern",
            "CC0 1.0",
            "Jigmo (GlyphWiki contributors)",
            "train",
        ),
        FontSpec(
            "font:ipamj-mincho",
            han2ids_root / "cache/fonts/ipamj/ipamjm.ttf",
            "ming/modern",
            "IPA Font License 1.0",
            "IPAmjMincho (IPA)",
            "val",
        ),
        FontSpec(
            "font:shippori-mincho",
            home / ".local/share/fonts/shippori/ShipporiMinchoB1-ExtraBold.ttf",
            "ming/modern",
            "SIL OFL 1.1",
            "Shippori Mincho B1 (FONTDASU)",
            "test",
        ),
        # gothic/square (4 distinct open families -> train / val / test split by family)
        FontSpec(
            "font:noto-sans-cjk",
            Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
            "gothic/square",
            "SIL OFL 1.1",
            "Noto Sans CJK (Adobe / Google)",
            "train",
        ),
        FontSpec(
            "font:plangothic",
            atlas_root / "cache/fonts/PlangothicP1-Regular.ttf",
            "gothic/square",
            "SIL OFL 1.1",
            "Plangothic P1 (Fitzgerald P. Köeingsegg)",
            "train",
        ),
        FontSpec(
            "font:genzui-sans",
            home / ".local/share/fonts/GenZuiSans-Regular.ttf",
            "gothic/square",
            "SIL OFL 1.1",
            "GenZui Sans",
            "val",
        ),
        FontSpec(
            "font:droid-sans-fallback",
            Path("/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf"),
            "gothic/square",
            "Apache-2.0",
            "Droid Sans Fallback (Google)",
            "test",
        ),
        # seal/small (open font complementing historical codh-tensho)
        FontSpec(
            "font:sealie",
            atlas_root / "cache/fonts/Sealie-Medium.ttf",
            "seal/small",
            "SIL OFL 1.1",
            "Sealie 1.4.0 Medium",
            "train",
            is_seal_block=True,
        ),
        # regular/typeface (SIL OFL Kai / textbook regular families)
        FontSpec(
            "font:lxgw-wenkai-tc",
            Path("cache/fonts/LXGWWenKaiTC-Regular.ttf").resolve(),
            "regular/typeface",
            "SIL OFL 1.1",
            "LXGW WenKai TC",
            "train",
        ),
        FontSpec(
            "font:klee-one",
            Path("cache/fonts/KleeOne-Regular.ttf").resolve(),
            "regular/typeface",
            "SIL OFL 1.1",
            "Klee One (Fontworks)",
            "val",
        ),
        # fangsong (modern digital Fangsong, SIL OFL)
        FontSpec(
            "font:zhuque-fangsong",
            Path("cache/fonts/ZhuqueFangsong-Regular.ttf").resolve(),
            "fangsong",
            "SIL OFL 1.1",
            "Zhuque Fangsong (TrionesType)",
            "train",
        ),
        # running & cursive (SIL OFL calligraphic fonts complementing historical manuscripts)
        FontSpec(
            "font:zhi-mang-xing",
            Path("cache/fonts/ZhiMangXing-Regular.ttf").resolve(),
            "running",
            "SIL OFL 1.1",
            "Zhi Mang Xing (Google Fonts)",
            "train",
        ),
        FontSpec(
            "font:liu-jian-mao-cao",
            Path("cache/fonts/LiuJianMaoCao-Regular.ttf").resolve(),
            "cursive",
            "SIL OFL 1.1",
            "Liu Jian Mao Cao (Google Fonts)",
            "train",
        ),
    ]
    return [spec for spec in candidates if spec.path.is_file()]


def render_glyph(font: ImageFont.FreeTypeFont, char: str, *, canvas_size: int = 160) -> Image.Image | None:
    img = Image.new("L", (canvas_size, canvas_size), color=255)
    draw = ImageDraw.Draw(img)
    bbox = draw.textbbox((0, 0), char, font=font)
    w, h = bbox[2] - bbox[0], bbox[3] - bbox[1]
    if w < 10 or h < 10:
        return None
    x = (canvas_size - w) / 2 - bbox[0]
    y = (canvas_size - h) / 2 - bbox[1]
    draw.text((x, y), char, fill=12, font=font)
    # Reject blank or tofu-like all-white renders.
    extrema = img.getextrema()
    if extrema[0] > 200:
        return None
    return img


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--atlas-root", type=Path, default=Path("../glyph-atlas"))
    parser.add_argument("--han2ids-root", type=Path, default=Path("../han2ids"))
    parser.add_argument("--out", type=Path, default=Path("benchmarks/open-fonts-v0"))
    parser.add_argument("--per-font", type=int, default=60, help="Glyphs rendered per font family")
    args = parser.parse_args()

    specs = discover_fonts(args.atlas_root.resolve(), args.han2ids_root.resolve())
    if not specs:
        raise SystemExit("No open-licence fonts found on this machine.")

    out_dir = args.out.resolve()
    crops_dir = out_dir / "crops"
    if crops_dir.exists():
        shutil.rmtree(crops_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    records: list[dict] = []
    for spec in specs:
        font = ImageFont.truetype(str(spec.path), size=112)
        chars = [chr(cp) for cp in SEAL_CODEPOINTS] if spec.is_seal_block else list(HAN_CHARS)
        rendered = 0
        for char in chars:
            if rendered >= args.per_font:
                break
            im = render_glyph(font, char)
            if im is None:
                continue
            sample_id = f"{spec.group_id}:U+{ord(char):04X}"
            slug = hashlib.sha1(sample_id.encode()).hexdigest()[:16]
            rel_img = f"crops/{spec.group_id.replace(':', '_')}/{slug}.png"
            dst = out_dir / rel_img
            dst.parent.mkdir(parents=True, exist_ok=True)
            im.save(dst, format="PNG")
            records.append(
                {
                    "id": sample_id,
                    "image": rel_img,
                    "style": spec.style,
                    "group_id": spec.group_id,
                    "character": char,
                    "han": "" if spec.is_seal_block else char,
                    "corpus": "open-fonts",
                    "production": "printed/digital",
                    "rendition": "font",
                    "sha256": hashlib.sha256(dst.read_bytes()).hexdigest(),
                    "attribution": spec.attribution,
                    "licence": spec.licence,
                    "label_source": "synthetic-font",
                    "split": spec.split,
                }
            )
            rendered += 1

    manifest_path = out_dir / "manifest.jsonl"
    with manifest_path.open("w", encoding="utf-8") as handle:
        for rec in records:
            handle.write(json.dumps(rec, ensure_ascii=False) + "\n")

    stats = {
        "total_samples": len(records),
        "total_groups": len({r["group_id"] for r in records}),
        "by_style": dict(sorted(Counter(r["style"] for r in records).items())),
        "by_split": dict(sorted(Counter(r["split"] for r in records).items())),
        "by_group": dict(sorted(Counter(r["group_id"] for r in records).items())),
    }
    (out_dir / "stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
