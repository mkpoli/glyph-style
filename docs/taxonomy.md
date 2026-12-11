# Style Taxonomy

`src/glyph_style/data/styles.yaml` (version 3) defines a two-level hierarchy of CJK script and typeface styles (書體), plus an `adjacency` graph for transitional forms (`style_alt`):

- **Coarse styles (10 classes)**: `oracle`, `bronze`, `seal`, `clerical`, `regular`, `running`, `cursive`, `fangsong`, `ming`, `gothic`.
- **Fine subtypes (`<coarse>/<fine>`)**: Optional second-level distinctions for typographic and paleographic research. Every fine label collapses deterministically to its coarse parent (`ming/old` -> `ming`).
- **Auxiliary triage labels**: `mixed`, `unassessed`, `illegible`, and `non_han` for human annotation and rejection of damaged or non-Han crops.
- **`glyph-atlas` compatibility**: `glyph_atlas_mapping` maps `seal`, `clerical`, `regular`, `running`, `cursive`, `ming`, `gothic` 1:1 and maps `fangsong` -> `ming`; paleographic classes (`oracle`, `bronze`) map to `null` until `glyph-atlas` adds them.

## Print and typographic continuum (`regular`, `fangsong`, `ming`, `gothic`)

| Label | Chinese / Japanese | Visual traits | Typical sources |
| --- | --- | --- | --- |
| `regular/woodblock` | 刻本楷書（宋元刻本・寫刻本） | Carved calligraphic regular script; brush ductus preserved | Song–Yuan woodblock editions (*Guangyun*, *Yupian*) and Ming–Qing calligraphic woodblocks (寫刻本 / 軟體字) |
| `fangsong` | 仿宋體・宋朝体 | Modern movable-type or digital typeface (`printed/type`, `printed/digital` only) between `regular` and `ming`: thin even strokes, slight tilt, calligraphic terminals | Republican-era metal type (聚珍仿宋), modern digital Fangsong fonts (never historical woodblocks) |
| `ming/old` | 老宋體・木刻宋體 / 整版明朝体 | Emergent horizontal–vertical contrast (匠體字); organic modulation and softer serifs | Late-Ming and Qing woodblock prints (*Kangxi Zidian*, Edo整版 prints) |
| `ming/modern` | 現代宋體・鉛字明朝體 | High geometric contrast between thin horizontals and thick verticals, crisp triangular *uroko* (鱗) serifs | Lead movable type, phototypesetting, digital Ming/Song fonts |
| `regular/typeface` | 楷體 / 楷書体・清朝体 | Standardised typographic Kai letterforms | Movable-type, phototypeset, and digital Kai fonts |

## Paleographic scripts (`oracle`, `bronze`, `seal`, `clerical/early`)

Early scripts reflect period, region, and medium as well as letterform, so `oracle` (甲骨文) and `bronze` (金文) are separate coarse classes rather than folded into `seal`:

- `oracle` (甲骨文): Incised Shang–early Zhou bone/shell script with sharp, angular strokes.
- `bronze` (金文): Shang–Han cast/inscribed vessel script; record `period` as sample metadata rather than multiplying classes.
- `seal/large` (大篆・籀文・石鼓文): Pre-unification large seal forms. Because 石鼓文 is a single monument, it should be recorded as a `group_id` rather than a standalone class (a single monument cannot be split leak-free into train and test).
- `seal/small` (小篆): Standardised Qin–Han small seal and later seal-engraving.
- `clerical/early` (秦隸・古隸): Early Qin–Han bamboo/wood-slip clerical bridging seal and mature Han stele clerical (`clerical/han`).

Warring States regional scripts (楚簡, 侯馬盟書, 璽印, 陶文, 貨幣) are deferred until verified open-licence datasets are curated.

## Orthogonal sample metadata

Record `production` (`handwritten`, `inscribed`, `printed/woodblock`, `printed/type`, `printed/digital`), `period`, `region`, and `rendition` (`photo`, `scan`, `rubbing`, `hand-traced`, `font`) as sample metadata. `rendition` is critical for paleographic data: hand-traced copies teach a copyist's hand, and rubbings invert ink polarity.
