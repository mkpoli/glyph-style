# Style Taxonomy

`taxonomy/styles.yaml` defines a two-level hierarchy of CJK script and typeface styles (書體):

- **Coarse styles (7 classes)**: `seal`, `clerical`, `regular`, `running`, `cursive`, `ming`, `gothic`. These match `glyph-atlas`'s `data/vocab/style.yaml` verbatim so predictions and human annotations interoperate directly.
- **Fine subtypes (`<coarse>/<fine>`)**: Optional second-level distinctions for typographic research and finer model heads. Every fine label collapses deterministically to its parent coarse label (`ming/fangsong` -> `ming`).

## Why `ming` is subdivided (`ming/old`, `ming/modern`, `ming/fangsong`)

In CJK printing history, the label "Song / Ming" covers visually distinct families that sit along a continuum from carved regular script to modern geometric type:

| Label | Chinese / Japanese | Visual traits | Typical sources |
| --- | --- | --- | --- |
| `regular/woodblock` | 木刻楷書（宋元刻本） | Calligraphic regular script carved on woodblocks; brush ductus preserved, horizontals rarely flattened to hairlines | Song and Yuan dynasty woodblock editions (e.g. Song *Guangyun*, Yuan *Yupian*) |
| `ming/old` | 老宋體・木刻宋體 | Emergent horizontal–vertical contrast (匠體字); organic modulation, softened serifs, slight irregularity from carving or early type | Late-Ming/Qing woodblock prints (*Kangxi Zidian*, Edo woodblocks), early wooden/metal movable type |
| `ming/fangsong` | 仿宋體・宋朝体 | Intermediate between `regular` and `ming`: relatively thin even strokes, slightly tilted horizontals, brush-like entry/exit terminals | Republican-era metal type (聚珍仿宋), modern Fangsong typefaces |
| `ming/modern` | 現代宋體・鉛字明朝體 | High geometric contrast between thin horizontals and thick verticals, crisp triangular *uroko* (鱗) serifs | Lead movable type, phototypesetting, modern digital Ming/Song fonts |

Keeping `ming/old`, `ming/modern`, and `ming/fangsong` under the `ming` parent allows:
1. Coarse evaluation against datasets that only label `ming` vs. `regular`.
2. Fine-grained research on the `regular/woodblock` -> `ming/old` -> `ming/fangsong` -> `ming/modern` boundary without changing the coarse contract.

## Orthogonality with production method

How a glyph reached the page (`handwritten`, `inscribed`, `printed/woodblock`, `printed/type`, `printed/digital`) is kept separate from script style. A woodblock book can be cut in `cursive` (kuzushiji), `regular/woodblock`, or `ming/old`; movable type can be set in `regular/typeface`, `ming/old`, `ming/modern`, or `gothic`. Production method may be recorded in a sample's optional `production` metadata field for stratified error analysis, while style classification focuses on visual letterform style first.
