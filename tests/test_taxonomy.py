from glyph_style.taxonomy import default_taxonomy


def test_coarse_styles_and_glyph_atlas_mapping():
    tax = default_taxonomy()
    assert tax.version == 3
    assert tax.are_adjacent("regular", "running")
    assert tax.are_adjacent("running", "cursive")
    assert not tax.are_adjacent("seal", "cursive")
    assert tax.is_production_allowed("fangsong", "printed/digital")
    assert not tax.is_production_allowed("fangsong", "printed/woodblock")
    assert tax.coarse_ids == (
        "oracle",
        "bronze",
        "seal",
        "clerical",
        "regular",
        "running",
        "cursive",
        "fangsong",
        "ming",
        "gothic",
    )
    assert tax.to_glyph_atlas("fangsong") == "ming"
    assert tax.to_glyph_atlas("ming/old") == "ming"
    assert tax.to_glyph_atlas("oracle") is None
    assert tax.to_glyph_atlas("bronze") is None
    assert tax.to_glyph_atlas("regular/woodblock") == "regular"


def test_fine_subtypes_and_auxiliary_labels():
    tax = default_taxonomy()
    assert tax.to_coarse("ming/old") == "ming"
    assert tax.to_coarse("ming/modern") == "ming"
    assert tax.to_coarse("clerical/early") == "clerical"
    assert tax.to_coarse("regular/woodblock") == "regular"
    assert tax.to_coarse("seal/large") == "seal"
    assert tax.to_coarse("fangsong") == "fangsong"
    assert {"mixed", "unassessed", "illegible", "non_han"}.issubset(set(tax.auxiliary_ids))


def test_external_calli_tongji_mapping():
    tax = default_taxonomy()
    assert tax.map_external("calli_tongji", "篆") == "seal"
    assert tax.map_external("calli_tongji", "隶") == "clerical"
    assert tax.map_external("calli_tongji", "楷") == "regular"
    assert tax.map_external("calli_tongji", "行") == "running"
    assert tax.map_external("calli_tongji", "草") == "cursive"
