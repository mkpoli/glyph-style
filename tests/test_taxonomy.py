from glyph_style.taxonomy import default_taxonomy


def test_coarse_styles_match_glyph_atlas():
    tax = default_taxonomy()
    assert tax.coarse_ids == ("seal", "clerical", "regular", "running", "cursive", "ming", "gothic")


def test_fine_subtypes_collapse_to_coarse():
    tax = default_taxonomy()
    assert tax.to_coarse("ming/old") == "ming"
    assert tax.to_coarse("ming/modern") == "ming"
    assert tax.to_coarse("ming/fangsong") == "ming"
    assert tax.to_coarse("regular/woodblock") == "regular"
    assert tax.to_coarse("seal/small") == "seal"
    assert tax.to_coarse("regular") == "regular"


def test_external_calli_tongji_mapping():
    tax = default_taxonomy()
    assert tax.map_external("calli_tongji", "篆") == "seal"
    assert tax.map_external("calli_tongji", "隶") == "clerical"
    assert tax.map_external("calli_tongji", "楷") == "regular"
    assert tax.map_external("calli_tongji", "行") == "running"
    assert tax.map_external("calli_tongji", "草") == "cursive"
