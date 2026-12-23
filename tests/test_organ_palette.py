from medview.segmentation.rendering.organ_palette import organ_display_style


def test_anatomy_palette_uses_distinct_realistic_tones():
    liver, liver_alpha = organ_display_style("liver")
    spleen, spleen_alpha = organ_display_style("spleen")
    ribs, bone_alpha = organ_display_style("rib_left_7")
    assert liver == "#965443" and spleen == "#8d4650"
    assert liver != spleen
    assert ribs == "#aaa79f" and bone_alpha > liver_alpha
    assert 0 < spleen_alpha < 1


def test_blood_vessels_use_arterial_red_and_venous_blueviolet():
    aorta, aorta_alpha = organ_display_style("aorta")
    artery, _ = organ_display_style("pulmonary artery")
    vein, vein_alpha = organ_display_style("vena_cava")
    portal, _ = organ_display_style("portal_vein")
    assert aorta == "#a3423f"
    assert artery == "#bb4e50"
    assert vein == "#526d98"
    assert portal == "#72547f"
    assert aorta_alpha < 0.8 and vein_alpha < 0.8


def test_unknown_segments_keep_user_color():
    assert organ_display_style("custom lesion", "#12abef") == ("#12abef", 0.86)
