from medview.segmentation.rendering.threejs_groups import classify_segment_group


def test_common_totalsegmentator_labels_group_into_bone_soft_tissue_and_vessels():
    assert classify_segment_group("vertebrae_L1") == "Bones"
    assert classify_segment_group("rib_left_7") == "Bones"
    assert classify_segment_group("hip_left") == "Bones"
    assert classify_segment_group("acetabulum_right") == "Bones"
    assert classify_segment_group("ilium") == "Bones"
    assert classify_segment_group("hippocampus") == "Soft tissue"
    assert classify_segment_group("iliac_artery_left") == "Vessels"
    assert classify_segment_group("liver") == "Soft tissue"
    assert classify_segment_group("lung_upper_lobe_left") == "Soft tissue"
    assert classify_segment_group("aorta") == "Vessels"
    assert classify_segment_group("portal_vein_and_splenic_vein") == "Vessels"
