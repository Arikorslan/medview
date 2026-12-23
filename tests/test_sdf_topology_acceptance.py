"""SDF topology changes require explicit user consent and confirmed components."""
from medview.segmentation.engine3d.sdf_mesh_builder import _topology_change_is_unsafe


def _report(*, qa=True, source=1, reconstructed=1, euler_reference=-34, euler_refined=-16):
    return {
        "component_qa_available": qa,
        "source_components_6_connected": source,
        "reconstructed_components_6_connected": reconstructed,
        "reference": {"euler_number": euler_reference},
        "refined": {"euler_number": euler_refined},
    }


def test_euler_difference_fails_closed_without_explicit_user_consent():
    assert _topology_change_is_unsafe(_report(), allow_topology_change=False)


def test_explicit_consent_allows_euler_difference_only_when_components_are_verified_equal():
    assert not _topology_change_is_unsafe(_report(), allow_topology_change=True)
    assert _topology_change_is_unsafe(
        _report(source=1, reconstructed=2), allow_topology_change=True
    )
    assert _topology_change_is_unsafe(_report(qa=False), allow_topology_change=True)


def test_matching_euler_is_safe_without_override():
    assert not _topology_change_is_unsafe(
        _report(euler_reference=-4, euler_refined=-4), allow_topology_change=False
    )
