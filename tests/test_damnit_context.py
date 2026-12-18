import shutil
from pathlib import Path

import pytest


@pytest.mark.parametrize("proposal", [11658, 6659])
def test_database_uses_its_own_group_definitions(tmp_path, proposal):
    context = pytest.importorskip("damnit.context")
    if not hasattr(context, "Group"):
        pytest.skip("DAMNIT with Group support is required")
    from damnit.backend.extract_data import get_context_file

    template = Path(__file__).resolve().parents[1] / "contexts" / "damnit"
    database = shutil.copytree(template, tmp_path / "database")
    path = database / "context.py"
    path.write_text(
        path.read_text().replace("proposal = 11658", f"proposal = {proposal}")
    )
    group = database / "dipole_groups" / "dipole.py"
    group.write_text(
        group.read_text().replace('title="Energy"', 'title="Local energy"')
    )

    pipeline, error = get_context_file(path)
    assert error is None, error
    variables = pipeline.vars
    assert "Local energy" in variables["dipole_analysis.energy"].title
    assert "visar_1w.shot" in variables
    assert ("varex.dataset" in variables) == (proposal == 6659)
    assert ("visar_2w.shot" in variables) == (proposal == 11658)
