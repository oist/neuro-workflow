"""Saved projects lose nodes that are no longer in the catalog."""

import pytest
from app.box.models import PythonFile
from app.workflow.models import FlowEdge, FlowNode, FlowProject
from app.workflow.retired_nodes import remove_retired_catalog_nodes
from django.core.files.base import ContentFile

pytestmark = pytest.mark.django_db


def _file(name, owner, directory):
    record = PythonFile(
        name=name, uploaded_by=owner, category="analysis", file_hash=name
    )
    record.file.save(f"{directory}/{name}", ContentFile(b"# node\n"), save=True)
    return record


def test_cleanup_drops_retired_nodes_and_keeps_the_rest(user_alice, tmp_path, settings):
    settings.MEDIA_ROOT = tmp_path
    project = FlowProject.objects.create(name="Private model", owner=user_alice)
    kept = FlowNode.objects.create(
        id="kept",
        project=project,
        position_x=0,
        position_y=0,
        node_type="default",
        data={
            "label": "NW_Analysis",
            "study": {
                "objectives": [
                    {"node_id": "retired", "port": "out", "name": "old"},
                    {"node_id": "kept", "port": "out", "name": "still"},
                ]
            },
        },
    )
    retired = FlowNode.objects.create(
        id="retired",
        project=project,
        position_x=10,
        position_y=0,
        node_type="default",
        data={"label": "TVBSimulatorNode"},
    )
    FlowEdge.objects.create(
        id="between", project=project, source_node=kept, target_node=retired
    )
    shipped = _file("TVBSimulatorNode.py", None, "simulation")
    owned = _file("MyNode.py", user_alice, "analysis")

    remove_retired_catalog_nodes()

    assert list(
        FlowNode.objects.filter(project=project).values_list("id", flat=True)
    ) == ["kept"]
    assert not FlowEdge.objects.filter(id="between").exists()
    kept.refresh_from_db()
    assert kept.data["study"]["objectives"] == [
        {"node_id": "kept", "port": "out", "name": "still"}
    ]
    assert not PythonFile.objects.filter(pk=shipped.pk).exists()
    assert PythonFile.objects.filter(pk=owned.pk).exists()
