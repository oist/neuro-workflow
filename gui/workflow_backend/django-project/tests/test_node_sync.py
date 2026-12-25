"""Bulk sync of node files from disk into the database."""

import pytest
from django.urls import reverse

from app.box.models import PythonFile
from app.tenants import TENANT_PROJECT

pytestmark = pytest.mark.django_db

_NODE = """\
from neuroworkflow.core.node import Node
from neuroworkflow.core.schema import NodeDefinitionSchema, PortDefinition
from neuroworkflow.core.port import PortType


class SyncProbeNode(Node):
    NODE_DEFINITION = NodeDefinitionSchema(
        type='sync_probe',
        description='sync probe',
        parameters={},
        inputs={},
        outputs={'ok': PortDefinition(type=PortType.STR, description='probe')},
        methods={},
    )
"""


def _media(settings, tmp_path):
    root = tmp_path / "nodes"
    (root / "analysis").mkdir(parents=True)
    settings.MEDIA_ROOT = str(root)
    return root


def test_sync_adds_updates_and_skips(auth_client, user_alice, tmp_path, settings):
    root = _media(settings, tmp_path)
    path = root / "analysis" / "SyncProbeNode.py"
    path.write_text(_NODE)
    client = auth_client(user_alice)

    first = client.post(reverse("box:bulk-sync-nodes"), {}, format="json")
    assert first.status_code == 200, first.content
    body = first.json()
    assert body["added"] >= 1
    row = PythonFile.objects.get(name="SyncProbeNode.py", tenant=TENANT_PROJECT)
    assert row.status == PythonFile.Status.PUBLIC
    assert row.review_status == PythonFile.ReviewStatus.REVIEWED

    second = client.post(reverse("box:bulk-sync-nodes"), {}, format="json")
    assert second.status_code == 200
    assert second.json()["skipped"] >= 1

    path.write_text(_NODE + "\n# changed\n")
    third = client.post(reverse("box:bulk-sync-nodes"), {}, format="json")
    assert third.status_code == 200
    row.refresh_from_db()
    assert "# changed" in row.file_content


def test_sync_does_not_publish_private_owner_node(
    auth_client, user_alice, tmp_path, settings
):
    root = _media(settings, tmp_path)
    path = root / "analysis" / "PrivateSyncNode.py"
    path.write_text(_NODE.replace("SyncProbeNode", "PrivateSyncNode"))
    PythonFile.objects.create(
        name="PrivateSyncNode.py",
        category="analysis",
        file_content=path.read_text(),
        file_hash="private-sync",
        uploaded_by=user_alice,
        tenant=TENANT_PROJECT,
        status=PythonFile.Status.PRIVATE,
        review_status=PythonFile.ReviewStatus.UNREVIEWED,
        is_analyzed=True,
        node_classes={"PrivateSyncNode": {"name": "PrivateSyncNode"}},
    )
    path.write_text(path.read_text() + "\n# owner edit on disk\n")
    resp = auth_client(user_alice).post(reverse("box:bulk-sync-nodes"), {}, format="json")
    assert resp.status_code == 200, resp.content
    row = PythonFile.objects.get(name="PrivateSyncNode.py", uploaded_by=user_alice)
    assert row.status == PythonFile.Status.PRIVATE
    assert row.review_status == PythonFile.ReviewStatus.UNREVIEWED
