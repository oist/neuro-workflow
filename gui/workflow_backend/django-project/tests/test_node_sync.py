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
    assert "# owner edit on disk" in row.file_content


def test_sync_matches_upload_name_without_py_and_keeps_private(
    auth_client, user_alice, tmp_path, settings
):
    root = _media(settings, tmp_path)
    path = root / "analysis" / "NoPySync.py"
    path.write_text(_NODE.replace("SyncProbeNode", "NoPySync"))
    PythonFile.objects.create(
        name="NoPySync",
        category="analysis",
        file_content=path.read_text(),
        file_hash="nopy-sync",
        uploaded_by=user_alice,
        tenant=TENANT_PROJECT,
        status=PythonFile.Status.PRIVATE,
        review_status=PythonFile.ReviewStatus.UNREVIEWED,
        is_analyzed=True,
        node_classes={"NoPySync": {"name": "NoPySync"}},
    )
    path.write_text(path.read_text() + "\n# edited after upload\n")
    resp = auth_client(user_alice).post(reverse("box:bulk-sync-nodes"), {}, format="json")
    assert resp.status_code == 200, resp.content
    rows = PythonFile.objects.filter(category="analysis", is_active=True)
    assert rows.count() == 1
    row = rows.get()
    assert row.uploaded_by_id == user_alice.id
    assert row.status == PythonFile.Status.PRIVATE
    assert row.name == "NoPySync.py"
    assert "# edited after upload" in row.file_content


def test_sync_resets_review_after_owner_disk_edit(
    auth_client, user_alice, tmp_path, settings
):
    root = _media(settings, tmp_path)
    path = root / "analysis" / "ReviewedSync.py"
    path.write_text(_NODE.replace("SyncProbeNode", "ReviewedSync"))
    PythonFile.objects.create(
        name="ReviewedSync.py",
        category="analysis",
        file_content=path.read_text(),
        file_hash="reviewed-sync",
        uploaded_by=user_alice,
        tenant=TENANT_PROJECT,
        status=PythonFile.Status.PRIVATE,
        review_status=PythonFile.ReviewStatus.REVIEWED,
        is_analyzed=True,
        node_classes={"ReviewedSync": {"name": "ReviewedSync"}},
    )
    path.write_text(path.read_text() + "\n# reviewed node edited\n")
    resp = auth_client(user_alice).post(reverse("box:bulk-sync-nodes"), {}, format="json")
    assert resp.status_code == 200, resp.content
    row = PythonFile.objects.get(name="ReviewedSync.py", uploaded_by=user_alice)
    assert row.status == PythonFile.Status.PRIVATE
    assert row.review_status == PythonFile.ReviewStatus.UNREVIEWED
    assert "# reviewed node edited" in row.file_content


def test_delete_removes_kernel_file_so_sync_cannot_revive(
    auth_client, user_alice, tmp_path, settings
):
    root = _media(settings, tmp_path)
    path = root / "analysis" / "DeleteSyncNode.py"
    path.write_text(_NODE.replace("SyncProbeNode", "DeleteSyncNode"))
    row = PythonFile.objects.create(
        name="DeleteSyncNode.py",
        category="analysis",
        file_content=path.read_text(),
        file_hash="delete-sync",
        uploaded_by=user_alice,
        tenant=TENANT_PROJECT,
        status=PythonFile.Status.PRIVATE,
        review_status=PythonFile.ReviewStatus.UNREVIEWED,
        is_analyzed=True,
        node_classes={"DeleteSyncNode": {"name": "DeleteSyncNode"}},
    )
    client = auth_client(user_alice)
    deleted = client.delete(reverse("box:python-file-detail", args=[row.id]))
    assert deleted.status_code == 204, deleted.content
    assert not path.exists()
    synced = client.post(reverse("box:bulk-sync-nodes"), {}, format="json")
    assert synced.status_code == 200, synced.content
    assert not PythonFile.objects.filter(
        name="DeleteSyncNode.py", is_active=True
    ).exists()
