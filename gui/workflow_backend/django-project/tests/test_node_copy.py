"""Copy a node to a new class/file name."""

import pytest
from django.urls import reverse

from app.box.models import PythonFile
from app.tenants import TENANT_PROJECT

pytestmark = pytest.mark.django_db

_SOURCE = """\
from neuroworkflow.core.node import Node
from neuroworkflow.core.schema import NodeDefinitionSchema, PortDefinition
from neuroworkflow.core.port import PortType


class NW_Foo(Node):
    NODE_DEFINITION = NodeDefinitionSchema(
        type='nw_foo',
        description='copy source',
        parameters={},
        inputs={},
        outputs={'ok': PortDefinition(type=PortType.STR, description='probe')},
        methods={},
    )
"""


def _media(settings, tmp_path):
    root = tmp_path / "nodes"
    (root / "network").mkdir(parents=True)
    settings.MEDIA_ROOT = str(root)
    return root


def _make_source(owner, tmp_path, settings):
    root = _media(settings, tmp_path)
    node = PythonFile.objects.create(
        name="NW_Foo.py",
        category="network",
        file_content=_SOURCE,
        file_hash="copy-src-hash",
        uploaded_by=owner,
        tenant=TENANT_PROJECT,
        status=PythonFile.Status.PUBLIC,
        review_status=PythonFile.ReviewStatus.REVIEWED,
        is_analyzed=True,
        node_classes={
            "NW_Foo": {
                "name": "NW_Foo",
                "description": "copy source",
                "inputs": {},
                "outputs": {},
                "parameters": {},
                "methods": {},
            }
        },
    )
    (root / "network" / "NW_Foo.py").write_text(_SOURCE)
    return node


def test_copy_renames_class_and_keeps_original(
    auth_client, user_alice, tmp_path, settings
):
    node = _make_source(user_alice, tmp_path, settings)
    resp = auth_client(user_alice).post(
        reverse("box:python-file-copy"),
        {"source_filename": "NW_Foo.py", "target_filename": "NW_FooLocal"},
        format="json",
    )
    assert resp.status_code == 201, resp.content
    copied = PythonFile.objects.get(name="NW_FooLocal.py", uploaded_by=user_alice)
    assert "class NW_FooLocal" in copied.file_content
    assert "class NW_Foo(" not in copied.file_content
    assert copied.status == PythonFile.Status.PRIVATE
    assert copied.review_status == PythonFile.ReviewStatus.UNREVIEWED
    assert copied.uploaded_by_id == user_alice.id
    node.refresh_from_db()
    assert node.name == "NW_Foo.py"
    assert "class NW_Foo(" in node.file_content
    assert node.status == PythonFile.Status.PUBLIC


def test_copy_rejects_invalid_and_colliding_names(
    auth_client, user_alice, tmp_path, settings
):
    _make_source(user_alice, tmp_path, settings)
    client = auth_client(user_alice)
    bad = client.post(
        reverse("box:python-file-copy"),
        {"source_filename": "NW_Foo.py", "target_filename": "123bad"},
        format="json",
    )
    assert bad.status_code == 400
    clash = client.post(
        reverse("box:python-file-copy"),
        {"source_filename": "NW_Foo.py", "target_filename": "NW_Foo.py"},
        format="json",
    )
    assert clash.status_code == 400


def test_copy_rejects_unsynced_disk_collision(
    auth_client, user_alice, tmp_path, settings
):
    _make_source(user_alice, tmp_path, settings)
    root = tmp_path / "nodes"
    (root / "network" / "NW_FooDisk.py").write_text("# unsynced\n")
    resp = auth_client(user_alice).post(
        reverse("box:python-file-copy"),
        {"source_filename": "NW_Foo.py", "target_filename": "NW_FooDisk"},
        format="json",
    )
    assert resp.status_code == 400
    assert "already exists" in resp.json()["error"]


def test_file_ids_copy_renames_class(auth_client, user_alice, tmp_path, settings):
    node = _make_source(user_alice, tmp_path, settings)
    resp = auth_client(user_alice).post(
        reverse("box:python-file-copy"),
        {"file_ids": [str(node.id)]},
        format="json",
    )
    assert resp.status_code == 201, resp.content
    copied = PythonFile.objects.get(name="NW_FooCopy.py", uploaded_by=user_alice)
    assert "class NW_FooCopy" in copied.file_content
    assert copied.status == PythonFile.Status.PRIVATE
    assert copied.review_status == PythonFile.ReviewStatus.UNREVIEWED
    node.refresh_from_db()
    assert "class NW_Foo(" in node.file_content


def test_copy_uses_disk_code_when_it_differs(
    auth_client, user_alice, tmp_path, settings
):
    node = _make_source(user_alice, tmp_path, settings)
    root = tmp_path / "nodes"
    disk_code = _SOURCE + "\n# disk edit\n"
    (root / "network" / "NW_Foo.py").write_text(disk_code)
    resp = auth_client(user_alice).post(
        reverse("box:python-file-copy"),
        {"source_filename": "NW_Foo.py", "target_filename": "NW_FooDiskCopy"},
        format="json",
    )
    assert resp.status_code == 201, resp.content
    copied = PythonFile.objects.get(name="NW_FooDiskCopy.py", uploaded_by=user_alice)
    assert "# disk edit" in copied.file_content
    node.refresh_from_db()
    assert node.file_content == _SOURCE
