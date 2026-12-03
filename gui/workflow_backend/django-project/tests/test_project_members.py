"""An owner can invite a same-space user to edit a private project."""

from unittest.mock import patch

import pytest
from app.tenants import TENANT_COMMUNITY, set_user_tenant
from app.workflow.jupyter_views import visible_paths_payload
from app.workflow.models import FlowEdge, FlowNode, FlowProject, ProjectMember
from app.workflow.path_utils import legacy_folder_name
from django.contrib.auth import get_user_model
from django.db import IntegrityError
from django.urls import reverse

pytestmark = pytest.mark.django_db


def _project(owner, name="Private model", **kwargs):
    kwargs.setdefault("visibility", "private")
    return FlowProject.objects.create(name=name, owner=owner, **kwargs)


def _detail(project):
    return reverse("workflow:workflow-detail", args=[project.id])


def _members(project):
    return reverse("workflow:workflow-members", args=[project.id])


def _member(project, user):
    return reverse("workflow:workflow-member", args=[project.id, user.id])


def test_invited_user_can_read_and_update_a_private_project(
    auth_client, user_alice, user_bob
):
    project = _project(user_alice)
    ProjectMember.objects.create(project=project, user=user_bob)

    invited = auth_client(user_bob)
    listed = invited.get(reverse("workflow:workflow-list-create"))
    assert listed.status_code == 200
    assert str(project.id) in {row["id"] for row in listed.json()}

    detail = invited.get(_detail(project))
    assert detail.status_code == 200
    assert detail.json()["can_edit"] is True
    assert detail.json()["can_delete"] is False
    assert detail.json()["can_change_visibility"] is False

    updated = invited.patch(
        _detail(project), {"description": "edited by invitee"}, format="json"
    )
    assert updated.status_code == 200
    project.refresh_from_db()
    assert project.description == "edited by invitee"


def test_a_third_user_still_cannot_see_the_private_project(
    auth_client, user_alice, user_bob, user_admin
):
    project = _project(user_alice)
    ProjectMember.objects.create(project=project, user=user_bob)
    response = auth_client(user_admin).get(_detail(project))
    assert response.status_code == 404


def test_owner_invites_by_email_and_refuses_the_wrong_people(
    auth_client, user_alice, user_bob
):
    project = _project(user_alice)
    owner = auth_client(user_alice)

    missing = owner.post(_members(project), {"email": "nobody@example.com"}, format="json")
    assert missing.status_code == 400
    assert missing.json()["error"] == "No signed-in user has that email."

    set_user_tenant(user_bob, TENANT_COMMUNITY)
    other_space = owner.post(
        _members(project), {"email": "bob@example.com"}, format="json"
    )
    assert other_space.status_code == 400
    assert other_space.json()["error"] == "That user is in another space."

    set_user_tenant(user_bob, "project")
    added = owner.post(_members(project), {"email": "Bob@Example.com"}, format="json")
    assert added.status_code == 201
    assert added.json()["email"] == "bob@example.com"
    assert ProjectMember.objects.filter(project=project, user=user_bob).exists()

    again = owner.post(_members(project), {"email": "bob@example.com"}, format="json")
    assert again.status_code == 400
    assert again.json()["error"] == "That user is already invited."

    owner_row = owner.post(
        _members(project), {"email": "alice@example.com"}, format="json"
    )
    assert owner_row.status_code == 400
    assert owner_row.json()["error"] == "The project owner already has access."

    twin = get_user_model().objects.create_user(
        username="bob-twin", email="shared@example.com"
    )
    get_user_model().objects.create_user(username="bob-twin-2", email="shared@example.com")
    shared = owner.post(_members(project), {"email": "shared@example.com"}, format="json")
    assert shared.status_code == 400
    assert shared.json()["error"] == "More than one signed-in user has that email."
    assert not ProjectMember.objects.filter(user=twin).exists()


def test_duplicate_invite_race_returns_already_invited(
    auth_client, user_alice, user_bob
):
    project = _project(user_alice)
    with patch(
        "app.workflow.project_members.ProjectMember.objects.create",
        side_effect=IntegrityError,
    ):
        response = auth_client(user_alice).post(
            _members(project), {"email": "bob@example.com"}, format="json"
        )
    assert response.status_code == 400
    assert response.json()["error"] == "That user is already invited."
    assert not ProjectMember.objects.filter(project=project, user=user_bob).exists()


def test_member_cannot_delete_change_visibility_or_invite(
    auth_client, user_alice, user_bob
):
    project = _project(user_alice)
    invited = auth_client(user_bob)
    owner = auth_client(user_alice)
    assert owner.post(
        _members(project), {"email": "bob@example.com"}, format="json"
    ).status_code == 201

    removed = invited.delete(_detail(project))
    assert removed.status_code == 403
    assert FlowProject.objects.filter(pk=project.pk, is_active=True).exists()

    visibility = invited.patch(
        _detail(project), {"visibility": "public"}, format="json"
    )
    assert visibility.status_code == 403
    project.refresh_from_db()
    assert project.visibility == "private"

    invite = invited.post(
        _members(project), {"email": "admin@example.com"}, format="json"
    )
    assert invite.status_code == 403
    assert invite.json()["error"] == "Only the project owner can invite."

    listing = invited.get(_members(project))
    assert listing.status_code == 403


def test_owner_can_list_and_remove_an_invite(auth_client, user_alice, user_bob):
    project = _project(user_alice)
    owner = auth_client(user_alice)
    assert owner.post(
        _members(project), {"email": "bob@example.com"}, format="json"
    ).status_code == 201

    listed = owner.get(_members(project))
    assert listed.status_code == 200
    assert listed.json()["members"] == [
        {"user_id": user_bob.id, "email": "bob@example.com", "name": ""}
    ]

    removed = owner.delete(_member(project, user_bob))
    assert removed.status_code == 204
    assert not ProjectMember.objects.filter(project=project, user=user_bob).exists()
    assert auth_client(user_bob).get(_detail(project)).status_code == 404


def test_invited_user_can_read_nodes_and_edges(
    auth_client, user_alice, user_bob, user_admin
):
    project = _project(user_alice)
    ProjectMember.objects.create(project=project, user=user_bob)
    source = FlowNode.objects.create(
        id="n1",
        project=project,
        position_x=0,
        position_y=0,
        node_type="default",
        data={"label": "Reader", "nodeType": "analysis"},
    )
    target = FlowNode.objects.create(
        id="n2",
        project=project,
        position_x=10,
        position_y=0,
        node_type="default",
        data={"label": "Writer", "nodeType": "analysis"},
    )
    FlowEdge.objects.create(
        id="e1", project=project, source_node=source, target_node=target
    )
    invited = auth_client(user_bob)
    nodes_url = reverse("workflow:workflow-node-list-create", args=[project.id])
    edges_url = reverse("workflow:workflow-edge-list-create", args=[project.id])
    node_url = reverse("workflow:workflow-node-detail", args=[project.id, "n1"])

    listed = invited.get(nodes_url)
    assert listed.status_code == 200, listed.content
    assert {row["id"] for row in listed.json()} == {"n1", "n2"}

    one = invited.get(node_url)
    assert one.status_code == 200, one.content
    assert one.json()["id"] == "n1"

    edges = invited.get(edges_url)
    assert edges.status_code == 200, edges.content
    assert {row["id"] for row in edges.json()} == {"e1"}

    stranger = auth_client(user_admin)
    assert stranger.get(nodes_url).status_code == 404
    assert stranger.get(node_url).status_code == 404
    assert stranger.get(edges_url).status_code == 404


def test_public_project_with_two_invitees_lists_each_node_and_edge_once(
    auth_client, user_alice, user_bob, user_admin
):
    project = _project(user_alice, visibility="public")
    ProjectMember.objects.create(project=project, user=user_bob)
    ProjectMember.objects.create(project=project, user=user_admin)
    node = FlowNode.objects.create(
        id="n1",
        project=project,
        position_x=0,
        position_y=0,
        node_type="default",
        data={"label": "Reader", "nodeType": "analysis"},
    )
    FlowEdge.objects.create(
        id="e1", project=project, source_node=node, target_node=node
    )
    client = auth_client(user_bob)
    nodes = client.get(reverse("workflow:workflow-node-list-create", args=[project.id]))
    edges = client.get(reverse("workflow:workflow-edge-list-create", args=[project.id]))
    assert nodes.status_code == 200, nodes.content
    assert edges.status_code == 200, edges.content
    assert [row["id"] for row in nodes.json()] == ["n1"]
    assert [row["id"] for row in edges.json()] == ["e1"]


def test_jupyter_writable_list_contains_the_invited_project_id(
    auth_client, user_alice, user_bob
):
    project = _project(user_alice, name="Shared Model")
    ProjectMember.objects.create(project=project, user=user_bob)
    payload = visible_paths_payload(user_bob)
    assert str(project.id) in payload["project_ids"]
    assert str(project.id) in payload["writable_project_ids"]
    assert legacy_folder_name(project) not in payload["writable_project_ids"]
