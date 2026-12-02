"""Invite signed-in users in the same space to edit a project."""

from __future__ import annotations

from app.auth.authentication import KeycloakAuthentication
from app.tenants import same_tenant
from app.workflow.models import ProjectMember
from app.workflow.permissions import get_accessible_project
from django.contrib.auth import get_user_model
from django.db import IntegrityError, transaction
from rest_framework import status
from rest_framework.permissions import IsAuthenticated
from rest_framework.response import Response
from rest_framework.views import APIView


def _member_payload(member: ProjectMember) -> dict:
    user = member.user
    name = f"{user.first_name} {user.last_name}".strip()
    return {"user_id": user.id, "email": user.email, "name": name}


def _owner_project(request, workflow_id):
    project = get_accessible_project(request, workflow_id, write=False)
    if project.owner_id != request.user.id:
        return None, Response(
            {"error": "Only the project owner can invite."},
            status=status.HTTP_403_FORBIDDEN,
        )
    return project, None


class ProjectMemberListView(APIView):
    authentication_classes = [KeycloakAuthentication]
    permission_classes = [IsAuthenticated]

    def get(self, request, workflow_id):
        project, denied = _owner_project(request, workflow_id)
        if denied is not None:
            return denied
        members = project.members.select_related("user").order_by("created_at", "id")
        return Response({"members": [_member_payload(member) for member in members]})

    def post(self, request, workflow_id):
        project, denied = _owner_project(request, workflow_id)
        if denied is not None:
            return denied
        email = str((request.data or {}).get("email") or "").strip()
        if not email:
            return Response(
                {"error": "Email is required."}, status=status.HTTP_400_BAD_REQUEST
            )
        matches = list(
            get_user_model().objects.filter(email__iexact=email, is_active=True)
        )
        if not matches:
            return Response(
                {"error": "No signed-in user has that email."},
                status=status.HTTP_400_BAD_REQUEST,
            )
        if len(matches) > 1:
            return Response(
                {"error": "More than one signed-in user has that email."},
                status=status.HTTP_400_BAD_REQUEST,
            )
        person = matches[0]
        if not same_tenant(person, project):
            return Response(
                {"error": "That user is in another space."},
                status=status.HTTP_400_BAD_REQUEST,
            )
        if person.id == project.owner_id:
            return Response(
                {"error": "The project owner already has access."},
                status=status.HTTP_400_BAD_REQUEST,
            )
        if project.members.filter(user=person).exists():
            return Response(
                {"error": "That user is already invited."},
                status=status.HTTP_400_BAD_REQUEST,
            )
        try:
            with transaction.atomic():
                member = ProjectMember.objects.create(project=project, user=person)
        except IntegrityError:
            return Response(
                {"error": "That user is already invited."},
                status=status.HTTP_400_BAD_REQUEST,
            )
        return Response(_member_payload(member), status=status.HTTP_201_CREATED)


class ProjectMemberDetailView(APIView):
    authentication_classes = [KeycloakAuthentication]
    permission_classes = [IsAuthenticated]

    def delete(self, request, workflow_id, user_id):
        project, denied = _owner_project(request, workflow_id)
        if denied is not None:
            return denied
        deleted, _ = project.members.filter(user_id=user_id).delete()
        if not deleted:
            return Response(
                {"error": "That user is not invited."},
                status=status.HTTP_404_NOT_FOUND,
            )
        return Response(status=status.HTTP_204_NO_CONTENT)
