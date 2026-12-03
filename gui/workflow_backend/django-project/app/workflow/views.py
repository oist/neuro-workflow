import ast
import asyncio
import copy
import hashlib
import json
import logging
import os
import re
import shutil
from pathlib import Path

from app.auth.authentication import KeycloakAuthentication
from app.box.services.python_file_service import PythonFileService
from django.db import transaction
from django.db.models import Q
from django.http import (
    FileResponse,
    Http404,
    JsonResponse,
    StreamingHttpResponse,
)
from django.shortcuts import get_object_or_404
from django.utils.decorators import method_decorator
from django.views.decorators.csrf import csrf_exempt
from django.views.static import serve as static_file_serve
from rest_framework import permissions, status, viewsets
from rest_framework.decorators import action
from rest_framework.parsers import FormParser, MultiPartParser
from rest_framework.permissions import AllowAny, IsAuthenticated
from rest_framework.response import Response
from rest_framework.views import APIView

from app.tenants import (
    TENANT_PROJECT,
    get_user_tenant,
    hub_username_for_tenant,
    normalize_tenant,
    tenant_query_values,
)
from rest_framework.exceptions import PermissionDenied, ValidationError
CLUSTER_PROJECT_ONLY = "Cluster jobs are available to the project space only."


def _require_project_space(user):
    if get_user_tenant(user) != TENANT_PROJECT:
        raise PermissionDenied(CLUSTER_PROJECT_ONLY)


from .code_generation_service import (
    OPTIMIZATION_NODE_LABEL,
    CodeGenerationError,
    CodeGenerationService,
)
from .execution import LocalExecutor, RemoteSlurmExecutor
from .execution.remote_slurm_executor import jupyter_sbatch_path
from .jupyter_execution_service import JupyterExecutionService
from .models import FlowEdge, FlowNode, FlowProject, WorkflowRun
from .path_utils import (
    PROJECT_UPLOAD_MAX_BYTES,
    batch_run_dir,
    code_file_path,
    existing_project_dir,
    notebook_file_path,
    safe_project_upload_path,
    safe_report_path,
)
from .permissions import (
    IsAuthenticatedAndProjectVisible,
    IsOwnerForDestructive,
    get_accessible_project,
)
from .project_nodes import (
    PROJECT_NODE_PATH_KEY,
    apply_project_node,
    node_schema_from_source,
    project_node_file,
    project_node_jupyter_path,
)
from .run_attribution import FIGURES_SUBDIR, NodeAttributor, load_var_to_node
from .run_workflow_service import RunWorkflowService
from .serializers import (
    FlowDataSerializer,
    FlowEdgeSerializer,
    FlowNodeSerializer,
    FlowProjectSerializer,
    WorkflowRunPrepareSerializer,
    WorkflowRunSbatchSerializer,
    WorkflowRunSerializer,
    WorkflowRunSubmitSerializer,
)
from .services import FlowService

logger = logging.getLogger(__name__)


@method_decorator(csrf_exempt, name="dispatch")
class FlowProjectViewSet(viewsets.ModelViewSet):
    """CRUD operations for flow projects"""

    authentication_classes = [KeycloakAuthentication]
    permission_classes = [
        IsAuthenticated,
        IsAuthenticatedAndProjectVisible,
        IsOwnerForDestructive,
    ]
    serializer_class = FlowProjectSerializer
    lookup_url_kwarg = "workflow_id"

    def get_queryset(self):
        from .permissions import tenant_queryset

        return tenant_queryset(self.request.user)

    def perform_create(self, serializer):
        project = serializer.save(
            owner=self.request.user,
            tenant=get_user_tenant(self.request.user),
        )
        try:
            self.create_project_python_file(project)
        except Exception:
            logger.exception(
                "Failed to create Jupyter files for project %s", project.id
            )
            project.delete()
            raise
        return project

    def create_project_python_file(self, project):
        """Create the UUID folder Jupyter opens, with workflow.py and workflow.ipynb.

        An existing file is left as it is. Raises if a missing file cannot be written.
        """
        code_service = CodeGenerationService()
        code_file = code_service.get_code_file_path(project, create=True)
        code_file.parent.mkdir(parents=True, exist_ok=True)
        if not code_file.exists():
            code_file.write_text(
                code_service._create_base_template(project), encoding="utf-8"
            )
            logger.info("Created Python file for project %s: %s", project.id, code_file)

        notebook_file = code_service.get_notebook_file_path(project, create=True)
        if notebook_file.exists():
            return
        if not code_service._convert_py_to_ipynb(project.id):
            raise RuntimeError(
                f"Failed to create notebook for project {project.id}"
            )
        if not notebook_file.exists():
            raise RuntimeError(
                f"Notebook was not created for project {project.id}: {notebook_file}"
            )

    @action(detail=True, methods=["get", "put"])
    def flow(self, request, **kwargs):
        """Acquire and save flow data (keep it for bulk saving)"""
        project = self.get_object()

        if request.method == "GET":
            flow_data = FlowService.get_flow_data(str(project.id))
            return Response(flow_data)

        elif request.method == "PUT":
            serializer = FlowDataSerializer(data=request.data)
            if serializer.is_valid():
                try:
                    FlowService.save_flow_data(
                        str(project.id),
                        serializer.validated_data["nodes"],
                        serializer.validated_data["edges"],
                    )

                    response_data = {
                        "status": "success",
                        "message": "Flow data saved successfully (code generation disabled - use /generate-code/ endpoint for batch code generation)",
                    }

                    return Response(response_data)
                except Exception as e:
                    logger.error(f"Error saving flow data: {e}")
                    return Response(
                        {"error": str(e)}, status=status.HTTP_400_BAD_REQUEST
                    )
            return Response(serializer.errors, status=status.HTTP_400_BAD_REQUEST)


@method_decorator(csrf_exempt, name="dispatch")
class FlowNodeViewSet(viewsets.ModelViewSet):
    """CRUD operations for flow nodes (real-time support)"""

    authentication_classes = [KeycloakAuthentication]
    permission_classes = [IsAuthenticated]
    lookup_url_kwarg = "node_id"
    serializer_class = FlowNodeSerializer

    def get_queryset(self):
        project_id = self.kwargs.get("workflow_id")
        if not project_id:
            return FlowNode.objects.none()
        user = self.request.user
        return (
            FlowNode.objects.filter(project_id=project_id)
            .filter(
                Q(project__tenant__in=tenant_query_values(get_user_tenant(user)))
                & (
                    Q(project__owner=user)
                    | Q(project__visibility=FlowProject.Visibility.PUBLIC)
                    | Q(project__members__user=user)
                )
            )
            .distinct()
        )

    def initial(self, request, *args, **kwargs):
        super().initial(request, *args, **kwargs)
        project_id = kwargs.get("workflow_id") or self.kwargs.get("workflow_id")
        if project_id:
            write = request.method not in ("GET", "HEAD", "OPTIONS")
            get_accessible_project(request, project_id, write=write)

    @transaction.atomic
    def create(self, request, *args, **kwargs):
        """Node creation (real-time saving + code generation)"""
        project_id = self.kwargs.get("workflow_id")
        logger.info(f"Creating node in project {project_id} with data: {request.data}")

        try:
            project = get_accessible_project(request, project_id, write=True)

            # Validating request data
            required_fields = ["id", "position"]
            for field in required_fields:
                if field not in request.data:
                    logger.warning(f"Missing required field: {field}")
                    return Response(
                        {"error": f"Missing required field: {field}"},
                        status=status.HTTP_400_BAD_REQUEST,
                    )

            # Validate nodeType in data
            data_field = request.data.get("data", {})
            node_type_val = (
                data_field.get("nodeType") if isinstance(data_field, dict) else None
            )
            if not node_type_val:
                return Response(
                    {
                        "error": "Missing required field: data.nodeType. "
                        "Each node's data must contain a non-empty 'nodeType' field "
                        "(e.g. 'analysis', 'simulation')."
                    },
                    status=status.HTTP_400_BAD_REQUEST,
                )
            from app.box.models import get_categories

            valid_categories = [cat[0] for cat in get_categories()]
            if node_type_val.lower() not in valid_categories:
                return Response(
                    {
                        "error": f"Invalid data.nodeType '{node_type_val}'. "
                        f"Must be one of: {valid_categories}"
                    },
                    status=status.HTTP_400_BAD_REQUEST,
                )

            # Create a node using FlowService (same as existing process)
            node_data = {
                "id": request.data["id"],
                "position": request.data["position"],
                "type": request.data.get("type", "default"),
                "data": data_field,
            }

            # Check for existing nodes (avoid creating duplicates)
            try:
                existing_node = FlowNode.objects.get(
                    id=node_data["id"], project=project
                )
                logger.info(f"Node {node_data['id']} already exists, updating instead")

                # Update if existing
                existing_node.position_x = node_data["position"]["x"]
                existing_node.position_y = node_data["position"]["y"]
                existing_node.node_type = node_data.get("type", existing_node.node_type)
                new_data = node_data.get("data", existing_node.data)
                if isinstance(new_data, dict):
                    for key in (
                        "parameter_modifications",
                        "has_parameter_modifications",
                    ):
                        if key in existing_node.data:
                            new_data[key] = existing_node.data[key]
                        elif key in new_data:
                            del new_data[key]
                existing_node.data = new_data
                existing_node.save()

                serializer = FlowNodeSerializer(existing_node)
                response_data = {
                    "status": "success",
                    "message": "Node updated (already existed - code generation disabled)",
                    "data": serializer.data,
                }

                return Response(response_data, status=status.HTTP_200_OK)

            except FlowNode.DoesNotExist:
                # Create new; a class with a project copy uses the copy's schema
                if isinstance(node_data["data"], dict):
                    apply_project_node(project, node_data["data"])
                node = FlowService.create_node(str(project.id), node_data)

                serializer = FlowNodeSerializer(node)

                response_data = {
                    "status": "success",
                    "message": "Node created successfully (code generation disabled - use batch generation endpoint)",
                    "data": serializer.data,
                }

                logger.info(
                    f"Successfully created node {node.id} in project {project.id}"
                )
                return Response(response_data, status=status.HTTP_201_CREATED)

        except Exception as e:
            logger.error(
                f"Error creating node in project {project_id}: {e}", exc_info=True
            )
            return Response(
                {"error": f"Failed to create node: {str(e)}"},
                status=status.HTTP_400_BAD_REQUEST,
            )

    @transaction.atomic
    def update(self, request, *args, **kwargs):
        """Node updates (position changes, data changes, etc. + conditional code generation)"""
        project_id = self.kwargs.get("workflow_id")
        node_id = self.kwargs.get("node_id")
        logger.info(
            f"Updating node {node_id} in project {project_id} with data: {request.data}"
        )

        try:
            project = get_accessible_project(request, project_id, write=True)

            # Checking node existence (direct search by ID)
            try:
                existing_node = FlowNode.objects.get(id=node_id, project=project)
            except FlowNode.DoesNotExist:
                logger.warning(f"Node {node_id} not found in project {project_id}")
                return Response(
                    {"error": f"Node {node_id} not found"},
                    status=status.HTTP_404_NOT_FOUND,
                )

            # Update nodes using FlowService
            node_data = {}
            if "position" in request.data:
                node_data["position"] = request.data["position"]
            if "type" in request.data:
                node_data["type"] = request.data["type"]
            if "data" in request.data:
                node_data["data"] = request.data["data"]

            node = FlowService.update_node(node_id, project_id, node_data)

            serializer = FlowNodeSerializer(node)

            response_data = {
                "status": "success",
                "message": "Node updated successfully (code generation disabled - use batch generation endpoint)",
                "data": serializer.data,
            }

            logger.info(f"Successfully updated node {node_id} in project {project_id}")
            return Response(response_data)

        except Exception as e:
            logger.error(
                f"Error updating node {node_id} in project {project_id}: {e}",
                exc_info=True,
            )
            return Response(
                {"error": f"Failed to update node: {str(e)}"},
                status=status.HTTP_400_BAD_REQUEST,
            )

    @transaction.atomic
    def destroy(self, request, *args, **kwargs):
        """Node deletion + code deletion"""
        project_id = self.kwargs.get("workflow_id")
        node_id = self.kwargs.get("node_id")
        logger.info(f"Deleting node {node_id} from project {project_id}")

        try:
            project = get_accessible_project(request, project_id, write=True)

            # Checking node existence (direct search by ID)
            try:
                existing_node = FlowNode.objects.get(id=node_id, project=project)
            except FlowNode.DoesNotExist:
                logger.warning(
                    f"Node {node_id} not found in project {project_id}, but returning success"
                )
                # Treat the case where the node does not exist as a success (idempotence)
                return Response(
                    {
                        "status": "success",
                        "message": "Node already deleted or not found",
                    },
                    status=status.HTTP_200_OK,
                )

            # Delete a node using FlowService (associated edges are also deleted automatically)
            FlowService.delete_node(node_id, project_id)

            response_data = {
                "status": "success",
                "message": "Node and related edges deleted successfully (code generation disabled - use batch generation endpoint)",
            }

            logger.info(
                f"Successfully deleted node {node_id} from project {project_id}"
            )
            return Response(response_data, status=status.HTTP_200_OK)

        except Exception as e:
            logger.error(
                f"Error deleting node {node_id} from project {project_id}: {e}",
                exc_info=True,
            )
            return Response(
                {"error": f"Failed to delete node: {str(e)}"},
                status=status.HTTP_400_BAD_REQUEST,
            )


@method_decorator(csrf_exempt, name="dispatch")
class FlowEdgeViewSet(viewsets.ModelViewSet):
    """CRUD operations on flow edges (real-time support)"""

    serializer_class = FlowEdgeSerializer
    authentication_classes = [KeycloakAuthentication]
    permission_classes = [IsAuthenticated]

    def get_queryset(self):
        project_id = self.kwargs.get("workflow_id")
        if not project_id:
            return FlowEdge.objects.none()
        user = self.request.user
        return (
            FlowEdge.objects.filter(project_id=project_id)
            .filter(
                Q(project__tenant__in=tenant_query_values(get_user_tenant(user)))
                & (
                    Q(project__owner=user)
                    | Q(project__visibility=FlowProject.Visibility.PUBLIC)
                    | Q(project__members__user=user)
                )
            )
            .distinct()
        )

    def initial(self, request, *args, **kwargs):
        super().initial(request, *args, **kwargs)
        project_id = kwargs.get("workflow_id") or self.kwargs.get("workflow_id")
        if project_id:
            write = request.method not in ("GET", "HEAD", "OPTIONS")
            get_accessible_project(request, project_id, write=write)

    @transaction.atomic
    def create(self, request, *args, **kwargs):
        """CRUD operations on flow edges (real-time support)"""
        project_id = self.kwargs.get("workflow_id")
        logger.info(f"Creating edge in project {project_id} with data: {request.data}")

        try:
            project = get_accessible_project(request, project_id, write=True)

            # Validating request data
            required_fields = ["id", "source", "target"]
            for field in required_fields:
                if field not in request.data:
                    logger.warning(f"Missing required field: {field}")
                    return Response(
                        {"error": f"Missing required field: {field}"},
                        status=status.HTTP_400_BAD_REQUEST,
                    )

            edge_data = {
                "id": request.data["id"],
                "source": request.data["source"],
                "target": request.data["target"],
                "sourceHandle": request.data.get("sourceHandle"),
                "targetHandle": request.data.get("targetHandle"),
                "data": request.data.get("data", {}),
            }

            # Check for existing edges (avoid creating duplicates)
            try:
                existing_edge = FlowEdge.objects.get(
                    id=edge_data["id"], project=project
                )
                logger.info(f"Edge {edge_data['id']} already exists")

                serializer = FlowEdgeSerializer(existing_edge)
                response_data = {
                    "status": "success",
                    "message": "Edge already exists (code generation disabled)",
                    "data": serializer.data,
                }

                return Response(response_data, status=status.HTTP_200_OK)

            except FlowEdge.DoesNotExist:
                # create new
                edge = FlowService.create_edge(str(project.id), edge_data)

                serializer = FlowEdgeSerializer(edge)

                response_data = {
                    "status": "success",
                    "message": "Edge created successfully (code generation disabled - use batch generation endpoint)",
                    "data": serializer.data,
                }

                logger.info(
                    f"Successfully created edge {edge.id} in project {project.id}"
                )
                return Response(response_data, status=status.HTTP_201_CREATED)

        except Exception as e:
            logger.error(
                f"Error creating edge in project {project_id}: {e}", exc_info=True
            )
            return Response(
                {"error": f"Failed to create edge: {str(e)}"},
                status=status.HTTP_400_BAD_REQUEST,
            )

    @transaction.atomic
    def destroy(self, request, *args, **kwargs):
        """Edge deletion + WorkflowBuilder update"""
        project_id = self.kwargs.get("workflow_id")
        edge_id = self.kwargs.get("edge_id")
        logger.info(f"Deleting edge {edge_id} from project {project_id}")

        try:
            project = get_accessible_project(request, project_id, write=True)

            # Checking the existence of an edge (direct search by ID)
            try:
                existing_edge = FlowEdge.objects.get(id=edge_id, project=project)
            except FlowEdge.DoesNotExist:
                logger.warning(
                    f"Edge {edge_id} not found in project {project_id}, but returning success"
                )
                # Treat the case where no edge exists as a success (idempotence)
                return Response(
                    {
                        "status": "success",
                        "message": "Edge already deleted or not found",
                    },
                    status=status.HTTP_200_OK,
                )

            # Delete edges using FlowService
            FlowService.delete_edge(edge_id, project_id)

            response_data = {
                "status": "success",
                "message": "Edge deleted successfully (code generation disabled - use batch generation endpoint)",
            }

            logger.info(
                f"Successfully deleted edge {edge_id} from project {project_id}"
            )
            return Response(response_data, status=status.HTTP_200_OK)

        except Exception as e:
            logger.error(
                f"Error deleting edge {edge_id} from project {project_id}: {e}",
                exc_info=True,
            )
            return Response(
                {"error": f"Failed to delete edge: {str(e)}"},
                status=status.HTTP_400_BAD_REQUEST,
            )


@method_decorator(csrf_exempt, name="dispatch")
class SampleFlowView(APIView):
    """Providing sample flow data"""

    permission_classes = [permissions.AllowAny]
    authentication_classes = []

    def get(self, request):
        """Return sample flow data"""
        try:
            sample_flow = FlowService.get_sample_flow_data()
            return Response(sample_flow, content_type="application/json")
        except Exception as e:
            logger.error(f"Error getting sample flow data: {e}")
            return Response(
                {"error": "Failed to get sample flow data"},
                status=status.HTTP_500_INTERNAL_SERVER_ERROR,
            )


@method_decorator(csrf_exempt, name="dispatch")
class JupyterLabView(APIView):
    """Views for integration with JupyterLab"""

    authentication_classes = [KeycloakAuthentication]
    permission_classes = [IsAuthenticated]

    def get(self, request, workflow_id):
        """Return the JupyterLab URL"""
        try:
            project = get_accessible_project(request, workflow_id, write=False)
            hub_user = hub_username_for_tenant(get_user_tenant(request.user))
            jupyter_url = (
                f"/jupyter/user/{hub_user}/lab/tree/codes/projects/{project.id}/"
            )

            return JsonResponse({
                "status": "success",
                "jupyter_url": jupyter_url,
                "workflow_id": str(workflow_id),
                "project_name": project.name,
                "hub_user": hub_user,
                "tenant": normalize_tenant(project.tenant),
            })

        except Exception as e:
            logger.error(
                f"Error generating JupyterLab URL for workflow {workflow_id}: {e}"
            )
            return JsonResponse(
                {"error": f"Failed to generate JupyterLab URL: {str(e)}"}, status=500
            )


@method_decorator(csrf_exempt, name="dispatch")
class FlowNodeParameterUpdateView(APIView):
    """Update the schema.parameters of the FlowNode (leave the base node unchanged)"""

    authentication_classes = [KeycloakAuthentication]
    permission_classes = [IsAuthenticated]

    def put(self, request, workflow_id, node_id):
        """Update a specific parameter in the schema.parameters of a FlowNode"""
        try:
            project = get_accessible_project(request, workflow_id, write=True)
            node = get_object_or_404(FlowNode, id=node_id, project=project)

            # Debug: Print request data
            print(f"🔍 DEBUG: Request data: {request.data}", flush=True)
            print(f"🔍 DEBUG: Current node data: {node.data}", flush=True)

            # Validating request data
            parameter_key = request.data.get("parameter_key")
            parameter_value = request.data.get("parameter_value")
            parameter_field = request.data.get("parameter_field", "default_value")
            if parameter_field == "value":
                parameter_field = "default_value"

            print(
                f"🔍 DEBUG: Parsed - parameter_key: {parameter_key}, parameter_value: {parameter_value}, parameter_field: {parameter_field}",
                flush=True,
            )

            if not parameter_key:
                return Response(
                    {"error": "parameter_key is required"},
                    status=status.HTTP_400_BAD_REQUEST,
                )

            if parameter_value is None:
                return Response(
                    {"error": "parameter_value is required"},
                    status=status.HTTP_400_BAD_REQUEST,
                )

            logger.info(
                f"Updating parameter '{parameter_key}.{parameter_field}' to {parameter_value} in node {node_id}"
            )

            # Check if schema.parameters exists
            if "schema" not in node.data:
                print("❌ DEBUG: No schema found in node data", flush=True)
                return Response(
                    {"error": "Node schema not found"},
                    status=status.HTTP_400_BAD_REQUEST,
                )

            if "parameters" not in node.data["schema"]:
                print("❌ DEBUG: No parameters found in schema", flush=True)
                return Response(
                    {"error": "Node parameters not found in schema"},
                    status=status.HTTP_400_BAD_REQUEST,
                )

            if parameter_key not in node.data["schema"]["parameters"]:
                available_keys = list(node.data["schema"]["parameters"].keys())
                print(
                    f"❌ DEBUG: Parameter '{parameter_key}' not found. Available: {available_keys}",
                    flush=True,
                )
                return Response(
                    {
                        "error": f"Parameter '{parameter_key}' not found. Available: {available_keys}"
                    },
                    status=status.HTTP_400_BAD_REQUEST,
                )

            # Get the value before update
            old_value = node.data["schema"]["parameters"][parameter_key].get(
                parameter_field
            )
            print(
                f"🔍 DEBUG: Updating {parameter_key}.{parameter_field} from {old_value} to {parameter_value}",
                flush=True,
            )

            # Save original value (for change history)
            original_value = node.data["schema"]["parameters"][parameter_key].get(
                parameter_field
            )

            # Directly update the field specified by parameter_field
            print(
                f"🔍 DEBUG: Before update - schema.parameters[{parameter_key}]: {node.data['schema']['parameters'][parameter_key]}",
                flush=True,
            )
            node.data["schema"]["parameters"][parameter_key][
                parameter_field
            ] = parameter_value
            print(
                f"🔍 DEBUG: After update - schema.parameters[{parameter_key}]: {node.data['schema']['parameters'][parameter_key]}",
                flush=True,
            )

            print(
                f"🔍 DEBUG: Updated {parameter_field} from {original_value} to {parameter_value}",
                flush=True,
            )

            # Track parameter changes (changes across all fields)
            self._update_parameter_modification_status(
                node.data,
                parameter_key,
                parameter_field,
                node.data["schema"]["parameters"][parameter_key],
                parameter_value,
                original_value,
            )

            # save node
            node.save()

            print(f"✅ DEBUG: Successfully saved parameter update", flush=True)
            print(
                f"🔍 DEBUG: After save - node.data keys: {list(node.data.keys())}",
                flush=True,
            )
            print(
                f"🔍 DEBUG: After save - parameter_modifications: {node.data.get('parameter_modifications', 'NOT FOUND')}",
                flush=True,
            )

            logger.info(
                f"Successfully updated parameter '{parameter_key}.{parameter_field}' in node {node_id}"
            )

            return Response(
                {
                    "status": "success",
                    "message": f"Parameter '{parameter_key}.{parameter_field}' updated successfully",
                    "node_id": node_id,
                    "workflow_id": str(workflow_id),
                    "parameter_key": parameter_key,
                    "parameter_field": parameter_field,
                    "parameter_value": parameter_value,
                    "updated_parameter": node.data["schema"]["parameters"][
                        parameter_key
                    ],
                }
            )

        except Exception as e:
            logger.error(
                f"Parameter update failed for node {node_id}: {e}", exc_info=True
            )
            return Response(
                {"error": f"Parameter update failed: {str(e)}"},
                status=status.HTTP_500_INTERNAL_SERVER_ERROR,
            )

    def _update_parameter_modification_status(
        self,
        node_data,
        parameter_key,
        parameter_field,
        parameter,
        new_value,
        original_value=None,
    ):
        """Track and update parameter changes (all fields)"""
        print(
            f"🔍 DEBUG: Tracking modification status for {parameter_key}.{parameter_field}",
            flush=True,
        )

        # Ensure the structure of parameter_modifications
        if "parameter_modifications" not in node_data:
            node_data["parameter_modifications"] = {}

        modifications = node_data["parameter_modifications"]

        # Ensure tracking data structure for each parameter
        if parameter_key not in modifications:
            modifications[parameter_key] = {
                "is_modified": False,
                "field_modifications": {},
            }

        param_mod = modifications[parameter_key]

        # Ensuring compatibility of existing data (conversion from old format to new format)
        if "field_modifications" not in param_mod:
            # Converting old data to new format
            old_original = param_mod.get("original_value")
            old_current = param_mod.get("current_value")
            param_mod["field_modifications"] = {}

            # If old data exists, it will be migrated as default_value
            if old_original is not None:
                param_mod["field_modifications"][
                    "default_value_original"
                ] = old_original
                param_mod["field_modifications"]["default_value"] = {
                    "current_value": old_current,
                    "is_modified": param_mod.get("is_modified", False),
                    "modified_at": param_mod.get("modified_at"),
                }

            # remove old key
            for old_key in ["original_value", "current_value", "modified_at"]:
                if old_key in param_mod:
                    del param_mod[old_key]

        # Get the original value of each field (saved only the first time)
        field_key = f"{parameter_field}_original"
        if field_key not in param_mod["field_modifications"]:
            # Save original value on first change
            param_mod["field_modifications"][field_key] = original_value

        # Compare current and original values ​​to determine changes
        original_field_value = param_mod["field_modifications"][field_key]
        is_field_modified = new_value != original_field_value

        print(
            f"🔍 DEBUG: {parameter_field} - original={original_field_value}, new={new_value}, modified={is_field_modified}",
            flush=True,
        )

        # Update field change status
        param_mod["field_modifications"][parameter_field] = {
            "current_value": new_value,
            "is_modified": is_field_modified,
            "modified_at": None,  # Assumes that the current time is set on the front end
        }

        # Update the overall parameter change status (if any field has changed) True）
        param_mod["is_modified"] = any(
            field_data.get("is_modified", False)
            for field_name, field_data in param_mod["field_modifications"].items()
            if isinstance(field_data, dict) and not field_name.endswith("_original")
        )

        # If all fields are reverted to their original values, remove the entire parameter
        if not param_mod["is_modified"]:
            del modifications[parameter_key]

        # Update overall changes
        node_data["has_parameter_modifications"] = len(modifications) > 0

        print(
            f"✅ DEBUG: Parameter '{parameter_key}.{parameter_field}' modification status: {'modified' if is_field_modified else 'default'}",
            flush=True,
        )
        print(f"🔍 DEBUG: Final modifications data: {modifications}", flush=True)


_OBJECTIVE_GOALS = ("in_range", "minimize", "maximize")


class _StudyError(Exception):
    """A rejected study edit; rendered as ``{"error": message}`` with its status."""

    def __init__(self, message, status_code=status.HTTP_400_BAD_REQUEST):
        super().__init__(message)
        self.status_code = status_code


def _node_display_name(node: FlowNode) -> str:
    data = node.data or {}
    return str(data.get("instanceName") or data.get("label") or node.id)


def _optimization_flow_node(project) -> FlowNode:
    """The workflow's single NW_Optimization node; a 400 without exactly one."""
    found = list(
        FlowNode.objects.filter(project=project, data__label=OPTIMIZATION_NODE_LABEL)
    )
    if not found:
        raise _StudyError(
            "No NW_Optimization node in this workflow. Add one first (add_node with "
            "label 'NW_Optimization', nodeType 'optimization'), then set objectives."
        )
    if len(found) > 1:
        names = ", ".join(_node_display_name(n) for n in found)
        raise _StudyError(
            f"Only one {OPTIMIZATION_NODE_LABEL} node is allowed; found {len(found)}: "
            f"{names}. Remove the extra one."
        )
    return found[0]


def _objective_auto_name(instance_name: str, port: str, key: str = "") -> str:
    """Default objective name, identical to the study panel's objectiveAutoName."""
    raw = f"{instance_name}_{port}" + (f"_{key}" if key else "")
    return re.sub(r"[^A-Za-z0-9_]", "_", raw)


def _objective_bound(value):
    """A number, None when absent, or a 400 for anything else."""
    if value is None or value == "":
        return None
    number = CodeGenerationService._coerce_number(value)
    if number is None:
        raise _StudyError("low and high must be numbers.")
    return number


@method_decorator(csrf_exempt, name="dispatch")
class WorkflowStudyObjectiveView(APIView):
    """Add, replace or remove one objective of the optimization study.

    The study lives on the workflow's single NW_Optimization node as
    ``data.study.objectives``; the code generator turns each entry into
    ``spec.add_objective()``. An objective always measures an OUTPUT port of a
    node (optionally one key inside it), never a parameter. This endpoint is
    where that rule is enforced, so the chat assistant cannot bypass it.
    """

    authentication_classes = [KeycloakAuthentication]
    permission_classes = [IsAuthenticated]

    def put(self, request, workflow_id, name=None):
        """Add or replace one objective, or replace the whole list.

        A body with ``objectives: [...]`` (the study panel) replaces the list,
        every entry validated; any other body is a single objective, added or
        replacing the one with the same name (the chat tool).
        """
        project = get_accessible_project(request, workflow_id, write=True)
        try:
            opt = _optimization_flow_node(project)
            if "objectives" in request.data:
                return self._replace_all(request.data["objectives"], project, opt)
            objective = self._validated_objective(request.data, project, opt)
        except _StudyError as e:
            return Response({"error": str(e)}, status=e.status_code)

        objectives = opt.data.setdefault("study", {}).setdefault("objectives", [])
        for i, existing in enumerate(objectives):
            if isinstance(existing, dict) and existing.get("name") == objective["name"]:
                objectives[i] = objective
                break
        else:
            objectives.append(objective)
        opt.save()

        return Response(
            {
                "status": "success",
                "message": self._set_message(objective, project),
                "optimization_node_id": opt.id,
                "objective": objective,
                "objectives": objectives,
            }
        )

    def _replace_all(self, items, project, opt):
        if not isinstance(items, list):
            raise _StudyError("objectives must be a list.")
        objectives = []
        for item in items:
            if not isinstance(item, dict):
                raise _StudyError("Each objective must be an object.")
            # A row whose node left the canvas is kept as the panel shows it
            # ("node removed"); the generator skips it and the user can delete it.
            objectives.append(
                self._validated_objective(item, project, opt, allow_missing_node=True)
            )
        names = [o["name"] for o in objectives]
        duplicates = sorted({n for n in names if names.count(n) > 1})
        if duplicates:
            raise _StudyError(
                f"Objective names must be unique; repeated: {duplicates}."
            )
        opt.data.setdefault("study", {})["objectives"] = objectives
        opt.save()
        return Response(
            {
                "status": "success",
                "message": f"{len(objectives)} objective(s) set",
                "optimization_node_id": opt.id,
                "objectives": objectives,
            }
        )

    def delete(self, request, workflow_id, name=None):
        """Remove the objective called ``name``."""
        project = get_accessible_project(request, workflow_id, write=True)
        try:
            opt = _optimization_flow_node(project)
        except _StudyError as e:
            return Response({"error": str(e)}, status=e.status_code)

        objectives = (opt.data.get("study") or {}).get("objectives") or []
        remaining = [
            o for o in objectives if not (isinstance(o, dict) and o.get("name") == name)
        ]
        if len(remaining) == len(objectives):
            existing = [o.get("name") for o in objectives if isinstance(o, dict)]
            return Response(
                {
                    "error": f"No objective named '{name}'. "
                    f"Existing objectives: {existing}"
                },
                status=status.HTTP_404_NOT_FOUND,
            )
        opt.data.setdefault("study", {})["objectives"] = remaining
        opt.save()
        return Response(
            {
                "status": "success",
                "message": f"Objective '{name}' removed",
                "optimization_node_id": opt.id,
                "objectives": remaining,
            }
        )

    @staticmethod
    def _validated_objective(body, project, opt, allow_missing_node=False) -> dict:
        node_id = str(body.get("node_id") or "").strip()
        if not node_id:
            raise _StudyError("node_id is required.")
        if node_id == opt.id:
            raise _StudyError(
                "The NW_Optimization node has no outputs. An objective measures an "
                "OUTPUT port of another node (typically an analysis node)."
            )
        port = str(body.get("port") or "").strip()
        target = FlowNode.objects.filter(project=project, id=node_id).first()
        if target is None:
            if not allow_missing_node:
                raise _StudyError(f"Node '{node_id}' not found in this workflow.")
            if not port:
                raise _StudyError("port is required.")
            inst = node_id
        else:
            inst = _node_display_name(target)
            outputs = ((target.data or {}).get("schema") or {}).get("outputs") or {}
            if not outputs:
                raise _StudyError(
                    f"'{inst}' has no output ports, so nothing on it can be an "
                    "objective. Pick a node that produces the quantity to measure."
                )
            if port not in outputs:
                raise _StudyError(
                    f"'{port}' is not an output port of '{inst}'. An objective must "
                    "measure an OUTPUT port, never a parameter. Valid output ports: "
                    f"{sorted(outputs)}."
                )

        goal = str(body.get("goal") or "in_range").strip()
        if goal not in _OBJECTIVE_GOALS:
            raise _StudyError(f"goal must be one of {', '.join(_OBJECTIVE_GOALS)}.")
        low = _objective_bound(body.get("low"))
        high = _objective_bound(body.get("high"))
        if goal == "in_range" and (low is None or high is None or low >= high):
            raise _StudyError(
                "in_range needs numeric low and high with low < high "
                "(the target range)."
            )

        key = str(body.get("key") or "").strip()
        unit = str(body.get("unit") or "").strip()
        name = str(body.get("name") or "").strip() or _objective_auto_name(
            inst, port, key
        )
        objective = {
            "node_id": node_id,
            "port": port,
            "name": name,
            "goal": goal,
            "low": low,
            "high": high,
        }
        if key:
            objective["key"] = key
        if unit:
            objective["unit"] = unit
        return objective

    @staticmethod
    def _set_message(objective, project) -> str:
        target = FlowNode.objects.filter(
            project=project, id=objective["node_id"]
        ).first()
        measures = f"{_node_display_name(target)}.{objective['port']}"
        if objective.get("key"):
            measures += f".{objective['key']}"
        goal = objective["goal"]
        if goal == "in_range":
            goal = f"in_range {objective['low']}-{objective['high']}"
        if objective.get("unit"):
            goal += f" {objective['unit']}"
        return f"Objective '{objective['name']}' set: measures {measures} ({goal})"


@method_decorator(csrf_exempt, name="dispatch")
class BatchCodeGenerationView(APIView):
    """React Flow's JSON to Batch Code Generation View"""

    authentication_classes = [KeycloakAuthentication]
    permission_classes = [IsAuthenticated]

    def post(self, request, workflow_id):
        """React Flow Bulk code generation from JSON"""
        try:
            project = get_accessible_project(request, workflow_id, write=True)

            # Get JSON data from request body in React Flow
            data = json.loads(request.body)
            nodes_data = data.get("nodes", [])
            edges_data = data.get("edges", [])

            logger.info(
                f"Batch code generation for project {workflow_id}: {len(nodes_data)} nodes, {len(edges_data)} edges"
            )

            # Generate code in bulk using the code generation service
            code_service = CodeGenerationService()
            success = code_service.generate_code_from_flow_data(
                str(workflow_id), project.name, nodes_data, edges_data
            )

            response_data = {
                "status": "success",
                "message": f"Code generated from {len(nodes_data)} nodes and {len(edges_data)} edges",
                "workflow_id": str(workflow_id),
                "nodes_processed": len(nodes_data),
                "edges_processed": len(edges_data),
            }

            if success:
                response_data["code_status"] = "Code generation completed successfully"
                # Get Project by Id
                # Returns the path of the generated code file.
                code_file = code_service.get_code_file_path(project)
                notebook_file = code_service.get_notebook_file_path(project)

                response_data["files"] = {
                    "python_file": str(code_file),
                    "notebook_file": str(notebook_file),
                    "python_exists": code_file.exists(),
                    "notebook_exists": notebook_file.exists(),
                }
            else:
                response_data["code_status"] = "Code generation failed"
                response_data["error"] = "Code generation process encountered errors"

            return Response(response_data, status=status.HTTP_200_OK)

        except json.JSONDecodeError:
            return Response(
                {"error": "Invalid JSON format"}, status=status.HTTP_400_BAD_REQUEST
            )
        except FlowProject.DoesNotExist:
            return Response(
                {"error": f"Project {workflow_id} not found"},
                status=status.HTTP_404_NOT_FOUND,
            )
        except CodeGenerationError as e:
            return Response({"error": str(e)}, status=status.HTTP_400_BAD_REQUEST)
        except Exception as e:
            logger.error(
                f"Error in batch code generation for project {workflow_id}: {e}"
            )
            return Response(
                {"error": f"Batch code generation failed: {str(e)}"},
                status=status.HTTP_500_INTERNAL_SERVER_ERROR,
            )


def _format_sse(event_type: str, data: dict) -> str:
    """Format a Server-Sent Event string."""
    return f"event: {event_type}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


# Track in-progress workflow executions to prevent concurrent runs
_running_workflows: set[str] = set()

# Jupyter notebook home directory (configurable via env)
JUPYTER_HOME = os.environ.get("JUPYTER_HOME", "/home/jovyan")


@method_decorator(csrf_exempt, name="dispatch")
class WorkflowRunStreamView(APIView):
    """Run workflow code on a Jupyter kernel and stream output via SSE."""

    authentication_classes = [KeycloakAuthentication]
    permission_classes = [IsAuthenticated]

    def post(self, request, workflow_id):
        workflow_id_str = str(workflow_id)

        if workflow_id_str in _running_workflows:
            return Response(
                {"error": "This workflow is already running."},
                status=status.HTTP_409_CONFLICT,
            )

        try:
            project = get_accessible_project(request, workflow_id, write=True)
        except Exception:
            return Response(
                {"error": f"Project {workflow_id} not found"},
                status=status.HTTP_404_NOT_FOUND,
            )

        project_dir = existing_project_dir(project)
        project_name = project_dir.name
        script_path = code_file_path(project)

        if not script_path.exists():
            return Response(
                {
                    "error": f"Script not found: {script_path.name}. Generate code first."
                },
                status=status.HTTP_404_NOT_FOUND,
            )

        code = script_path.read_text(encoding="utf-8")

        # Validate generated code syntax before execution
        try:
            ast.parse(code)
        except SyntaxError as e:
            return Response(
                {
                    "error": f"Generated code has syntax error at line {e.lineno}: {e.msg}"
                },
                status=status.HTTP_400_BAD_REQUEST,
            )

        # Replace sys.exit(main()) with main() so the script does not raise
        # SystemExit(0) when executed in a Jupyter kernel.
        code = code.replace("sys.exit(main())", "main()")

        # Prepend os.chdir so the script runs in the correct working directory
        working_dir = f"{JUPYTER_HOME}/codes/projects/{project_dir.name}"
        code = (
            f"import os\nos.makedirs({working_dir!r}, exist_ok=True)\n"
            f"os.chdir({working_dir!r})\n\n" + code
        )

        # Attribute streamed output to canvas nodes via the sidecar map
        # written at code-generation time, and tee figures to disk so they
        # survive reloads.
        var_to_node = load_var_to_node(project_dir)
        figures_dir = project_dir / FIGURES_SUBDIR

        response = StreamingHttpResponse(
            self._sync_event_generator(
                workflow_id_str, project_name, code, var_to_node, figures_dir
            ),
            content_type="text/event-stream",
        )
        response["Cache-Control"] = "no-cache"
        response["X-Accel-Buffering"] = "no"
        return response

    def _sync_event_generator(
        self, workflow_id, project_name, code, var_to_node, figures_dir
    ):
        """Wrap the async Jupyter execution into a sync generator for WSGI."""
        _running_workflows.add(workflow_id)
        loop = asyncio.new_event_loop()
        attributor = NodeAttributor(var_to_node, figures_dir)
        # "aborted" unless a done event reports otherwise (finally also runs
        # on GeneratorExit when the client disconnects mid-run).
        final_status = "aborted"
        try:
            yield _format_sse(
                "run_started",
                {
                    "workflow_id": workflow_id,
                    "project_name": project_name,
                },
            )

            service = JupyterExecutionService(
                user=hub_username_for_tenant(get_user_tenant(self.request.user))
            )
            agen = service.execute_code(code)

            while True:
                try:
                    event = loop.run_until_complete(agen.__anext__())
                    for out_event in attributor.process_event(event):
                        if out_event["type"] == "done":
                            final_status = out_event["data"].get("status", "ok")
                        yield _format_sse(out_event["type"], out_event["data"])
                except StopAsyncIteration:
                    break
                except Exception as e:
                    logger.error("Jupyter execution stream error: %s", e, exc_info=True)
                    yield _format_sse(
                        "error",
                        {
                            "ename": type(e).__name__,
                            "evalue": str(e),
                            "traceback": [],
                        },
                    )
                    final_status = "error"
                    yield _format_sse("done", {"status": "error"})
                    break
        finally:
            _running_workflows.discard(workflow_id)
            attributor.write_manifest(final_status)
            loop.close()


@method_decorator(csrf_exempt, name="dispatch")
class BatchWorkflowRunView(APIView):
    """Run Workflow Project View (legacy non-streaming)"""

    authentication_classes = [KeycloakAuthentication]
    permission_classes = [IsAuthenticated]

    def post(self, request, workflow_id):
        """Run Workflow Project"""
        try:
            project = get_accessible_project(request, workflow_id, write=True)

            # Run Workflow Project Service
            run_workflow_service = RunWorkflowService()
            project_name = str(project.id)
            result = run_workflow_service.run_workflow_code(
                str(workflow_id), project_name
            )

            response_data = {
                "status": "success",
                "message": f"Workflow project completed successfully.",
                "workflow_id": str(workflow_id),
                "result": result,
            }

            return Response(response_data, status=status.HTTP_200_OK)

        except json.JSONDecodeError:
            return Response(
                {"error": "Invalid JSON format"}, status=status.HTTP_400_BAD_REQUEST
            )
        except FlowProject.DoesNotExist:
            return Response(
                {"error": f"Project {workflow_id} not found"},
                status=status.HTTP_404_NOT_FOUND,
            )
        except Exception as e:
            logger.error(
                f"Error in batch code generation for project {workflow_id}: {e}"
            )
            return Response(
                {"error": f"Batch code generation failed: {str(e)}"},
                status=status.HTTP_500_INTERNAL_SERVER_ERROR,
            )


@method_decorator(csrf_exempt, name="dispatch")
class FlowNodeInstanceNameUpdateView(APIView):
    """Update the instanceName of the FlowNode (do not change the base node)"""

    authentication_classes = [KeycloakAuthentication]
    permission_classes = [IsAuthenticated]

    def put(self, request, workflow_id, node_id):
        """Update the instanceName of the FlowNode"""
        try:
            project = get_accessible_project(request, workflow_id, write=True)
            node = get_object_or_404(FlowNode, id=node_id, project=project)

            # Debug: Print request data
            print(f"🔍 DEBUG: Request data: {request.data}", flush=True)
            print(f"🔍 DEBUG: Current node data: {node.data}", flush=True)

            # Validating request data
            instance_name = request.data.get("instance_name")

            print(f"🔍 DEBUG: Parsed - instance_name: {instance_name}", flush=True)

            if not instance_name:
                return Response(
                    {"error": "instance_name is required"},
                    status=status.HTTP_400_BAD_REQUEST,
                )

            logger.info(f"Updating instance_name '{instance_name}' in node {node_id}")

            # Checks whether instance_name exists
            if "instanceName" not in node.data:
                print("❌ DEBUG: No instanceName found in node data", flush=True)
                return Response(
                    {"error": "Node instanceName not found"},
                    status=status.HTTP_400_BAD_REQUEST,
                )

            # Get the value before update
            old_value = node.data["instanceName"]
            print(
                f"🔍 DEBUG: Updating instanceName from {old_value} to {instance_name}",
                flush=True,
            )

            # Save original value (for change history)
            original_value = node.data["instanceName"]

            # Directly update the field specified by parameter_field
            node.data["instanceName"] = instance_name

            print(
                f"🔍 DEBUG: Updated instance_name from {original_value} to {instance_name}",
                flush=True,
            )

            # save node
            node.save()

            print(f"✅ DEBUG: Successfully saved instance_name update", flush=True)

            return Response(
                {
                    "status": "success",
                    "message": f"instance_name instance_name updated successfully",
                    "node_id": node_id,
                    "workflow_id": str(workflow_id),
                    "updated_instance_name": node.data["instanceName"],
                }
            )

        except Exception as e:
            logger.error(
                f"InstanceName update failed for node {node_id}: {e}", exc_info=True
            )
            return Response(
                {"error": f"InstanceName update failed: {str(e)}"},
                status=status.HTTP_500_INTERNAL_SERVER_ERROR,
            )


def _schema_with_modifications(schema, modifications):
    """Re-apply a node's own parameter edits onto a freshly parsed schema.

    Each edit is rebased on the new code: its ``<field>_original`` becomes
    the value the new code declares, and an edit equal to that value is no
    longer an edit. So setting the canvas value back to the code's value
    later clears the edit, and the generated configure() follows the canvas.
    Edits of parameters the new code no longer declares are dropped (a
    configure() of an unknown key would fail at run time). Returns the kept
    modifications and the dropped parameter keys.
    """
    parameters = schema.get("parameters", {})
    kept, dropped = {}, []
    for key, mod in (modifications or {}).items():
        if key not in parameters:
            dropped.append(key)
            continue
        fields = mod.get("field_modifications", {}) if isinstance(mod, dict) else {}
        rebased = {}
        for field, change in fields.items():
            if field.endswith("_original") or not isinstance(change, dict):
                continue
            declared = parameters[key].get(field)
            value = change.get("current_value")
            if not change.get("is_modified") or value == declared:
                continue
            parameters[key][field] = value
            rebased[f"{field}_original"] = declared
            rebased[field] = change
        if rebased:
            kept[key] = {**mod, "is_modified": True, "field_modifications": rebased}
    return kept, dropped


def _refresh_node_schemas(nodes, schema, *, set_data=None, unset=()):
    """Replace the schema snapshot of ``nodes`` with ``schema``.

    Each node keeps its own parameter edits (see _schema_with_modifications).
    ``set_data`` / ``unset`` add or remove other keys of ``node.data``.
    Returns which nodes changed and their new ``data``, and what they lost:
    parameter edits, ports (removed, or retyped: a handle id holds the port
    type, so an edge to a retyped port no longer attaches), and the edges
    attached to those ports.
    """
    port_name = CodeGenerationService()._extract_handle_name
    updated, dropped_parameters, removed_ports = [], {}, {}
    retyped_ports, dangling_edges, node_data = {}, set(), {}

    def gone_ports(old, new):
        old, new = old or {}, new or {}
        removed = set(old) - set(new)
        retyped = {
            name
            for name in set(old) & set(new)
            if isinstance(old[name], dict)
            and old[name].get("type") != new[name].get("type")
        }
        return removed, retyped

    with transaction.atomic():
        for node in nodes.select_for_update():
            data = node.data
            old_schema = data.get("schema") or {}
            new_schema = copy.deepcopy(schema)
            kept, dropped = _schema_with_modifications(
                new_schema, data.get("parameter_modifications")
            )
            data["schema"] = new_schema
            data["parameter_modifications"] = kept
            data["has_parameter_modifications"] = bool(kept)
            data.update(set_data or {})
            for key in unset:
                data.pop(key, None)
            node.save(update_fields=["data", "updated_at"])

            removed_in, retyped_in = gone_ports(
                old_schema.get("inputs"), new_schema["inputs"]
            )
            removed_out, retyped_out = gone_ports(
                old_schema.get("outputs"), new_schema["outputs"]
            )
            gone_inputs = removed_in | retyped_in
            gone_outputs = removed_out | retyped_out
            updated.append(node.id)
            node_data[node.id] = data
            if dropped:
                dropped_parameters[node.id] = sorted(dropped)
            if removed_in or removed_out:
                removed_ports[node.id] = sorted(removed_in | removed_out)
            if retyped_in or retyped_out:
                retyped_ports[node.id] = sorted(retyped_in | retyped_out)
            dangling_edges.update(
                e.id
                for e in FlowEdge.objects.filter(
                    Q(target_node=node) | Q(source_node=node)
                )
                if (
                    e.target_node_id == node.id
                    and port_name(e.target_handle) in gone_inputs
                )
                or (
                    e.source_node_id == node.id
                    and port_name(e.source_handle) in gone_outputs
                )
            )

    return {
        "updated": updated,
        "nodes": node_data,
        "dropped_parameters": dropped_parameters,
        "removed_ports": removed_ports,
        "retyped_ports": retyped_ports,
        "dangling_edges": sorted(dangling_edges),
    }


def _library_node_schema(user, class_name, file_id=None):
    """The library file defining ``class_name`` and its frontend schema.

    Looks the file up by ``file_id`` when given, else by the class it defines
    (nodes dropped before file_id was stored). The schema is parsed from the
    file on disk, the code the kernel runs and the editor shows (JupyterLab
    edits do not reach the DB copy). Returns (None, None) if missing.
    """
    from app.box.governance import visible_python_files

    files = visible_python_files(user)
    if file_id:
        python_file = files.filter(pk=file_id).first()
    else:
        python_file = files.filter(node_classes__has_key=class_name).first()
    if python_file is None:
        return None, None
    code = PythonFileService().read_current_content(python_file)
    if PythonFileService().validate_node_source(code, class_name):
        return python_file, None
    return python_file, node_schema_from_source(code, class_name)


def _class_nodes(project, class_name):
    return FlowNode.objects.filter(project=project, data__label=class_name)


class FlowNodeSchemaRefreshView(APIView):
    """Rebuild the schema of node instances after their library code changed.

    Each instance keeps a snapshot of its class's schema taken when it was
    dropped on the canvas. After the library file is edited, this refreshes
    the snapshot from the re-parsed file and keeps the instance's own
    parameter edits. Nodes that use a project copy of the class are skipped.

    Body: {file_id, class_name}
    """

    authentication_classes = [KeycloakAuthentication]
    permission_classes = [IsAuthenticated]

    def post(self, request, workflow_id):
        project = get_accessible_project(request, workflow_id, write=True)
        class_name = request.data.get("class_name") or ""
        file_id = request.data.get("file_id")
        if not file_id:
            return Response(
                {"error": "file_id is required"},
                status=status.HTTP_400_BAD_REQUEST,
            )

        python_file, schema = _library_node_schema(request.user, class_name, file_id)
        if python_file is None:
            raise Http404("Node file not found")
        if schema is None:
            return Response(
                {
                    "error": f"'{class_name}' is not a node class of "
                    f"{python_file.name}",
                    "analysis_error": python_file.analysis_error,
                },
                status=status.HTTP_400_BAD_REQUEST,
            )

        nodes = _class_nodes(project, class_name).exclude(
            data__has_key=PROJECT_NODE_PATH_KEY
        )
        return Response(_refresh_node_schemas(nodes, schema))


class ProjectNodeCodeView(APIView):
    """The code of a node class as used by one project.

    GET: the project copy if there is one, else the library code it would
         start from (``?file_id=`` names the library file).
    PUT: save ``code`` as the project copy (created on first save) and move
         every node of the class in this project onto it. The library file
         is never written. Body: {code, base_hash?}; ``?file_id=`` as above.
    DELETE: drop the project copy; the nodes go back to the library code.
    """

    authentication_classes = [KeycloakAuthentication]
    permission_classes = [IsAuthenticated]

    @staticmethod
    def _copy_file(project, class_name):
        try:
            return project_node_file(project, class_name)
        except ValueError as e:
            raise ValidationError(str(e))

    @staticmethod
    def _library_code(request, class_name):
        python_file, _ = _library_node_schema(
            request.user, class_name, request.query_params.get("file_id")
        )
        if python_file is None:
            raise Http404(f"No node file defines '{class_name}'")
        return python_file, PythonFileService().read_current_content(python_file)

    def get(self, request, workflow_id, class_name):
        project = get_accessible_project(request, workflow_id, write=False)
        path = self._copy_file(project, class_name)
        try:
            get_accessible_project(request, workflow_id, write=True)
            can_edit = True
        except PermissionDenied:
            can_edit = False

        if path.is_file():
            code = path.read_text(encoding="utf-8")
            source, file_name = "project", path.name
        else:
            python_file, code = self._library_code(request, class_name)
            source, file_name = "library", python_file.name

        warnings = []
        if "__file__" in code:
            warnings.append(
                "This node finds files next to its own source file (__file__). "
                "The project copy lives in the project's project_nodes/ folder, "
                "so those files may not be found from there."
            )
        return Response(
            {
                "code": code,
                "content_hash": hashlib.sha256(code.encode("utf-8")).hexdigest(),
                "source": source,
                "filename": file_name,
                "class_names": [class_name],
                "can_edit": can_edit,
                "jupyter_path": project_node_jupyter_path(project, class_name),
                "warnings": warnings,
            }
        )

    @staticmethod
    def _lock(project):
        """Serialize saves and reverts of this project's copies.

        Held (inside transaction.atomic) from reading the copy to refreshing
        the nodes, so a second save with the same base_hash gets 409 and the
        nodes' schema always matches the code on disk.
        """
        FlowProject.objects.select_for_update().filter(pk=project.pk).first()

    @staticmethod
    def _write_atomically(path, code):
        temp = path.with_name(f".{path.name}.tmp")
        temp.write_text(code, encoding="utf-8")
        os.replace(temp, path)

    def put(self, request, workflow_id, class_name):
        project = get_accessible_project(request, workflow_id, write=True)
        path = self._copy_file(project, class_name)
        code = request.data.get("code") or ""
        if not code:
            return Response(
                {"error": "Code is required"}, status=status.HTTP_400_BAD_REQUEST
            )

        problem = PythonFileService().validate_node_source(code, class_name)
        schema = None if problem else node_schema_from_source(code, class_name)
        if schema is None:
            return Response(
                problem
                or {"error": f"Could not read the NODE_DEFINITION of '{class_name}'"},
                status=status.HTTP_400_BAD_REQUEST,
            )

        with transaction.atomic():
            self._lock(project)
            current = (
                path.read_text(encoding="utf-8")
                if path.is_file()
                else self._library_code(request, class_name)[1]
            )
            base_hash = request.data.get("base_hash")
            if base_hash and (
                base_hash != hashlib.sha256(current.encode("utf-8")).hexdigest()
            ):
                return Response(
                    {
                        "error": "The code was changed elsewhere (for example in "
                        "JupyterLab) after you opened it. Reload it before saving."
                    },
                    status=status.HTTP_409_CONFLICT,
                )

            path = project_node_file(project, class_name, create=True)
            self._write_atomically(path, code)
            result = _refresh_node_schemas(
                _class_nodes(project, class_name),
                schema,
                set_data={
                    PROJECT_NODE_PATH_KEY: project_node_jupyter_path(
                        project, class_name
                    )
                },
            )
        return Response(
            {
                "content_hash": hashlib.sha256(code.encode("utf-8")).hexdigest(),
                "source": "project",
                "filename": path.name,
                **result,
            }
        )

    def delete(self, request, workflow_id, class_name):
        project = get_accessible_project(request, workflow_id, write=True)
        path = self._copy_file(project, class_name)
        _, schema = _library_node_schema(
            request.user, class_name, request.query_params.get("file_id")
        )
        if schema is None:
            return Response(
                {"error": f"No library node defines '{class_name}' to go back to"},
                status=status.HTTP_400_BAD_REQUEST,
            )

        with transaction.atomic():
            self._lock(project)
            path.unlink(missing_ok=True)
            result = _refresh_node_schemas(
                _class_nodes(project, class_name),
                schema,
                unset=(PROJECT_NODE_PATH_KEY,),
            )
        return Response({"source": "library", **result})


# ---------------------------------------------------------------------------
# Viewer file serving
# ---------------------------------------------------------------------------


@csrf_exempt
def viewer_file(request, project_id, subpath):
    """Serve a file from a project's directory, looked up by project id.

    Resolves the stable (UUID) or legacy (name) directory via
    existing_project_dir(), so callers only need the project id and don't have
    to guess the on-disk folder name. Kept unauthenticated like the previous
    static /api/viewer/ route so the in-app brain-viewer iframe (which carries
    no bearer token) can fetch its data. django.views.static.serve safely joins
    subpath and rejects directory traversal.
    """
    project = get_object_or_404(FlowProject, id=project_id)
    project_dir = existing_project_dir(project)
    return static_file_serve(request, subpath, document_root=str(project_dir))


# ---------------------------------------------------------------------------
# Viewer chat tools (LLM tool dispatch over a run's viewer data)
# ---------------------------------------------------------------------------


@method_decorator(csrf_exempt, name="dispatch")
class ViewerChatToolView(APIView):
    """Run one brain-viewer chat tool against the active project's run data.

    The browser chat's MCP ``viewer_*`` tools POST here (carrying the user's
    Keycloak JWT). We load the run's connectivity JSON + the species' region
    descriptions into a ViewerData and dispatch to the vendored Group 1-5
    function. Unlike the unauthenticated ``viewer_file`` route, this is
    JWT-authenticated and project-scoped via ``get_accessible_project``, since it
    runs (numpy) compute rather than serving a static asset.
    """

    authentication_classes = [KeycloakAuthentication]
    permission_classes = [IsAuthenticated]

    def post(self, request, workflow_id):
        # Import lazily so a viewer_tools import error never breaks other routes.
        from .viewer_tools.registry import UnknownTool, call_registered_tool
        from .viewer_tools.resolver import (
            ViewerDataNotFound,
            load_project_viewer_data,
        )

        project = get_accessible_project(request, workflow_id, write=False)

        tool = request.data.get("tool")
        args = request.data.get("args") or {}
        data_path = request.data.get("data_path")
        if not isinstance(tool, str) or not tool:
            return Response(
                {"error": "Missing or invalid 'tool' (expected a string)"},
                status=status.HTTP_400_BAD_REQUEST,
            )
        if not isinstance(args, dict):
            return Response(
                {"error": "Invalid 'args' (expected an object)"},
                status=status.HTTP_400_BAD_REQUEST,
            )

        try:
            vd = load_project_viewer_data(project, data_path)
        except ViewerDataNotFound as e:
            return Response({"status": "no_viewer_data", "note": str(e)})
        except ValueError as e:  # bad/traversing data_path
            return Response({"error": str(e)}, status=status.HTTP_400_BAD_REQUEST)

        try:
            result = call_registered_tool(tool, vd, args)
        except UnknownTool:
            return Response(
                {"error": f"Unknown tool: {tool}"},
                status=status.HTTP_400_BAD_REQUEST,
            )
        except (ValueError, IndexError) as e:
            # No-signal runs and bad-region args raise these; surface them as a
            # 200 status so the LLM narrates the reason instead of erroring.
            return Response({"status": "no_signal_or_bad_arg", "note": str(e)})
        except NotImplementedError as e:
            return Response({"status": "not_implemented", "note": str(e)})

        return Response(result)


# ---------------------------------------------------------------------------
# Results listing and report saving
# ---------------------------------------------------------------------------


@method_decorator(csrf_exempt, name="dispatch")
class WorkflowResultsView(APIView):
    """List simulation result files for a workflow project."""

    authentication_classes = [KeycloakAuthentication]
    permission_classes = [IsAuthenticated]

    def get(self, request, workflow_id):
        project = get_accessible_project(request, workflow_id, write=False)
        project_dir = existing_project_dir(project)
        results_dir = project_dir / "results"

        if not results_dir.exists():
            return JsonResponse(
                {"status": "success", "results": [], "results_dir": str(results_dir)}
            )

        files = []
        for f in sorted(results_dir.iterdir()):
            if not f.is_file():
                continue
            entry = {
                "filename": f.name,
                "size_bytes": f.stat().st_size,
                "path": str(f.relative_to(project_dir)),
            }
            if f.suffix == ".npz":
                try:
                    import numpy as np

                    with np.load(f, allow_pickle=False) as npz:
                        entry["arrays"] = {k: list(npz[k].shape) for k in npz.files}
                except Exception as e:
                    entry["arrays"] = {"error": str(e)}
            files.append(entry)

        return JsonResponse(
            {"status": "success", "results": files, "results_dir": str(results_dir)}
        )


@method_decorator(csrf_exempt, name="dispatch")
class WorkflowCodeView(APIView):
    """Return the generated Python code and notebook cell outputs for a workflow."""

    authentication_classes = [KeycloakAuthentication]
    permission_classes = [IsAuthenticated]

    def get(self, request, workflow_id):
        project = get_accessible_project(request, workflow_id, write=False)
        project_dir = existing_project_dir(project)

        result = {}

        # Generated Python code
        code_path = code_file_path(project)
        if code_path.exists():
            result["code"] = code_path.read_text(encoding="utf-8")
        else:
            result["code"] = None

        # Notebook cell outputs (text/stdout from executed cells only)
        notebook_outputs = []
        notebook_path = notebook_file_path(project)
        if notebook_path.exists():
            try:
                import json as _json

                nb = _json.loads(notebook_path.read_text(encoding="utf-8"))
                for cell in nb.get("cells", []):
                    if cell.get("cell_type") != "code":
                        continue
                    source = "".join(cell.get("source", []))
                    cell_outputs = []
                    for out in cell.get("outputs", []):
                        if out.get("output_type") in (
                            "stream",
                            "execute_result",
                            "display_data",
                        ):
                            text = (
                                out.get("text")
                                or out.get("data", {}).get("text/plain")
                                or []
                            )
                            if isinstance(text, list):
                                text = "".join(text)
                            if text.strip():
                                cell_outputs.append(text.strip())
                    if cell_outputs:
                        notebook_outputs.append(
                            {
                                "source_snippet": source[:200],
                                "outputs": cell_outputs,
                            }
                        )
            except Exception as e:
                notebook_outputs = [{"error": str(e)}]

        result["notebook_outputs"] = notebook_outputs
        return JsonResponse({"status": "success", **result})


@method_decorator(csrf_exempt, name="dispatch")
class WorkflowProjectFilesView(APIView):
    """List / upload / delete data files in a workflow project's directory.

    Files land in ``codes/projects/<project_id>/`` (same folder Jupyter opens),
    so nodes and notebooks can read them by relative path.
    """

    parser_classes = (MultiPartParser, FormParser)
    authentication_classes = [KeycloakAuthentication]
    permission_classes = [IsAuthenticated]

    def get(self, request, workflow_id):
        project = get_accessible_project(request, workflow_id, write=False)
        project_dir = existing_project_dir(project, create=True)
        files = []
        if project_dir.exists():
            for entry in sorted(project_dir.iterdir(), key=lambda p: p.name.lower()):
                if not entry.is_file():
                    continue
                files.append(
                    {
                        "filename": entry.name,
                        "size_bytes": entry.stat().st_size,
                        "modified_at": entry.stat().st_mtime,
                    }
                )
        return JsonResponse(
            {
                "status": "success",
                "project_id": str(project.id),
                "max_bytes": PROJECT_UPLOAD_MAX_BYTES,
                "files": files,
            }
        )

    def post(self, request, workflow_id):
        project = get_accessible_project(request, workflow_id, write=True)
        uploads = list(request.FILES.getlist("file")) or list(
            request.FILES.getlist("files")
        )
        if not uploads:
            return JsonResponse(
                {"error": "No file provided (field name: file)"}, status=400
            )

        overwrite = str(
            request.data.get("overwrite", request.query_params.get("overwrite", ""))
        ).lower() in {"1", "true", "yes"}

        saved = []
        errors = []
        for uploaded in uploads:
            raw_name = getattr(uploaded, "name", "") or ""
            original_name = Path(raw_name).name
            try:
                if not original_name:
                    raise ValueError("Missing filename")
                # Reject client-supplied paths even if basename alone would be safe.
                if (
                    raw_name != original_name
                    or "/" in raw_name
                    or "\\" in raw_name
                    or ".." in Path(raw_name).parts
                ):
                    raise ValueError("Invalid upload filename")
                if (
                    uploaded.size is not None
                    and uploaded.size > PROJECT_UPLOAD_MAX_BYTES
                ):
                    raise ValueError(
                        f"File exceeds maximum size of "
                        f"{PROJECT_UPLOAD_MAX_BYTES // (1024 * 1024)} MB"
                    )

                dest = safe_project_upload_path(project, original_name, create_dir=True)
                existed = dest.exists()
                if existed and not overwrite:
                    raise ValueError(
                        f"File '{original_name}' already exists "
                        "(pass overwrite=true to replace)"
                    )

                # Stream to a temp file beside the destination, then rename.
                tmp_path = dest.with_name(f".{dest.name}.uploading")
                try:
                    written = 0
                    with open(tmp_path, "wb") as out:
                        for chunk in uploaded.chunks():
                            written += len(chunk)
                            if written > PROJECT_UPLOAD_MAX_BYTES:
                                raise ValueError(
                                    f"File exceeds maximum size of "
                                    f"{PROJECT_UPLOAD_MAX_BYTES // (1024 * 1024)} MB"
                                )
                            out.write(chunk)
                    os.replace(tmp_path, dest)
                finally:
                    if tmp_path.exists():
                        tmp_path.unlink(missing_ok=True)

                saved.append(
                    {
                        "filename": dest.name,
                        "size_bytes": dest.stat().st_size,
                        "overwritten": existed,
                    }
                )
            except ValueError as exc:
                errors.append({"filename": original_name or None, "error": str(exc)})
            except Exception as exc:
                logger.exception(
                    "Project file upload failed for %s / %s", workflow_id, original_name
                )
                errors.append(
                    {
                        "filename": original_name or None,
                        "error": f"Upload failed: {exc}",
                    }
                )

        if not saved and errors:
            status_code = 400
            return JsonResponse(
                {
                    "status": "error",
                    "max_bytes": PROJECT_UPLOAD_MAX_BYTES,
                    "uploaded": saved,
                    "errors": errors,
                },
                status=status_code,
            )

        return JsonResponse(
            {
                "status": "success" if not errors else "partial",
                "max_bytes": PROJECT_UPLOAD_MAX_BYTES,
                "uploaded": saved,
                "errors": errors,
            },
            status=201 if saved and not errors else 200,
        )

    def delete(self, request, workflow_id):
        project = get_accessible_project(request, workflow_id, write=True)
        filename = (
            request.query_params.get("filename") or request.data.get("filename") or ""
        ).strip()
        if not filename:
            return JsonResponse({"error": "filename is required"}, status=400)

        try:
            target = safe_project_upload_path(project, filename, create_dir=False)
        except ValueError as exc:
            return JsonResponse({"error": str(exc)}, status=400)

        if not target.exists() or not target.is_file():
            return JsonResponse({"error": "File not found"}, status=404)

        target.unlink()
        return JsonResponse(
            {"status": "success", "filename": filename, "deleted": True}
        )


@method_decorator(csrf_exempt, name="dispatch")
class WorkflowReportView(APIView):
    """Save or retrieve a markdown report for a workflow project."""

    authentication_classes = [KeycloakAuthentication]
    permission_classes = [IsAuthenticated]

    def post(self, request, workflow_id):
        project = get_accessible_project(request, workflow_id, write=True)
        report_text = request.data.get("report_text", "")
        filename = request.data.get("filename", "report.md")

        if not report_text:
            return JsonResponse({"error": "report_text is required"}, status=400)

        try:
            report_path = safe_report_path(project, filename, create_dir=True)
        except ValueError as exc:
            return JsonResponse({"error": str(exc)}, status=400)

        with open(report_path, "w", encoding="utf-8") as f:
            f.write(report_text)

        return JsonResponse(
            {
                "status": "success",
                "message": f"Report saved to {filename}",
                "path": str(report_path),
                "size_bytes": report_path.stat().st_size,
            }
        )

    def get(self, request, workflow_id):
        project = get_accessible_project(request, workflow_id, write=False)
        filename = request.GET.get("filename", "report.md")
        try:
            report_path = safe_report_path(project, filename)
        except ValueError as exc:
            return JsonResponse({"error": str(exc)}, status=400)

        if not report_path.exists():
            return JsonResponse({"error": "Report not found"}, status=404)

        return JsonResponse(
            {
                "status": "success",
                "filename": filename,
                "report_text": report_path.read_text(encoding="utf-8"),
            }
        )


# ---------------------------------------------------------------------------
# Async run / status API (Phase 3)
# ---------------------------------------------------------------------------


def _get_executor(backend_name: str):
    """Instantiate the appropriate execution backend."""
    if backend_name == WorkflowRun.Backend.SLURM:
        return RemoteSlurmExecutor()
    return LocalExecutor()


def _get_accessible_run(request, workflow_id, run_id) -> WorkflowRun:
    return get_object_or_404(
        WorkflowRun.objects.filter(
            Q(user=request.user) | Q(workflow__owner=request.user)
        ),
        id=run_id,
        workflow_id=workflow_id,
    )


def _run_payload(run: WorkflowRun, *, sbatch: str = "") -> dict:
    data = WorkflowRunSerializer(run).data
    data["sbatch"] = sbatch
    data["jupyter_path"] = jupyter_sbatch_path(run.workflow_id, run.id)
    return data


@method_decorator(csrf_exempt, name="dispatch")
class WorkflowRunPrepareView(APIView):
    """Create a draft Slurm run and write ``run.sbatch`` locally. No SSH."""

    authentication_classes = [KeycloakAuthentication]
    permission_classes = [IsAuthenticated]

    def post(self, request, workflow_id):
        project = get_accessible_project(request, workflow_id, write=True)
        ser = WorkflowRunPrepareSerializer(data=request.data)
        ser.is_valid(raise_exception=True)
        resource_reqs = ser.validated_data.get("resource_requests", {}) or {}
        from_run_id = ser.validated_data.get("from_run_id")
        incoming = (ser.validated_data.get("sbatch") or "").strip()

        source_text = incoming
        if not source_text and from_run_id:
            source_run = _get_accessible_run(request, workflow_id, from_run_id)
            source_path = (
                batch_run_dir(str(workflow_id), str(source_run.id)) / "run.sbatch"
            )
            if source_path.is_file():
                source_text = source_path.read_text()

        run = WorkflowRun.objects.create(
            workflow=project,
            user=request.user,
            backend=WorkflowRun.Backend.SLURM,
            status=WorkflowRun.Status.DRAFT,
            resource_requests=resource_reqs,
        )
        executor = RemoteSlurmExecutor()
        run.remote_run_dir = executor._remote_run_dir(str(run.id))
        if source_text and from_run_id:
            source_run = _get_accessible_run(request, workflow_id, from_run_id)
            source_text = source_text.replace(str(source_run.id), str(run.id))
        try:
            script = executor.write_sbatch(
                str(workflow_id),
                str(run.id),
                str(project.id),
                resource_reqs,
                sbatch_text=source_text or None,
            )
        except ValueError as exc:
            run.delete()
            return Response({"error": str(exc)}, status=status.HTTP_400_BAD_REQUEST)
        run.save()
        return Response(
            _run_payload(run, sbatch=script), status=status.HTTP_201_CREATED
        )


@method_decorator(csrf_exempt, name="dispatch")
class WorkflowRunSbatchView(APIView):
    """Read or write the local ``run.sbatch`` for a cluster run."""

    authentication_classes = [KeycloakAuthentication]
    permission_classes = [IsAuthenticated]

    def get(self, request, workflow_id, run_id):
        _require_project_space(request.user)
        get_accessible_project(request, workflow_id, write=False)
        run = _get_accessible_run(request, workflow_id, run_id)
        path = batch_run_dir(str(workflow_id), str(run.id)) / "run.sbatch"
        if not path.is_file():
            return Response(
                {"error": "run.sbatch not found for this run"},
                status=status.HTTP_404_NOT_FOUND,
            )
        return Response(_run_payload(run, sbatch=path.read_text()))

    def put(self, request, workflow_id, run_id):
        _require_project_space(request.user)
        get_accessible_project(request, workflow_id, write=True)
        run = _get_accessible_run(request, workflow_id, run_id)
        if run.status != WorkflowRun.Status.DRAFT:
            return Response(
                {"error": "run.sbatch can only be edited while the run is a draft"},
                status=status.HTTP_400_BAD_REQUEST,
            )
        ser = WorkflowRunSbatchSerializer(data=request.data)
        ser.is_valid(raise_exception=True)
        incoming = (ser.validated_data.get("sbatch") or "").strip()
        resource_reqs = ser.validated_data.get("resource_requests")
        if resource_reqs:
            run.resource_requests = resource_reqs
            run.save(update_fields=["resource_requests"])
        if not incoming and not resource_reqs:
            return Response(
                {"error": "Provide sbatch text or resource_requests"},
                status=status.HTTP_400_BAD_REQUEST,
            )
        executor = RemoteSlurmExecutor()
        remote = run.remote_run_dir or executor._remote_run_dir(str(run.id))
        if not run.remote_run_dir:
            run.remote_run_dir = remote
            run.save(update_fields=["remote_run_dir"])
        try:
            script = executor.write_sbatch(
                str(workflow_id),
                str(run.id),
                str(run.workflow_id),
                run.resource_requests or {},
                sbatch_text=incoming or None,
            )
        except ValueError as exc:
            return Response({"error": str(exc)}, status=status.HTTP_400_BAD_REQUEST)
        return Response(_run_payload(run, sbatch=script))


@method_decorator(csrf_exempt, name="dispatch")
class WorkflowRunSubmitView(APIView):
    """Submit a workflow run (returns immediately with run_id + status)."""

    authentication_classes = [KeycloakAuthentication]
    permission_classes = [IsAuthenticated]

    def post(self, request, workflow_id):
        _require_project_space(request.user)
        project = get_accessible_project(request, workflow_id, write=True)
        ser = WorkflowRunSubmitSerializer(data=request.data)
        ser.is_valid(raise_exception=True)

        backend_choice = ser.validated_data["backend"]
        resource_reqs = ser.validated_data.get("resource_requests", {}) or {}
        project_name = str(project.id)
        draft_id = ser.validated_data.get("run_id")
        sbatch_text = ser.validated_data.get("sbatch") or ""

        script_path = code_file_path(project)
        code = script_path.read_text() if script_path.exists() else ""

        if draft_id:
            run = _get_accessible_run(request, workflow_id, draft_id)
            if run.status != WorkflowRun.Status.DRAFT:
                return Response(
                    {"error": "run_id must refer to a draft run"},
                    status=status.HTTP_400_BAD_REQUEST,
                )
            if backend_choice != WorkflowRun.Backend.SLURM:
                return Response(
                    {"error": "draft runs can only be submitted to Slurm"},
                    status=status.HTTP_400_BAD_REQUEST,
                )
            if resource_reqs:
                run.resource_requests = resource_reqs
            run.backend = WorkflowRun.Backend.SLURM
        else:
            run = WorkflowRun.objects.create(
                workflow=project,
                user=request.user,
                backend=backend_choice,
                status=WorkflowRun.Status.PENDING,
                resource_requests=resource_reqs,
            )

        if not sbatch_text and draft_id:
            existing = batch_run_dir(str(workflow_id), str(run.id)) / "run.sbatch"
            if existing.is_file():
                sbatch_text = existing.read_text()

        executor = _get_executor(backend_choice)
        try:
            exec_result = executor.submit(
                workflow_id=str(workflow_id),
                project_name=project_name,
                code=code,
                run_id=str(run.id),
                resource_requests=resource_reqs or run.resource_requests,
                sbatch_text=sbatch_text or None,
            )
            run.status = exec_result.status.value
            if exec_result.remote_job_id:
                run.slurm_job_id = exec_result.remote_job_id
            if exec_result.remote_run_dir:
                run.remote_run_dir = exec_result.remote_run_dir
            if exec_result.error:
                run.error_message = exec_result.error
            run.save()
        except Exception as exc:
            logger.exception("Failed to submit run %s", run.id)
            run.status = WorkflowRun.Status.FAILED
            run.error_message = str(exc)
            run.save()

        return Response(
            WorkflowRunSerializer(run).data,
            status=status.HTTP_202_ACCEPTED,
        )


@method_decorator(csrf_exempt, name="dispatch")
class WorkflowRunDetailView(APIView):
    """Get status / logs / artifacts for a specific run."""

    authentication_classes = [KeycloakAuthentication]
    permission_classes = [IsAuthenticated]

    def get(self, request, workflow_id, run_id):
        get_accessible_project(request, workflow_id, write=False)
        run = get_object_or_404(
            WorkflowRun.objects.filter(
                Q(user=request.user) | Q(workflow__owner=request.user)
            ),
            id=run_id,
            workflow_id=workflow_id,
        )

        if run.status in (
            WorkflowRun.Status.PENDING,
            WorkflowRun.Status.RUNNING,
        ):
            executor = _get_executor(run.backend)
            try:
                exec_result = executor.get_status(
                    str(run.id),
                    job_id=run.slurm_job_id or None,
                    remote_dir=run.remote_run_dir or None,
                    project_id=str(run.workflow_id),
                )
                run.status = exec_result.status.value
                if exec_result.exit_code is not None:
                    run.exit_code = exec_result.exit_code
                if exec_result.stdout:
                    run.stdout = exec_result.stdout
                if exec_result.stderr:
                    run.stderr = exec_result.stderr
                if exec_result.error:
                    run.error_message = exec_result.error
                if exec_result.artifacts:
                    run.artifacts = exec_result.artifacts
                if exec_result.started_at:
                    run.started_at = exec_result.started_at
                if exec_result.finished_at:
                    run.finished_at = exec_result.finished_at
                run.save()
            except Exception as exc:
                logger.warning("Status poll failed for run %s: %s", run.id, exc)

        return Response(WorkflowRunSerializer(run).data)

    def delete(self, request, workflow_id, run_id):
        """Delete a run: its DB record, local results, and remote run dir.

        Allowed for the run's creator or the project owner. If the run is still
        active it is cancelled first; remote cleanup is best-effort so a
        transient SSH failure never blocks removing the local record.
        """
        get_accessible_project(request, workflow_id, write=False)
        run = get_object_or_404(
            WorkflowRun.objects.filter(
                Q(user=request.user) | Q(workflow__owner=request.user)
            ),
            id=run_id,
            workflow_id=workflow_id,
        )

        executor = _get_executor(run.backend)
        if run.status in (WorkflowRun.Status.PENDING, WorkflowRun.Status.RUNNING):
            try:
                executor.cancel(str(run.id), job_id=run.slurm_job_id or None)
            except Exception as exc:
                logger.warning(
                    "cancel before delete failed for run %s: %s", run.id, exc
                )
        try:
            executor.cleanup(str(run.id), remote_dir=run.remote_run_dir or None)
        except Exception as exc:
            logger.warning("remote cleanup failed for run %s: %s", run.id, exc)

        local_dir = batch_run_dir(str(workflow_id), str(run.id))
        if local_dir.exists():
            shutil.rmtree(local_dir, ignore_errors=True)

        run.delete()
        return Response(status=status.HTTP_204_NO_CONTENT)


@method_decorator(csrf_exempt, name="dispatch")
class WorkflowRunListView(APIView):
    """List all runs for a workflow."""

    authentication_classes = [KeycloakAuthentication]
    permission_classes = [IsAuthenticated]

    def get(self, request, workflow_id):
        get_accessible_project(request, workflow_id, write=False)
        runs = WorkflowRun.objects.filter(workflow_id=workflow_id).filter(
            Q(user=request.user) | Q(workflow__owner=request.user)
        )[:50]
        return Response(WorkflowRunSerializer(runs, many=True).data)


@method_decorator(csrf_exempt, name="dispatch")
class WorkflowRunCancelView(APIView):
    """Cancel a running workflow run."""

    authentication_classes = [KeycloakAuthentication]
    permission_classes = [IsAuthenticated]

    def post(self, request, workflow_id, run_id):
        get_accessible_project(request, workflow_id, write=True)
        run = get_object_or_404(
            WorkflowRun.objects.filter(
                Q(user=request.user) | Q(workflow__owner=request.user)
            ),
            id=run_id,
            workflow_id=workflow_id,
        )
        if run.status not in (
            WorkflowRun.Status.PENDING,
            WorkflowRun.Status.RUNNING,
        ):
            return Response(
                {"error": f"Cannot cancel run in '{run.status}' state"},
                status=status.HTTP_400_BAD_REQUEST,
            )
        executor = _get_executor(run.backend)
        cancelled = executor.cancel(str(run.id), job_id=run.slurm_job_id or None)
        if cancelled:
            run.status = WorkflowRun.Status.CANCELLED
            if (
                run.backend == WorkflowRun.Backend.SLURM
                and run.remote_run_dir
                and hasattr(executor, "_fetch_job_files")
            ):
                try:
                    artifacts = executor._fetch_job_files(
                        str(run.id), run.remote_run_dir, str(workflow_id)
                    )
                    if artifacts:
                        run.artifacts = artifacts
                except Exception:
                    logger.warning(
                        "Cancel copied no logs for run %s", run.id, exc_info=True
                    )
            run.save()
        return Response(WorkflowRunSerializer(run).data)


def _resolve_run_artifact(workflow_id, run_id, rel: str) -> Path:
    """Resolve a download path under the batch run dir.

    Allowed: ``logs/**``, ``results/**`` (including legacy paths relative to
    ``results/``), and ``run.sbatch`` at the run root. ``nodes/`` is not.
    """
    rel = (rel or "").replace("\\", "/").strip().lstrip("/")
    if not rel or any(part == ".." for part in Path(rel).parts):
        raise ValueError("Invalid path")
    first = Path(rel).parts[0]
    if first == "nodes":
        raise ValueError("Invalid path")
    batch = batch_run_dir(str(workflow_id), str(run_id)).resolve()
    nodes = (batch / "nodes").resolve()

    def _under(root: Path, target: Path) -> bool:
        return target == root or root in target.parents

    def _ok(target: Path) -> bool:
        if not _under(batch, target):
            return False
        if _under(nodes, target):
            return False
        logs = (batch / "logs").resolve()
        results = (batch / "results").resolve()
        if target.name == "run.sbatch" and target.parent == batch:
            return True
        if _under(logs, target) or _under(results, target):
            return True
        return False

    direct = (batch / rel).resolve()
    if _ok(direct):
        return direct
    if first in ("logs", "results"):
        raise ValueError("Invalid path")
    legacy = (batch / "results" / rel).resolve()
    if _ok(legacy):
        return legacy
    raise ValueError("Invalid path")


@method_decorator(csrf_exempt, name="dispatch")
class WorkflowRunArtifactView(APIView):
    """Download a single file fetched back from a remote run.

    Files live under ``codes/projects/<project_id>/batch/<run_id>/``.
    ``path`` may be ``logs/...``, ``results/...``, ``run.sbatch``, or a
    legacy path relative to ``results/``. ``nodes/`` is rejected.
    """

    authentication_classes = [KeycloakAuthentication]
    permission_classes = [IsAuthenticated]

    def get(self, request, workflow_id, run_id):
        get_accessible_project(request, workflow_id, write=False)
        run = _get_accessible_run(request, workflow_id, run_id)

        rel = request.query_params.get("path", "").strip()
        if not rel:
            return Response(
                {"error": "Missing 'path' query parameter"},
                status=status.HTTP_400_BAD_REQUEST,
            )
        try:
            target = _resolve_run_artifact(workflow_id, run.id, rel)
        except ValueError:
            return Response(
                {"error": "Invalid path"}, status=status.HTTP_400_BAD_REQUEST
            )
        if not target.is_file():
            raise Http404("Artifact not found")

        return FileResponse(
            open(target, "rb"), as_attachment=True, filename=target.name
        )
