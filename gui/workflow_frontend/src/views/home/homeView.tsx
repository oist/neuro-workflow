import { useCallback, useRef, useState, useEffect, useMemo } from 'react';
import {
  Node,
  Edge,
  ReactFlowInstance,
  NodeProps,
} from '@xyflow/react';
import {
  Box,
  Button,
  Modal,
  ModalOverlay,
  ModalContent,
  ModalHeader,
  ModalBody,
  ModalFooter,
  ModalCloseButton,
  useDisclosure,
  Text,
  useToast,
  useColorMode,
  AlertDialog,
  AlertDialogBody,
  AlertDialogContent,
  AlertDialogFooter,
  AlertDialogHeader,
  AlertDialogOverlay,
  VStack,
} from '@chakra-ui/react';
import { CodeEditorModal, NodeRefreshResult, SavedCode } from './components/codeEditorModal';
import { API_BASE_URL } from '../../config/urls';
import { openJupyterTree, normalizeTenant } from '../../api/jupyterTenant';
import '@xyflow/react/dist/style.css';
import SideBoxArea from '../box/boxView';
import { CalculationNodeData, Project, FlowData } from './type';
import { ProjectSelector } from './components/projectSelector';
import { EdgeMenu } from './components/edgeMenu';
import { NodeMenu } from './components/nodeMenu';
import { CalculationNode } from './components/calculationNode';
import { WorkflowCanvasProvider } from './WorkflowCanvas';
import { WorkflowToolbar } from './WorkflowToolbar';
import { applyConfigureValues, assignImportedNames, canvasNodeForImport, connectionAlreadyOnCanvas, parseWorkflowSource, pickCatalogEntry, portOnSchema, portsCanConnect } from './notebookToCanvas';
import { generateHandleId } from '@/utils/handleId';
import { flowChrome, readableSurface } from './readableSurface';
import { nodeUpdateForViewer } from './workspaceStatus';
import { createAuthHeaders } from '../../api/authHeaders';
import { useAuth } from '../../auth/authContext';
import { useUploadedNodes } from '../../hooks/useUploadedNodes';
import { useWorkflowApi } from '../../hooks/useWorkflowApi';
import { useKeyboardShortcuts } from '../../hooks/useKeyboardShortcuts';
import NodeDetailsContent from './components/nodeDetailModal';
import { SimulationIoModal } from './components/SimulationIoModal';
import OptimizationStudyModal from './components/optimization/OptimizationStudyModal';
import { isOptimizationNode } from './utils/studyAddress';
import { DeleteConfirmDialog } from './components/deleteConfirmDialog';
import RunStatusPanel from './components/runStatusPanel';
import NotebookChatsModal from './components/NotebookChatsModal';
import ClusterRunModal, { ClusterSubmitPayload } from './components/ClusterRunModal';
import { submitWorkflowRun, fetchRunFigureManifest } from '../../api/workflowRunApi';
import { useRunStore, NodeFigure } from '../../stores/runStore';
import { useTabContext } from '../../components/tabs/TabManager';
import { useFlowStore, PROJECT_ID_KEY } from '../../stores/flowStore';
import { refreshFailureMessage, refreshResultIsCurrent, releaseRefreshRequest, saveIsKeptDuringRefresh } from '../../stores/refreshRequest';
import { convertToStrIncFloat } from '../../utils/typeConversion';
import { archiveFailureMessage } from './archiveFailureMessage';

function downloadNameFromDisposition(header: string | null, fallback: string): string {
  if (!header) {
    return fallback;
  }
  const encoded = /filename\*=UTF-8''([^;]+)/i.exec(header);
  if (encoded?.[1]) {
    try {
      const decoded = decodeURIComponent(encoded[1].trim().replace(/"/g, ''));
      if (decoded) {
        return decoded;
      }
    } catch {
      // The plain filename parameter below is the fallback.
    }
  }
  const quoted = /filename="([^"]+)"/i.exec(header);
  if (quoted?.[1]) {
    return quoted[1];
  }
  const plain = /filename=([^;]+)/i.exec(header);
  if (plain?.[1]) {
    const name = plain[1].trim().replace(/^"|"$/g, '');
    if (name) {
      return name;
    }
  }
  return fallback;
}

const HomeView = () => {
  const toast = useToast();
  const { colorMode } = useColorMode();
  const mode = colorMode === "dark" ? "dark" : "light";
  const canvasChrome = flowChrome(mode);
  const surface = readableSurface(mode);
  const { user, loading: authLoading, setHasPendingSaves, registerSaveFlusher } = useAuth();
  const currentUserId = user?.id ?? null;
  const prevUserIdRef = useRef<string | null | undefined>(undefined);
  const { data: uploadedNodes, isLoading: isNodesLoading, error, refetch: refetchNodes } = useUploadedNodes();
  const reactFlowInstance = useRef<ReactFlowInstance<Node<CalculationNodeData>, Edge> | null>(null);
  const { isOpen: isCodeOpen, onOpen: onCodeOpen, onClose: onCodeClose } = useDisclosure();
  const { isOpen: isSimulationOpen, onOpen: onSimulationOpen, onClose: onSimulationClose } = useDisclosure();
  const [projects, setProjects] = useState<Project[]>([]);
  const [selectedProject, setSelectedProject] = useState<string | null>(null);
  const [isLoading, setIsLoading] = useState<boolean>(false);
  const [isGeneratingCode, setIsGeneratingCode] = useState<boolean>(false);
  const [isRefreshingCanvas, setIsRefreshingCanvas] = useState(false);
  const refreshInFlight = useRef(false);
  const [isImportingNotebook, setIsImportingNotebook] = useState(false);
  const importInFlight = useRef(false);
  const [isDownloadingProject, setIsDownloadingProject] = useState<boolean>(false);
  const downloadInFlight = useRef(false);
  const [latestRunId, setLatestRunId] = useState<string | undefined>(undefined);
  const [isClusterModalOpen, setIsClusterModalOpen] = useState<boolean>(false);
  const [isNotebookChatsOpen, setIsNotebookChatsOpen] = useState<boolean>(false);
  const [isSubmittingCluster, setIsSubmittingCluster] = useState<boolean>(false);
  const [clusterFromRunId, setClusterFromRunId] = useState<string | null>(null);

  // Autosave related status
  const [isConnected, setIsConnected] = useState<boolean>(true);
  const [autoSaveEnabled, setAutoSaveEnabled] = useState<boolean>(true);
  const saveTimeoutRef = useRef<NodeJS.Timeout | null>(null);
  const pendingActionRef = useRef<(() => Promise<void>) | null>(null);
  const inFlightSaveRef = useRef<Promise<void> | null>(null);
  const refreshTimeoutRef = useRef<NodeJS.Timeout | null>(null);
  // Guards the async figure-manifest restore against project switches: a
  // slow response for a previous project must not overwrite the current one.
  const figureRestoreProjectRef = useRef<string | null>(null);
  const updateNodeAPIRef = useRef<((nodeId: string, nodeData: Partial<Node<CalculationNodeData>>) => Promise<void>) | null>(null);

  // Node menu related status
  const [nodeMenuPosition, setNodeMenuPosition] = useState<{ x: number, y: number } | null>(null);
  const [selectedNodeId, setSelectedNodeId] = useState<string | null>(null);

  // Edge menu related status
  const [edgeMenuPosition, setEdgeMenuPosition] = useState<{ x: number, y: number } | null>(null);
  const [selectedEdgeId, setSelectedEdgeId] = useState<string | null>(null);

  const { isOpen: isViewOpen, onOpen: onViewOpen, onClose: onViewClose } = useDisclosure();
  const { isOpen: isEditOpen, onOpen: onEditOpen, onClose: onEditClose } = useDisclosure();
  const { isOpen: isDeleteOpen, onOpen: onDeleteOpen, onClose: onDeleteClose } = useDisclosure();
  const {
    isOpen: isNodeDeleteOpen,
    onOpen: onNodeDeleteOpen,
    onClose: onNodeDeleteClose,
  } = useDisclosure();
  const [selectedNode, setSelectedNode] = useState<Node<CalculationNodeData> | null>(null);
  const [nodesPendingDelete, setNodesPendingDelete] = useState<Node<CalculationNodeData>[]>([]);
  const [projectToDelete, setProjectToDelete] = useState<Project | null>(null);
  const [isDeletingProject, setIsDeletingProject] = useState(false);
  const [isDeletingNodes, setIsDeletingNodes] = useState(false);
  const nodeDeleteCancelRef = useRef<HTMLButtonElement>(null);

  // Comon Selector
  // Note: sharedNodes / sharedEdges are intentionally NOT subscribed at the
  // HomeView top level. During a node drag React Flow fires onNodesChange
  // ~60×/sec; subscribing here would re-render the whole HomeView tree
  // (toolbar, chatbot, modals) every frame and remount the React Flow nodes
  // via nodeTypes (see handleNodeJupyter/handleNodeInfo). Callbacks below
  // read fresh state with useFlowStore.getState() instead.
  const setSharedNodes = useFlowStore(state => state.setSharedNodes);
  const setSharedEdges = useFlowStore(state => state.setSharedEdges);
  const flowRefreshRequestedAt = useFlowStore(state => state.flowRefreshRequestedAt);
  const requestFlowRefresh = useFlowStore(state => state.requestButtonFlowRefresh);
  const setFlowRefreshInProgress = useFlowStore(state => state.setFlowRefreshInProgress);
  const clearFlowRefreshRequest = useFlowStore(state => state.clearFlowRefreshRequest);

  // Use the tab system context
  const { addJupyterTab } = useTabContext();

  // Island menu opening/closing management
  const [isIslandCodeOpen, setIslandCodeOpen] = useState(true);

  // Viewing the source code of a workflow project
  const handleOpenJupyter = useCallback(async () => {
    if (!selectedProject) {
      toast({
        title: "No Project Selected",
        description: "Please select a project first",
        status: "warning",
        duration: 2000,
        isClosable: true,
      });
      return;
    }

    try {
      // Get project name
      const project = projects.find(p => p.id === selectedProject);
      const projectName = project?.name || selectedProject;
      const jupyterUrl = await openJupyterTree(
        `codes/projects/${selectedProject}/workflow.py`,
        project?.tenant,
      );
      
      // Create new tab
      addJupyterTab(selectedProject, projectName, jupyterUrl);
      
      toast({
        title: "JupyterLab Tab Created",
        description: `Created tab for project "${projectName}"`,
        status: "success",
        duration: 2000,
        isClosable: true,
      });
      
    } catch (error) {
      console.error('Error creating JupyterLab tab:', error);
      toast({
        title: "Error",
        description: "Failed to create JupyterLab tab",
        status: "error",
        duration: 3000,
        isClosable: true,
      });
    }
  }, [selectedProject, projects, addJupyterTab, toast]);

  // Node callback functions.
  // Read sharedNodes via useFlowStore.getState() — keeping it out of the deps
  // array is what makes these callbacks stable across drag frames, which in
  // turn keeps the `nodeTypes` useMemo from being recreated and remounting
  // every React Flow node on every drag event.
  const handleNodeJupyter = useCallback((nodeId: string) => {
    const node = useFlowStore.getState().sharedNodes.find(n => n.id === nodeId);
    if (node) {
      setSelectedNode(node);
      onCodeOpen();
    }
  }, [onCodeOpen]);


  const handleNodeInfo = useCallback((nodeId: string) => {
    // Try to find node in sharedNodes first
    let node = useFlowStore.getState().sharedNodes.find(n => n.id === nodeId);

    // If not found, try to get it from ReactFlow instance (for newly added nodes)
    if (!node && reactFlowInstance.current) {
      const flowNodes = reactFlowInstance.current.getNodes();
      node = flowNodes.find(n => n.id === nodeId) as Node<CalculationNodeData> | undefined;
    }

    if (node) {
      setSelectedNode(node);
      onViewOpen();
    } else {
      console.warn(`Node ${nodeId} not found for info display`);
      toast({
        title: "Node Not Found",
        description: "Could not find node information. Please try again.",
        status: "warning",
        duration: 2000,
        isClosable: true,
      });
    }
  }, [onViewOpen, reactFlowInstance, toast]);

  // Clear the dirty flag only when nothing is queued, scheduled, or in flight.
  // Prevents an in-flight save's `finally` from clearing the flag while a newer
  // debounced save is already queued behind it.
  const maybeClearPendingState = useCallback(() => {
    if (
      saveTimeoutRef.current === null &&
      pendingActionRef.current === null &&
      inFlightSaveRef.current === null
    ) {
      setHasPendingSaves(false);
    }
  }, [setHasPendingSaves]);

  // Consume whatever is in pendingActionRef and run it, tracking the promise so
  // flushPendingSaves can await an already-running save. The promise stored on
  // inFlightSaveRef rejects when the action rejects, so callers (flush path)
  // can surface the failure; we also log here so debounce-driven errors are
  // not silently lost.
  const runPendingAction = useCallback(async () => {
    const action = pendingActionRef.current;
    pendingActionRef.current = null;
    if (!action) {
      maybeClearPendingState();
      return;
    }
    const promise = action();
    inFlightSaveRef.current = promise;
    try {
      await promise;
    } finally {
      if (inFlightSaveRef.current === promise) {
        inFlightSaveRef.current = null;
      }
      maybeClearPendingState();
    }
  }, [maybeClearPendingState]);

  // Debounced Storage Function
  const debouncedSave = useCallback((action: () => Promise<void>) => {
    const refreshState = useFlowStore.getState();
    if (!saveIsKeptDuringRefresh(
      refreshState.flowRefreshInProgress,
      refreshState.flowRefreshRequestedAt > 0,
      refreshState.flowRefreshFlushBeforeLoad,
    )) {
      return;
    }

    if (saveTimeoutRef.current) {
      clearTimeout(saveTimeoutRef.current);
    }

    pendingActionRef.current = action;
    setHasPendingSaves(true);

    saveTimeoutRef.current = setTimeout(() => {
      saveTimeoutRef.current = null;
      // Swallow errors on the debounce path so a transient save failure does
      // not turn into an unhandled rejection. The flush path re-throws.
      runPendingAction().catch((err) => {
        console.error("Debounced save failed:", err);
      });
    }, 500);
  }, [setHasPendingSaves, runPendingAction]);

  // Flush any debounced or in-flight save immediately. Called by the re-auth
  // modal before redirecting. Loops so a save queued during the wait is also
  // drained before we return. Rejects if any save fails so the modal can show
  // an error and keep the user from being redirected onto a lost write.
  const flushPendingSaves = useCallback(async () => {
    if (saveTimeoutRef.current) {
      clearTimeout(saveTimeoutRef.current);
      saveTimeoutRef.current = null;
    }
    while (pendingActionRef.current || inFlightSaveRef.current) {
      if (pendingActionRef.current) {
        await runPendingAction();
      } else if (inFlightSaveRef.current) {
        await inFlightSaveRef.current;
      }
    }
    maybeClearPendingState();
  }, [runPendingAction, maybeClearPendingState]);

  // Register the flusher with AuthContext, and on unmount also reset any
  // pending-save bookkeeping. Otherwise a stale hasPendingSaves=true could
  // outlive HomeView and make ReAuthGate offer "Save & re-login" with no
  // flusher available to actually save.
  useEffect(() => {
    registerSaveFlusher(flushPendingSaves);
    return () => {
      registerSaveFlusher(null);
      if (saveTimeoutRef.current) {
        clearTimeout(saveTimeoutRef.current);
        saveTimeoutRef.current = null;
      }
      pendingActionRef.current = null;
      inFlightSaveRef.current = null;
      setHasPendingSaves(false);
    };
  }, [flushPendingSaves, registerSaveFlusher, setHasPendingSaves]);

  const handleRefreshCanvas = useCallback(async () => {
    if (!selectedProject || refreshInFlight.current) {
      return;
    }
    const refreshState = useFlowStore.getState();
    if (refreshState.flowRefreshRequestedAt > 0 || refreshState.flowRefreshInProgress) {
      return;
    }
    refreshInFlight.current = true;
    setIsRefreshingCanvas(true);
    try {
      await flushPendingSaves();
      requestFlowRefresh();
    } catch (error) {
      toast({
        title: "Could not refresh the canvas",
        description: error instanceof Error ? error.message : "Unknown error",
        status: "error",
        duration: 3000,
        isClosable: true,
      });
    } finally {
      refreshInFlight.current = false;
      setIsRefreshingCanvas(false);
    }
  }, [selectedProject, flushPendingSaves, requestFlowRefresh, toast]);

  const canEditRef = useRef(true);
  const canEdit =
    projects.find((project) => project.id === selectedProject)?.can_edit ?? true;
  canEditRef.current = canEdit;

  const handleNodeUpdate = useCallback((nodeId: string, updatedData: Partial<CalculationNodeData>) => {
    console.log('handleNodeUpdate called for node:', nodeId, 'with data:', updatedData);
    const allowed = nodeUpdateForViewer(canEditRef.current, updatedData);
    if (!allowed) {
      return;
    }
    
    setSharedNodes((nds) => {
      const updatedNodes = nds.map((node) => {
        if (node.id === nodeId) {
          // Create an entirely new object and let React Flow recognize the change
          const updatedNode = { 
            ...node, 
            data: { ...node.data, ...allowed },
            // Add a timestamp to force a re-render
            __timestamp: Date.now()
          };
          console.log('Node updated:', updatedNode);
          return updatedNode;
        }
        return node;
      });
      console.log('Updated nodes array length:', updatedNodes.length);
      return updatedNodes;
    });
    
    // selectedNode also updated
    setSelectedNode((prevNode) => {
      if (prevNode?.id === nodeId) {
        const updatedSelectedNode = {
          ...prevNode,
          data: { ...prevNode.data, ...allowed }
        };
        console.log('Selected node updated:', updatedSelectedNode);
        return updatedSelectedNode;
      }
      return prevNode;
    });

    // Persist to backend via API (ref always points to the latest updateNodeAPI)
    if (!canEditRef.current) {
      return;
    }
    debouncedSave(async () => {
      const updatedNode = useFlowStore.getState().sharedNodes.find(n => n.id === nodeId);
      if (updatedNode) {
        await updateNodeAPIRef.current?.(nodeId, updatedNode);
      }
    });
  }, [setSharedNodes, debouncedSave]);

  // The handleSyncWorkflowNodes function has been removed. - Sidebar and workflow nodes are treated independently

  // Viewing node information from the sidebar
  const handleSidebarNodeInfo = useCallback((nodeData: any) => {
    // Sidebar nodes are always created as independent temporary nodes
    console.log('Creating temporary node for sidebar view');
    const tempNode = {
      id: `sidebar_${nodeData.id}`,
      data: {
        label: nodeData.label,
        schema: nodeData.schema,
        file_name: nodeData.file_name,
        file_id: nodeData.file_id
      }
    };
    setSelectedNode(tempNode as any);
    onViewOpen();
  }, [onViewOpen]);

  // View source code from the sidebar
  const handleSidebarViewCode = useCallback((nodeData: any) => {
    // Sidebar nodes are always created as independent temporary nodes
    console.log('Creating temporary node for sidebar code view');
    const tempNode = {
      id: `sidebar_${nodeData.id}`,
      data: {
        label: nodeData.label,
        schema: nodeData.schema,
        file_name: nodeData.file_name,
        file_id: nodeData.file_id
      }
    };
    setSelectedNode(tempNode as any);
    onCodeOpen();
  }, [onCodeOpen]);

  // Tell the user what nodes lost when they moved to new code
  const reportNodeRefresh = useCallback((result: NodeRefreshResult) => {
    const dropped = Object.values(result.dropped_parameters || {}).flat();
    const ports = Object.values(result.removed_ports || {}).flat();
    const retyped = Object.values(result.retyped_ports || {}).flat();
    if (!dropped.length && !ports.length && !retyped.length) return;
    const parts = [];
    if (dropped.length) parts.push(`dropped edits of removed parameters: ${[...new Set(dropped)].join(', ')}`);
    if (ports.length) parts.push(`removed ports: ${[...new Set(ports)].join(', ')}`);
    if (retyped.length) parts.push(`ports with a new type: ${[...new Set(retyped)].join(', ')}`);
    if (result.dangling_edges?.length) parts.push(`${result.dangling_edges.length} connection(s) now point to a removed or retyped port; delete them`);
    toast({
      title: "Nodes updated to the new code",
      description: parts.join('; '),
      status: "warning",
      duration: 9000,
      isClosable: true,
    });
  }, [toast]);

  // Put the server's new data on the updated canvas nodes. Only their data
  // changes, so moves and other canvas edits made meanwhile are kept (a
  // full flow refresh would replace them, and drops saves until it lands).
  const applyNodeRefresh = useCallback((result: NodeRefreshResult) => {
    const fresh = result.nodes || {};
    setSharedNodes(nds => nds.map(n => (
      fresh[n.id] ? { ...n, data: { ...fresh[n.id], color: n.data.color } } : n
    )));
    reportNodeRefresh(result);
  }, [setSharedNodes, reportNodeRefresh]);

  // After node code was saved in the editor. A canvas node's code is the
  // project copy: the server already moved the project's nodes onto it.
  // Palette code is the library file: refresh the palette, then the canvas
  // nodes of this project that still use the library code.
  const handleNodeCodeSaved = useCallback(async (saved: SavedCode) => {
    if (saved.refresh) {
      applyNodeRefresh(saved.refresh);
      return;
    }

    void refetchNodes();
    const node = selectedNode;
    if (!node || !saved.className || !saved.fileId) return;
    if (saved.forked) {
      // Point the editor at the copy so later saves go to it
      setSelectedNode({
        ...node,
        data: { ...node.data, label: saved.className, file_name: saved.fileName ?? '', file_id: saved.fileId },
      });
      return;
    }
    if (!selectedProject) return;

    try {
      const header = await createAuthHeaders();
      const response = await fetch(`${API_BASE_URL}/workflow/${selectedProject}/nodes/refresh-schema/`, {
        method: 'POST',
        credentials: 'include',
        headers: { ...header, 'Content-Type': 'application/json' },
        body: JSON.stringify({ file_id: saved.fileId, class_name: saved.className }),
      });
      const result = await response.json().catch(() => ({}));
      if (!response.ok) {
        throw new Error(result.error || `HTTP ${response.status}`);
      }
      applyNodeRefresh(result);
    } catch (error) {
      console.error('Failed to refresh node schemas:', error);
      toast({
        title: "Canvas not updated",
        description: `The code was saved, but the nodes on the canvas were not updated: ${error instanceof Error ? error.message : error}`,
        status: "error",
        duration: 6000,
        isClosable: true,
      });
    }
  }, [selectedNode, selectedProject, refetchNodes, applyNodeRefresh, toast]);

  // Canvas nodes edit this project's copy of their class; palette entries
  // edit the library file itself.
  const codeEditorTarget = useMemo(() => {
    const data = selectedNode?.data;
    const isCanvasNode = !!selectedNode && !selectedNode.id.startsWith('sidebar_');
    if (isCanvasNode && selectedProject && data?.label) {
      const query = data.file_id ? `?file_id=${encodeURIComponent(data.file_id)}` : '';
      const endpoint = `/node-code/{identifier}/${query}`;
      return {
        identifier: data.label,
        endpoints: {
          baseUrl: `${API_BASE_URL}/workflow/${selectedProject}`,
          getCode: endpoint,
          saveCode: endpoint,
          revertCode: endpoint,
        },
      };
    }
    return {
      identifier: data?.file_id || data?.file_name || '',
      endpoints: {
        baseUrl: `${API_BASE_URL}/box`,
        getCode: '/files/{identifier}/code/',
        saveCode: '/files/{identifier}/code/',
        forkCode: '/files/{file_id}/fork/',
      },
    };
  }, [selectedNode, selectedProject]);

  // Change category color from the sidebar
  const handleChangeCategoryColor = useCallback((catname: string, color: string) => {
    console.log('Change category color for sidebar color change', { catname, color });
    void refetchNodes();
  }, [refetchNodes]);

  const requestNodeDelete = useCallback((nodeIds: string[]) => {
    if (nodeIds.length === 0) {
      return;
    }

    const pendingNodes = useFlowStore.getState().sharedNodes.filter((node) => nodeIds.includes(node.id));
    if (pendingNodes.length === 0) {
      return;
    }

    setNodesPendingDelete(pendingNodes);
    onNodeDeleteOpen();
  }, [onNodeDeleteOpen]);

  const handleNodeDelete = useCallback((nodeId: string) => {
    requestNodeDelete([nodeId]);
  }, [requestNodeDelete]);

  const selectedProjectTenant = useMemo(
    () => projects.find((project) => project.id === selectedProject)?.tenant,
    [projects, selectedProject],
  );

  // Define nodeTypes in useMemo - map all category types to calculationNode components
  const nodeTypes = useMemo(() => {
    const calculationNodeComponent = (props: NodeProps<Node<CalculationNodeData>>) => (
      <CalculationNode
        {...props}
        onJupyter={handleNodeJupyter}
        onInfo={handleNodeInfo}
        onDelete={handleNodeDelete}
        onNodeUpdate={handleNodeUpdate}
        projectTenant={selectedProjectTenant}
      />
    );

    // basic type
    const types: Record<string, any> = {
      calculationNode: calculationNodeComponent,
      default: calculationNodeComponent, // fallback
    };

    // Dynamically add category types from uploadedNodes.
    // Normalize to lowercase folder name (e.g. 'I/O' → 'io') so the registered
    // type matches what WorkflowCanvas stores in node.data.nodeType.
    if (uploadedNodes?.nodes) {
      const categories = new Set(uploadedNodes.nodes.map(node => node.category));
      categories.forEach(category => {
        if (category) {
          const normalizedCategory = category.toLowerCase().replace('/', '');
          if (!types[normalizedCategory]) {
            types[normalizedCategory] = calculationNodeComponent;
          }
        }
      });
    }

    // Predefined common categories
    const commonCategories = ['analysis', 'preprocessing', 'visualization', 'modeling', 'utils', 'Uploaded Nodes'];
    commonCategories.forEach(category => {
      if (!types[category]) {
        types[category] = calculationNodeComponent;
      }
    });

    return types;
  }, [handleNodeJupyter, handleNodeInfo, handleNodeDelete, handleNodeUpdate, uploadedNodes, selectedProjectTenant]);


  // Workflow API hooks
  const { createNodeAPI, updateNodeAPI, deleteNodeAPI, createEdgeAPI, deleteEdgeAPI } = useWorkflowApi({
    selectedProject,
    autoSaveEnabled,
    canEdit,
    toast,
    setIsConnected,
  });
  updateNodeAPIRef.current = updateNodeAPI;

  const handleImportNotebook = useCallback(async () => {
    if (!selectedProject || importInFlight.current) {
      return;
    }
    const project = projects.find((item) => item.id === selectedProject);
    if (project?.can_edit === false) {
      toast({
        title: "View only",
        description: "This project is view only.",
        status: "info",
        duration: 2500,
        isClosable: true,
      });
      return;
    }
    importInFlight.current = true;
    setIsImportingNotebook(true);
    const projectId = selectedProject;
    const stillThisProject = () => localStorage.getItem(PROJECT_ID_KEY) === projectId;
    let saving = false;
    try {
      const headers = await createAuthHeaders();
      if (!stillThisProject()) {
        return;
      }
      const response = await fetch(`/api/workflow/${projectId}/code/`, {
        credentials: "include",
        headers,
      });
      if (!stillThisProject()) {
        return;
      }
      if (!response.ok) {
        let message = `HTTP ${response.status}`;
        try {
          const errBody = await response.json();
          if (typeof errBody?.error === "string" && errBody.error) {
            message = errBody.error;
          } else if (typeof errBody?.detail === "string" && errBody.detail) {
            message = errBody.detail;
          }
        } catch {
          // The status line is the message when the body is not JSON.
        }
        throw new Error(message);
      }
      const body = await response.json();
      if (!stillThisProject()) {
        return;
      }
      const parsed = parseWorkflowSource(body.code || "");
      const storeForNames = useFlowStore.getState();
      const canvasNodes = storeForNames.sharedNodes.map((node) => ({
        instanceName: String(node.data.instanceName || ""),
        className: String(node.data.label || ""),
      }));
      const assigned = assignImportedNames(
        parsed.nodes,
        parsed.edges,
        canvasNodes.map((node) => node.instanceName),
        canvasNodes,
      );
      if (assigned.nodes.length === 0) {
        toast({
          title: "No network found",
          description: "The notebook has no node constructors the canvas can read.",
          status: "warning",
          duration: 3000,
          isClosable: true,
        });
        return;
      }
      const catalog = uploadedNodes?.nodes ?? [];
      saving = true;
      const store = useFlowStore.getState();
      const byName = new Map(
        store.sharedNodes.map((node) => [String(node.data.instanceName || ""), node])
      );
      let added = 0;
      const missing: string[] = [];
      const unknownSettings: string[] = [];
      for (const [index, item] of assigned.nodes.entries()) {
        if (!stillThisProject()) {
          return;
        }
        if (byName.has(item.instanceName)) {
          continue;
        }
        const match = pickCatalogEntry(catalog, item.className);
        if (!match?.schema) {
          missing.push(item.className);
          continue;
        }
        let fileName = match.file_name || "";
        if (fileName && !fileName.includes(".py")) {
          fileName += ".py";
        }
        const id = `calc_${Date.now()}_${index}_${Math.random().toString(36).slice(2, 8)}`;
        const configured = applyConfigureValues(match.schema, item.parameters);
        for (const key of configured.unknown) {
          unknownSettings.push(`${item.instanceName}.${key}`);
        }
        const node: Node<CalculationNodeData> = {
          id,
          type: item.category,
          position: { x: 80 + index * 48, y: 80 + index * 36 },
          data: {
            file_name: fileName,
            label: match.label || item.className,
            instanceName: item.instanceName,
            schema: configured.schema as CalculationNodeData["schema"],
            nodeType: item.category,
            nodeParameters: {},
            parameter_modifications: configured.parameterModifications,
            has_parameter_modifications: Object.keys(configured.parameterModifications).length > 0,
            color: match.color || "#6b46c1",
          },
        };
        store.addNode(node);
        if (autoSaveEnabled) {
          await createNodeAPI(node);
          if (!stillThisProject()) {
            return;
          }
        }
        byName.set(item.instanceName, node);
        added += 1;
      }
      let connected = 0;
      const missingPorts: string[] = [];
      const mismatched: string[] = [];
      for (const item of assigned.edges) {
        if (!stillThisProject()) {
          return;
        }
        const source = canvasNodeForImport(store.sharedNodes, item.source, item.sourceCanvasIndex)
          ?? byName.get(item.source);
        const target = canvasNodeForImport(store.sharedNodes, item.target, item.targetCanvasIndex)
          ?? byName.get(item.target);
        if (!source || !target) {
          continue;
        }
        const sourcePort = portOnSchema(source.data.schema, "output", item.sourcePort);
        const targetPort = portOnSchema(target.data.schema, "input", item.targetPort);
        const absent: string[] = [];
        if (!sourcePort) {
          absent.push(`${item.source}.${item.sourcePort}`);
        }
        if (!targetPort) {
          absent.push(`${item.target}.${item.targetPort}`);
        }
        if (!sourcePort || !targetPort) {
          missingPorts.push(...absent);
          continue;
        }
        if (!portsCanConnect(sourcePort.type, targetPort.type)) {
          mismatched.push(
            `${item.source}.${item.sourcePort} (${sourcePort.type}) and ${item.target}.${item.targetPort} (${targetPort.type})`,
          );
          continue;
        }
        const sourceHandle = generateHandleId(source.id, item.sourcePort, "output", sourcePort.type);
        const targetHandle = generateHandleId(target.id, item.targetPort, "input", targetPort.type);
        const edge: Edge = {
          id: `import_${source.id}_${target.id}_${item.sourcePort}_${item.targetPort}`,
          source: source.id,
          target: target.id,
          sourceHandle,
          targetHandle,
        };
        let addedEdge = false;
        setSharedEdges((current) => {
          if (!stillThisProject()) {
            return current;
          }
          if (connectionAlreadyOnCanvas(
            current,
            source.id,
            target.id,
            sourceHandle,
            targetHandle,
            targetPort.fanIn,
          )) {
            return current;
          }
          addedEdge = true;
          return [...current, edge];
        });
        if (!addedEdge) {
          continue;
        }
        connected += 1;
        if (autoSaveEnabled) {
          await createEdgeAPI(edge);
          if (!stillThisProject()) {
            return;
          }
        }
      }
      if (!stillThisProject()) {
        return;
      }
      const uniqueMissing = [...new Set(missing)];
      const uniquePorts = [...new Set(missingPorts)];
      const uniqueMismatched = [...new Set(mismatched)];
      const notes = [
        `Added ${added} nodes and ${connected} connections.`,
        uniqueMissing.length ? `No catalog entry for ${uniqueMissing.join(", ")}.` : "",
        uniquePorts.length ? `No port for ${uniquePorts.join(", ")}.` : "",
        uniqueMismatched.length ? `Types differ for ${uniqueMismatched.join("; ")}.` : "",
        unknownSettings.length
          ? `Left notebook settings that are not parameters: ${unknownSettings.join(", ")}.`
          : "",
      ].filter(Boolean);
      toast({
        title: "Notebook loaded onto the canvas",
        description: notes.join(" "),
        status: uniqueMissing.length || uniquePorts.length || uniqueMismatched.length || unknownSettings.length ? "warning" : "success",
        duration: 4000,
        isClosable: true,
      });
    } catch (error) {
      if (!stillThisProject()) {
        return;
      }
      const saveFailed = saving;
      toast({
        title: saveFailed ? "Could not save the canvas" : "Could not read the notebook",
        description: error instanceof Error ? error.message : "Unknown error",
        status: "error",
        duration: 3000,
        isClosable: true,
      });
    } finally {
      importInFlight.current = false;
      setIsImportingNotebook(false);
    }
  }, [selectedProject, projects, uploadedNodes, autoSaveEnabled, createNodeAPI, createEdgeAPI, setSharedEdges, toast]);

  // Monitor connection status
  useEffect(() => {
    if (authLoading) return;

    const checkConnection = async () => {
      try {
        const headers = await createAuthHeaders();
        const response = await fetch('/api/workflow/', {
          method: 'HEAD',
          credentials: 'include',
          headers: {
            ...headers
          }
        });
        setIsConnected(response.ok);
      } catch (error) {
        setIsConnected(false);
      }
    };

    checkConnection();
    const interval = setInterval(checkConnection, 30000);

    return () => clearInterval(interval);
  }, [authLoading]);

  // Reset everything tied to the previous user when the signed-in user changes
  // (logout, then login as a different user). Skip the very first run so that
  // the initial mount doesn't wipe state before the user is resolved.
  useEffect(() => {
    if (prevUserIdRef.current === undefined) {
      prevUserIdRef.current = currentUserId;
      return;
    }
    if (prevUserIdRef.current === currentUserId) {
      return;
    }
    prevUserIdRef.current = currentUserId;
    setProjects([]);
    setSelectedProject(null);
    setSharedNodes([]);
    setSharedEdges([]);
    localStorage.removeItem(PROJECT_ID_KEY);
  }, [currentUserId, setSharedNodes, setSharedEdges]);


  // Get project list — refetch whenever the signed-in user changes
  useEffect(() => {
    if (authLoading) {
      return;
    }

    if (!user) {
      setProjects([]);
      return;
    }

    const fetchProjects = async () => {
      try {
        console.log('Fetching projects...');
        const header = await createAuthHeaders();
        if (!header.Authorization) {
          console.warn('Projects API skipped — no auth token available');
          setProjects([]);
          setIsConnected(false);
          return;
        }

        const response = await fetch('/api/workflow/', {
          credentials: 'include',
          headers: {
            ...header
          }
        });
        console.log('Projects response status:', response.status);
        
        if (response.ok) {
          const data: Project[] = await response.json();
          console.log('Projects data:', data);
          setProjects(data.map((project) => ({
            ...project,
            tenant: normalizeTenant(project.tenant),
          })));
          setIsConnected(true);
        } else if (response.status === 401) {
          console.warn('Projects API returned 401 — user not authenticated');
          setProjects([]);
          setIsConnected(false);
          toast({
            title: "Sign in required",
            description: "Please sign in to load your projects.",
            status: "warning",
            duration: 4000,
            isClosable: true,
          });
        } else if (response.status === 403) {
          console.warn('Projects API returned 403 — access denied');
          setIsConnected(false);
          toast({
            title: "Access denied",
            description: "You don't have permission to view this project list.",
            status: "error",
            duration: 4000,
            isClosable: true,
          });
        } else {
          console.error('Projects API failed with status:', response.status);
          setIsConnected(false);
        }
      } catch (error) {
        console.error('Failed to fetch projects:', error);
        setIsConnected(false);
        toast({
          title: "Error",
          description: "Failed to fetch projects",
          status: "error",
          duration: 3000,
          isClosable: true,
        });
      }
    };

    fetchProjects();
  }, [toast, currentUserId, user, authLoading]);

  // Start project deletion
  const handleProjectDeleteStart = useCallback((project: Project) => {
    setProjectToDelete(project);
    onDeleteOpen();
  }, [onDeleteOpen]);

  const handleProjectUpdate = useCallback((projectId: string, updates: Partial<Project>) => {
    setProjects(prevProjects =>
      prevProjects.map(project =>
        project.id === projectId
          ? {
              ...project,
              ...updates,
              tenant: normalizeTenant(updates.tenant ?? project.tenant),
            }
          : project
      )
    );
  }, []);

  // Executing project deletion
  const handleProjectDelete = useCallback(async () => {
    if (!projectToDelete) return;

    setIsDeletingProject(true);
    try {
      const headers = await createAuthHeaders();
      const response = await fetch(`/api/workflow/${projectToDelete.id}/`, {
        method: 'DELETE',
        credentials: 'include',
        headers: {
          ...headers,
        },
      });

      if (response.ok) {
        // Remove from project list
        setProjects(prevProjects => prevProjects.filter(p => p.id !== projectToDelete.id));
        
        // If the deleted project is selected, clear
        if (selectedProject === projectToDelete.id) {
          setSelectedProject(null);
          setSharedNodes([]);
          setSharedEdges([]);
        }

        toast({
          title: "Project Deleted",
          description: `Project "${projectToDelete.name}" has been successfully deleted`,
          status: "success",
          duration: 3000,
          isClosable: true,
        });

        onDeleteClose();
        setProjectToDelete(null);
      } else {
        const errorData = await response.json().catch(() => ({}));
        throw new Error(errorData.error || 'Failed to delete project');
      }
    } catch (error) {
      console.error('Error deleting project:', error);
      toast({
        title: "Deletion Error",
        description: `Failed to delete project: ${error instanceof Error ? error.message : 'Unknown error'}`,
        status: "error",
        duration: 5000,
        isClosable: true,
      });
    } finally {
      setIsDeletingProject(false);
    }
  }, [projectToDelete, selectedProject, toast, onDeleteClose]);

  // Get flow data when selecting a project
  const handleProjectChange = async (projectId: string | null) => {
    if (!projectId) {
      setSelectedProject(null);
      setSharedNodes([]);
      setSharedEdges([]);
      figureRestoreProjectRef.current = null;
      useRunStore.getState().clearRunFigures();
      localStorage.removeItem(PROJECT_ID_KEY);
      return;
    }

    localStorage.setItem(PROJECT_ID_KEY, projectId)

    setIsLoading(true);
    try {
      const header = await createAuthHeaders();
      const response = await fetch(`/api/workflow/${projectId}/flow/`, {
        credentials: 'include',
        headers:{
          ...header
        }
      });
      if (response.ok) {
        const flowData: FlowData = await response.json();

        // set changed color 
        for (let i = 0; i < flowData.nodes.length; i++) {          
          const nodeType = flowData.nodes[i].data.nodeType;
          const cat_name = typeof nodeType === 'string' ? nodeType.toLowerCase() : undefined;
          if (uploadedNodes?.categories != null) {
            const node_color = cat_name ? uploadedNodes.categories[cat_name]?.color : undefined;
            if (node_color && flowData.nodes[i].data.color != node_color) {
              flowData.nodes[i].data.color = node_color;
            }
          }
        }

        setSharedNodes(flowData.nodes as Node<CalculationNodeData>[] || []);
        setSharedEdges(flowData.edges || []);
        setSelectedProject(projectId);
        setIsConnected(true);
        localStorage.setItem(PROJECT_ID_KEY, projectId);

        // Restore figures persisted by this project's last run (one-shot
        // fetch into runStore; nothing here subscribes to node state).
        useRunStore.getState().clearRunFigures();
        figureRestoreProjectRef.current = projectId;
        fetchRunFigureManifest(projectId).then((manifest) => {
          // Stale response for a project no longer selected — drop it.
          if (figureRestoreProjectRef.current !== projectId) return;
          if (!manifest?.figures?.length) return;
          const byNode: Record<string, NodeFigure[]> = {};
          for (const fig of manifest.figures) {
            if (!fig.node_id) continue;
            (byNode[fig.node_id] = byNode[fig.node_id] || []).push({
              src: `/api/viewer/${projectId}/${fig.path}?t=${encodeURIComponent(manifest.finished_at)}`,
              mime: 'image/png',
              index: fig.index,
            });
          }
          useRunStore.getState().setAllFigures(byNode);
        });

        toast({
          title: "Loaded",
          description: "Flow data loaded successfully",
          status: "success",
          duration: 2000,
          isClosable: true,
        });
      } else {
        // Cannot load — clear any stale canvas state from a previous user/project
        setSharedNodes([]);
        setSharedEdges([]);
        figureRestoreProjectRef.current = null;
        useRunStore.getState().clearRunFigures();
        setSelectedProject(null);
        localStorage.removeItem(PROJECT_ID_KEY);
        setIsConnected(false);
        if (response.status === 404 || response.status === 403) {
          toast({
            title: "Project unavailable",
            description: "The previously selected project is no longer accessible.",
            status: "info",
            duration: 3000,
            isClosable: true,
          });
        }
      }
    } catch (error) {
      console.error('Failed to fetch flow data:', error);
      setSharedNodes([]);
      setSharedEdges([]);
      setIsConnected(false);
      toast({
        title: "Error",
        description: "Failed to load flow data",
        status: "error",
        duration: 3000,
        isClosable: true,
      });
    } finally {
      setIsLoading(false);
    }
  };

  // Keyboard shortcuts (Delete/Backspace for selected nodes/edges).
  // The hook reads nodes/edges from useFlowStore internally so HomeView does
  // not need to subscribe to them at the top level.

  useEffect(() => {
    if (authLoading || !user || selectedProject || projects.length === 0) {
      return;
    }
    const projectId = localStorage.getItem(PROJECT_ID_KEY);
    if (projectId && projects.some((project) => project.id === projectId)) {
      void handleProjectChange(projectId);
    }
  }, [authLoading, user, projects, selectedProject, uploadedNodes]);
  useKeyboardShortcuts({
    toast,
    autoSaveEnabled,
    isViewOpen,
    isCodeOpen,
    onRequestDeleteNodes: requestNodeDelete,
    deleteEdgeAPI,
  });

  // handleRefreshNodeData
  const handleRefreshNodeData = useCallback(async (filename?: string) => {
    try {
      console.log('Refreshing node data for filename:', filename);
      
      const headers = await createAuthHeaders();
      console.log('Auth headers created:', headers);
      
      const response = await fetch(`/api/box/uploaded-nodes/`, {
        method: 'GET',
        credentials: 'include',
        headers: {
          ...headers,
        },
      });

      console.log('Refresh response status:', response.status);

      if (!response.ok) {
        const errorText = await response.text();
        console.error('Refresh API error:', errorText);
        throw new Error(`HTTP error! status: ${response.status}: ${errorText}`);
      }

      const result = await response.json();
      console.log('Refresh API result:', result);
      
      // filename Find a node with
      if (filename && result.nodes && Array.isArray(result.nodes)) {
        const refreshedNode = result.nodes.find((node: any) => node.file_name === filename);
        console.log('Found refreshed node:', refreshedNode);
        return refreshedNode;
      }
      
      console.log('No nodes found in result or result.nodes is not an array');
      return null;
    } catch (error) {
      console.error('Error refreshing node data:', error);
      throw error;
    }
  }, []);

  const closeNodeDeleteDialog = useCallback(() => {
    setNodesPendingDelete([]);
    onNodeDeleteClose();
  }, [onNodeDeleteClose]);

  const handleConfirmNodeDelete = useCallback(async () => {
    if (nodesPendingDelete.length === 0) {
      return;
    }

    const nodeIds = nodesPendingDelete.map((node) => node.id);
    const currentSharedEdges = useFlowStore.getState().sharedEdges;
    const relatedEdgeIds = currentSharedEdges
      .filter((edge) => nodeIds.includes(edge.source) || nodeIds.includes(edge.target))
      .map((edge) => edge.id);

    try {
      setIsDeletingNodes(true);

      if (autoSaveEnabled) {
        await Promise.all(nodeIds.map((nodeId) => deleteNodeAPI(nodeId)));
        await Promise.all(relatedEdgeIds.map((edgeId) => deleteEdgeAPI(edgeId)));
      }

      setSharedNodes((nds) => nds.filter((node) => !nodeIds.includes(node.id)));
      setSharedEdges((eds) =>
        eds.filter((edge) => !nodeIds.includes(edge.source) && !nodeIds.includes(edge.target))
      );

      if (selectedProject) {
        await handleProjectChange(selectedProject);
      }

      toast({
        title: "Deleted",
        description: `${nodeIds.length} node(s) deleted`,
        status: "info",
        duration: 2000,
        isClosable: true,
      });
      closeNodeDeleteDialog();
    } catch (error) {
      console.error('Error deleting node:', error);
      toast({
        title: "Error",
        description: "Failed to delete node",
        status: "error",
        duration: 2000,
        isClosable: true,
      });
    } finally {
      setIsDeletingNodes(false);
    }
  }, [nodesPendingDelete, autoSaveEnabled, deleteNodeAPI, setSharedNodes, setSharedEdges, deleteEdgeAPI, selectedProject, toast, closeNodeDeleteDialog]);

  // Node deletion process (from menu)
  const handleDeleteNode = useCallback(() => {
    if (selectedNodeId) {
      requestNodeDelete([selectedNodeId]);
    }
  }, [selectedNodeId, requestNodeDelete]);

  // Edge removal process (from the menu)
  const handleDeleteEdge = useCallback(() => {
    if (selectedEdgeId) {
      if (autoSaveEnabled) {
        deleteEdgeAPI(selectedEdgeId);
      }
      
      setSharedEdges((eds) => eds.filter((edge) => edge.id !== selectedEdgeId));
      
      toast({
        title: "Deleted",
        description: `Connection deleted`,
        status: "info",
        duration: 2000,
        isClosable: true,
      });
    }
  }, [selectedEdgeId, setSharedEdges, toast, autoSaveEnabled]);

  // Export the entire flow as JSON
  const handleExportFlowJSON = useCallback(() => {
    if (!reactFlowInstance.current) {
      toast({
        title: "Error",
        description: "Flow instance not ready",
        status: "error",
        duration: 2000,
        isClosable: true,
      });
      return;
    }

    try {
      // Get the entire flow using React Flow's toObject() method
      const flowData = reactFlowInstance.current.toObject();
      
      // Include project information
      const exportData = {
        project: {
          id: selectedProject,
          name: projects.find(p => p.id === selectedProject)?.name || 'Unknown',
          exportedAt: new Date().toISOString()
        },
        flow: flowData
      };

      // Download as JSON file
      const jsonString = JSON.stringify(exportData, null, 2);
      const blob = new Blob([jsonString], { type: 'application/json' });
      const url = URL.createObjectURL(blob);
      
      const projectName = projects.find(p => p.id === selectedProject)?.name || 'flow';
      const filename = `${projectName}_flow_${new Date().toISOString().split('T')[0]}.json`;
      
      const link = document.createElement('a');
      link.href = url;
      link.download = filename;
      document.body.appendChild(link);
      link.click();
      document.body.removeChild(link);
      URL.revokeObjectURL(url);

      toast({
        title: "Export Complete",
        description: `Flow exported as ${filename}`,
        status: "success",
        duration: 3000,
        isClosable: true,
      });
      
      console.log('Exported flow data:', exportData);
    } catch (error) {
      console.error('Failed to export flow:', error);
      toast({
        title: "Export Error",
        description: "Failed to export flow data",
        status: "error",
        duration: 3000,
        isClosable: true,
      });
    }
  }, [reactFlowInstance, selectedProject, projects, toast]);

  const handleDownloadProject = useCallback(async () => {
    if (!selectedProject || downloadInFlight.current) {
      return;
    }
    downloadInFlight.current = true;
    setIsDownloadingProject(true);
    try {
      const headers = await createAuthHeaders();
      const response = await fetch(`/api/workflow/${selectedProject}/archive/`, {
        credentials: 'include',
        headers,
      });
      if (!response.ok) {
        let body: unknown = null;
        try {
          body = await response.json();
        } catch {
          body = null;
        }
        throw new Error(archiveFailureMessage(body, response.status));
      }
      const blob = await response.blob();
      const url = URL.createObjectURL(blob);
      const link = document.createElement('a');
      link.href = url;
      link.download = downloadNameFromDisposition(
        response.headers.get('Content-Disposition'),
        `${selectedProject}.zip`,
      );
      document.body.appendChild(link);
      link.click();
      document.body.removeChild(link);
      URL.revokeObjectURL(url);
    } catch (error) {
      toast({
        title: 'Download failed',
        description: error instanceof Error ? error.message : 'Unknown error',
        status: 'error',
        duration: 3000,
        isClosable: true,
      });
    } finally {
      downloadInFlight.current = false;
      setIsDownloadingProject(false);
    }
  }, [selectedProject, toast]);

  // Code generation (entire flow)
  const handleGenerateCode = useCallback(async () => {
    if (!selectedProject) {
      toast({
        title: "No Project Selected",
        description: "Please select a project first",
        status: "warning",
        duration: 2000,
        isClosable: true,
      });
      return false;
    }

    if (!reactFlowInstance.current) {
      toast({
        title: "Flow Not Ready",
        description: "Flow instance is not ready, please wait",
        status: "warning",
        duration: 2000,
        isClosable: true,
      });
      return false;
    }

    const currentSharedNodes = useFlowStore.getState().sharedNodes;
    if (currentSharedNodes.length === 0) {
      toast({
        title: "Empty Flow",
        description: "Please add nodes to the flow before generating code",
        status: "warning",
        duration: 3000,
        isClosable: true,
      });
      return false;
    }

    // CRITICAL: Save all nodes to database before generating code
    // This ensures newly added nodes are persisted and won't disappear
    toast({
      title: "Saving nodes...",
      description: "Ensuring all nodes are saved before code generation",
      status: "info",
      duration: 2000,
      isClosable: true,
    });

    // Save all nodes that haven't been saved yet
    // Get current nodes from ReactFlow instance (includes newly added ones)
    const currentNodes = reactFlowInstance.current?.getNodes() || currentSharedNodes;
    const saveErrors: string[] = [];
    
    for (const node of currentNodes) {
      try {
        await createNodeAPI(node as Node<CalculationNodeData>);
      } catch (error) {
        // Node might already exist, try updating instead
        try {
          await updateNodeAPI(node.id, node as Partial<Node<CalculationNodeData>>);
        } catch (updateError) {
          console.warn(`Failed to save/update node ${node.id}:`, updateError);
          saveErrors.push(node.id);
        }
      }
    }

    if (saveErrors.length > 0) {
      toast({
        title: "Save Failed",
        description: `Failed to save ${saveErrors.length} node(s) before code generation: ${saveErrors.join(', ')}`,
        status: "error",
        duration: 5000,
        isClosable: true,
      });
      return false;
    }

    // Wait a bit for all saves to complete
    await new Promise(resolve => setTimeout(resolve, 500));

    setIsGeneratingCode(true);

    // Loading status toast
    const loadingToast = toast({
      title: "Generating Code...",
      description: "Please wait while we generate the code",
      status: "loading",
      duration: null,
      isClosable: false,
    });

    try {
      if (!reactFlowInstance.current) {
        toast.close(loadingToast);
        throw new Error('Flow instance not ready');
      }

      // Get flow data for React Flow
      const flowData = reactFlowInstance.current.toObject();
      console.log('Sending flow data to API:', flowData);

      const headers = await createAuthHeaders();
      const response = await fetch(`/api/workflow/${selectedProject}/generate-code/`, {
        method: 'POST',
        credentials: 'include',
        headers: {
          ...headers,
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({
          nodes: flowData.nodes,
          edges: flowData.edges,
          project_id: selectedProject
        }),
      });

      // Close Loading Toast
      toast.close(loadingToast);

      if (!response.ok) {
        const errorData = await response.json().catch(() => ({}));
        throw new Error(`HTTP ${response.status}: ${errorData.error || 'Failed to generate code'}`);
      }

      const result = await response.json();
      console.log('Code generation result:', result);

      toast({
        title: "Code Generated Successfully! ✅",
        description: result.message || "Code has been generated and is ready to use",
        status: "success",
        duration: 5000,
        isClosable: true,
      });

      return true;
    } catch (error) {
      // Close loading toast (on error)
      toast.close(loadingToast);
      
      console.error('Code generation error:', error);
      toast({
        title: "Code Generation Failed ❌",
        description: `Failed to generate code: ${error instanceof Error ? error.message : 'Unknown error'}`,
        status: "error",
        duration: 5000,
        isClosable: true,
      });
      return false;
    } finally {
      setIsGeneratingCode(false);
    }
  }, [selectedProject, reactFlowInstance, createNodeAPI, updateNodeAPI, toast]);

  // Regenerate code and submit the workflow as a Slurm batch job on the
  // RIKEN compute cluster. Progress is surfaced by the RunStatusPanel.
  const handleRunOnClusterSubmit = useCallback(
    async ({ resourceRequests, runId, sbatch }: ClusterSubmitPayload) => {
      if (!selectedProject) return;
      setIsSubmittingCluster(true);
      try {
        const generated = await handleGenerateCode();
        if (!generated) {
          return;
        }
        await new Promise((resolve) => setTimeout(resolve, 400));
        const run = await submitWorkflowRun(
          selectedProject,
          "slurm",
          resourceRequests,
          { runId, sbatch }
        );
        setLatestRunId(run.id);
        setIsClusterModalOpen(false);
        setClusterFromRunId(null);
        toast({
          title: "Job submitted to compute cluster",
          description: `Run ${run.id.slice(0, 8)} (${run.status}). Track progress in the Runs panel.`,
          status: "success",
          duration: 5000,
          isClosable: true,
        });
      } catch (error) {
        toast({
          title: "Cluster submission failed",
          description: error instanceof Error ? error.message : "Unknown error",
          status: "error",
          duration: 6000,
          isClosable: true,
        });
      } finally {
        setIsSubmittingCluster(false);
      }
    },
    [selectedProject, handleGenerateCode, toast]
  );

  // Clean up
  useEffect(() => {
    return () => {
      if (saveTimeoutRef.current) {
        clearTimeout(saveTimeoutRef.current);
      }
      if (refreshTimeoutRef.current) {
        clearTimeout(refreshTimeoutRef.current);
      }
    };
  }, []);

  // Watch for flow refresh requests from MCP tool completions
  useEffect(() => {
    if (flowRefreshRequestedAt === 0) return;

    if (refreshTimeoutRef.current) {
      clearTimeout(refreshTimeoutRef.current);
    }

    refreshTimeoutRef.current = setTimeout(async () => {
      const requestId = flowRefreshRequestedAt;
      const projectId = localStorage.getItem(PROJECT_ID_KEY);
      const loadIsCurrent = () => refreshResultIsCurrent(
        requestId,
        useFlowStore.getState().flowRefreshRequestedAt,
        projectId || "",
        localStorage.getItem(PROJECT_ID_KEY),
      );
      if (!projectId) {
        if (releaseRefreshRequest(requestId, useFlowStore.getState().flowRefreshRequestedAt)) {
          clearFlowRefreshRequest();
          setFlowRefreshInProgress(false);
        }
        return;
      }

      if (
        useFlowStore.getState().flowRefreshFlushBeforeLoad
        && useFlowStore.getState().flowRefreshRequestedAt === requestId
      ) {
        try {
          await flushPendingSaves();
        } catch (error) {
          toast({
            title: "Could not refresh the canvas",
            description: error instanceof Error ? error.message : "Unknown error",
            status: "error",
            duration: 3000,
            isClosable: true,
          });
          if (releaseRefreshRequest(requestId, useFlowStore.getState().flowRefreshRequestedAt)) {
            clearFlowRefreshRequest();
            setFlowRefreshInProgress(false);
          }
          return;
        }
        if (!loadIsCurrent()) {
          if (releaseRefreshRequest(requestId, useFlowStore.getState().flowRefreshRequestedAt)) {
            clearFlowRefreshRequest();
            setFlowRefreshInProgress(false);
          }
          return;
        }
      }

      setFlowRefreshInProgress(true);
      try {
        const header = await createAuthHeaders();
        const response = await fetch(`/api/workflow/${projectId}/flow/`, {
          credentials: 'include',
          headers: { ...header },
        });
        if (!loadIsCurrent()) {
          return;
        }
        if (!response.ok) {
          let body: unknown = null;
          try {
            body = await response.json();
          } catch {
            body = null;
          }
          toast({
            title: "Could not refresh the canvas",
            description: refreshFailureMessage(response.status, body),
            status: "error",
            duration: 3000,
            isClosable: true,
          });
          return;
        }
        const flowData: FlowData = await response.json();
        if (!loadIsCurrent()) {
          return;
        }

        // Apply category colors (same logic as handleProjectChange)
        for (let i = 0; i < flowData.nodes.length; i++) {
          const nodeType = flowData.nodes[i].data.nodeType;
          const cat_name = typeof nodeType === 'string' ? nodeType.toLowerCase() : undefined;
          if (cat_name && uploadedNodes?.categories != null) {
            const node_color = uploadedNodes.categories[cat_name]?.color;
            if (node_color && flowData.nodes[i].data.color !== node_color) {
              flowData.nodes[i].data.color = node_color;
            }
          }
        }

        setSharedNodes(flowData.nodes as Node<CalculationNodeData>[] || []);
        setSharedEdges(flowData.edges || []);
      } catch (error) {
        if (loadIsCurrent()) {
          toast({
            title: "Could not refresh the canvas",
            description: error instanceof Error ? error.message : "Unknown error",
            status: "error",
            duration: 3000,
            isClosable: true,
          });
        }
      } finally {
        if (useFlowStore.getState().flowRefreshRequestedAt === requestId) {
          clearFlowRefreshRequest();
          setFlowRefreshInProgress(false);
        }
      }
    }, 750);

    return () => {
      if (refreshTimeoutRef.current) {
        clearTimeout(refreshTimeoutRef.current);
      }
    };
  }, [flowRefreshRequestedAt, uploadedNodes, setSharedNodes, setSharedEdges, setFlowRefreshInProgress, clearFlowRefreshRequest, toast, flushPendingSaves]);

  // ReactFlow closeMenu(onPanelClick)
  const closeMenu = useCallback(() => {
    setNodeMenuPosition(null);
    setSelectedNodeId(null);
    setEdgeMenuPosition(null);
    setSelectedEdgeId(null);
  }, []);

  // ReactFlow onPaneClick
  const onPaneClick = useCallback(() => {
    closeMenu();
  }, [closeMenu]);


  // OistWorkFlow extracted to WorkflowCanvas.tsx

  //////////////////////////////////////////////////////////////
  // homeView: Main Page
  //////////////////////////////////////////////////////////////
  return (
    <div style={{ position: 'absolute', top: 0, left: 0, right: 0, bottom: 0, overflow: 'hidden' }}>
      <SideBoxArea
        nodes={uploadedNodes}
        isLoading={isNodesLoading}
        error={error}
        onRefresh={refetchNodes}
        onNodeInfo={handleSidebarNodeInfo}
        onViewCode={handleSidebarViewCode}
        onChangeColor={handleChangeCategoryColor}
      />
        <style>
          {canvasChrome.css}
        </style>
        
        {/* Project selection UI */}
        <ProjectSelector
          projects={projects}
          selectedProject={selectedProject}
          onProjectChange={handleProjectChange}
          onProjectDelete={handleProjectDeleteStart}
          onProjectUpdate={handleProjectUpdate}
          autoSaveEnabled={autoSaveEnabled}
          isConnected={isConnected}
        />
        <WorkflowToolbar
          isIslandCodeOpen={isIslandCodeOpen}
          setIslandCodeOpen={setIslandCodeOpen}
          isConnected={isConnected}
          autoSaveEnabled={autoSaveEnabled}
          selectedProject={selectedProject}
          projects={projects}
          isGeneratingCode={isGeneratingCode}
          handleOpenJupyter={handleOpenJupyter}
          handleGenerateCode={handleGenerateCode}
          handleExportFlowJSON={handleExportFlowJSON}
          onRunOnCluster={() => setIsClusterModalOpen(true)}
          onOpenNotebookChats={() => setIsNotebookChatsOpen(true)}
          onRefreshCanvas={handleRefreshCanvas}
          isRefreshingCanvas={isRefreshingCanvas}
          onImportNotebook={handleImportNotebook}
          isImportingNotebook={isImportingNotebook}
          onOpenSimulationFiles={onSimulationOpen}
          onDownloadProject={handleDownloadProject}
          isDownloadingProject={isDownloadingProject}
        />
        <SimulationIoModal
          isOpen={isSimulationOpen}
          onClose={onSimulationClose}
          projectId={selectedProject}
          canEdit={projects.find((project) => project.id === selectedProject)?.can_edit ?? true}
        />
          
        {/* ReactFlow: Needs to be wrapped in ReactFlowProvider */}
        <WorkflowCanvasProvider
          reactFlowInstance={reactFlowInstance}
          selectedProject={selectedProject}
          autoSaveEnabled={autoSaveEnabled}
          toast={toast}
          nodeTypes={nodeTypes}
          onPaneClick={onPaneClick}
          setEdgeMenuPosition={setEdgeMenuPosition}
          setSelectedEdgeId={setSelectedEdgeId}
          createNodeAPI={createNodeAPI}
          updateNodeAPI={updateNodeAPI}
          deleteNodeAPI={deleteNodeAPI}
          createEdgeAPI={createEdgeAPI}
          deleteEdgeAPI={deleteEdgeAPI}
          debouncedSave={debouncedSave}
          uploadedNodes={uploadedNodes}
          handleRefreshNodeData={handleRefreshNodeData}
          handleNodeUpdate={handleNodeUpdate}
          canEdit={canEdit}
        />
        {isLoading && (
          <Box
            position="absolute"
            top="50%"
            left="50%"
            transform="translate(-50%, -50%)"
            bg={surface.bg}
            color={surface.text}
            p={4}
            borderRadius="md"
            boxShadow="lg"
            zIndex={1000}
          >
            <Text>Loading...</Text>
          </Box>
        )}
        
        {/* Async run status panel */}
        {selectedProject && (
          <RunStatusPanel
            workflowId={selectedProject}
            latestRunId={latestRunId}
            canEdit={projects.find((project) => project.id === selectedProject)?.can_edit ?? true}
            onResubmit={(runId) => {
              setClusterFromRunId(runId);
              setIsClusterModalOpen(true);
            }}
          />
        )}

        {/* Saved notebook agent conversations of the project */}
        <NotebookChatsModal
          isOpen={isNotebookChatsOpen}
          onClose={() => setIsNotebookChatsOpen(false)}
          projectId={selectedProject}
        />

        {/* Run-on-compute-cluster (Slurm) resource dialog */}
        <ClusterRunModal
          isOpen={isClusterModalOpen}
          onClose={() => {
            setIsClusterModalOpen(false);
            setClusterFromRunId(null);
          }}
          onSubmit={handleRunOnClusterSubmit}
          isSubmitting={isSubmittingCluster}
          workflowId={selectedProject}
          fromRunId={clusterFromRunId}
          contextResources={
            projects.find((p) => p.id === selectedProject)?.workflow_context
              ?.resource_requirements as Record<string, unknown> | undefined
          }
        />

        {/* Node menu */}
        {nodeMenuPosition && (
          <NodeMenu
            position={nodeMenuPosition}
            onDelete={handleDeleteNode}
            onView={onViewOpen}
            onEdit={onEditOpen}
            onClose={closeMenu}
          />
        )}
        
        {/* Edge menu */}
        {edgeMenuPosition && (
          <EdgeMenu
            position={edgeMenuPosition}
            onDelete={handleDeleteEdge}
            onClose={closeMenu}
          />
        )}

        {/* View Modal. An NW_Optimization node opens the study instead of
            the generic node panel. */}
        {selectedNode && isOptimizationNode(selectedNode.data) ? (
          <OptimizationStudyModal
            isOpen={isViewOpen}
            onClose={onViewClose}
            optNodeId={selectedNode.id}
            workflowId={selectedProject || undefined}
          />
        ) : (
        <Modal isOpen={isViewOpen} onClose={onViewClose} size="2xl">
          <ModalOverlay />
          <ModalContent maxW="1200px" w="90vw">
            <ModalHeader>Node Details: {/* selectedNode?.data.label */}</ModalHeader>
            <ModalCloseButton />
            <ModalBody marginTop={5}>
              <NodeDetailsContent
                nodeData={selectedNode}
                canEdit={canEdit}
                onNodeUpdate={handleNodeUpdate}
                onRefreshNodeData={handleRefreshNodeData}
                onViewCode={() => {
                  onViewClose();
                  onCodeOpen();
                }}
                convertToStrIncFloat={convertToStrIncFloat}
                workflowId={selectedProject || undefined}
              />
            </ModalBody>
            <ModalFooter>
              <Button variant="ghost" onClick={onViewClose}>Close</Button>
            </ModalFooter>
          </ModalContent>
        </Modal>
        )}

        {/* Code Editor Modal */}
        <CodeEditorModal
          isOpen={isCodeOpen}
          onClose={onCodeClose}
          identifier={codeEditorTarget.identifier}
          endpoints={codeEditorTarget.endpoints}
          title={selectedNode ? `Code: ${selectedNode.data.label}` : 'Code Editor'}
          downloadFileName={selectedNode?.data.file_name || 'code.py'}
          showExecute={false}
          language="python"
          nodeClassName={selectedNode?.data.label}
          onSaved={handleNodeCodeSaved}
        />

        {/* Project deletion confirmation dialog */}
        <DeleteConfirmDialog
          isOpen={isDeleteOpen}
          onClose={() => {
            onDeleteClose();
            setProjectToDelete(null);
          }}
          onConfirm={handleProjectDelete}
          project={projectToDelete}
          isDeleting={isDeletingProject}
        />

        <AlertDialog
          isOpen={isNodeDeleteOpen}
          leastDestructiveRef={nodeDeleteCancelRef}
          onClose={() => {
            if (!isDeletingNodes) {
              closeNodeDeleteDialog();
            }
          }}
        >
          <AlertDialogOverlay>
            <AlertDialogContent>
              <AlertDialogHeader fontSize="lg" fontWeight="bold" color="red.600">
                Delete Node{nodesPendingDelete.length === 1 ? '' : 's'}
              </AlertDialogHeader>

              <AlertDialogBody>
                <VStack spacing={3} align="stretch">
                  <Text>
                    You are about to permanently delete {nodesPendingDelete.length} node{nodesPendingDelete.length === 1 ? '' : 's'} from this workflow.
                  </Text>

                  {nodesPendingDelete.length === 1 ? (
                    <Text
                      p={3}
                      bg="red.50"
                      borderRadius="md"
                      borderLeft="4px solid"
                      borderColor="red.400"
                      fontWeight="semibold"
                      color="red.700"
                    >
                      Node Name: {nodesPendingDelete[0]?.data.instanceName || nodesPendingDelete[0]?.data.label || nodesPendingDelete[0]?.id}
                    </Text>
                  ) : (
                    <Box
                      p={3}
                      bg="red.50"
                      borderRadius="md"
                      borderLeft="4px solid"
                      borderColor="red.400"
                      color="red.700"
                    >
                      {nodesPendingDelete.map((node) => (
                        <Text key={node.id} fontWeight="semibold">
                          • {node.data.instanceName || node.data.label || node.id}
                        </Text>
                      ))}
                    </Box>
                  )}

                  <Text fontSize="sm" color="gray.600">
                    Connected edges will also be removed. This action cannot be undone.
                  </Text>
                </VStack>
              </AlertDialogBody>

              <AlertDialogFooter>
                <Button
                  ref={nodeDeleteCancelRef}
                  onClick={closeNodeDeleteDialog}
                  isDisabled={isDeletingNodes}
                >
                  Cancel
                </Button>
                <Button
                  colorScheme="red"
                  onClick={handleConfirmNodeDelete}
                  ml={3}
                  isLoading={isDeletingNodes}
                  loadingText="Deleting..."
                >
                  Delete Node{nodesPendingDelete.length === 1 ? '' : 's'}
                </Button>
              </AlertDialogFooter>
            </AlertDialogContent>
          </AlertDialogOverlay>
        </AlertDialog>
    </div>
  );
}

export default HomeView;
