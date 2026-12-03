import { useEffect, useState, useCallback, useRef, useMemo } from 'react';
import { AttributionDraft, HpcTarget, Project, Visibility } from '../type'
import { workspaceStatus } from '../workspaceStatus';
import { localRunButton } from '../clusterRunButton';
import {
  HStack,
  Box,
  VStack,
  Select,
  FormLabel,
  Badge,
  Text,
  Flex,
  IconButton,
  Tooltip,
  useToast,
  Modal,
  ModalOverlay,
  ModalContent,
  ModalHeader,
  ModalBody,
  ModalFooter,
  Textarea,
  Input,
  Button,
  RadioGroup,
  Radio,
  Stack,
  Divider,
  useDisclosure,
  useColorMode,
} from '@chakra-ui/react';
import { CheckIcon, WarningIcon, DeleteIcon, EditIcon, InfoOutlineIcon, AttachmentIcon } from '@chakra-ui/icons';
import { FiMenu, FiPlay } from 'react-icons/fi';
import { useTabContext } from '../../../components/tabs/TabManager';
import { useAuth } from '../../../auth/authContext';
import { createAuthHeaders } from '../../../api/authHeaders';
import LogViewModal, { LogEntry } from "./logViewModal";
import { runWorkflowStream } from '../../../api/workflowRunApi';
import { useRunStore } from '../../../stores/runStore';
import { WorkflowContextEditor } from '../../../components/WorkflowContextEditor';
import { AttributionEditor } from './attributionEditor';
import { AcknowledgmentModal } from './acknowledgmentModal';
import { ProjectDataUploadModal } from './ProjectDataUploadModal';
import { Select as ProjectCombobox } from 'chakra-react-select';
import {
  matchProjectFilterOption,
  toProjectOptions,
  type ProjectOption,
} from './projectFilter';

const emptyAttribution = (): AttributionDraft => ({
  doi: '',
  data_source: '',
  license: '',
  funding: '',
  contact_email: '',
  links: [],
  contributors: [],
});
import { openJupyterTree } from '../../../api/jupyterTenant';
import { readableSurface, toggleIcon } from '../readableSurface';

export const ProjectSelector = ({ 
  projects, 
  selectedProject, 
  onProjectChange, 
  onProjectDelete,
  onProjectUpdate,
  autoSaveEnabled = true,
  isConnected = true 
}: {
  projects: Project[];
  selectedProject: string | null;
  onProjectChange: (projectId: string) => void;
  onProjectDelete?: (project: Project) => void;
  onProjectUpdate?: (projectId: string, updates: Partial<Project>) => void;
  autoSaveEnabled?: boolean;
  isConnected?: boolean;
}) => {
  const toast = useToast();
  const { colorMode } = useColorMode();
  const mode = colorMode === "dark" ? "dark" : "light";
  const surface = readableSurface(mode);
  const iconColor = toggleIcon(mode);
  const { isOpen: isContextOpen, onOpen: onContextOpen, onClose: onContextClose } = useDisclosure();
  const [contextInitial, setContextInitial] = useState<Record<string, any>>({});
  const [contextDraft, setContextDraft] = useState<Record<string, any> | null>(null);
  const [isContextValid, setIsContextValid] = useState<boolean>(true);
  const [contextResetKey, setContextResetKey] = useState<number>(0);
  const [descriptionDraft, setDescriptionDraft] = useState<string>('');
  const [nameDraft, setNameDraft] = useState<string>('');
  const [visibilityDraft, setVisibilityDraft] = useState<Visibility>('private');
  const [referenceDraft, setReferenceDraft] = useState<string>('');
  const [hpcTargetDraft, setHpcTargetDraft] = useState<HpcTarget>('');
  const [attributionDraft, setAttributionDraft] = useState<AttributionDraft>(emptyAttribution());
  const [invited, setInvited] = useState<{ user_id: number; email: string; name: string }[]>([]);
  const [inviteEmail, setInviteEmail] = useState("");
  const [inviteBusy, setInviteBusy] = useState(false);
  const { isOpen: isAckOpen, onOpen: onAckOpen, onClose: onAckClose } = useDisclosure();
  const { isOpen: isUploadOpen, onOpen: onUploadOpen, onClose: onUploadClose } = useDisclosure();
  const currentProject = selectedProject
    ? projects.find((p) => p.id === selectedProject) ?? null
    : null;
  const loadInvites = useCallback(async (projectId: string) => {
    const headers = await createAuthHeaders();
    const response = await fetch(`/api/workflow/${projectId}/members/`, {
      credentials: "include",
      headers,
    });
    if (!response.ok) {
      setInvited([]);
      return;
    }
    const body = await response.json();
    setInvited(Array.isArray(body.members) ? body.members : []);
  }, []);

  const invitePerson = useCallback(async () => {
    if (!selectedProject || !inviteEmail.trim() || inviteBusy) {
      return;
    }
    setInviteBusy(true);
    try {
      const headers = await createAuthHeaders();
      const response = await fetch(`/api/workflow/${selectedProject}/members/`, {
        method: "POST",
        credentials: "include",
        headers: { ...headers, "Content-Type": "application/json" },
        body: JSON.stringify({ email: inviteEmail.trim() }),
      });
      let message = `HTTP ${response.status}`;
      try {
        const body = await response.json();
        if (typeof body.error === "string" && body.error) {
          message = body.error;
        }
      } catch {
        message = `HTTP ${response.status}`;
      }
      if (!response.ok) {
        toast({
          title: "Could not invite",
          description: message,
          status: "error",
          duration: 3000,
          isClosable: true,
        });
        return;
      }
      setInviteEmail("");
      await loadInvites(selectedProject);
    } finally {
      setInviteBusy(false);
    }
  }, [inviteBusy, inviteEmail, loadInvites, selectedProject, toast]);

  const removeInvite = useCallback(async (userId: number) => {
    if (!selectedProject) {
      return;
    }
    const headers = await createAuthHeaders();
    const response = await fetch(`/api/workflow/${selectedProject}/members/${userId}/`, {
      method: "DELETE",
      credentials: "include",
      headers,
    });
    if (!response.ok) {
      toast({
        title: "Could not remove the invite",
        status: "error",
        duration: 3000,
        isClosable: true,
      });
      return;
    }
    await loadInvites(selectedProject);
  }, [loadInvites, selectedProject, toast]);

  const projectOptions = useMemo(() => toProjectOptions(projects), [projects]);
  const selectedOption =
    projectOptions.find((option) => option.value === selectedProject) ?? null;
  // Island menu opening/closing management
  const [isIslandProjectOpen, setIslandProjectOpen] = useState(true);
  // Use the tab system context
  const { addJupyterTab } = useTabContext();
  // Log View Modal - streaming state
  const [isLogOpen, setIsLogOpen] = useState<boolean>(false);
  const [logEntries, setLogEntries] = useState<LogEntry[]>([]);
  const [isRunning, setIsRunning] = useState<boolean>(false);
  const [runStatus, setRunStatus] = useState<"idle" | "running" | "ok" | "error">("idle");
  const abortControllerRef = useRef<AbortController | null>(null);
  const { registerRunController } = useAuth();

  useEffect(() => {
    registerRunController({
      isRunning,
      abort: () => {
        abortControllerRef.current?.abort();
        abortControllerRef.current = null;
        setIsRunning(false);
        setRunStatus("idle");
      },
    });
    return () => registerRunController(null);
  }, [isRunning, registerRunController]);

  // Helper functions for API communication
  const createAuthHeadersLocal = async () => {
    return await createAuthHeaders();
  };

  const handleSaveContext = async () => {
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

    if (!isContextValid) {
      toast({
        title: "Invalid JSON",
        description: "Workflow context must be valid JSON.",
        status: "error",
        duration: 3000,
        isClosable: true,
      });
      return;
    }
    const trimmedName = nameDraft.trim();
    if (!trimmedName) {
      toast({
        title: "Name required",
        description: "Project name cannot be empty.",
        status: "error",
        duration: 3000,
        isClosable: true,
      });
      return;
    }
    const parsedContext = contextDraft ?? {};
    const descriptionPayload = descriptionDraft.trim();
    const payload: Record<string, any> = {
      name: trimmedName,
      workflow_context: parsedContext,
      description: descriptionPayload,
      reference: referenceDraft,
      hpc_target: hpcTargetDraft,
      doi: attributionDraft.doi,
      data_source: attributionDraft.data_source,
      license: attributionDraft.license,
      funding: attributionDraft.funding,
      contact_email: attributionDraft.contact_email,
      links: attributionDraft.links,
      contributors: attributionDraft.contributors,
    };
    if (currentProject?.can_change_visibility && visibilityDraft !== currentProject.visibility) {
      payload.visibility = visibilityDraft;
    }

    try {
      const headers = await createAuthHeadersLocal();
      const response = await fetch(`/api/workflow/${selectedProject}/`, {
        method: "PATCH",
        credentials: "include",
        headers: {
          ...headers,
          "Content-Type": "application/json",
        },
        body: JSON.stringify(payload),
      });

      if (!response.ok) {
        const errorData = await response.json();
        const nameError = Array.isArray(errorData?.name)
          ? errorData.name.join(' ')
          : errorData?.name;
        throw new Error(
          nameError || errorData?.error || "Failed to update workflow context"
        );
      }

      const updated: Partial<Project> = await response.json();
      onProjectUpdate?.(selectedProject, updated);
      toast({
        title: "Project Updated",
        description: "Project settings saved successfully.",
        status: "success",
        duration: 3000,
        isClosable: true,
      });
      setContextInitial(parsedContext);
      setContextDraft(parsedContext);
      if (updated.name !== undefined) {
        setNameDraft(updated.name);
      }
      if (updated.visibility) {
        setVisibilityDraft(updated.visibility);
      }
      if (updated.reference !== undefined) {
        setReferenceDraft(updated.reference);
      }
      if (updated.hpc_target !== undefined) {
        setHpcTargetDraft(updated.hpc_target);
      }
      setAttributionDraft({
        doi: updated.doi ?? '',
        data_source: updated.data_source ?? '',
        license: updated.license ?? '',
        funding: updated.funding ?? '',
        contact_email: updated.contact_email ?? '',
        links: updated.links ?? [],
        contributors: updated.contributors ?? [],
      });
      onContextClose();
    } catch (error) {
      toast({
        title: "Update Failed",
        description: error instanceof Error ? error.message : "Unknown error",
        status: "error",
        duration: 3000,
        isClosable: true,
      });
    }
  };

  const status = workspaceStatus(
    isConnected,
    currentProject?.can_edit ?? true,
    autoSaveEnabled,
  );

  // Get status badge
  const getStatusBadge = () => {
    if (status.tone === "offline") {
      return (
        <Badge colorScheme="red" size="sm" variant="subtle">
          <HStack spacing={1}>
            <WarningIcon w={2} h={2} />
            <Text fontSize="xs">{status.badge}</Text>
          </HStack>
        </Badge>
      );
    }
    if (status.tone === "view-only") {
      return (
        <Badge colorScheme="gray" size="sm" variant="subtle">
          <HStack spacing={1}>
            <InfoOutlineIcon w={2} h={2} />
            <Text fontSize="xs">{status.badge}</Text>
          </HStack>
        </Badge>
      );
    }
    if (status.tone === "auto-save") {
      return (
        <Badge colorScheme="green" size="sm" variant="subtle">
          <HStack spacing={1}>
            <CheckIcon w={2} h={2} />
            <Text fontSize="xs">{status.badge}</Text>
          </HStack>
        </Badge>
      );
    }
    return (
      <Badge colorScheme="orange" size="sm" variant="subtle">
        <HStack spacing={1}>
          <WarningIcon w={2} h={2} />
          <Text fontSize="xs">{status.badge}</Text>
        </HStack>
      </Badge>
    );
  };

  const getStatusMessage = () => status.message;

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
      let projectId = localStorage.getItem('projectId');
      projectId = projectId ? projectId : "";
      // Get project name
      const project = projects.find(p => p.id === selectedProject);
      const projectName = project?.name || selectedProject;
      // Initial capitalization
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

  // Stop a running workflow
  const handleStopWorkflow = useCallback(() => {
    abortControllerRef.current?.abort();
    abortControllerRef.current = null;
    setIsRunning(false);
    setRunStatus("idle");
    setLogEntries(prev => [...prev, { type: "info", content: "\n--- Execution cancelled by user ---\n" }]);
  }, []);

  // Track whether a "done" event was received (avoids stale closure on runStatus)
  const receivedDoneRef = useRef(false);

  // Run workflow project (SSE streaming)
  const handleRunWorkflow = useCallback(async () => {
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

    if (currentProject?.can_edit === false) {
      return;
    }

    // Prevent concurrent executions
    if (isRunning) {
      toast({
        title: "Already Running",
        description: "A workflow is already running. Stop it first.",
        status: "warning",
        duration: 2000,
        isClosable: true,
      });
      return;
    }

    // Reset state and open modal
    setLogEntries([]);
    useRunStore.getState().clearRunFigures();
    setIsRunning(true);
    setRunStatus("running");
    setIsLogOpen(true);
    receivedDoneRef.current = false;

    const controller = new AbortController();
    abortControllerRef.current = controller;

    try {
      await runWorkflowStream(
        selectedProject,
        (event) => {
          switch (event.type) {
            case "run_started":
              setLogEntries(prev => [
                ...prev,
                { type: "info", content: `Starting workflow: ${event.data.project_name}\n` },
              ]);
              break;
            case "stdout":
              setLogEntries(prev => [
                ...prev,
                { type: "stdout", content: event.data.content as string },
              ]);
              break;
            case "stderr":
              setLogEntries(prev => [
                ...prev,
                { type: "stderr", content: event.data.content as string },
              ]);
              break;
            case "execute_result":
              setLogEntries(prev => [
                ...prev,
                { type: "execute_result", content: event.data.content as string },
              ]);
              break;
            case "image": {
              const mime = (event.data.mime as string) || "image/png";
              setLogEntries(prev => [
                ...prev,
                {
                  type: "image",
                  content: event.data.content as string,
                  mime,
                },
              ]);
              useRunStore.getState().addFigure(
                (event.data.node_id as string | null) ?? null,
                { src: `data:${mime};base64,${event.data.content as string}`, mime }
              );
              break;
            }
            case "node_executing":
              useRunStore.getState().setExecutingNodeId(
                (event.data.node_id as string | null) ?? null
              );
              break;
            case "error": {
              const tb = (event.data.traceback as string[]) || [];
              const errorText = tb.length > 0
                ? tb.join("\n")
                : `${event.data.ename}: ${event.data.evalue}`;
              setLogEntries(prev => [
                ...prev,
                { type: "error", content: errorText + "\n" },
              ]);
              break;
            }
            case "done": {
              receivedDoneRef.current = true;
              const status = event.data.status as string;
              setRunStatus(status === "ok" ? "ok" : "error");
              setIsRunning(false);
              setLogEntries(prev => [
                ...prev,
                { type: "info", content: `\n--- Execution finished (${status}) ---\n` },
              ]);
              break;
            }
          }
        },
        controller.signal
      );

      // Stream ended – only update if no "done" event was received
      if (!receivedDoneRef.current) {
        setIsRunning(false);
        setRunStatus("ok");
      }
    } catch (error) {
      if ((error as Error).name === "AbortError") {
        // User cancelled – already handled in handleStopWorkflow
        return;
      }
      console.error("Error running workflow:", error);
      setIsRunning(false);
      setRunStatus("error");
      setLogEntries(prev => [
        ...prev,
        { type: "error", content: `\nConnection error: ${(error as Error).message}\n` },
      ]);
      toast({
        title: "Error",
        description: (error as Error).message || "Failed to run workflow",
        status: "error",
        duration: 3000,
        isClosable: true,
      });
    } finally {
      abortControllerRef.current = null;
      useRunStore.getState().setExecutingNodeId(null);
    }
  }, [selectedProject, currentProject, toast, isRunning]);

  const localRun = localRunButton(currentProject?.can_edit ?? true);

  return (
    <Box
      position="absolute"
      top="8px"
      left="16px"
    >
      <HStack spacing={2}>
        <IconButton
          position="absolute"
          top="16px"
          left="16px"
          zIndex={1000}
          aria-label="Open/close menu"
          icon={<FiMenu />}
          onClick={() => setIslandProjectOpen(!isIslandProjectOpen)}
          colorScheme="gray"
          bg="gray.300"
          color={iconColor}
          _hover={{ bg: 'gray.600' }}
        />
        <Tooltip
          label={localRun.label}
          isDisabled={!localRun.disabled}
          hasArrow
        >
          <Box
            as="span"
            position="absolute"
            top="16px"
            left="64px"
            zIndex={1000}
            display="inline-flex"
          >
            <IconButton
              aria-label={localRun.disabled ? localRun.label : "Execute"}
              icon={<FiPlay />}
              onClick={() => handleRunWorkflow()}
              isDisabled={localRun.disabled}
              colorScheme="gray"
              bg="pink.300"
              color={iconColor}
              _hover={{ bg: 'gray.600' }}
            />
          </Box>
        </Tooltip>
      </HStack>
      <Box
        position="absolute"
        top="0px"
        left="0px"
        p={4}
        bg={surface.bg}
        color={surface.text}
        borderRadius="md"
        boxShadow="md"
        zIndex={5}
        minWidth="320px"
        borderWidth={1}
        borderColor={surface.border}
        display={isIslandProjectOpen ? 'block' : 'none'}
      >
        <VStack spacing={3} align="stretch" width="100%">
          {/* header part */}
          <Flex justify="space-between" align="center">
            <Box marginLeft={24}>
              <FormLabel fontSize="sm" mb={0} color={surface.text} fontWeight="semibold">
                Project Workspace
              </FormLabel>
              <HStack spacing={2}>
                {getStatusBadge()}
                {currentProject && (
                  <Badge
                    colorScheme={currentProject.visibility === 'public' ? 'teal' : 'gray'}
                    size="sm"
                    variant="subtle"
                  >
                    {currentProject.visibility === 'public' ? 'Public' : 'Private'}
                  </Badge>
                )}
              </HStack>
            </Box>
          </Flex>
          
          {/* Project selection */}
          <HStack spacing={2} align="flex-start">
            <Box flex="1" minW="220px" mt={2}>
              <ProjectCombobox<ProjectOption, false>
                instanceId="project-workspace-select"
                inputId="project-workspace-select"
                aria-label="Choose a project"
                placeholder="Search projects..."
                size="sm"
                isSearchable
                isClearable={false}
                backspaceRemovesValue={false}
                options={projectOptions}
                value={selectedOption}
                onChange={(option) => onProjectChange(option ? option.value : '')}
                filterOption={matchProjectFilterOption}
                noOptionsMessage={() => 'No matching projects'}
                menuPortalTarget={typeof document === 'undefined' ? undefined : document.body}
                menuPosition="fixed"
                selectedOptionColorScheme="blue"
                focusBorderColor="blue.500"
                chakraStyles={{
                  container: (provided) => ({
                    ...provided,
                    width: '100%',
                  }),
                  control: (provided) => ({
                    ...provided,
                    bg: surface.bg,
                    color: surface.text,
                    borderColor: surface.border,
                    _hover: { borderColor: 'blue.300' },
                  }),
                  input: (provided) => ({
                    ...provided,
                    color: surface.text,
                  }),
                  placeholder: (provided) => ({
                    ...provided,
                    color: surface.muted,
                  }),
                  menu: (provided) => ({
                    ...provided,
                    bg: surface.bg,
                    color: surface.text,
                    borderColor: surface.border,
                    boxShadow: 'md',
                  }),
                  menuList: (provided) => ({
                    ...provided,
                    minWidth: '320px',
                    bg: surface.bg,
                    color: surface.text,
                    borderColor: surface.border,
                  }),
                  option: (provided) => ({
                    ...provided,
                    bg: surface.bg,
                    color: surface.text,
                    _hover: { bg: surface.hover },
                  }),
                  singleValue: (provided) => ({
                    ...provided,
                    color: surface.text,
                    overflow: 'hidden',
                    textOverflow: 'ellipsis',
                    whiteSpace: 'nowrap',
                    maxWidth: '100%',
                  }),
                }}
                styles={{
                  menuPortal: (base) => ({ ...base, zIndex: 1500 }),
                }}
                formatOptionLabel={(option, { context }) => {
                  if (context === 'value') {
                    return option.label;
                  }
                  return (
                    <Box py={0.5}>
                      <HStack spacing={2} align="center">
                        <Text fontSize="sm" color={surface.text} whiteSpace="normal">
                          {option.label}
                        </Text>
                        <Badge
                          size="sm"
                          colorScheme={option.visibility === 'public' ? 'teal' : 'gray'}
                          variant="subtle"
                          flexShrink={0}
                        >
                          {option.visibility === 'public' ? 'Public' : 'Private'}
                        </Badge>
                      </HStack>
                      {option.description ? (
                        <Text fontSize="xs" color={surface.muted} noOfLines={1}>
                          {option.description}
                        </Text>
                      ) : null}
                    </Box>
                  );
                }}
              />
            </Box>

            {selectedProject && (
              <Tooltip
                label={(() => {
                  const project = projects.find(p => p.id === selectedProject);
                  const ctx = project?.workflow_context ?? {};
                  const species = ctx.species ? `species: ${ctx.species}` : "species: -";
                  const sources = Array.isArray(ctx.metadata_sources) && ctx.metadata_sources.length > 0
                    ? `sources: ${ctx.metadata_sources.join(", ")}`
                    : "sources: -";
                  const resources = ctx.resource_requirements || {};
                  const cpus = resources.cpus !== undefined ? `cpus: ${resources.cpus}` : "cpus: -";
                  const mem = resources.memory_gb !== undefined ? `mem_gb: ${resources.memory_gb}` : "mem_gb: -";
                  return `${species} | ${sources} | ${cpus} | ${mem}`;
                })()}
                placement="top"
              >
                <IconButton
                  aria-label="Edit workflow context"
                  icon={<EditIcon />}
                  size="sm"
                  colorScheme="blue"
                  variant="outline"
                  onClick={() => {
                    const project = projects.find(p => p.id === selectedProject);
                    const context = project?.workflow_context ?? {};
                    setDescriptionDraft(project?.description ?? '');
                    setNameDraft(project?.name ?? '');
                    setContextInitial(context);
                    setContextDraft(context);
                    setIsContextValid(true);
                    setContextResetKey(prev => prev + 1);
                    setVisibilityDraft(project?.visibility ?? 'private');
                    setReferenceDraft(project?.reference ?? '');
                    setHpcTargetDraft(project?.hpc_target ?? '');
                    setAttributionDraft({
                      doi: project?.doi ?? '',
                      data_source: project?.data_source ?? '',
                      license: project?.license ?? '',
                      funding: project?.funding ?? '',
                      contact_email: project?.contact_email ?? '',
                      links: project?.links ?? [],
                      contributors: project?.contributors ?? [],
                    });
                    setInviteEmail("");
                    if (project?.can_change_visibility) {
                      void loadInvites(project.id);
                    } else {
                      setInvited([]);
                    }
                    onContextOpen();
                  }}
                  _hover={{
                    bg: "blue.50",
                    borderColor: "blue.400"
                  }}
                  marginTop={2}
                />
              </Tooltip>
            )}

            {selectedProject && (
              <Tooltip label="How to cite / Acknowledgment" placement="top">
                <IconButton
                  aria-label="How to cite / Acknowledgment"
                  icon={<InfoOutlineIcon />}
                  size="sm"
                  colorScheme="teal"
                  variant="outline"
                  onClick={onAckOpen}
                  _hover={{
                    bg: "teal.50",
                    borderColor: "teal.400"
                  }}
                  marginTop={2}
                />
              </Tooltip>
            )}

            {selectedProject && currentProject?.can_edit && (
              <Tooltip label="Upload data to project folder" placement="top">
                <IconButton
                  aria-label="Upload data to project"
                  icon={<AttachmentIcon />}
                  size="sm"
                  colorScheme="purple"
                  variant="outline"
                  onClick={onUploadOpen}
                  _hover={{
                    bg: "purple.50",
                    borderColor: "purple.400"
                  }}
                  marginTop={2}
                />
              </Tooltip>
            )}

            {selectedProject && onProjectDelete && currentProject?.can_delete && (
              <Tooltip label="Delete project" placement="top">
                <IconButton
                  aria-label="Delete project"
                  icon={<DeleteIcon />}
                  size="sm"
                  colorScheme="red"
                  variant="outline"
                  onClick={() => {
                    const project = projects.find(p => p.id === selectedProject);
                    if (project) {
                      onProjectDelete(project);
                    }
                  }}
                  _hover={{
                    bg: "red.50",
                    borderColor: "red.400"
                  }}
                  marginTop={2}
                />
              </Tooltip>
            )}
          </HStack>
          
          {/* status message */}
          {selectedProject && (
            <Text 
              fontSize="xs" 
              color={status.tone === "offline" ? "red.600" : status.tone === "view-only" ? "gray.700" : status.tone === "auto-save" ? "green.600" : "orange.600"}
              textAlign="center"
              py={1}
              px={2}
              bg={status.tone === "offline" ? "red.50" : status.tone === "view-only" ? "gray.50" : status.tone === "auto-save" ? "green.50" : "orange.50"}
              borderRadius="sm"
              borderWidth={1}
              borderColor={status.tone === "offline" ? "red.200" : status.tone === "view-only" ? "gray.200" : status.tone === "auto-save" ? "green.200" : "orange.200"}
            >
              {getStatusMessage()}
            </Text>
          )}
          
          {/* Project information (displayed only when selected) */}
          {selectedProject && (
            <Box pt={2} borderTop="1px" borderColor={surface.border}>
              <Text fontSize="xs" color={surface.muted}>
                Project ID: {selectedProject}
              </Text>
            </Box>
          )}
        </VStack>
      </Box>

      <LogViewModal
        isOpen={isLogOpen}
        onClose={() => {
          setIsLogOpen(false);
        }}
        logEntries={logEntries}
        isRunning={isRunning}
        runStatus={runStatus}
        onStop={handleStopWorkflow}
      />

      <AcknowledgmentModal
        project={currentProject}
        isOpen={isAckOpen}
        onClose={onAckClose}
      />

      <ProjectDataUploadModal
        projectId={selectedProject}
        projectName={currentProject?.name}
        isOpen={isUploadOpen}
        onClose={onUploadClose}
      />

      <Modal isOpen={isContextOpen} onClose={onContextClose} size="xl">
        <ModalOverlay />
        <ModalContent>
          <ModalHeader>Edit Project</ModalHeader>
          <ModalBody>
            <Box mb={4}>
              <FormLabel fontSize="sm">Project Name</FormLabel>
              <Input
                value={nameDraft}
                onChange={(e) => setNameDraft(e.target.value)}
                placeholder="Enter project name..."
                isDisabled={!currentProject?.can_edit}
              />
              {!currentProject?.can_edit && (
                <Text fontSize="xs" color="gray.500" mt={1}>
                  You do not have permission to rename this project.
                </Text>
              )}
            </Box>
            <Box mb={4}>
              <FormLabel fontSize="sm">Project Description</FormLabel>
              <Textarea
                value={descriptionDraft}
                onChange={(e) => setDescriptionDraft(e.target.value)}
                placeholder="Describe your workflow project..."
                isDisabled={!currentProject?.can_edit}
              />
            </Box>
            <Box mb={4}>
              <FormLabel fontSize="sm">Visibility</FormLabel>
              <RadioGroup
                value={visibilityDraft}
                onChange={(value) => setVisibilityDraft(value as Visibility)}
                isDisabled={!currentProject?.can_change_visibility}
              >
                <Stack direction="row" spacing={6}>
                  <Radio value="private">Private</Radio>
                  <Radio value="public">Public</Radio>
                </Stack>
              </RadioGroup>
              {!currentProject?.can_change_visibility && (
                <Text fontSize="xs" color="gray.500" mt={1}>
                  Only the project owner can change visibility.
                </Text>
              )}
            </Box>
            {currentProject?.can_change_visibility && (
              <Box mb={4}>
                <FormLabel fontSize="sm">Invite to this project</FormLabel>
                <HStack mb={2}>
                  <Input
                    value={inviteEmail}
                    onChange={(event) => setInviteEmail(event.target.value)}
                    placeholder="Email of a signed-in user in this space"
                    aria-label="Invite email"
                  />
                  <Button
                    onClick={() => void invitePerson()}
                    isLoading={inviteBusy}
                    isDisabled={!inviteEmail.trim()}
                  >
                    Invite
                  </Button>
                </HStack>
                {invited.length === 0 ? (
                  currentProject.visibility === "private" ? (
                    <Text fontSize="xs" color="gray.500">
                      No one else can edit this project yet.
                    </Text>
                  ) : null
                ) : (
                  <VStack align="stretch" spacing={1}>
                    {invited.map((person) => (
                      <HStack key={person.user_id} justify="space-between">
                        <Text fontSize="sm">{person.email}</Text>
                        <Button size="xs" variant="ghost" onClick={() => void removeInvite(person.user_id)}>
                          Remove
                        </Button>
                      </HStack>
                    ))}
                  </VStack>
                )}
              </Box>
            )}
            <Box mb={4}>
              <FormLabel fontSize="sm">Reference</FormLabel>
              <Textarea
                value={referenceDraft}
                onChange={(e) => setReferenceDraft(e.target.value)}
                placeholder="Papers, URLs, or other references for this workflow..."
              />
            </Box>
            <Box mb={4}>
              <FormLabel fontSize="sm">HPC Target</FormLabel>
              <Select
                value={hpcTargetDraft}
                onChange={(e) => setHpcTargetDraft(e.target.value as HpcTarget)}
              >
                <option value="">Not specified</option>
                <option value="riken">Riken</option>
                <option value="fugaku">Fugaku</option>
              </Select>
            </Box>
            <Divider my={4} />
            <Box mb={4}>
              <AttributionEditor value={attributionDraft} onChange={setAttributionDraft} />
            </Box>
            <Divider my={4} />
            <WorkflowContextEditor
              key={contextResetKey}
              initialContext={contextInitial}
              onChange={(context, rawText, isValid) => {
                setContextDraft(context);
                setIsContextValid(isValid);
              }}
            />
          </ModalBody>
          <ModalFooter>
            <Button variant="ghost" mr={3} onClick={onContextClose}>
              Cancel
            </Button>
            <Button
              colorScheme="blue"
              onClick={handleSaveContext}
              isDisabled={!nameDraft.trim() || !currentProject?.can_edit}
            >
              Save
            </Button>
          </ModalFooter>
        </ModalContent>
      </Modal>
    </Box>
  );
};
