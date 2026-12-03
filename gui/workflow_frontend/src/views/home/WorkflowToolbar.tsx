import { useEffect, useState } from 'react';
import {
  HStack,
  Box,
  Button,
  Text,
  VStack,
  Badge,
  IconButton,
  useColorMode,
} from '@chakra-ui/react';
import { ViewIcon } from '@chakra-ui/icons';
import { FiMenu } from 'react-icons/fi';
import { Project } from './type';
import { useFlowStore } from '../../stores/flowStore';
import { outlineHover, readableSurface, toggleIcon } from './readableSurface';
import { getJupyterSession, Tenant } from '../../api/jupyterTenant';
import { clusterRunButton } from './clusterRunButton';

interface WorkflowToolbarProps {
  isIslandCodeOpen: boolean;
  setIslandCodeOpen: (open: boolean) => void;
  isConnected: boolean;
  autoSaveEnabled: boolean;
  selectedProject: string | null;
  projects: Project[];
  isGeneratingCode: boolean;
  handleOpenJupyter: () => void;
  handleGenerateCode: () => void;
  handleExportFlowJSON: () => void;
  onRunOnCluster: () => void;
  onOpenNotebookChats: () => void;
  onRefreshCanvas: () => void;
  isRefreshingCanvas: boolean;
  onImportNotebook: () => void;
  isImportingNotebook: boolean;
  onOpenSimulationFiles: () => void;
  onDownloadProject: () => void;
  isDownloadingProject: boolean;
}

export const WorkflowToolbar: React.FC<WorkflowToolbarProps> = ({
  isIslandCodeOpen,
  setIslandCodeOpen,
  isConnected,
  autoSaveEnabled,
  selectedProject,
  projects,
  isGeneratingCode,
  handleOpenJupyter,
  handleGenerateCode,
  handleExportFlowJSON,
  onRunOnCluster,
  onOpenNotebookChats,
  onRefreshCanvas,
  isRefreshingCanvas,
  onImportNotebook,
  isImportingNotebook,
  onOpenSimulationFiles,
  onDownloadProject,
  isDownloadingProject,
}) => {
  // Subscribe only to the node count, not the full sharedNodes array, so the
  // toolbar does not re-render on every drag frame. Length changes only when
  // nodes are added or removed.
  const nodesCount = useFlowStore(state => state.sharedNodes.length);
  const flowRefreshRequestedAt = useFlowStore(state => state.flowRefreshRequestedAt);
  const flowRefreshInProgress = useFlowStore(state => state.flowRefreshInProgress);
  const refreshBusy = isRefreshingCanvas || flowRefreshRequestedAt > 0 || flowRefreshInProgress;
  const { colorMode } = useColorMode();
  const mode = colorMode === "dark" ? "dark" : "light";
  const surface = readableSurface(mode);
  const hover = outlineHover(mode);
  const iconColor = toggleIcon(mode);
  const [userTenant, setUserTenant] = useState<Tenant | null>(null);
  useEffect(() => {
    let cancelled = false;
    getJupyterSession()
      .then((session) => {
        if (!cancelled) {
          setUserTenant(session.tenant);
        }
      })
      .catch(() => {
        if (!cancelled) {
          setUserTenant(null);
        }
      });
    return () => {
      cancelled = true;
    };
  }, []);
  const clusterButton = clusterRunButton({
    canEdit: projects.find((project) => project.id === selectedProject)?.can_edit ?? true,
    userTenant,
    hasProject: Boolean(selectedProject),
    nodeCount: nodesCount,
  });
  return (
    <>
      <IconButton
        position="absolute"
        top="16px"
        right="16px"
        zIndex={1000}
        aria-label="Open/close menu"
        icon={<FiMenu />}
        onClick={() => setIslandCodeOpen(!isIslandCodeOpen)}
        colorScheme="gray"
        bg="gray.300"
        color={iconColor}
        _hover={{ bg: 'gray.600' }}
      />
      {/* explanation */}
      <Box
        position="absolute"
        top="10px"
        right="10px"
        display={isIslandCodeOpen ? 'block' : 'none'}
        p={4}
        bg={surface.bg}
        color={surface.text}
        borderRadius="lg"
        boxShadow="lg"
        maxWidth="340px"
        zIndex={5}
        borderWidth={1}
        borderColor={surface.border}
      >
        <VStack spacing={4} align="stretch">
          {/* header */}
          <Box paddingRight={12}>
            <HStack justify="space-between" align="center">
              <Text fontWeight="bold" fontSize="md" color={surface.text}>
                🔬 Flow Designer
              </Text>
              {isConnected ? (
                <Badge colorScheme="green" size="sm" variant="subtle">
                  Online
                </Badge>
              ) : (
                <Badge colorScheme="red" size="sm" variant="subtle">
                  Offline
                </Badge>
              )}
            </HStack>
          </Box>
          {/* Explanatory text */}
          <Box>
            <Text fontSize="sm" color={surface.muted} lineHeight="1.4">
              Drag nodes from the left panel to build mathematical workflows. Connect outputs to inputs to create calculations.
            </Text>
          </Box>

          {/* Tips & Status */}
          <Box>
            <Text fontSize="xs" color={surface.tip} mb={1}>
              💡 Tips: Click edges to delete • Press Delete key for selected items
            </Text>
            {!autoSaveEnabled && (
              <Text fontSize="xs" color={surface.warning}>
                ⚠️ Auto-save disabled
              </Text>
            )}
          </Box>

          {/* Action Buttons */}
          <VStack spacing={2} align="stretch">
            <Button
              leftIcon={<ViewIcon />}
              colorScheme="purple"
              variant="outline"
              size="sm"
              onClick={handleOpenJupyter}
              isDisabled={!selectedProject}
              _hover={{ bg: hover.jupyter, transform: "translateY(-1px)" }}
              _disabled={{
                opacity: 0.4,
                cursor: "not-allowed"
              }}
              transition="all 0.2s"
            >
              {selectedProject ? "🚀 Open JupyterLab Tab" : "Select Project First"}
            </Button>
            <Text fontSize="xs" color="gray.600" lineHeight="1.4">
              The canvas and the notebook are two views of the same workflow. Generating code writes the canvas edits into the notebook.
            </Text>

            <Button
              colorScheme="purple"
              variant="outline"
              size="sm"
              onClick={onOpenNotebookChats}
              isDisabled={!selectedProject}
              _hover={{ bg: hover.jupyter, transform: "translateY(-1px)" }}
              _disabled={{
                opacity: 0.4,
                cursor: "not-allowed"
              }}
              transition="all 0.2s"
            >
              {selectedProject ? "💬 Notebook chats" : "Select Project First"}
            </Button>

            <Button
              colorScheme="blue"
              variant="solid"
              size="sm"
              onClick={handleGenerateCode}
              isDisabled={!selectedProject || nodesCount === 0}
              isLoading={isGeneratingCode}
              loadingText="Generating..."
              _hover={{ bg: "blue.600", transform: "translateY(-1px)" }}
              _disabled={{
                opacity: 0.4,
                cursor: "not-allowed"
              }}
              transition="all 0.2s"
            >
              {!selectedProject ? "Select Project First" :
              nodesCount === 0 ? "Add Nodes to Generate" :
              "📝 Generate Code"}
            </Button>

            <Button
              colorScheme="teal"
              variant="solid"
              size="sm"
              onClick={onRunOnCluster}
              isDisabled={clusterButton.disabled}
              _hover={{ bg: "teal.600", transform: "translateY(-1px)" }}
              _disabled={{
                opacity: 0.4,
                cursor: "not-allowed"
              }}
              transition="all 0.2s"
            >
              {clusterButton.label}
            </Button>

            <Button
              colorScheme="green"
              variant="outline"
              size="sm"
              onClick={handleExportFlowJSON}
              isDisabled={!selectedProject || nodesCount === 0}
              _hover={{ bg: hover.export, transform: "translateY(-1px)" }}
              _disabled={{
                opacity: 0.4,
                cursor: "not-allowed"
              }}
              transition="all 0.2s"
            >
              {nodesCount === 0 ? "No Flow to Export" : "📋 Export Flow JSON"}
            </Button>

            <Button
              colorScheme="gray"
              variant="outline"
              size="sm"
              onClick={onImportNotebook}
              isDisabled={!selectedProject || isImportingNotebook}
              isLoading={isImportingNotebook}
              loadingText="Reading notebook..."
              _disabled={{
                opacity: 0.4,
                cursor: "not-allowed"
              }}
            >
              Notebook to canvas
            </Button>

            <Button
              colorScheme="gray"
              variant="outline"
              size="sm"
              onClick={onRefreshCanvas}
              isDisabled={!selectedProject || refreshBusy}
              isLoading={refreshBusy}
              loadingText="Refreshing..."
              _disabled={{
                opacity: 0.4,
                cursor: "not-allowed"
              }}
            >
              Refresh canvas
            </Button>

            <Button
              colorScheme="gray"
              variant="outline"
              size="sm"
              onClick={onOpenSimulationFiles}
              isDisabled={!selectedProject}
              _disabled={{
                opacity: 0.4,
                cursor: "not-allowed"
              }}
            >
              Simulation files
            </Button>

            <Button
              colorScheme="gray"
              variant="outline"
              size="sm"
              onClick={onDownloadProject}
              isDisabled={!selectedProject || isDownloadingProject}
              isLoading={isDownloadingProject}
              loadingText="Downloading..."
              _disabled={{
                opacity: 0.4,
                cursor: "not-allowed"
              }}
            >
              Download project
            </Button>

            {selectedProject && (
              <Text fontSize="xs" color={surface.muted} textAlign="center">
                Project: {projects.find(p => p.id === selectedProject)?.name || 'Unknown'}
              </Text>
            )}
          </VStack>
        </VStack>
      </Box>
    </>
  );
};

export default WorkflowToolbar;
