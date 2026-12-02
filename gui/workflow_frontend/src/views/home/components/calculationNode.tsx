import { memo, useState, useEffect } from 'react';
import { Handle, Node, NodeProps, Position, useUpdateNodeInternals } from "@xyflow/react";
import { CalculationNodeData, ParameterField } from "../type";
import {
  Badge,
  Box,
  Flex,
  Text,
  HStack,
  VStack,
  Image,
  Spinner,
  useDisclosure,
  useToast,
  IconButton,
  Button,
  Tooltip, Icon,
  useColorMode } from "@chakra-ui/react";
import { EditIcon, DeleteIcon, ChevronDownIcon, ChevronUpIcon } from "@chakra-ui/icons";
import { FiCode, FiEdit3, FiEye, FiImage } from "react-icons/fi";
import { useTabContext } from '../../../components/tabs/TabManager';
import { openJupyterTree } from '../../../api/jupyterTenant';
import { projectFolderTreePath } from '../projectFolderPath';
import { generateHandleId } from '@/utils/handleId';
import { nodeClassName } from '../nodeClassName';
import { useRunStore, NodeFigure } from '../../../stores/runStore';
import { useFlowStore } from '../../../stores/flowStore';
import { isOptimizationNode, studyObjectives } from '../utils/studyAddress';
import NodeFiguresModal from './nodeFiguresModal';
import { readableSurface } from '../readableSurface';

interface NodeCallbacks {
  onJupyter?: (nodeId: string) => void;
  onInfo?: (nodeId: string) => void;
  onDelete?: (nodeId: string) => void;
  onNodeUpdate?: (nodeId: string, updatedData: Partial<CalculationNodeData>) => void;
}

// Figures the node emitted during the last run: count badge plus, when
// expanded, the latest figure as a click-to-enlarge thumbnail. Memoized so
// unrelated node-prop churn does not re-render the image.
const NodeFiguresSection = memo(({ figures, isExpanded, onOpen }: {
  figures: NodeFigure[];
  isExpanded: boolean;
  onOpen: () => void;
}) => {
  const latest = figures[figures.length - 1];
  return (
    <Box borderTop="1px solid #e2e8f0" px={2} py={1.5}>
      <Badge
        colorScheme="purple"
        fontSize="10px"
        variant="subtle"
        cursor="pointer"
        onClick={(e) => {
          e.stopPropagation();
          onOpen();
        }}
      >
        {figures.length} figure{figures.length > 1 ? 's' : ''}
      </Badge>
      {isExpanded && (
        <Image
          src={latest.src}
          alt="latest figure"
          maxW="100%"
          maxH="90px"
          mx="auto"
          mt={1}
          borderRadius="sm"
          cursor="pointer"
          className="nodrag"
          draggable={false}
          loading="lazy"
          onClick={(e) => {
            e.stopPropagation();
            onOpen();
          }}
        />
      )}
    </Box>
  );
});

export const CalculationNode = ({ 
  id, 
  data, 
  isConnectable, 
  selected,
  projectTenant,
  ...callbacks 
}: NodeProps<Node<CalculationNodeData>> & NodeCallbacks & { projectTenant?: string }) => {
  const schema = data.schema || { inputs: {}, outputs: {}, parameters: {} };
  const nodeIsDisabled = data.disabled === true;
  const toast = useToast();
  const { colorMode } = useColorMode();
  const surface = readableSurface(colorMode === "dark" ? "dark" : "light");

  //console.log("This is the schema data", schema);
  //console.log("Node data timestamp:", data.__timestamp || 'no timestamp');

  // Convert inputs and outputs to arrays
  const inputEntries = schema.inputs ? Object.entries(schema.inputs) : [];
  const outputEntries = schema.outputs ? Object.entries(schema.outputs) : [];

  // Use the tab system context
  const { addJupyterTab, addViewerTab } = useTabContext();

  // Combine all fields (inputs first, outputs second)
  const allFields = [
    ...inputEntries.map(([name, data]) => ({
      name,
      type: data.type || 'any',
      description: data.description,
      port_direction: 'input',
      optional: data.optional,
      fan_in: data.fan_in === true,
    })),
    ...outputEntries.map(([name, data]) => ({
      name,
      type: data.type || 'any',
      description: data.description,
      port_direction: 'output',
      optional: data.optional,
      fan_in: false,
    }))
  ];

  // Input/output parameter expansion/contraction management
  const [isParamExpand, setIsParamExpand] = useState<boolean>(data.isParamExpand ?? true);
  const updateNodeInternals = useUpdateNodeInternals();
  //const isParamExpand = data.isParamExpand || false;

  // Figures streamed for this node during the last run (per-id selectors so
  // only nodes whose run state changed re-render while a workflow runs).
  const figures = useRunStore((s) => s.figuresByNode[id]);
  const isExecuting = useRunStore((s) => s.executingNodeId === id);
  // Optimization study badges: this node has a parameter being explored, or
  // an objective on an NW_Optimization node measures one of its outputs.
  const ownParameters = (schema.parameters ?? {}) as Record<string, ParameterField | undefined>;
  const isTuned = Object.values(ownParameters).some((p) => p?.optimizable === true);
  const isTarget = useFlowStore((s) =>
    s.sharedNodes.some((n) => isOptimizationNode(n.data) && studyObjectives(n).some((o) => o.node_id === id))
  );
  const studySize = useFlowStore((s) => {
    if (!isOptimizationNode(data)) return null;
    const self = s.sharedNodes.find((n) => n.id === id);
    const explored = s.sharedNodes.reduce(
      (acc, n) => acc + Object.values(n.data.schema?.parameters ?? {}).filter((p) => p?.optimizable === true).length,
      0
    );
    return `${explored}/${studyObjectives(self).length}`;
  });
  const hasBadges = !!data.projectNodePath || isTuned || isTarget || !!studySize;
  const [isFiguresExpand, setIsFiguresExpand] = useState<boolean>(true);
  const { isOpen: isFiguresOpen, onOpen: onFiguresOpen, onClose: onFiguresClose } = useDisclosure();

  useEffect(() => {
    updateNodeInternals(id);
  }, [isParamExpand, figures?.length, isFiguresExpand, id, updateNodeInternals]);

  // Open Jupyter in a new tab
  const OpenJupyter = async (filename : string, category : string) => {
    try {
      // A project copy of the class is what this project runs
      const jupyterUrl = await openJupyterTree(
        data.projectNodePath ??
          "codes/nodes/"+category.replace('/','').toLowerCase()+"/"+filename,
        projectTenant,
      );
      
      let projectId = localStorage.getItem('projectId');
      projectId = projectId ? projectId : "";
      addJupyterTab(projectId, filename, jupyterUrl);
    } catch (err) {
      toast({
        title: "Could not open Jupyter",
        description: err instanceof Error ? err.message : "Failed to resolve the Jupyter URL",
        status: "error",
        duration: 4000,
        isClosable: true,
      });
    }
  };

  const openProjectFolder = async () => {
    const projectId = localStorage.getItem('projectId') || '';
    if (!projectId) {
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
      const jupyterUrl = await openJupyterTree(projectFolderTreePath(projectId), projectTenant);
      addJupyterTab(projectId, "Project folder", jupyterUrl);
    } catch (err) {
      toast({
        title: "Could not open the project folder",
        description: err instanceof Error ? err.message : "Failed to resolve the Jupyter URL",
        status: "error",
        duration: 4000,
        isClosable: true,
      });
    }
  };

  const normalizeViewerOutputDir = (rawOutputDir?: unknown) => {
    const fallback = 'results/viewer';

    if (typeof rawOutputDir !== 'string' || rawOutputDir.trim() === '') {
      return fallback;
    }

    let normalized = rawOutputDir.trim().replace(/\\/g, '/');

    normalized = normalized.replace(/^\.\/+/, '');
    normalized = normalized.replace(/^\/+/, '');

    const projectsMarker = 'codes/projects/';
    const markerIndex = normalized.indexOf(projectsMarker);
    if (markerIndex >= 0) {
      normalized = normalized.slice(markerIndex + projectsMarker.length);
      const parts = normalized.split('/').filter(Boolean);
      if (parts.length > 1) {
        normalized = parts.slice(1).join('/');
      }
    }

    return normalized || fallback;
  };

  const isBrainViewerNode = () => {
    // Match any brain-viewer node (marmoset or the generic TVBBrainViewerNode)
    // across whichever field carries its identity — robust to instance renames
    // and exact-string drift.
    const hay = [data.file_name, data.label, data.instanceName, data.nodeType]
      .filter(Boolean)
      .join(' ');
    return /brain[_\s]?viewer/i.test(hay);
  };

  const handleOpenBrainViewer = () => {
    const projectId = localStorage.getItem('projectId');
    if (!projectId) {
      toast({
        title: "No Project Selected",
        description: "Please select a project first",
        status: "warning",
        duration: 2500,
        isClosable: true,
      });
      return;
    }

    const configuredOutputDir = data.schema?.parameters?.output_dir?.default_value;
    const viewerOutputDir = normalizeViewerOutputDir(configuredOutputDir);
    // (A) Open the frontend-hosted viewer page, which is served by Vite so it can be framed
    // in the viewer tab. It fetches the node's connectivity_data.json via the /api/viewer/
    // route. The viewer JS lives at public/static/viewer/brain_viewer.js (kept in sync with
    // the node's io/viewer_static copy, itself synced from the upstream repo).
    // NB: pointing the tab straight at the node's own /api/viewer/.../brain_viewer.html (B)
    // is blocked by Django's `X-Frame-Options: DENY` on the iframe — so we use A.
    // Dataset-aware filename: marmoset -> connectivity_data.json, human -> human_data.json
    // (matches the node output + upstream viewer convention). Chosen by the node's species param.
    const species = data.schema?.parameters?.species?.default_value;
    const dataFile = species === 'human' ? 'human_data.json' : 'connectivity_data.json';
    const dataPath = `/api/viewer/${projectId}/${viewerOutputDir}/${dataFile}`;
    // Cache-buster so re-opening an existing viewer tab forces the iframe to reload fresh data
    const viewerUrl = `/brain-viewer.html?data=${encodeURIComponent(dataPath)}&reload=${Date.now()}`;

    const tabId = `viewer-${projectId}-${viewerOutputDir}`.replace(/[^a-zA-Z0-9_-]/g, '-');
    addViewerTab(tabId, 'Brain Viewer', viewerUrl);
  };

  return (
    <Box
      bg={surface.cardBg}
      color={surface.text}
      border="2px solid"
      borderColor={selected ? "purple.500" : surface.border}
      borderRadius="lg"
      minWidth="200px"
      maxWidth="280px"
      boxShadow={selected ? "lg" : "md"}
      _hover={{ boxShadow: "lg", borderColor: "purple.400" }}
      position="relative"
      transition="all 0.2s"
      role="group"
      opacity={nodeIsDisabled ? 0.45 : 1}
    >
      {/* header */}
      <Box 
        //bg={selected ? "purple.300" : "purple.300"}
        bg={data.color}
        color="white" 
        p={2} 
        borderTopRadius="lg"
        fontWeight="bold"
        fontSize="sm"
        transition="all 0.2s"
      >
        {/* Node name (center) */}
        <HStack justify="space-between" align="center">
          <VStack spacing={0} align="stretch" flex="1" minW={0}>
            <Text fontSize="sm" fontWeight="bold" textAlign="center" wordBreak="break-word">
              {data.instanceName || data.label || data.file_name || data.nodeType || 'Unnamed Node'}
            </Text>
            {nodeClassName(data) && (
              <Text fontSize="10px" fontWeight="normal" textAlign="center" opacity={0.9}>
                {nodeClassName(data)}
              </Text>
            )}
            {nodeIsDisabled && (
              <Text fontSize="10px" fontWeight="normal" textAlign="center">
                Disabled
              </Text>
            )}
          </VStack>
          {isExecuting && <Spinner size="xs" speed="0.8s" />}
        </HStack>
        {/* Badges on their own row, wrapping so they stay inside the node */}
        {hasBadges && (
          <Flex wrap="wrap" justify="center" gap={1} mt={1}>
            {data.projectNodePath && (
              <Tooltip label="Uses this project's own copy of the node code; the library node is unchanged" hasArrow>
                <Badge colorScheme="blue" fontSize="9px">project code</Badge>
              </Tooltip>
            )}
            {isTuned && (
              <Tooltip label="A parameter of this node is explored by the optimization study" hasArrow>
                <Badge colorScheme="yellow" fontSize="9px">tune</Badge>
              </Tooltip>
            )}
            {isTarget && (
              <Tooltip label="An objective of the optimization study measures this node" hasArrow>
                <Badge colorScheme="purple" fontSize="9px">target</Badge>
              </Tooltip>
            )}
            {studySize && (
              <Tooltip label="parameters explored / objectives" hasArrow>
                <Badge colorScheme="yellow" fontSize="9px">study {studySize}</Badge>
              </Tooltip>
            )}
          </Flex>
        )}
      </Box>
      
      {/* Button field */}
      <Box 
        bg={selected ? "purple.100" : "gray.50"}
        borderBottom="1px solid #e2e8f0"
        px={2}
        py={1}
        display="flex"
        justifyContent="center"
        opacity={0.8}
        _groupHover={{ opacity: 1 }}
        transition="all 0.2s"
      >
        <HStack spacing={1}>
          <Tooltip label="Open Jupyter" hasArrow>
            <IconButton
              aria-label="Open Jupyter"
              size="xs"
              variant="solid"
              bg="orange.400"
              color="white"
              icon={<Icon as={FiCode} boxSize={2.5} />}
              onClick={(e) => {
                e.stopPropagation();
                //callbacks.onJupyter?.(id);
                OpenJupyter(data.file_name, data.nodeType ?? 'analysis');
              }}
              _hover={{ bg: "orange.500", transform: "scale(1.1)" }}
              minW="18px"
              h="18px"
              borderRadius="sm"
              boxShadow="sm"
            />
          </Tooltip>
          <Tooltip label="Edit Code" hasArrow>
            <IconButton
              aria-label="Edit Code"
              size="xs"
              variant="solid"
              bg="blue.400"
              color="white"
              icon={<Icon as={FiEdit3} boxSize={2.5} />}
              onClick={(e) => {
                e.stopPropagation();
                // Opens the in-browser code editor (CodeEditorModal)
                callbacks.onJupyter?.(id);
              }}
              _hover={{ bg: "blue.500", transform: "scale(1.1)" }}
              minW="18px"
              h="18px"
              borderRadius="sm"
              boxShadow="sm"
            />
          </Tooltip>
          <Tooltip label="Back to this project's folder" hasArrow>
            <IconButton
              aria-label="Back to project folder"
              size="xs"
              variant="solid"
              bg="purple.400"
              color="white"
              icon={<Icon as={FiCode} boxSize={2.5} />}
              onClick={(e) => {
                e.stopPropagation();
                void openProjectFolder();
              }}
              _hover={{ bg: "purple.500", transform: "scale(1.1)" }}
              minW="18px"
              h="18px"
              borderRadius="sm"
              boxShadow="sm"
            />
          </Tooltip>
          {isBrainViewerNode() && (
            <Tooltip label="Open Brain Viewer" hasArrow>
              <IconButton
                aria-label="Open Brain Viewer"
                size="xs"
                variant="solid"
                bg="teal.400"
                color="white"
                icon={<Icon as={FiEye} boxSize={2.5} />}
                onClick={(e) => {
                  e.stopPropagation();
                  handleOpenBrainViewer();
                }}
                _hover={{ bg: "teal.500", transform: "scale(1.1)" }}
                minW="18px"
                h="18px"
                borderRadius="sm"
                boxShadow="sm"
              />
            </Tooltip>
          )}
          <Tooltip label="Edit Node" hasArrow>
            <IconButton
              aria-label="Edit Node"
              size="xs"
              variant="solid"
              bg="green.400"
              color="white"
              icon={<EditIcon boxSize={2.5} />}
              onClick={(e) => {
                e.stopPropagation();
                callbacks.onInfo?.(id);
              }}
              _hover={{ bg: "green.500", transform: "scale(1.1)" }}
              minW="18px"
              h="18px"
              borderRadius="sm"
              boxShadow="sm"
            />
          </Tooltip>
          <Tooltip label={nodeIsDisabled ? "Enable node" : "Disable node"} hasArrow>
            <Button
              aria-label={nodeIsDisabled ? "Enable node" : "Disable node"}
              size="xs"
              variant="solid"
              bg={nodeIsDisabled ? "green.400" : "gray.500"}
              color="white"
              onClick={(e) => {
                e.stopPropagation();
                e.preventDefault();
                callbacks.onNodeUpdate?.(id, { disabled: !data.disabled });
              }}
              _hover={{ bg: nodeIsDisabled ? "green.500" : "gray.600" }}
              h="18px"
              minW="18px"
              px={1}
              fontSize="9px"
              borderRadius="sm"
              boxShadow="sm"
            >
              {nodeIsDisabled ? "Enable" : "Disable"}
            </Button>
          </Tooltip>
          <Tooltip label="Delete Node" hasArrow>
            <IconButton
              aria-label="Delete Node"
              size="xs"
              variant="solid"
              bg="red.400"
              color="white"
              icon={<DeleteIcon boxSize={2.5} />}
              onClick={(e) => {
                e.stopPropagation();
                e.preventDefault();
                callbacks.onDelete?.(id);
              }}
              _hover={{ bg: "red.500", transform: "scale(1.1)" }}
              minW="18px"
              h="18px"
              borderRadius="sm"
              boxShadow="sm"
            />
          </Tooltip>
          <Tooltip label={isParamExpand ? "Collapse Ports" : "Expand Ports"} hasArrow>
            <IconButton
              aria-label="Toggle Ports"
              size="xs"
              variant="solid"
              bg="gray.400"
              color="white"
              icon={isParamExpand ? <ChevronUpIcon boxSize={2.5} /> : <ChevronDownIcon boxSize={2.5} />}
              onClick={(e) => {
                e.stopPropagation();
                const newVal = !isParamExpand;
                setIsParamExpand(newVal);
                callbacks.onNodeUpdate?.(id, { isParamExpand: newVal });
              }}
              _hover={{ bg: "gray.500", transform: "scale(1.1)" }}
              minW="18px"
              h="18px"
              borderRadius="sm"
              boxShadow="sm"
            />
          </Tooltip>
          {figures && figures.length > 0 && (
            <Tooltip label={isFiguresExpand ? "Hide Figures" : "Show Figures"} hasArrow>
              <IconButton
                aria-label="Toggle Figures"
                size="xs"
                variant="solid"
                bg="purple.400"
                color="white"
                icon={<Icon as={FiImage} boxSize={2.5} />}
                onClick={(e) => {
                  e.stopPropagation();
                  setIsFiguresExpand(!isFiguresExpand);
                }}
                _hover={{ bg: "purple.500", transform: "scale(1.1)" }}
                minW="18px"
                h="18px"
                borderRadius="sm"
                boxShadow="sm"
              />
            </Tooltip>
          )}
        </HStack>
      </Box>
      

      {/* field display - expanded */}
      {isParamExpand && (
        <Box p={0}>
          {allFields.map((field, index) => {
            const isInput = field.port_direction === 'input';
            const isOutput = field.port_direction === 'output';

            return (
              <Box
                key={`${field.port_direction}-${field.name}`}
                position="relative"
                py={1.5}
                px={3}
                borderBottom={index < allFields.length - 1 ? "1px solid #e2e8f0" : "none"}
                display="flex"
                justifyContent="space-between"
                alignItems="center"
                minHeight="12px"
                bg={isOutput ? 'green.50' : isInput ? 'blue.50' : 'gray.50'}
                _hover={{ bg: isOutput ? 'green.100' : isInput ? 'blue.100' : 'gray.100' }}
                transition="background-color 0.2s"
                height="32px"
              >
                <Text
                  fontSize="xs"
                  fontWeight="medium"
                  color={isOutput ? 'green.700' : isInput ? 'blue.700' : 'gray.700'}
                  maxWidth="150px"
                  isTruncated
                  title={field.description || field.name}
                >
                  {field.name}{ field.optional ? '' : '*' }
                </Text>

                <Badge
                  colorScheme={
                    field.type === 'int' || field.type === 'float' || field.type === 'number' ?
                      (isOutput ? 'green' : isInput ? 'blue' : 'gray') :
                    field.type === 'str' || field.type === 'string' ? 'purple' :
                    field.type === 'bool' || field.type === 'boolean' ? 'orange' :
                    field.type === 'list' || field.type === 'array' || field.type?.includes('[]') ? 'teal' :
                    field.type === 'dict' || field.type === 'object' ? 'yellow' :
                    'gray'
                  }
                  size="sm"
                  fontSize="10px"
                  variant="subtle"
                >
                  {field.type?.includes('[]') ? `${field.type}` : field.type}
                </Badge>

                {/* input handle */}
                {isInput && (
                  <Handle
                    type="target"
                    position={Position.Left}
                    id={generateHandleId(id, field.name, 'input', field.type)}
                    style={{
                      background: field.fan_in ? '#dd6b20' : '#3182ce',
                      border: '2px solid #fff',
                      width: 12,
                      height: 12,
                      left: -6,
                      top: '50%',
                      transform: 'translateY(-50%)',
                      position: 'absolute',
                      boxShadow: field.fan_in ? '0 0 0 2px #dd6b2040' : '0 0 0 2px #3182ce40',
                    }}
                    isConnectable={isConnectable}
                  />
                )}

                {/* output handle */}
                {isOutput && (
                  <Handle
                    type="source"
                    position={Position.Right}
                    id={generateHandleId(id, field.name, 'output', field.type)}
                    style={{
                      background: '#38a169',
                      border: '2px solid #fff',
                      width: 12,
                      height: 12,
                      right: -6,
                      top: '50%',
                      transform: 'translateY(-50%)',
                      position: 'absolute',
                      boxShadow: '0 0 0 2px #38a16940',
                    }}
                    isConnectable={isConnectable}
                  />
                )}
              </Box>
            );
          })}
        </Box>
      )}

      {/* field display - collapsed (handles only) */}
      {!isParamExpand && (
        <Box position="relative" minHeight="20px">
          {/* Input Handles - left side, evenly distributed */}
          {inputEntries.map(([name, data], index) => (
            <Handle
              key={`collapsed-input-${name}`}
              type="target"
              position={Position.Left}
              id={generateHandleId(id, name, 'input', data.type || 'any')}
              style={{
                background: data.fan_in === true ? '#dd6b20' : '#3182ce',
                border: '2px solid #fff',
                width: 10,
                height: 10,
                left: -5,
                top: `${((index + 1) / (inputEntries.length + 1)) * 100}%`,
                position: 'absolute',
                boxShadow: data.fan_in === true ? '0 0 0 2px #dd6b2040' : '0 0 0 2px #3182ce40',
              }}
              isConnectable={isConnectable}
            />
          ))}
          {/* Output Handles - right side, evenly distributed */}
          {outputEntries.map(([name, data], index) => (
            <Handle
              key={`collapsed-output-${name}`}
              type="source"
              position={Position.Right}
              id={generateHandleId(id, name, 'output', data.type || 'any')}
              style={{
                background: '#38a169',
                border: '2px solid #fff',
                width: 10,
                height: 10,
                right: -5,
                top: `${((index + 1) / (outputEntries.length + 1)) * 100}%`,
                position: 'absolute',
                boxShadow: '0 0 0 2px #38a16940',
              }}
              isConnectable={isConnectable}
            />
          ))}
        </Box>
      )}

      {/* Figures from the last run */}
      {figures && figures.length > 0 && (
        <NodeFiguresSection
          figures={figures}
          isExpanded={isFiguresExpand}
          onOpen={onFiguresOpen}
        />
      )}
      {isFiguresOpen && (
        <NodeFiguresModal
          isOpen={isFiguresOpen}
          onClose={onFiguresClose}
          title={data.instanceName || data.label || data.file_name || data.nodeType || 'Unnamed Node'}
          figures={figures ?? []}
        />
      )}

      {/* Debug information (displayed only during development) */}
      {process.env.NODE_ENV === 'development' && (
        <Box
          position="absolute"
          bottom="-20px"
          left="0"
          fontSize="8px"
          color="gray.500"
          bg="white"
          px={1}
          borderRadius="sm"
          border="1px solid #e2e8f0"
        >
          ID: {id}
        </Box>
      )}
    </Box>
  );
};
