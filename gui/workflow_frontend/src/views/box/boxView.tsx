import KeywordSearch from '@/shared/keyWordSearch/keyWordSearch';
import {
  VStack,
  Box,
  Text,
  SimpleGrid,
  Icon,
  Heading,
  Divider,
  Spinner,
  Alert,
  AlertIcon,
  IconButton,
  HStack,
  useToast,
  Modal,
  ModalOverlay,
  ModalContent,
  ModalHeader,
  ModalBody,
  ModalFooter,
  ModalCloseButton,
  Input,
  Button,
  useDisclosure,
  AlertDialog,
  AlertDialogOverlay,
  AlertDialogContent,
  AlertDialogHeader,
  AlertDialogBody,
  AlertDialogFooter,
  Tooltip,
  Collapse,
  Badge,
  useColorModeValue,
  ButtonGroup,
} from '@chakra-ui/react';
import { useEffect, useState, useRef, useCallback } from 'react';
import { IconType } from 'react-icons';
import { FiBox, FiCopy, FiTrash2, FiEdit2, FiEdit3, FiCode, FiRefreshCw, FiChevronDown, FiChevronRight, FiMenu, FiBookOpen } from 'react-icons/fi'; // Use as default icon
import { SchemaFields } from '../home/type';
import { createAuthHeaders } from '../../api/authHeaders';
import { openJupyterTree } from '../../api/jupyterTenant';
import { useTabContext } from '../../components/tabs/TabManager';
import { useNodeCatalog } from '../home/nodeCatalog/NodeCatalogContext';
import {
  countPaletteByScope,
  filterPaletteNodes,
  isPaletteNodeDroppable,
  type PaletteScope,
} from './paletteFilter';

interface SidebarProps {
  nodes: UploadedNodesResponse | null;
  isLoading?: boolean;
  error?: string;
  onRefresh?: () => Promise<void>;
  onNodeInfo?: (node: BackendNodeType) => void;
  onViewCode?: (node: BackendNodeType) => void;
  onChangeColor?: (category: string, color: string) => void;
}

// Defined according to the backend response type
interface UploadedNodesResponse {
  categories: any;
  nodes: BackendNodeType[];
  total_files: number;
  total_nodes: number;
  is_node_reviewer?: boolean;
  tenant?: string;
}

interface BackendNodeType {
  id: string;
  type: string;
  label: string;
  description: string;
  category: string;
  category_key?: string;
  file_id: string;
  class_name: string;
  file_name: string;
  schema: SchemaFields;
  color: string;
  parse_ok?: boolean;
  draggable?: boolean;
  status?: string;
  review_status?: string;
  tenant?: string;
  can_submit?: boolean;
  can_publish?: boolean;
  can_unpublish?: boolean;
  is_owner?: boolean;
}

interface NodeTypeWithIcon extends Omit<BackendNodeType, 'icon'> {
  icon: IconType;
}

const SideBoxArea: React.FC<SidebarProps> = ({ nodes, isLoading = false, error, onRefresh, onNodeInfo, onViewCode, onChangeColor }) => {
  const [searchResult, setSearchResult] = useState<string>('');
  const [scope, setScope] = useState<PaletteScope>('all');
  const [filteredNodes, setFilteredNodes] = useState<NodeTypeWithIcon[]>([]);
  const [isDeleting, setIsDeleting] = useState<string | null>(null);
  const [isCopying, setIsCopying] = useState<string | null>(null);
  const [copyFileName, setCopyFileName] = useState<string>('');
  const [nodeToAction, setNodeToAction] = useState<NodeTypeWithIcon | null>(null);
  const [isSyncing, setIsSyncing] = useState<boolean>(false);
  const [isRefreshing, setIsRefreshing] = useState<boolean>(false);
  const governanceBusy = useRef(new Set<string>());
  const [isColorUpdating, setIsColorUpdating] = useState<boolean>(false);
  const [collapsedCategories, setCollapsedCategories] = useState<Record<string, boolean>>({});
  const toast = useToast();

  const [categoryColors, setCategoryColors] = useState<Record<string, string>>({});
  const [categoryColorKey, setCategoryColorKey] = useState('');
  const [categoryColorValue, setCategoryColorValue] = useState('');

  // Side menu opening/closing management
  const [isSideExpand, setIsSideExpand] = useState<boolean>(true);

  // Dialog management
  const { isOpen: isCopyModalOpen, onOpen: onCopyModalOpen, onClose: onCopyModalClose } = useDisclosure();
  const { isOpen: isDeleteAlertOpen, onOpen: onDeleteAlertOpen, onClose: onDeleteAlertClose } = useDisclosure();
  const cancelRef = useRef<HTMLButtonElement>(null);

  // Use the tab system context
  const { addJupyterTab } = useTabContext();
  const { open: openNodeCatalog } = useNodeCatalog();

  const bg = useColorModeValue('white', 'gray.800');
  const panelBg = useColorModeValue('#f7f7f8', 'gray.900');
  const borderColor = useColorModeValue('#e5e5e5', 'gray.700');
  const textColor = useColorModeValue('#1a1a1a', 'white');
  const subtextColor = useColorModeValue('gray.500', 'gray.400');
  const hoverBg = useColorModeValue('#f5f5f5', 'gray.700');
  const inputBg = useColorModeValue('white', 'gray.700');
  const inputBorder = useColorModeValue('#e5e5e5', 'gray.600');
  // gray.750 does not exist — map to gray.700 (dark) / #ebebeb (light)
  const categoryHeaderBg = useColorModeValue('#ebebeb', 'gray.700');
  const nodeCardBg = useColorModeValue('white', 'gray.800');
  const nodeCardBorder = useColorModeValue('#e5e5e5', 'gray.700');
  const nodeHeaderBg = useColorModeValue('#f5f5f5', 'gray.700');
  const nodeHeaderBorder = useColorModeValue('#e5e5e5', 'gray.100');
  const tooltipBg = useColorModeValue('gray.700', 'gray.800');
  const menuButtonBg = useColorModeValue('gray.200', 'gray.200');

  //console.log("side box area", filteredNodes)

  useEffect(() => {
    if (nodes && nodes.nodes) {
      initCategoryColors();
      const filtered = filterPaletteNodes(nodes.nodes, {
        scope,
        query: searchResult,
      });
      setFilteredNodes(filtered.map((node) => ({ ...node, icon: FiBox })));
    } else {
      setFilteredNodes([]);
    }
  }, [nodes, scope, searchResult]);

  // Getting values from the color picker and updating the state
  const handleColorChange = async (selectedCategory: string, colorValue: string) => {
    if (!nodes?.categories?.[selectedCategory]) {
      return;
    }

    setCategoryColors(prevCategoryColors => ({
      ...prevCategoryColors,
      [selectedCategory]: colorValue,
    }));
    setCategoryColorKey(selectedCategory);
    setCategoryColorValue(colorValue);

    const updated = await updateCategoryColorAPI(selectedCategory, colorValue);
    if (updated) {
      onChangeColor?.(selectedCategory, colorValue);
    }
  };

  // Initialize category colors
  const initCategoryColors = () => {
    if(nodes?.categories){
      const initialColors: Record<string, string> = {};
      for (const key in nodes.categories) {
        initialColors[key] = nodes.categories[key].color;
      }
      setCategoryColors(initialColors);
    }
  };

  const handleSearch = useCallback((keyword: string) => {
    setSearchResult(keyword);
  }, []);

  const paletteScopes: PaletteScope[] = ['all', 'mine', 'shared'];
  const scopeButtonRefs = useRef<Record<PaletteScope, HTMLButtonElement | null>>({
    all: null,
    mine: null,
    shared: null,
  });

  const selectPaletteScope = (next: PaletteScope) => {
    setScope(next);
    scopeButtonRefs.current[next]?.focus();
  };

  const handleScopeKeyDown = (
    event: React.KeyboardEvent<HTMLButtonElement>,
    current: PaletteScope
  ) => {
    const idx = paletteScopes.indexOf(current);
    if (event.key === 'ArrowRight' || event.key === 'ArrowDown') {
      event.preventDefault();
      selectPaletteScope(paletteScopes[(idx + 1) % paletteScopes.length]);
      return;
    }
    if (event.key === 'ArrowLeft' || event.key === 'ArrowUp') {
      event.preventDefault();
      selectPaletteScope(
        paletteScopes[(idx - 1 + paletteScopes.length) % paletteScopes.length]
      );
      return;
    }
    if (event.key === ' ' || event.key === 'Enter') {
      event.preventDefault();
      selectPaletteScope(current);
    }
  };

  const handleRefreshList = async () => {
    if (!onRefresh) {
      return;
    }
    setIsRefreshing(true);
    try {
      await onRefresh();
    } finally {
      setIsRefreshing(false);
    }
  };

  const paletteCounts = countPaletteByScope(nodes?.nodes ?? []);

  const onDragStart = (event: React.DragEvent, node: NodeTypeWithIcon, categoryColors: {}) => {
    // Include detailed backend information in drag data
    const dragData = {
      id: node.id,
      type: node.type,
      label: node.label,
      file_id: node.file_id,
      class_name: node.class_name,
      file_name: node.file_name,
      schema: node.schema,
      description: node.description,
      parse_ok: node.parse_ok,
      draggable: node.draggable,
      color: categoryColors[node.category.toLocaleLowerCase().replace("/","")],
    };

    event.dataTransfer.setData('application/reactflow', node.type);
    event.dataTransfer.setData('application/nodedata', JSON.stringify(dragData));
    event.dataTransfer.effectAllowed = 'move';
  };

  // Opens a delete confirmation dialog
  const openDeleteDialog = (node: NodeTypeWithIcon) => {
    if (!node.file_id) {
      toast({
        title: "Error",
        description: "No file ID available for deletion",
        status: "error",
        duration: 3000,
        isClosable: true,
      });
      return;
    }

    setNodeToAction(node);
    onDeleteAlertOpen();
  };

  // Delete execution on node list
  const handleDeleteNode = async () => {
    if (!nodeToAction) return;

    setIsDeleting(nodeToAction.file_id);

    try {
      const headers = await createAuthHeaders();
      const response = await fetch(`/api/box/files/${nodeToAction.file_id}/`, {
        method: 'DELETE',
        credentials: 'include',
        headers: {
          ...headers,
        },
      });

      if (response.ok) {
        toast({
          title: "Deleted",
          description: `Node "${nodeToAction.label}" deleted successfully`,
          status: "success",
          duration: 3000,
          isClosable: true,
        });

        onDeleteAlertClose();
        // Refresh the nodes list
        if (onRefresh) {
          await onRefresh();
        }
      } else {
        const errorData = await response.json();
        throw new Error(errorData.error || 'Failed to delete node');
      }
    } catch (error) {
      console.error('Error deleting node:', error);
      toast({
        title: "Error",
        description: `Failed to delete node: ${error instanceof Error ? error.message : 'Unknown error'}`,
        status: "error",
        duration: 5000,
        isClosable: true,
      });
    } finally {
      setIsDeleting(null);
    }
  };

  // Node data synchronization
  const handleSyncNodes = async () => {
    setIsSyncing(true);

    try {
      const headers = await createAuthHeaders();
      const response = await fetch('/api/box/sync/', {
        method: 'POST',
        credentials: 'include',
        headers: {
          ...headers,
        },
      });

      if (response.ok) {
        const result = await response.json();
        const added = result.added ?? 0;
        const skipped = result.skipped ?? 0;
        const errors = result.errors ?? 0;
        const firstError = result.files?.errors?.[0];
        const firstErrorText =
          firstError?.error || firstError?.filename || "Unknown sync error";
        toast({
          title: errors > 0 ? "Sync finished with errors" : "Sync Completed",
          description:
            errors > 0
              ? `Added ${added}, skipped ${skipped}, errors ${errors}. ${firstErrorText}`
              : `Added ${added}, skipped ${skipped}, errors ${errors}.`,
          status: errors > 0 ? "error" : "success",
          duration: 4000,
          isClosable: true,
        });

        // Refresh the nodes list after sync
        if (onRefresh) {
          await onRefresh();
        }
      } else {
        const errorData = await response.json();
        throw new Error(errorData.error || 'Failed to sync node data');
      }
    } catch (error) {
      console.error('Sync error:', error);
      toast({
        title: "Sync Failed",
        description: `Failed to sync node data: ${error instanceof Error ? error.message : 'Unknown error'}`,
        status: "error",
        duration: 5000,
        isClosable: true,
      });
    } finally {
      setIsSyncing(false);
    }
  };

  // Update category color
  const updateCategoryColorAPI = async (categoryName: string, categoryColor: string): Promise<boolean> => {
    if (!categoryName || !categoryColor) {
      console.log('Skipping category color update API call:', { categoryName, categoryColor });
      return false;
    }

    // Send category color updates to the server
    console.log('Updating category color via API:', { categoryName, categoryColor });

    try {
      const headers = await createAuthHeaders();
      const requestBody = {
        category: categoryName,
        color: categoryColor,
      };

      console.log('Update request body:', requestBody);

      const response = await fetch(`/api/box/categories/`, {
        method: 'POST',
        credentials: 'include',
        headers: {
          ...headers,
          'Content-Type': 'application/json',
        },
        body: JSON.stringify(requestBody),
      });

      const responseData = await response.json();
      console.log('Update category color response:', responseData);

      if (!response.ok) {
        setIsColorUpdating(false);
        throw new Error(`HTTP ${response.status}: ${responseData.error || 'Failed to update category color'}`);
      }

      setIsColorUpdating(true);
      return true;
    } catch (error) {
      console.error('Error updating category color:', error);
      setIsColorUpdating(false);
      toast({
        title: "Save Error",
        description: `Failed to update category color: ${error instanceof Error ? error.message : 'Unknown error'}`,
        status: "error",
        duration: 2000,
        isClosable: true,
      });
      return false;
    }
  };

  const postNodeGovernance = async (
    fileId: string,
    action: "submit" | "approve" | "reject" | "publish" | "unpublish",
  ): Promise<boolean> => {
    if (!fileId || governanceBusy.current.has(fileId)) {
      return false;
    }
    governanceBusy.current.add(fileId);
    try {
      const headers = await createAuthHeaders();
      const response = await fetch(`/api/box/files/${fileId}/${action}/`, {
        method: "POST",
        credentials: "include",
        headers,
        body: JSON.stringify({}),
      });
      if (!response.ok) {
        const err = await response.json().catch(() => ({}));
        throw new Error(err.error || `HTTP ${response.status}`);
      }
      await onRefresh?.();
      return true;
    } finally {
      governanceBusy.current.delete(fileId);
    }
  };

  const reviewColor = (reviewStatus?: string) => {
    if (reviewStatus === "reviewed") return "green";
    if (reviewStatus === "in_review") return "orange";
    return "gray";
  };

  const reviewLabel = (reviewStatus?: string) => {
    if (reviewStatus === "in_review") return "in review";
    if (reviewStatus === "reviewed") return "reviewed";
    return "unreviewed";
  };

  // Open copy dialog
  const openCopyDialog = (node: NodeTypeWithIcon) => {
    if (!node.file_name) {
      toast({
        title: "Error",
        description: "No file name available for copying",
        status: "error",
        duration: 3000,
        isClosable: true,
      });
      return;
    }

    setNodeToAction(node);
    const baseName = (node.class_name || node.label || node.file_name.replace(/\.py$/, "")).replace(
      /[^A-Za-z0-9_]/g,
      ""
    );
    setCopyFileName(`${baseName}Copy`);
    onCopyModalOpen();
  };

  // Copy execution
  const handleCopyNode = async () => {
    const nextName = copyFileName.trim().replace(/\.py$/, "");
    if (!nodeToAction || !nextName) {
      toast({
        title: "Error",
        description: "File name is required",
        status: "error",
        duration: 3000,
        isClosable: true,
      });
      return;
    }
    if (!/^[A-Za-z][A-Za-z0-9_]*$/.test(nextName)) {
      toast({
        title: "Error",
        description: "Use a valid Python class name, starting with a letter.",
        status: "error",
        duration: 3000,
        isClosable: true,
      });
      return;
    }

    setIsCopying(nodeToAction.file_id);

    try {
      const headers = await createAuthHeaders();
      const requestBody = {
        source_filename: nodeToAction.file_name,
        target_filename: copyFileName.trim().replace(/\.py$/, "")
      };

      console.log('Copy request details:', {
        url: '/api/box/copy/',
        method: 'POST',
        body: requestBody,
      });

      const response = await fetch('/api/box/copy/', {
        method: 'POST',
        credentials: 'include',
        headers: {
          ...headers,
          'Content-Type': 'application/json',
        },
        body: JSON.stringify(requestBody),
      });

      console.log('Copy response status:', response.status);

      if (response.ok) {
        const responseData = await response.json();
        toast({
          title: "Copied",
          description: `Node "${nodeToAction.label}" copied as "${copyFileName}"`,
          status: "success",
          duration: 3000,
          isClosable: true,
        });

        console.log('Copy response data:', responseData);
        onCopyModalClose();
        // Refresh the nodes list to show the new copied node
        if (onRefresh) {
          await onRefresh();
        }
      } else {
        let errorData;
        const contentType = response.headers.get('content-type');

        if (contentType && contentType.includes('application/json')) {
          errorData = await response.json();
          console.error('Copy error (JSON):', errorData);
        } else {
          const textData = await response.text();
          console.error('Copy error (Text):', textData);
          errorData = { error: `HTTP ${response.status}: ${textData || 'Failed to copy node'}` };
        }

        throw new Error(errorData.error || `HTTP ${response.status}: Failed to copy node`);
      }
    } catch (error) {
      console.error('Error copying node:', error);
      toast({
        title: "Error",
        description: `Failed to copy node: ${error instanceof Error ? error.message : 'Unknown error'}`,
        status: "error",
        duration: 5000,
        isClosable: true,
      });
    } finally {
      setIsCopying(null);
    }
  };

  const nodesByCategory = filteredNodes.reduce((acc, node) => {
    if (!acc[node.category]) {
      acc[node.category] = [];
    }
    acc[node.category].push(node);
    return acc;
  }, {} as Record<string, NodeTypeWithIcon[]>);

  // A function to toggle the collapsed state of a category
  const toggleCategory = (category: string) => {
    setCollapsedCategories(prev => ({
      ...prev,
      [category]: !prev[category]
    }));
  };

  // Function to expand/collapse all categories
  const toggleAllCategories = (collapsed: boolean) => {
    const newState = Object.keys(nodesByCategory).reduce((acc, category) => {
      acc[category] = collapsed;
      return acc;
    }, {} as Record<string, boolean>);
    setCollapsedCategories(newState);
  };

  // Open Jupyter in a new tab
  const OpenJupyter = async (filename : string, category : string) => {
    const chkPy = filename.includes(".py");
    if (!chkPy) {
      filename += ".py";
    }
    try {
      const jupyterUrl = await openJupyterTree(
        "codes/nodes/"+category.replace('/','').toLowerCase()+"/"+filename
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

  return (
    <Box
        position="absolute"
        top="268px"
        left="8px"
        bottom={0}
    >
      <IconButton
        position="absolute"
        top="12px"
        left="32px"
        zIndex={1000}
        aria-label="メニュー開閉"
        icon={<FiMenu />}
        onClick={() => setIsSideExpand(!isSideExpand)}
        colorScheme="gray"
        bg={menuButtonBg}
        _hover={{ bg: hoverBg }}
      />
      <Box
        position="absolute"
        left={0}
        top="8px"
        bottom="16px"
        width="320px"
        marginLeft="16px"
        // The width changes depending on isOpen. Smooth transition
        // width={isSideExpand ? '320px' : '8px'}
        display={isSideExpand ? 'block' : 'none'}
        transition="width 200ms ease"
        bg={panelBg}
        color={textColor}
        borderRight="1px solid"
        borderColor={borderColor}
        zIndex={10}
        flex="1"
        flexDirection="column"
      >
        <Box
          p={4}
          overflowY="auto"
          height="100%"
          css={{
            '&::-webkit-scrollbar': {
              width: '8px',
            },
            '&::-webkit-scrollbar-track': {
              width: '8px',
              background: '#2D3748',
              borderRadius: '4px',
            },
            '&::-webkit-scrollbar-thumb': {
              background: '#4A5568',
              borderRadius: '4px',
            },
            '&::-webkit-scrollbar-thumb:hover': {
              background: '#718096',
            },
          }}
        >
          <VStack spacing={6} align="stretch">
            <Box position="sticky" top={0} bg={panelBg} pb={2} zIndex={1}>
              <Box
                display="flex"
                alignItems="center"
                justifyContent="space-between"
                flexWrap="wrap"
                gap={2}
                mb={4}
                pl="56px"
                pb={2}
              >
                {nodes && (
                  <Text fontSize="xs" color={subtextColor}>
                    {nodes.total_nodes} nodes from {nodes.total_files} files
                  </Text>
                )}
                <HStack spacing={1} flexShrink={0}>
                    <Tooltip
                      label="Node catalog — name, category, ports, description"
                      hasArrow
                      placement="bottom"
                      bg={tooltipBg}
                      color="white"
                      fontSize="sm"
                    >
                      <IconButton
                        aria-label="Open node catalog"
                        icon={<Icon as={FiBookOpen} />}
                        size="sm"
                        colorScheme="blue"
                        variant="ghost"
                        onClick={() => openNodeCatalog()}
                      />
                    </Tooltip>
                    <Tooltip
                      label="Refresh node list"
                      hasArrow
                      placement="bottom"
                      bg={tooltipBg}
                      color="white"
                      fontSize="sm"
                    >
                      <IconButton
                        aria-label="Refresh node list"
                        icon={<Icon as={FiRefreshCw} />}
                        size="sm"
                        colorScheme="blue"
                        variant="ghost"
                        isLoading={isRefreshing}
                        onClick={() => { void handleRefreshList(); }}
                        isDisabled={isRefreshing || isSyncing}
                      />
                    </Tooltip>
                    <Tooltip
                      label="Any signed-in user can scan this space's node folders, add new files, and update changed ones. Private owner nodes stay private."
                      hasArrow
                      placement="bottom"
                      bg={tooltipBg}
                      color="white"
                      fontSize="sm"
                    >
                      <Button
                        aria-label="Sync from disk"
                        size="xs"
                        variant="outline"
                        isLoading={isSyncing}
                        onClick={() => { void handleSyncNodes(); }}
                        isDisabled={isRefreshing || isSyncing}
                      >
                        Sync from disk
                      </Button>
                    </Tooltip>
                </HStack>
              </Box>
              <KeywordSearch
                onSearch={handleSearch}
                placeholder="Search nodes..."
                size="md"
                width="100%"
                live
              />
              <Text fontSize="xs" color={subtextColor} mt={2} lineHeight="short">
                Tags: unreviewed = new or edited, not submitted; in review =
                owner submitted, a reviewer can approve or reject; reviewed = a
                reviewer approved the current code; open = visible to other
                users in the same space. Editing code resets review to
                unreviewed.
              </Text>
              <ButtonGroup
                isAttached
                size="xs"
                mt={2}
                width="100%"
                role="radiogroup"
                aria-label="Filter nodes by owner"
              >
                <Button
                  flex={1}
                  role="radio"
                  aria-checked={scope === 'all'}
                  tabIndex={scope === 'all' ? 0 : -1}
                  ref={(el) => { scopeButtonRefs.current.all = el; }}
                  variant={scope === 'all' ? 'solid' : 'outline'}
                  colorScheme="blue"
                  onClick={() => setScope('all')}
                  onKeyDown={(event) => handleScopeKeyDown(event, 'all')}
                >
                  All ({paletteCounts.all})
                </Button>
                <Button
                  flex={1}
                  role="radio"
                  aria-checked={scope === 'mine'}
                  tabIndex={scope === 'mine' ? 0 : -1}
                  ref={(el) => { scopeButtonRefs.current.mine = el; }}
                  variant={scope === 'mine' ? 'solid' : 'outline'}
                  colorScheme="blue"
                  onClick={() => setScope('mine')}
                  onKeyDown={(event) => handleScopeKeyDown(event, 'mine')}
                >
                  My nodes ({paletteCounts.mine})
                </Button>
                <Button
                  flex={1}
                  role="radio"
                  aria-checked={scope === 'shared'}
                  tabIndex={scope === 'shared' ? 0 : -1}
                  ref={(el) => { scopeButtonRefs.current.shared = el; }}
                  variant={scope === 'shared' ? 'solid' : 'outline'}
                  colorScheme="blue"
                  onClick={() => setScope('shared')}
                  onKeyDown={(event) => handleScopeKeyDown(event, 'shared')}
                >
                  Shared ({paletteCounts.shared})
                </Button>
              </ButtonGroup>

              {/* Syncing indicator */}
              {isSyncing && (
                <Box
                  mt={2}
                  p={2}
                  bg="blue.900"
                  borderRadius="md"
                  border="1px solid"
                  borderColor="blue.700"
                >
                  <HStack spacing={2}>
                    <Spinner size="sm" color="blue.300" />
                    <Text fontSize="sm" color="blue.200">
                      Syncing node data... This may take a moment.
                    </Text>
                  </HStack>
                </Box>
              )}
            </Box>

            <Divider borderColor={borderColor} />

            <HStack
              justify="space-between"
              align="center"
              mt={-4}
              mb={-3}
            >
              <Text
                fontSize="sm"
                fontWeight="bold"
                color={subtextColor}
                textTransform="uppercase"
                letterSpacing="wider"
              >
                Nodes
              </Text>
              {Object.keys(nodesByCategory).length > 1 && (
                <HStack spacing={1}>
                  <Tooltip label="Expand all categories" hasArrow>
                    <IconButton
                      aria-label="Expand all"
                      icon={<FiChevronDown />}
                      size="xs"
                      variant="ghost"
                      color={subtextColor}
                      _hover={{ color: "blue.300" }}
                      onClick={() => toggleAllCategories(false)}
                    />
                  </Tooltip>
                  <Tooltip label="Collapse all categories" hasArrow>
                    <IconButton
                      aria-label="Collapse all"
                      icon={<FiChevronRight />}
                      size="xs"
                      variant="ghost"
                      color={subtextColor}
                      _hover={{ color: "blue.300" }}
                      onClick={() => toggleAllCategories(true)}
                    />
                  </Tooltip>
                </HStack>
              )}
            </HStack>

            <Box>
              {isLoading ? (
                <Box
                  textAlign="center"
                  py={8}
                >
                  <Spinner color="blue.400" size="lg" />
                  <Text mt={4} color={subtextColor}>Loading nodes...</Text>
                </Box>
              ) : error && (!nodes?.nodes || nodes.nodes.length === 0) ? (
                <Alert status="error" bg="red.900" borderColor="red.700">
                  <AlertIcon />
                  <Text fontSize="sm">{error}</Text>
                </Alert>
              ) : nodes === null || !nodes.nodes || nodes.nodes.length === 0 ? (
                <Box
                  textAlign="center"
                  py={8}
                  color={subtextColor}
                >
                  <Text>No nodes available</Text>
                  <Text fontSize="sm" mt={2}>Upload Python files to add custom nodes</Text>
                </Box>
              ) : (
                <>
                  {error && (
                    <Alert status="error" bg="red.900" borderColor="red.700" mb={3}>
                      <AlertIcon />
                      <Text fontSize="sm">{error}</Text>
                    </Alert>
                  )}
                  {Object.entries(nodesByCategory).length > 0 ? (
                    Object.entries(nodesByCategory).map(([category, categoryNodes]) => {
                      const isCollapsed = collapsedCategories[category];
                      const lower_category = category.toLowerCase().replace("/","");
                      return (
                        <Box key={category} mb={4}>
                          {/* category header */}
                          <Box
                            display="flex"
                            alignItems="center"
                            justifyContent="space-between"
                            p={2}
                            bg={categoryHeaderBg}
                            borderRadius="md"
                            cursor="pointer"
                            _hover={{ bg: hoverBg }}
                            onClick={() => toggleCategory(category)}
                            mb={2}
                          >
                            <HStack spacing={2}>
                              <Icon
                                as={isCollapsed ? FiChevronRight : FiChevronDown}
                                color={subtextColor}
                                transition="transform 0.2s"
                              />
                              <Text
                                fontSize="sm"
                                fontWeight="bold"
                                color={textColor}
                                textTransform="capitalize"
                              >
                                {category}
                              </Text>
                            </HStack>
                            <HStack>
                              <input
                                type="color"
                                value={categoryColors[lower_category] || '#6b46c1'}
                                onMouseDown={(event) => event.stopPropagation()}
                                onClick={(event) => event.stopPropagation()}
                                onChange={(event) => handleColorChange(lower_category, event.target.value)}
                                style={{ width: '24px', height: '24px', padding: '0', border: 'none', background: '#171923' }}
                              />
                              <Badge
                                size="sm"
                                colorScheme="blue"
                                variant="subtle"
                                borderRadius="full"
                              >
                                {categoryNodes.length}
                              </Badge>
                            </HStack>
                          </Box>
                          {/* Node in category */}
                          <Collapse in={!isCollapsed} animateOpacity>
                            <SimpleGrid columns={1} spacing={2}>
                              {categoryNodes.map((node) => {
                              const canDrag = isPaletteNodeDroppable(node);
                              return (
                            <Box
                              key={node.id}
                              bg={nodeCardBg}
                              borderRadius="md"
                              border="1px solid"
                              borderColor={nodeCardBorder}
                              cursor={canDrag ? "grab" : "default"}
                              _hover={{
                                bg: hoverBg,
                                borderColor: canDrag ? "blue.500" : nodeCardBorder,
                                transform: canDrag ? "translateY(-2px)" : undefined,
                                transition: "all 0.2s"
                              }}
                              onDragStart={canDrag ? (event) => onDragStart(event, node, categoryColors) : undefined}
                              draggable={canDrag}
                              overflow="hidden"
                            >
                              {/* header part */}
                              <Box
                                bg={nodeHeaderBg}
                                px={3}
                                borderBottom="1px solid"
                                borderColor={nodeHeaderBorder}
                                onDragStart={(e) => e.stopPropagation()}
                                onDrag={(e) => e.stopPropagation()}
                                draggable={false}
                              >
                                {/* action button area */}
                                <Box py={1} display="flex" justifyContent="flex-end">
                                  <HStack spacing={1}>
                                    <IconButton
                                      aria-label="View source code"
                                      icon={<FiCode />}
                                      size="xs"
                                      variant="ghost"
                                      color={subtextColor}
                                      _hover={{
                                        color: "purple.300",
                                        bg: "purple.700"
                                      }}
                                      onClick={(e) => {
                                        e.stopPropagation();
                                        e.preventDefault();
                                        //onViewCode?.(node);
                                        OpenJupyter(node.file_name, node.category_key || node.category);
                                      }}
                                      onMouseDown={(e) => {
                                        e.stopPropagation();
                                      }}
                                      onDragStart={(e) => {
                                        e.stopPropagation();
                                        e.preventDefault();
                                      }}
                                      draggable={false}
                                    />
                                    {node.parse_ok !== false && (
                                      <IconButton
                                        aria-label="Edit code"
                                        title="Edit code"
                                        icon={<FiEdit3 />}
                                        size="xs"
                                        variant="ghost"
                                        color={subtextColor}
                                        _hover={{
                                          color: "blue.300",
                                          bg: "blue.700"
                                        }}
                                        onClick={(e) => {
                                          e.stopPropagation();
                                          e.preventDefault();
                                          onViewCode?.(node);
                                        }}
                                        onMouseDown={(e) => {
                                          e.stopPropagation();
                                        }}
                                        onDragStart={(e) => {
                                          e.stopPropagation();
                                          e.preventDefault();
                                        }}
                                        draggable={false}
                                      />
                                    )}
                                    <IconButton
                                      aria-label="Open in node catalog"
                                      icon={<FiBookOpen />}
                                      size="xs"
                                      variant="ghost"
                                      color={subtextColor}
                                      _hover={{
                                        color: "teal.300",
                                        bg: "teal.700"
                                      }}
                                      onClick={(e) => {
                                        e.stopPropagation();
                                        e.preventDefault();
                                        openNodeCatalog(node.id);
                                      }}
                                      onMouseDown={(e) => {
                                        e.stopPropagation();
                                      }}
                                      onDragStart={(e) => {
                                        e.stopPropagation();
                                        e.preventDefault();
                                      }}
                                      draggable={false}
                                    />
                                    <IconButton
                                      aria-label="Edit node"
                                      icon={<FiEdit2 />}
                                      size="xs"
                                      variant="ghost"
                                      color={subtextColor}
                                      _hover={{
                                        color: "green.300",
                                        bg: "green.700"
                                      }}
                                      onClick={(e) => {
                                        e.stopPropagation();
                                        e.preventDefault();
                                        onNodeInfo?.(node);
                                      }}
                                      onMouseDown={(e) => {
                                        e.stopPropagation();
                                      }}
                                      onDragStart={(e) => {
                                        e.stopPropagation();
                                        e.preventDefault();
                                      }}
                                      draggable={false}
                                    />
                                    <IconButton
                                      aria-label="Copy node"
                                      icon={<FiCopy />}
                                      size="xs"
                                      variant="ghost"
                                      color={subtextColor}
                                      _hover={{
                                        color: "blue.300",
                                        bg: "blue.700"
                                      }}
                                      isLoading={isCopying === node.file_id}
                                      onClick={(e) => {
                                        e.stopPropagation();
                                        e.preventDefault();
                                        openCopyDialog(node);
                                      }}
                                      onMouseDown={(e) => {
                                        e.stopPropagation();
                                      }}
                                      onDragStart={(e) => {
                                        e.stopPropagation();
                                        e.preventDefault();
                                      }}
                                      draggable={false}
                                    />
                                    <IconButton
                                      aria-label="Delete node"
                                      icon={<FiTrash2 />}
                                      size="xs"
                                      variant="ghost"
                                      color={subtextColor}
                                      _hover={{
                                        color: "red.300",
                                        bg: "red.700"
                                      }}
                                      isLoading={isDeleting === node.file_id}
                                      onClick={(e) => {
                                        e.stopPropagation();
                                        e.preventDefault();
                                        openDeleteDialog(node);
                                      }}
                                      onMouseDown={(e) => {
                                        e.stopPropagation();
                                      }}
                                      onDragStart={(e) => {
                                        e.stopPropagation();
                                        e.preventDefault();
                                      }}
                                      draggable={false}
                                    />
                                  </HStack>
                                </Box>

                                {/* title area */}
                                <Box pb={2}>
                                  <HStack alignItems="center" spacing={2}>
                                    <Icon
                                      as={node.icon}
                                      boxSize={4}
                                      color="blue.400"
                                    />
                                    <Text fontWeight="bold" fontSize="sm" color={textColor}>
                                      {node.label}
                                    </Text>
                                    {node.parse_ok === false && (
                                      <Badge size="sm" colorScheme="orange">
                                        Not a node
                                      </Badge>
                                    )}
                                    {node.status === "public" && (
                                      <Badge size="sm" colorScheme="green">
                                        open
                                      </Badge>
                                    )}
                                    <Badge size="sm" colorScheme={reviewColor(node.review_status)}>
                                      {reviewLabel(node.review_status)}
                                    </Badge>
                                  </HStack>
                                  {(node.can_publish || node.can_unpublish || node.can_submit || (nodes?.is_node_reviewer && node.review_status === "in_review" && !node.is_owner)) && (
                                    <HStack spacing={1} mt={1} flexWrap="wrap">
                                      {node.can_publish && (
                                        <Button
                                          size="xs"
                                          colorScheme="blue"
                                          onClick={async (e) => {
                                            e.stopPropagation();
                                            try {
                                              if (await postNodeGovernance(node.file_id, "publish")) {
                                                toast({ title: "Node opened", status: "success", duration: 2000, isClosable: true });
                                              }
                                            } catch (err) {
                                              toast({ title: "Open failed", description: err instanceof Error ? err.message : "Unknown error", status: "error", duration: 3000, isClosable: true });
                                            }
                                          }}
                                        >
                                          Open
                                        </Button>
                                      )}
                                      {node.can_unpublish && (
                                        <Button
                                          size="xs"
                                          variant="outline"
                                          onClick={async (e) => {
                                            e.stopPropagation();
                                            try {
                                              if (await postNodeGovernance(node.file_id, "unpublish")) {
                                                toast({ title: "Node closed", status: "info", duration: 2000, isClosable: true });
                                              }
                                            } catch (err) {
                                              toast({ title: "Close failed", description: err instanceof Error ? err.message : "Unknown error", status: "error", duration: 3000, isClosable: true });
                                            }
                                          }}
                                        >
                                          Close
                                        </Button>
                                      )}
                                      {node.can_submit && (
                                        <Button
                                          size="xs"
                                          variant="outline"
                                          onClick={async (e) => {
                                            e.stopPropagation();
                                            try {
                                              if (await postNodeGovernance(node.file_id, "submit")) {
                                                toast({ title: "Submitted for review", status: "success", duration: 2000, isClosable: true });
                                              }
                                            } catch (err) {
                                              toast({ title: "Submit failed", description: err instanceof Error ? err.message : "Unknown error", status: "error", duration: 3000, isClosable: true });
                                            }
                                          }}
                                        >
                                          Submit for review
                                        </Button>
                                      )}
                                      {nodes?.is_node_reviewer && node.review_status === "in_review" && !node.is_owner && (
                                        <>
                                          <Button
                                            size="xs"
                                            colorScheme="green"
                                            onClick={async (e) => {
                                              e.stopPropagation();
                                              try {
                                                if (await postNodeGovernance(node.file_id, "approve")) {
                                                  toast({ title: "Marked reviewed", status: "success", duration: 2000, isClosable: true });
                                                }
                                              } catch (err) {
                                                toast({ title: "Approve failed", description: err instanceof Error ? err.message : "Unknown error", status: "error", duration: 3000, isClosable: true });
                                              }
                                            }}
                                          >
                                            Approve
                                          </Button>
                                          <Button
                                            size="xs"
                                            colorScheme="red"
                                            variant="outline"
                                            onClick={async (e) => {
                                              e.stopPropagation();
                                              try {
                                                if (await postNodeGovernance(node.file_id, "reject")) {
                                                  toast({ title: "Rejected", status: "info", duration: 2000, isClosable: true });
                                                }
                                              } catch (err) {
                                                toast({ title: "Reject failed", description: err instanceof Error ? err.message : "Unknown error", status: "error", duration: 3000, isClosable: true });
                                              }
                                            }}
                                          >
                                            Reject
                                          </Button>
                                        </>
                                      )}
                                    </HStack>
                                  )}
                                </Box>
                              </Box>

                              {/* content part */}
                              <Box p={3}>
                                <Text fontSize="xs" color={subtextColor} mb={2}>
                                  from {node.file_name}
                                </Text>
                                <Text fontSize="xs" color={subtextColor} mb={2}>
                                  {node.description}
                                </Text>
                                {node.schema && (Object.keys(node.schema.outputs).length  > 0 || Object.keys(node.schema.inputs).length  > 0) && (
                                  <Box>
                                    <Text fontSize="xs" color={subtextColor} mb={1}>
                                      Ports: {Object.keys(node.schema.inputs).length}in / {Object.keys(node.schema.outputs).length}out
                                    </Text>
                                  </Box>
                                )}
                                </Box>
                              </Box>
                              );
                              })}
                            </SimpleGrid>
                          </Collapse>
                        </Box>
                      );
                    })
                  ) : (
                    <Box
                      textAlign="center"
                      py={8}
                      color={subtextColor}
                    >
                      <Text>
                        {searchResult
                          ? `No nodes found matching "${searchResult}"`
                          : scope === "mine"
                            ? "No uploaded nodes of yours yet"
                            : scope === "shared"
                              ? "No shared catalog nodes"
                              : "No nodes available"}
                      </Text>
                    </Box>
                  )}
                </>
              )}
            </Box>
          </VStack>
        </Box>

        {/* Modal for inputting file name for copy */}
        <Modal isOpen={isCopyModalOpen} onClose={onCopyModalClose}>
          <ModalOverlay />
          <ModalContent bg={bg} color={textColor}>
            <ModalHeader>Copy Node</ModalHeader>
            <ModalCloseButton />
            <ModalBody>
              <Text mb={4}>
                Copy "{nodeToAction?.label}" as a new private node:
              </Text>
              <Input
                value={copyFileName}
                onChange={(e) => setCopyFileName(e.target.value)}
                placeholder="Enter new class and file name"
                bg={inputBg}
                border="1px solid"
                borderColor={inputBorder}
                _focus={{
                  borderColor: "blue.400",
                  boxShadow: "0 0 0 1px #63b3ed",
                }}
                onKeyDown={(e) => {
                  if (e.key === 'Enter') {
                    handleCopyNode();
                  }
                }}
              />
              <Text fontSize="xs" color={subtextColor} mt={2}>
                Use a valid Python class name, for example NW_PopulationCopy.
                The .py extension is added automatically. The copy stays private
                and unreviewed; the original node is not changed.
              </Text>
            </ModalBody>
            <ModalFooter>
              <Button
                variant="ghost"
                mr={3}
                onClick={onCopyModalClose}
                color={subtextColor}
              >
                Cancel
              </Button>
              <Button
                colorScheme="blue"
                onClick={handleCopyNode}
                isLoading={isCopying === nodeToAction?.file_id}
                isDisabled={!copyFileName.trim()}
              >
                Copy
              </Button>
            </ModalFooter>
          </ModalContent>
        </Modal>

        {/* Delete confirmation alert dialog */}
        <AlertDialog
          isOpen={isDeleteAlertOpen}
          leastDestructiveRef={cancelRef}
          onClose={onDeleteAlertClose}
        >
          <AlertDialogOverlay>
            <AlertDialogContent bg={bg} color={textColor}>
              <AlertDialogHeader fontSize="lg" fontWeight="bold">
                Delete Node
              </AlertDialogHeader>

              <AlertDialogBody>
                Are you sure you want to delete "{nodeToAction?.label}"?
                <br />
                <Text fontSize="sm" color={subtextColor} mt={2}>
                  This action cannot be undone.
                </Text>
              </AlertDialogBody>

              <AlertDialogFooter>
                <Button
                  ref={cancelRef}
                  onClick={onDeleteAlertClose}
                  variant="ghost"
                  color={subtextColor}
                >
                  Cancel
                </Button>
                <Button
                  colorScheme="red"
                  onClick={handleDeleteNode}
                  ml={3}
                  isLoading={isDeleting === nodeToAction?.file_id}
                >
                  Delete
                </Button>
              </AlertDialogFooter>
            </AlertDialogContent>
          </AlertDialogOverlay>
        </AlertDialog>
      </Box>
    </Box>
  );
};

export default SideBoxArea;
