"""Nodes removed from the catalog, and the cleanup that drops them from projects."""

from __future__ import annotations

RETIRED_NODE_CLASSES = (
    "BG_Maq_ConnectivityParams",
    "BG_Maq_InputParams",
    "BG_Maq_Network",
    "BG_Maq_NeuronParams",
    "BG_Maq_RestingAnalysis",
    "BG_Maq_RestingState",
    "BG_Maq_SimConfig",
    "BG_Maq_StriatumParams",
    "BMCR_Conn_To_TVB",
    "BMCR_DTI_to_Connectome",
    "BMCR_DTI_to_Connectome_1",
    "BuildSonataNetworkNode",
    "NESTBGNetworkNode",
    "NESTBGParametersNode",
    "NESTBGSimulationNode",
    "NESTBGWriterNode",
    "NESTNeuronSetupNode",
    "NeuronSimulationNode",
    "NiftiViewer3DNode",
    "NiftiViewerNode",
    "SimulateSonataNetworkNode",
    "SpikeAnalysisNode",
    "StimulusGeneratorNode",
    "TVBBrainViewerNode",
    "TVBConnectivitySetUpNode",
    "TVBConnectivitySetUpNode_1",
    "TVBCouplingNodeV2",
    "TVBEpileptorNode",
    "TVBIntegratorNode",
    "TVBIntegratorNodeV2",
    "TVBMarmosetBrainViewerNode",
    "TVBModelNodeV2",
    "TVBMonitorNode",
    "TVBMonitorNodeV2",
    "TVBSimulatorNode",
    "TVBSimulatorNodeV2",
    "TVBStimuliRegionNodeV2",
    "TVBTimeSeriesPlotNodeV2",
    "TVBVisualizationNode",
)


def remove_retired_catalog_nodes() -> None:
    """Drop retired nodes from saved projects and from the shipped palette."""
    from app.box.models import PythonFile
    from app.workflow.models import FlowNode

    FlowNode.objects.filter(data__label__in=RETIRED_NODE_CLASSES).delete()

    live_ids = set(FlowNode.objects.values_list("id", flat=True))
    for node in FlowNode.objects.iterator():
        data = node.data if isinstance(node.data, dict) else None
        study = data.get("study") if data else None
        if not isinstance(study, dict):
            continue
        objectives = study.get("objectives")
        if not isinstance(objectives, list):
            continue
        kept = [
            item
            for item in objectives
            if isinstance(item, dict) and item.get("node_id") in live_ids
        ]
        if len(kept) == len(objectives):
            continue
        updated = dict(data)
        updated_study = dict(study)
        updated_study["objectives"] = kept
        updated["study"] = updated_study
        node.data = updated
        node.save(update_fields=["data"])

    names = []
    for class_name in RETIRED_NODE_CLASSES:
        names.append(class_name)
        names.append(f"{class_name}.py")
    PythonFile.objects.filter(uploaded_by__isnull=True, name__in=names).delete()
