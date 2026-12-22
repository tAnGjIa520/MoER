"""MoER: Routers Route Routers — Your MoE's Internal Router Is Secretly an External LLM Router."""

from moer.bank import (
    OfflineRoutingBank,
    QueryEncoder,
    ResponseDebiaser,
    hellinger,
    l2_normalize,
    normalized_entropy,
)
from moer.cascade import (
    CascadePolicy,
    LinearVerifier,
    MoERCascade,
    NadarayaWatsonVerifier,
    QueryRetriever,
    SingleKernelVerifier,
)
from moer.lomo import ZeroLabelLOMO
from moer.metrics import (
    aiq,
    compute_pareto_frontier,
    evaluate_cascade_grid,
    paired_bootstrap_ci,
    sav95,
    score_at_budget,
    within_model_auroc,
)
from moer.plugin import JensenCostHead, MoEPlugInEncoder
from moer.retrieval import RetrievalPlugin, verification_plugin

__all__ = [
    "CascadePolicy",
    "JensenCostHead",
    "LinearVerifier",
    "MoEPlugInEncoder",
    "MoERCascade",
    "NadarayaWatsonVerifier",
    "OfflineRoutingBank",
    "QueryEncoder",
    "QueryRetriever",
    "ResponseDebiaser",
    "RetrievalPlugin",
    "SingleKernelVerifier",
    "ZeroLabelLOMO",
    "aiq",
    "compute_pareto_frontier",
    "evaluate_cascade_grid",
    "hellinger",
    "l2_normalize",
    "normalized_entropy",
    "paired_bootstrap_ci",
    "sav95",
    "score_at_budget",
    "verification_plugin",
    "within_model_auroc",
]
__version__ = "1.1.0"
