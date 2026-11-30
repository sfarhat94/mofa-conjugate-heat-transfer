"""Method of Finite Averages for conjugate heat transfer."""
from .paths import RunPaths
from .geometry import GeometryConfig, build_geometry
from .flow import FlowConfig, build_flow, plot_geometry_flow
from .thermal import CHTCase
from .upscaling import MoFAConfig, ClosureModel, solve_closures, solve_mofa, representative_closure_fields
from .dns import DNSConfig, solve_dns
from .validation import validate
