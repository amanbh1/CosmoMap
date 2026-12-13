"""CosmoMap: gas temperature and electron density from dark matter with a FiLM-conditioned 3D U-Net.

The results of the paper (Bhutani & Lieu, arXiv:2611.31282) come from the scripts in
``paper_experiments/``, which use this package's FiLM layer and residual blocks.
"""

from cosmomap.config import Config

__version__ = "1.0.0"
__all__ = ["Config", "__version__"]
