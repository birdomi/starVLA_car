"""Third-party model code kept in the repo for environments whose installed packages do not have it yet.

transformer_cosmos3.py: diffusers v0.40.0 (Apache-2.0, license header kept in the file). Delete it once every
environment runs diffusers >= 0.40.
"""
import inspect


def cosmos3_transformer_cls():
    """Cosmos3OmniTransformer of the installed diffusers when it can build Cosmos3-Edge (>= 0.40), else the vendored
    v0.40.0 one. diffusers 0.39 exports the class without the Edge options and would build a wrong model from the Edge
    config (it only warns about the config keys it does not know)."""
    try:
        from diffusers import Cosmos3OmniTransformer
    except ImportError:
        Cosmos3OmniTransformer = None
    if Cosmos3OmniTransformer is not None:
        params = inspect.signature(Cosmos3OmniTransformer.__init__).parameters
        if "hidden_act" in params and "use_und_k_norm_for_gen" in params:
            return Cosmos3OmniTransformer
    from .transformer_cosmos3 import Cosmos3OmniTransformer

    return Cosmos3OmniTransformer
