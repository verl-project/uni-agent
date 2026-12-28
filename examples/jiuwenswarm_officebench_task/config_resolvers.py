"""Arithmetic resolvers for the OfficeBench Hydra configuration."""

from operator import add, floordiv, mul

from omegaconf import OmegaConf

OmegaConf.register_new_resolver("officebench.add", add)
OmegaConf.register_new_resolver("officebench.floordiv", floordiv)
OmegaConf.register_new_resolver("officebench.mul", mul)
