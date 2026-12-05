"""Shared field names and dimensional conventions used by every entry point."""

PROPERTY_FIELDS = (
    "density",
    "dielectric_constant",
    "viscosity",
    "diffusion_coefficient",
    "conductivity",
)
CONDITION_FIELDS = PROPERTY_FIELDS + ("temperature", "concentration")

FORMULA_DIM = 128
SOLVENT_LATENT_DIM = 96
SALT_LATENT_DIM = 32
NUM_SOLVENTS = 67
NUM_SALTS = 9
MAX_SOLVENTS = 6
