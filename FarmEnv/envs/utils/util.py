import fractions
import numpy as np

def calculate_exponential_leaching(runoff, soil_water_content, leaching_k=1.0):
    """
    Caculate the fraction of nutrient loss using Exponential Decay Model.
    Based on the Burns Equation(1974) for solute leachinng.
    
    Args:
        runoff(np.float32): The amount of water draining out(mm).
        soil_water_content(np.float32): The volume of water acting as the solvent(mm). Typically, this is the Field Capacity during runoff events.
        leaching_k(float): Leaching efficient.

    Returns:
        float: The fraction of nutrient loss(0.0~1.0)
    """

    if soil_water_content <= 1e-6:
        return 0.0
    if runoff <= 0.0:
        return 0.0

    pore_volumes_flushed = runoff / soil_water_content

    fraction_loss = 1.0 - np.exp(-leaching_k * pore_volumes_flushed)

    return float(fraction_loss)
