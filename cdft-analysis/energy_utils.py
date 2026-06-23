import neural_utils as neural
from scipy.integrate import simpson
import numpy as np
import scipy.constants as const



def get_pressure(rho, elec, temp, model, dx):
    kT = const.Boltzmann * temp
    z_range = np.ones(1)
    elec_range = np.ones(1) * elec
    rho_range = np.ones(1) * rho
    Fexc_range = kT * get_betaFexR_alongrho_bulk(model, rho_range, elec_range, temp, dx)
    grad_c1, c1 = neural.get_c1_outputs_(model, rho_range, elec_range, params={"T": temp})
    derivPhi = -np.mean(c1) * kT
    pressure = (derivPhi + kT) * rho_range - Fexc_range / dx
    return pressure[0] 
    
    
def get_omega_per_area(rho, elec, betaVext, temp, model, betamu, dx):
    """
    Compute the grand potential per unit area Ω/A.

    Returns:
        tuple: (Ω/A total, Fid, Fex_R, Fex_LR, μ, Vext) in J/Å²
    """
    kT = const.Boltzmann * temp
    Fid = kT * get_betaFid(rho, temp, dx)
    Fex_R = kT * get_betaFexR_alongrho_bulk(model, rho, elec, temp, dx)
    #Fex_LR = get_Fex_LR(n_fluid, phi_C, dx)
    mu_term = kT * get_betamu_term(rho, betamu, dx)
    Vext_term = kT * get_betaVext_term(rho, betaVext, dx)

    omega = Fid + Fex_R + mu_term + Vext_term
    return omega, Fid, Fex_R, mu_term, Vext_term

def get_betamu_term(rho, betamu, dx):
    """
    Compute the -μ·ρ contribution to the grand potential.

    Parameters:
        rho_H, rho_O (ndarray): Densities (1/Å³)
        dx (float): Grid spacing (Å)

    Returns:
        float: -∫ (μ·ρ) dz in 1/Å²
    """
    if len(rho) == 1:
        return -np.sum(rho * betamu) * dx
    valid = rho > 0
    return -simpson(rho[valid] * betamu, dx=dx)

def get_betaVext_term(rho, betaVext, dx):
    """
    Compute the contribution of external potentials to the grand potential.

    Parameters:
        rho_H, rho_O (ndarray): Densities (1/Å³)
        betaVext_H, betaVext_O (ndarray): External potentials (dimensionless)
        dx (float): Grid spacing (Å)

    Returns:
        float: ∫ ρ·V_ext dz (1/Å²)
    """
    if len(rho) == 1:
        return np.sum(rho * betaVext) * dx
    valid = rho > 0
    return simpson(rho[valid] * betaVext[valid], dx=dx)

def get_betaFex_alongrho(model, rho_array, T, dx):
    
    alphas = np.linspace(0, 1, 100)
    integrands = np.empty_like(alphas)
    for j, alpha in enumerate(alphas):
        
        _, c1 = neural.get_c1(model, alpha * rho_array, params={"T": T})
        if len(rho_array) == 1:
            integrands[j] = np.sum(rho_array * c1 ) * dx 
        else:
            integrands[j] = simpson(rho_array * c1, dx=dx) 
        
        
    
    betaFex = -simpson(integrands, x=alphas)
        
    return betaFex



def get_betaFex_alongrho_single(model, rho_array, T, dx):
    
    alphas = np.linspace(0, 1, 100)
    integrands = np.empty_like(alphas)
    for j, alpha in enumerate(alphas):
        
        c1 = neural.get_c1_single(model, alpha * rho_array, params={"T": T})
        if len(rho_array) == 1:
            integrands[j] = np.sum(rho_array * c1 ) * dx 
        else:
            integrands[j] = simpson(rho_array * c1, dx=dx) 
        
        
    
    betaFex = -simpson(integrands, x=alphas)
        
    return betaFex

def get_betaFex_alongrho_bulk(model, rho_array, T, L_inv, dx):
    
    alphas = np.linspace(0, 1, 100)
    integrands = np.empty_like(alphas)
    for j, alpha in enumerate(alphas):
        
        c1 = neural.get_c1_bulk(model, alpha * rho_array, params={"T": T}, params2={"L_inv": L_inv})
        if len(rho_array) == 1:
            integrands[j] = np.sum(rho_array * c1 ) * dx 
        else:
            integrands[j] = simpson(rho_array * c1, dx=dx) 
        
        
    
    betaFex = -simpson(integrands, x=alphas)
        
    return betaFex

def get_betaFexR_alongrho_bulk(model, rho_array, elec_array, T, dx):
    
    alphas = np.linspace(0, 1, 100)
    integrands = np.empty_like(alphas)
    for j, alpha in enumerate(alphas):
        gradc1, c1 = neural.get_c1_outputs_(model,  alpha * rho_array, elec_array, params={"T": T})
        if len(rho_array) == 1:
            integrands[j] = np.sum(rho_array * c1 ) * dx 
        else:
            integrands[j] = simpson(rho_array * c1, dx=dx) 
        
        
    
    betaFex = -simpson(integrands, x=alphas)
        
    return betaFex



def get_betaFid(rho, temp, dx):
    """
    Compute the ideal free energy functional:
        βF_id = ∫ ρ(z) [log(ρ(z)) - 1] dz

    Parameters:
        rho (ndarray): Density profile (1/Å³)
        dx (float): Grid spacing (Å)

    Returns:
        float: βF_id in units of 1/Å²
    """
    lambdacubed = temp ** (-3 / 2)
    if len(rho) == 1:
        return np.sum(rho * (np.log(lambdacubed*rho) - 1)) * dx
    valid = rho > 1e-12
    return simpson(rho[valid] * (np.log(lambdacubed*rho[valid]) - 1), dx=dx)

def get_free_energy(rho_X, rho_C, elec, betamu_X, betamu_C, T, dx, model_c1X, model_c1C):
    
    betaFid = get_betaFid(rho_X, rho_C, T, dx)
    betaFexrho = get_betaFex_alongrho(model_c1X, model_c1C, rho_X, rho_C, elec, T, dx)
    betamuterm = -simpson(rho_X * betamu_X + rho_C * betamu_C, dx=dx)
    
    return betaFid, betaFexrho, betamuterm