import numpy as np
import plot_utils as plt
import neural_utils as neural


alpha_updates_default= {
    5: 0.00001,
    10: 0.00002,
    20: 0.00005,
    50: 0.0001,
    100: 0.0005,
    200: 0.001,
    300: 0.002,
    400: 0.005,
    500: 0.01,
    800: 0.02,
    1000: 0.05,
    1500: 0.08,
}


eta_updates_default = {
    5: 0.008,
    10: 0.009,
    20: 0.01,
    50: 0.012,
    100: 0.015,
    200: 0.025,
    300: 0.030,
    400: 0.040,
    500: 0.050,
    8000: 0.060,
    1200: 0.080,
    1500: 0.1,
    2000: 0.15,
}



def minimise_SR_C(model_c1, zbins, muloc, rho_target, window_bins, initial_guess,
                        plot=True, maxiter=100000, alpha_initial=0.00001, 
                        alpha_updates=None, eta_updates=None,
                        print_every=200, plot_every=200, tolerance=1e-6, tolerance_density=1e-6):
  
    # setting up grid
    rho_new = np.zeros_like(zbins)
    dz = zbins[1] - zbins[0]
    valid = np.isfinite(muloc)
    rho = initial_guess * np.ones_like(zbins)
    log_rho_new = np.zeros_like(zbins)
    log_rho = np.zeros_like(zbins)
    log_rho[valid] = np.log(initial_guess[valid])
    log_rho[~valid] = -np.inf
    eta = 0.1
    lagrange_multiplier = 0.0

    # Picard iteration parameter
    alpha = alpha_initial
    if alpha_updates is None:
        alpha_updates = alpha_updates_default
    if eta_updates is None:
        eta_updates = eta_updates_default
        
    if plot:
        fig, ax = plt.configure_plot(zbins)
        color_count = 0
  
    for i in range(maxiter + 1):
        if i in alpha_updates:
            alpha = alpha_updates[i]
        
        c1_f = neural.evaluate_model(model_c1, rho, window_bins, offset=True)
        c1_r = neural.evaluate_model(model_c1, rho[::-1], window_bins, offset=True)
        c1_pred = 0.5 * (c1_f + c1_r[::-1])
        
        
        
        if plot and i % plot_every == 0:
            plt.plot_interactive(fig, ax, zbins, rho, muloc - lagrange_multiplier, color_count)
        
            color_count += 1
        # update density
        
        log_rho_new[valid] = muloc[valid] + c1_pred[valid] - lagrange_multiplier
        log_rho_new[~valid] = -np.inf
        rho_new = np.exp(log_rho_new)
        
        
        log_rho = (1 - alpha) * log_rho + alpha * log_rho_new
        rho = np.exp(log_rho)
        
        
        delta = np.max(np.abs(rho_new - rho))

        net_density = np.trapz(rho[valid], zbins[valid])
        density_error = net_density - rho_target
   
        lagrange_multiplier += eta * density_error
        
        if np.isnan(delta):
            print("Not converged: delta is NaN")
            return  None, None, None

        
        if i % print_every == 0:
            print(net_density)
            print(f"Iteration {i}: delta = {delta}, density error = {density_error}")

        if delta < tolerance and abs(density_error) < tolerance_density:
            print(f"Converged after {i} iterations (delta = {delta})")
            if plot:
                plt.plot_end(zbins, rho, muloc - lagrange_multiplier, ax)
            return zbins, rho, -lagrange_multiplier
        
    print(f"Not converged after {maxiter} iterations (delta = {delta})")
    return None, None, None




def minimise_SR_GC(model_c1, zbins, muloc, window_bins,
                        plot=True, maxiter=100000, alpha_initial=0.00001, 
                        alpha_updates=None, initial_guess=0.04,
                        print_every=200, plot_every=200, tolerance=1e-6):
    rho_new = np.zeros_like(zbins)
    dz = zbins[1] - zbins[0]
    valid = np.isfinite(muloc) 
    rho = initial_guess * np.ones_like(zbins)
    log_rho_new = np.zeros_like(zbins)
    log_rho = np.zeros_like(zbins)
    if len(initial_guess) == 1:
        log_rho[valid] = np.log(initial_guess)
    else:
        
        log_rho = np.log(initial_guess)
    log_rho[~valid] = -np.inf

    alpha = alpha_initial
    if alpha_updates is None:
        alpha_updates = alpha_updates_default
        
    if plot:
        fig, ax = plt.configure_plot(zbins)
        color_count = 0
  
    for i in range(maxiter + 1):
        if i in alpha_updates:
            alpha = alpha_updates[i]
    
        # correlation from trained SR mod
        #c1_pred = neural.get_c1_outputs_(model_c1, rho, temp)
        c1_f = neural.evaluate_model(model_c1, rho, window_bins, offset=True)
        c1_r = neural.evaluate_model(model_c1, rho[::-1], window_bins, offset=True)
        c1_pred = 0.5 * (c1_f + c1_r[::-1])
        
        log_rho_new[valid] = muloc[valid]  + c1_pred[valid]
        log_rho_new[~valid] = -np.inf
        rho_new = np.exp(log_rho_new)
        
        
        log_rho = (1 - alpha) * log_rho + alpha * log_rho_new
        rho = np.exp(log_rho)
        
        
        delta = np.max(np.abs(rho_new - rho))
        
        if plot and i % plot_every == 0:
            plt.plot_interactive(fig, ax, zbins, rho, muloc, color_count)
        
            color_count += 1

        
        if np.isnan(delta):
            print("Not converged: delta is NaN")
            return  None, None, None

        
        if i % print_every == 0:
            print(f"Iteration {i}: delta = {delta}")

        if delta < tolerance:
            print(f"Converged after {i} iterations (delta = {delta})")
            if plot:
                plt.plot_end(zbins, rho, muloc, ax)
            return zbins, rho
        
    print(f"Not converged after {maxiter} iterations (delta = {delta})")
    return None, None
