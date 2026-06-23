import numpy as np
import tensorflow as tf
from tensorflow import keras
#from tensorflow.keras import layers, Model, Input
layers = tf.keras.layers
Model = tf.keras.Model
Input = tf.keras.Input

import warnings
warnings.filterwarnings("ignore", category=UserWarning, module="keras")




# Enable or disable Tensor Float 32 Execution
tf.config.experimental.enable_tensor_float_32_execution(False)

@keras.utils.register_keras_serializable()
class ConsistencyLossLayer(keras.layers.Layer):
    def __init__(self, lambda_consistency=0.1, dx=0.02, **kwargs):
        super().__init__(**kwargs)
        self.lambda_consistency = lambda_consistency
        self.dx = dx

    def call(self, inputs):
        c1_pred, gradc1_pred = inputs
        grad_fd = (c1_pred[:, 2] - c1_pred[:, 0]) / (2 * self.dx)
        grad_fd = tf.reshape(grad_fd, (-1, 1))
        consistency = tf.reduce_mean(tf.square(gradc1_pred - grad_fd))
        self.add_loss(self.lambda_consistency * consistency)
        return c1_pred  # Pass through c1 unchanged



@keras.utils.register_keras_serializable()
class CentralGradient(keras.layers.Layer):
    def __init__(self, dx=0.02, **kwargs):
        super().__init__(**kwargs)
        self.dx = dx

    def call(self, inputs):
        return (1 / (2 * self.dx)) * (inputs[:, 2:3] - inputs[:, 0:1])

@keras.utils.register_keras_serializable()
class GradientLayer(keras.layers.Layer):
    def __init__(self, dx=0.02, **kwargs):
        super().__init__(**kwargs)
        self.dx = dx

    def call(self, inputs):
        grad = (inputs[:, 2:] - inputs[:, :-2]) / (2 * self.dx)
        grad = tf.pad(grad, [[0, 0], [1, 1]])  # Pad to maintain original shape
        return grad
    
def generate_windows(array, window_bins):
    """
    Generate sliding windows for the input array with a given bin size.

    Parameters:
    - array (np.ndarray): Input array.
    - bins (int): Number of bins on each side of the central bin.
    - mode (str): Padding mode for np.pad (default is "wrap").

    Returns:
    - np.ndarray: Array of sliding windows.
    """
    padded_array = np.pad(array, window_bins, mode="wrap")
    windows = np.empty((len(array), 2 * window_bins + 1))
    for i in range(len(array)):
        windows[i] = padded_array[i:i + 2 * window_bins + 1]
    return windows

def generate_windows_(rho, window_bins):
    if window_bins % 2 == 0:
        raise ValueError("window_bins should be odd")

    rho = np.asarray(rho)
    pad = window_bins // 2 - 1
    # wrap padding: [last pad elements] + rho + [first pad elements]
    rho_padded = np.concatenate([rho[-(pad+1):], rho, rho[:pad+1]])

    rho_windows = np.empty((len(rho), window_bins), dtype=rho.dtype)
    for i in range(len(rho)):
        rho_windows[i] = rho_padded[i:i+window_bins]

    return rho_windows



def c1_onetype(model, density, params):
  
    input_bins = model.input_shape[1][1]
    window_bins = (input_bins - 1) // 2
    rho_windows = generate_windows(density, window_bins).reshape(density.shape[0], input_bins, 1)
    
    paramsInput = {key: tf.convert_to_tensor(np.full(density.shape[0], value)) for key, value in params.items()}
    
    c1_result = model.predict_on_batch({"rho_O": rho_windows, **paramsInput}).flatten()
    return c1_result 


def c1_onetype_old(model, density_X, params, params2):
    input_bins = np.max([model.input_shape[0][1], model.input_shape[1][1], model.input_shape[2][1]])


    window_bins = (input_bins - 1) // 2
    rhoX_windows = generate_windows(density_X, window_bins).reshape(density_X.shape[0], input_bins, 1)
   
    paramsInput = {key: tf.convert_to_tensor(np.full(density_X.shape[0], value)) for key, value in params.items()}
    paramsInput2 = {key: tf.convert_to_tensor(np.full(density_X.shape[0], value))  for key, value in params2.items()}
   
    return model.predict_on_batch({"rho_O": rhoX_windows, **paramsInput , **paramsInput2}).flatten()

def get_c1_single(model, density, params):
    
    input_bins = model.input_shape[1][1]

    window_bins = (input_bins - 1) // 2
    rho_windows = generate_windows(density, window_bins).reshape(density.shape[0], input_bins, 1)
    
    paramsInput = {key: tf.convert_to_tensor(np.full(density.shape[0], value)) for key, value in params.items()}
    
    return model.predict_on_batch({"rho_O": rho_windows, **paramsInput}).flatten()

def get_c1_bulk(model, density, params, params2):
    
    input_bins = np.max([model.input_shape[0][1], model.input_shape[1][1], model.input_shape[2][1]])

    window_bins = (input_bins - 1) // 2
    rho_windows = generate_windows(density, window_bins).reshape(density.shape[0], input_bins, 1)
    
    paramsInput = {key: tf.convert_to_tensor(np.full(density.shape[0], value)) for key, value in params.items()}
    paramsInput2 = {key: tf.convert_to_tensor(np.full(density.shape[0], value)) for key, value in params2.items()}
    
    outputs = model.predict_on_batch({"rho_O": rho_windows, **paramsInput, **paramsInput2})

    return outputs["c1"][:, 1]
def get_c1(model, density, params, center_bin=1):
    
    input_bins = model.input_shape[1][1]

    window_bins = (input_bins - 1) // 2
    rho_windows = generate_windows(density, window_bins).reshape(density.shape[0], input_bins, 1)
    
    paramsInput = {key: tf.convert_to_tensor(np.full(density.shape[0], value)) for key, value in params.items()}
    inputs = {"rho_O": rho_windows, **paramsInput}
    outputs = model.predict_on_batch(inputs)
    return outputs["gradc1"].flatten(), outputs["c1"][:, center_bin]



def get_c1R_outputs(model, density_X, elec, params, center_bin=1):
    input_bins = np.max([model.input_shape[0][1], model.input_shape[1][1]])
    window_bins = (input_bins - 1) // 2

    rhoX_windows = generate_windows(density_X, window_bins).reshape(density_X.shape[0], input_bins, 1)
    elec_windows = generate_windows(elec, window_bins).reshape(elec.shape[0], input_bins, 1)
    params_input = {key: tf.convert_to_tensor(np.full(density_X.shape[0], value)) for key, value in params.items()}
    inputs = {"rho_O": rhoX_windows, "elec_R": elec_windows, **params_input}
    outputs = model.predict_on_batch(inputs)

    return outputs["gradc1"].flatten(), outputs["c1"][:, center_bin]

def get_c1_outputs(model, density_X, elec, params, center_bin=1):
    input_bins = np.max([model.input_shape[0][1], model.input_shape[1][1]])
    window_bins = (input_bins - 1) // 2

    rhoX_windows = generate_windows(density_X, window_bins).reshape(density_X.shape[0], input_bins, 1)
    elec_windows = generate_windows(elec, window_bins).reshape(elec.shape[0], input_bins, 1)
    params_input = {key: tf.convert_to_tensor(np.full(density_X.shape[0], value)) for key, value in params.items()}
    inputs = {"rho_O": rhoX_windows, "elec": elec_windows,  **params_input}
    outputs = model.predict_on_batch(inputs)

    return outputs["gradc1"].flatten(), outputs["c1"][:, center_bin]

def get_c1R_outputs(model, density_X, elec, params, center_bin=1):
    input_bins = np.max([model.input_shape[0][1], model.input_shape[1][1]])
    window_bins = (input_bins - 1) // 2

    rhoX_windows = generate_windows(density_X, window_bins).reshape(density_X.shape[0], input_bins, 1)
    elec_windows = generate_windows(elec, window_bins).reshape(elec.shape[0], input_bins, 1)
    params_input = {key: tf.convert_to_tensor(np.full(density_X.shape[0], value)) for key, value in params.items()}
    inputs = {"rho_O": rhoX_windows, "elec_R": elec_windows,  **params_input}
    outputs = model.predict_on_batch(inputs)

    return outputs["gradc1"].flatten(), outputs["c1"][:, center_bin]


def get_c1_outputs_(model, density_X, elec, params, center_bin=1):
    input_bins = np.max([model.input_shape[0][1], model.input_shape[1][1]])
    window_bins = (input_bins - 1) // 2

    rhoX_windows = generate_windows(density_X, window_bins).reshape(density_X.shape[0], input_bins, 1)
    elec_windows = generate_windows(elec, window_bins).reshape(elec.shape[0], input_bins, 1)
    params_input = {key: tf.convert_to_tensor(np.full(density_X.shape[0], value)) for key, value in params.items()}
    inputs = {"rho_O": rhoX_windows, **params_input}
    outputs = model.predict_on_batch(inputs)

    return outputs["gradc1"].flatten(), outputs["c1"][:, center_bin]

class C1MuTModel(tf.keras.Model):
    def __init__(self, rho_window_size, n_sims, mu_init, T_init, 
                 c1_with_T=False, trainable=("c1", "mu"), hidden_nodes=[128, 64, 32]):
        super().__init__()
        self.c1_with_T = c1_with_T
        self.trainable_flags = trainable

        # --- c1 neural net ---
        input_size = rho_window_size + (1 if c1_with_T else 0)
        c1_layers = []
        c1_layers.append(layers.InputLayer(input_shape=(input_size,)))
        for h1, h2 in zip([input_size] + hidden_nodes[:-1], hidden_nodes):
            c1_layers.append(layers.Dense(h2, activation=tf.nn.softplus))
        c1_layers.append(layers.Dense(1))  # Final output layer
        self.c1_net = tf.keras.Sequential(c1_layers)

        # --- mu: Embedded layer ---
        self.mu_layer = layers.Embedding(
            input_dim=n_sims,  
            output_dim=1,
            embeddings_initializer=tf.constant_initializer(mu_init.reshape(-1, 1)),
            trainable=("mu" in trainable)
        )

        # --- T: Embedded layer ---
        self.T_layer = layers.Embedding(
            input_dim=n_sims,
            output_dim=1,
            embeddings_initializer=tf.constant_initializer(T_init.reshape(-1, 1)),
            trainable=("T" in trainable)
        )

        if "T" in trainable and not c1_with_T:
            raise ValueError("You should probably set c1_with_T=True if T is trainable")

    def call(self, inputs):
        rho_windows, sim_indices = inputs

        T_vals = tf.squeeze(self.T_layer(sim_indices), axis=1)  # shape: (batch_size,)
        mu_vals = tf.squeeze(self.mu_layer(sim_indices), axis=1)

        if self.c1_with_T:
            T_vals_expanded = tf.expand_dims(T_vals, axis=1)
            x = tf.concat([rho_windows, T_vals_expanded], axis=1)
        else:
            x = rho_windows

        c1_vals = tf.squeeze(self.c1_net(x), axis=1)
        return c1_vals, mu_vals, T_vals
    

def read_sim_data_from_npy(npy_path, n_max=float('inf')):
    sim_dict = np.load(npy_path, allow_pickle=True).item()

    rho_profiles = []
    Vext_profiles = []
    mu_values = []
    T_values = []

    for sim_name, sim_data in sim_dict.items():
        rho_profiles.append(sim_data['rho'])
        Vext_profiles.append((sim_data['Vext']))
        mu_values.append(sim_data['mu'])
        T_values.append(sim_data['T'])

        if len(T_values) >= n_max:
            break

    return rho_profiles, Vext_profiles, mu_values, T_values


#npy_path = '/scratch/btb32/LatentMuKeras/data/water/spce/sim_dict_long.npy'

#window_bins = 1001
#trainable = ("c1", "mu")
#hidden_nodes = [128, 64, 32]
#rho_profiles, Vext_profiles, mu_values, T_values = read_sim_data_from_npy(npy_path)
#num_sims = len(rho_profiles)
#mu_init = np.zeros_like(mu_values, dtype=np.float32) if "mu" in trainable else np.array(mu_values, dtype=np.float32)
#T_init  = np.ones_like(T_values, dtype=np.float32)   if "T" in trainable else np.array(T_values, dtype=np.float32)


def build_inference_model(model_path, window_bins, num_sims, T, hidden_nodes, c1_with_T=True):
    """
    Builds the model from saved weights. Construction needs to be indentical to training:
    assumes that both mu and c1 were trainable.

    Parameters:

        model_path (str): path to trained model (needs to be .weights.h5 file format)
        
        window_bins (int): size of density windows
        
        num_sims (int): number of simulations used in training
        
        T (float32): Temperature
        
        hidden_nodes (int): Python list of size of hidden_nodes in the model
        
        c1_with_T (bool): flag if c1 takes T as an argument. Note that c1_with_T=False has not been approached yet, 
                          so things are likely to break.
    """
    mu_init = np.zeros((len(mu_values), 1), dtype=np.float32)
    T_init = np.full((len(mu_values), 1), T, dtype=np.float32)
    

    model = C1MuTModel(window_bins, num_sims, mu_init, T_init,
                       hidden_nodes=hidden_nodes, c1_with_T=True, trainable=("c1", "mu"))
    model.build(input_shape=[(None, window_bins, 1), (None, num_sims)])
    model.load_weights(model_path)

    return model

def evaluate_model(model, rho, window_bins, offset=True):
    rho_windows = generate_windows_(rho, window_bins=window_bins).astype(np.float32)
    

    sim_index = 0    
    sim_indices = np.full((rho_windows.shape[0],), sim_index, dtype=np.int32)  
    
    if offset:
        rho_zero = np.zeros_like(rho)
        rho_windows_zero = generate_windows_(rho_zero, window_bins=window_bins).astype(np.float32)
        print(rho_windows_zero.shape, rho_windows.shape, sim_indices.shape)
        c1_pred, mu_pred, T_pred = model((rho_windows, sim_indices), training=False)
        c1_pred_zero, mu_pred_zero, T_pred_zero = model((rho_windows_zero, sim_indices), training=False)

        return c1_pred - c1_pred_zero.numpy()[0]

    c1_pred, mu_pred, T_pred = model((rho_windows, sim_indices), training=False)  
    return c1_pred



def get_c1_outputs_(model, density_X, temp):
    
    model_ = build_inference_model(model, window_bins=window_bins, 
                              num_sims=num_sims, T=temp, hidden_nodes=hidden_nodes, c1_with_T=True)
    
    c1_pred = evaluate_model(model_, density_X, window_bins, offset=True)
    

    return  c1_pred


def get_n1(model, density_X, elec, params):
    input_bins = model.input_shape[1][1]

    window_bins = (input_bins - 1) // 2
    rhoX_windows = generate_windows(density_X, window_bins).reshape(density_X.shape[0], input_bins, 1)
    elec_windows = generate_windows(elec, window_bins).reshape(elec.shape[0], input_bins, 1)
    
    paramsInput = {key: tf.convert_to_tensor(np.full(density_X.shape[0], value)) for key, value in params.items()}
    return model.predict_on_batch({"rho_O": rhoX_windows,  **paramsInput}).flatten()*1e-3

def get_nR(model, density_X, elec, params):
    input_bins = model.input_shape[1][1]

    window_bins = (input_bins - 1) // 2
    rhoX_windows = generate_windows(density_X, window_bins).reshape(density_X.shape[0], input_bins, 1)
    elec_windows = generate_windows(elec, window_bins).reshape(elec.shape[0], input_bins, 1)
    
    paramsInput = {key: tf.convert_to_tensor(np.full(density_X.shape[0], value)) for key, value in params.items()}
    return model.predict_on_batch({"rho_O": rhoX_windows, "elec_R": elec_windows, **paramsInput}).flatten()*1e-3


def get_n(model, density_X, elec, params):
    input_bins = model.input_shape[1][1]

    window_bins = (input_bins - 1) // 2
    rhoX_windows = generate_windows(density_X, window_bins).reshape(density_X.shape[0], input_bins, 1)
    elec_windows = generate_windows(elec, window_bins).reshape(elec.shape[0], input_bins, 1)
    
    paramsInput = {key: tf.convert_to_tensor(np.full(density_X.shape[0], value)) for key, value in params.items()}
    return model.predict_on_batch({"rho_O": rhoX_windows, "elec": elec_windows, **paramsInput}).flatten()*1e-3

def get_Pz_(model, density_X, elec, params):
    input_bins = model.input_shape[1][1]

    window_bins = (input_bins - 1) // 2
    rhoX_windows = generate_windows(density_X, window_bins).reshape(density_X.shape[0], input_bins, 1)
    elec_windows = generate_windows(elec, window_bins).reshape(elec.shape[0], input_bins, 1)
    
    paramsInput = {key: tf.convert_to_tensor(np.full(density_X.shape[0], value)) for key, value in params.items()}
    return model.predict_on_batch({"rho_O": rhoX_windows,  **paramsInput}).flatten()*1e-2 

def get_Pz(model, density_X, elec, params):
    input_bins = model.input_shape[1][1]

    window_bins = (input_bins - 1) // 2
    rhoX_windows = generate_windows(density_X, window_bins).reshape(density_X.shape[0], input_bins, 1)
    elec_windows = generate_windows(elec, window_bins).reshape(elec.shape[0], input_bins, 1)
    
    paramsInput = {key: tf.convert_to_tensor(np.full(density_X.shape[0], value)) for key, value in params.items()}
    return model.predict_on_batch({"rho_O": rhoX_windows, "elec": elec_windows,  **paramsInput}).flatten()*1e-2 

def get_PzR(model, density_X, elec, params):
    input_bins = model.input_shape[1][1]

    window_bins = (input_bins - 1) // 2
    rhoX_windows = generate_windows(density_X, window_bins).reshape(density_X.shape[0], input_bins, 1)
    elec_windows = generate_windows(elec, window_bins).reshape(elec.shape[0], input_bins, 1)
    
    paramsInput = {key: tf.convert_to_tensor(np.full(density_X.shape[0], value)) for key, value in params.items()}
    return model.predict_on_batch({"rho_O": rhoX_windows, "elec_R": elec_windows,  **paramsInput}).flatten()*1e-2 


def pad_pbc(xbins, muloc):
    """
    Pad arrays z and muloc_z for periodic boundary conditions (PBC).
    
    Returns:
    --------
    tuple
        Tuple containing z (padded array of positions), muloc_z (padded local chempot), and L (length scale).
    """
    muloc_z = muloc
    z = xbins - xbins[0] # shift
    dz = z[1] - z[0]
    z = np.append(z, z[-1] + dz)
    muloc_z = np.append(muloc_z, 0.5*(muloc_z[-1] + muloc_z[0]))
    L = z[-1] - z[0]
    
    return z, muloc_z, L
##



def read_sim_data_from_npy(npy_path, n_max=4000):
    sim_dict = np.load(npy_path, allow_pickle=True).item()

    # Filter sims with T < 900
    filtered_items = [
        (sim_name, sim_data)
        for sim_name, sim_data in sim_dict.items()
        if sim_data['T'] < 900 and sim_data['T'] > 0
    ]

    # Shuffle and take up to n_max entries
    # random.shuffle(filtered_items)
    selected_items = filtered_items[:n_max]

    # Extract fields
    rho_profiles = []
    Vext_profiles = []
    mu_values = []
    T_values = []

    for sim_name, sim_data in selected_items:
        rho_profiles.append(sim_data['rho'])
        Vext_profiles.append(sim_data['Vext'])
        mu_values.append(sim_data['mu'])
        T_values.append(sim_data['T'])

    return rho_profiles, Vext_profiles, mu_values, T_values

def generate_windows(rho, window_bins):
    if window_bins % 2 == 0:
        raise ValueError("window_bins should be odd")

    rho = np.asarray(rho)
    pad = window_bins // 2 - 1
    # wrap padding: [last pad elements] + rho + [first pad elements]
    rho_padded = np.concatenate([rho[-(pad+1):], rho, rho[:pad+1]])

    rho_windows = np.empty((len(rho), window_bins), dtype=rho.dtype)
    for i in range(len(rho)):
        rho_windows[i] = rho_padded[i:i+window_bins]

    return rho_windows

class C1MuTModel(tf.keras.Model):
    def __init__(self, rho_window_size, n_sims, mu_init, T_init, 
                 c1_with_T=False, trainable=("c1", "mu"), hidden_nodes=[128, 64, 32]):
        super().__init__()
        self.c1_with_T = c1_with_T
        self.trainable_flags = trainable

        # --- c1 neural net ---
        input_size = rho_window_size + (1 if c1_with_T else 0)
        c1_layers = []
        c1_layers.append(layers.InputLayer(input_shape=(input_size,)))
        for h1, h2 in zip([input_size] + hidden_nodes[:-1], hidden_nodes):
            c1_layers.append(layers.Dense(h2, activation=tf.nn.softplus))
        c1_layers.append(layers.Dense(1))  # Final output layer
        self.c1_net = tf.keras.Sequential(c1_layers)

        # --- mu: Embedded layer ---
        self.mu_layer = layers.Embedding(
            input_dim=n_sims,  
            output_dim=1,
            embeddings_initializer=tf.constant_initializer(mu_init.reshape(-1, 1)),
            trainable=("mu" in trainable)
        )

        # --- T: Embedded layer ---
        self.T_layer = layers.Embedding(
            input_dim=n_sims,
            output_dim=1,
            embeddings_initializer=tf.constant_initializer(T_init.reshape(-1, 1)),
            trainable=("T" in trainable)
        )

        if "T" in trainable and not c1_with_T:
            raise ValueError("You should probably set c1_with_T=True if T is trainable")

    def call(self, inputs):
        rho_windows, sim_indices = inputs

        T_vals = tf.squeeze(self.T_layer(sim_indices), axis=1)  # shape: (batch_size,)
        mu_vals = tf.squeeze(self.mu_layer(sim_indices), axis=1)

        if self.c1_with_T:
            T_vals_expanded = tf.expand_dims(T_vals, axis=1)
            x = tf.concat([rho_windows, T_vals_expanded], axis=1)
        else:
            x = rho_windows

        c1_vals = tf.squeeze(self.c1_net(x), axis=1)
        return c1_vals, mu_vals, T_vals

def build_inference_model(model_path, window_bins, num_sims, T, hidden_nodes, c1_with_T=True):
    """
    Builds the model from saved weights. Construction needs to be indentical to training:
    assumes that both mu and c1 were trainable.

    Parameters:

        model_path (str): path to trained model (needs to be .weights.h5 file format)
        
        window_bins (int): size of density windows
        
        num_sims (int): number of simulations used in training
        
        T (float32): Temperature
        
        hidden_nodes (int): Python list of size of hidden_nodes in the model
        
        c1_with_T (bool): flag if c1 takes T as an argument. Note that c1_with_T=False has not been approached yet, 
                          so things are likely to break.
    """
    mu_init = np.zeros((num_sims, 1), dtype=np.float32)
    T_init = np.full((num_sims, 1), T, dtype=np.float32)
    

    model = C1MuTModel(window_bins, num_sims, mu_init, T_init,
                       hidden_nodes=hidden_nodes, c1_with_T=True, trainable=("c1", "mu"))
    model.build(input_shape=[(None, window_bins, 1), (None, num_sims)])
    model.load_weights(model_path)

    return model

def evaluate_model(model, rho, window_bins, offset=True):
    rho_windows = generate_windows(rho, window_bins=window_bins).astype(np.float32)

    sim_index = 0    
    sim_indices = np.full((rho_windows.shape[0],), sim_index, dtype=np.int32)  

    if offset:
        rho_zero = np.zeros_like(rho)
        rho_windows_zero = generate_windows(rho_zero, window_bins=window_bins).astype(np.float32)
    
        c1_pred, mu_pred, T_pred = model((rho_windows, sim_indices), training=False)
        c1_pred_zero, mu_pred_zero, T_pred_zero = model((rho_windows_zero, sim_indices), training=False)

        return c1_pred - c1_pred_zero.numpy()[0]

    c1_pred, mu_pred, T_pred = model((rho_windows, sim_indices), training=False)  
    return c1_pred

class BulkCorrelationEvaluator:
    """
   Single–species bulk correlation extraction from a trained c1 model.
    c1(r) assumed to be -β δF_ex / δρ(r).
    Then c2(Δx) = δ c1(center)/δρ(center+Δx) at uniform ρ.
    """
    def __init__(self, model, rho_bulk, window_bins, dz):
        self.model = model
        self.rho_bulk = float(rho_bulk)
        self.window_bins = int(window_bins)
        self.dz = float(dz)

        rho_window = np.full(self.window_bins, self.rho_bulk, dtype=np.float32)
        half = self.window_bins // 2
        self.xWindow = self.dz * np.arange(-half, half + 1 if self.window_bins % 2 else half, 1, dtype=np.float32)
        if self.xWindow.shape[0] != self.window_bins:
            self.xWindow = self.dz * np.linspace(-half, half, self.window_bins, dtype=np.float32)

        self.inputWindow = tf.Variable(rho_window.reshape(1, self.window_bins), dtype=tf.float32)
        self.sim_indices = tf.constant([0], dtype=tf.int32)

    def c2z(self, center_only=False, symmetrize=True):
        with tf.GradientTape(watch_accessed_variables=False) as tape:
            tape.watch(self.inputWindow)
            c1_vals, mu, _ = self.model((self.inputWindow, self.sim_indices), training=False)  # (1,)
            c1_scalar = c1_vals[0]  # scalar
        grad = tape.gradient(c1_scalar, self.inputWindow).numpy().reshape(-1)

        if symmetrize:
            grad = 0.5 * (grad + grad[::-1])

        if center_only:
            return grad[self.window_bins // 2] #
        return self.xWindow, grad / self.dz