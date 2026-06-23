import os
# The line below is needed due to the way the environment is set up.
# Probably easiest to see if things work when commenting it out -- if not, then you need
# to find the equivalent path for your set up.
#os.environ["XLA_FLAGS"] = "--xla_gpu_cuda_data_dir=/nfs-pb/polarbear/anna-2/code/miniconda3/envs/tf-gpu"
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
import tensorflow as tf
from tensorflow.keras import layers, Model, Input
import numpy as np
import matplotlib.pyplot as plt
import copy
import scipy.constants as const
from datetime import datetime
import gc
import argparse
kB_eV = const.k / const.e

def parse_args():
    p = argparse.ArgumentParser(description="Train latent c1/mu model")
    p.add_argument("--system", default="co2", help="System name (matches data subfolder)")
    p.add_argument("--ff", default="pbe", help="Force field name (matches data subfolder)")
    p.add_argument("--minT", type=int, default=0,  help="Minimum temp to include")
    return p.parse_args()

args = parse_args()

# Configuration
system = args.system
ff = args.ff
minT = args.minT
datadir = f"../training-data/{system}-{ff}/"
dx = 0.02
c1_with_T = True
window_width = 10  # in Angstrom from the center of the window
trainable = ("c1", "mu")
# trainable = ("c1",)
hidden_nodes = [128, 64, 32]
window_bins = int(round(window_width * 2 / dx)) + 1

initial_lr = 0.001
lr_decay_rate = 0.05
epochs = 100
batch_size = 128 
timestamp = datetime.now().strftime("%b%d-%H%M")

def read_sim_data_from_npy(npy_path, n_max=10000):
    sim_dict = np.load(npy_path, allow_pickle=True).item()

    # Filter sims with T < 900
    filtered_items = [
        (sim_name, sim_data)
        for sim_name, sim_data in sim_dict.items()
        if sim_data['T'] < 900 and sim_data['T'] > minT
    ]

    # Shuffle and take up to n_max entries
    #random.shuffle(filtered_items)
    selected_items = filtered_items[:n_max]

    # Extract fields
    rho_profiles = []
    Vext_profiles = []
    mu_values = []
    T_values = []

    for sim_name, sim_data in selected_items:
        rho_profiles.append(sim_data['rho'])
        Vext_profiles.append(sim_data['Vext'])
        mu_values.append(np.nan)
        T_values.append(sim_data['T'])
    
    # flipped
    for sim_name, sim_data in selected_items:
        rho_profiles.append(np.flip(sim_data['rho']))
        Vext_profiles.append(np.flip(sim_data['Vext']))
        mu_values.append(np.nan)
        T_values.append(np.flip(sim_data['T']))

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

def generate_inout(rho_profiles, Vext_profiles, window_bins):
    rho_windows_all = []
    sim_indices_all = []
    rho_values_all = []
    Vext_values_all = []

    num_sims = len(rho_profiles)

    for sim_id, (rho, Vext) in enumerate(zip(rho_profiles, Vext_profiles)):
        rho = np.array(rho)
        Vext = np.array(Vext)
        rho_windows = generate_windows(rho, window_bins=window_bins)  # shape: (len(rho), window_bins)


        for i in range(len(rho)):
            if rho[i] < 1e-9:
                continue

            rho_windows_all.append(rho_windows[i].astype(np.float32))  # i-th window
            onehot = np.zeros(num_sims, dtype=np.float32)
            onehot[sim_id] = 1.0
            sim_indices_all.append(sim_id)
            rho_values_all.append(rho[i])
            Vext_values_all.append(Vext[i])

    rho_windows_all = np.stack(rho_windows_all, axis=0)  # shape: (samples, window_bins)
    sim_indices_all = np.array(sim_indices_all, dtype=np.int32)  # shape: (samples,)
    rho_values_all = np.array(rho_values_all, dtype=np.float32)
    Vext_values_all = np.array(Vext_values_all, dtype=np.float32)

    return rho_windows_all, sim_indices_all, rho_values_all, Vext_values_all, num_sims

def loss_EL(c1, mu, T, rho_values, Vext_values):
    """
    Computes the mean squared error loss over the Euler–Lagrange residual:
        residual = c1 + (mu - Vext) / T - log(rho)
    Arguments:
        c1, mu, T: outputs from model, shape (batch_size,)
        rho_values, Vext_values: true values per grid point, shape (batch_size,)
    Returns:
        scalar tf.Tensor (loss)
    """
    rho_values = tf.convert_to_tensor(rho_values, dtype=tf.float32)
    Vext_values = tf.convert_to_tensor(Vext_values, dtype=tf.float32)
    c1 = tf.convert_to_tensor(c1, dtype=tf.float32)
    mu = tf.convert_to_tensor(mu, dtype=tf.float32)
    T = tf.convert_to_tensor(T, dtype=tf.float32)

    # Ensure 1D shapes
    rho_values = tf.reshape(rho_values, [-1])
    Vext_values = tf.reshape(Vext_values, [-1])
    c1 = tf.reshape(c1, [-1])
    mu = tf.reshape(mu, [-1])
    T = tf.reshape(T, [-1])

    # Avoid log(0)
    rho_values = tf.clip_by_value(rho_values, 1e-10, tf.reduce_max(rho_values))

    # Residual expression (Euler–Lagrange functional)
    residual = c1 + (mu - Vext_values) / (kB_eV * T) - tf.math.log(rho_values)

    # Mean squared error loss
    return tf.reduce_mean(tf.square(residual))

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
            raise ValueError("You can set c1_with_T=True if T is trainable")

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



def set_trainable_flags(model, trainable):
    model.c1_net.trainable = "c1" in trainable
    model.mu_layer.trainable = "mu" in trainable
    model.T_layer.trainable = "T" in trainable

def get_learning_rate(epoch, initial=0.001, rate=0.05):
    return initial * (1 - rate) ** epoch

def get_model_state(model):
    return copy.deepcopy(model.get_weights())


@tf.function
def train_step(batch_rho_win, batch_sim_oh, batch_rho_val, batch_Vext_val):
    with tf.GradientTape() as tape:
        c1, mu, T = model((batch_rho_win, batch_sim_oh))
        loss = loss_EL(c1, mu, T, batch_rho_val, batch_Vext_val)
    gradients = tape.gradient(loss, model.trainable_variables)
    optimizer.apply_gradients(zip(gradients, model.trainable_variables))
    return loss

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





# These output a list of arrays for rho_profiles and Vext_profiles,
# and lists of numbers for mu_values and T_values.
#rho_profiles, Vext_profiles, mu_values, T_values = read_sim_data(datadir)

rho_profiles, Vext_profiles, mu_values, T_values = read_sim_data_from_npy(datadir + 'sim_dict.npy')

mu_init = np.zeros_like(mu_values, dtype=np.float32) if "mu" in trainable else np.array(mu_values, dtype=np.float32)
T_init  = np.ones_like(T_values, dtype=np.float32)   if "T" in trainable else np.array(T_values, dtype=np.float32)
print(mu_init.shape, T_init.shape)


# This cell only needs to be run if you plan to execute the training loop

# We now generate sliding windows based on the above simulation data. In addition,
# we provide one-hot encoding so that we can track which simulation each window comes from.
# We also provide the values for the density and external potential at the center of each window;
# these will be used in the custom loss function later on.
rho_windows, sim_indices, rho_values, Vext_values, num_sims = generate_inout(rho_profiles, Vext_profiles, window_bins=window_bins)
print(rho_windows.shape, sim_indices.shape, rho_values.shape, Vext_values.shape)



model = C1MuTModel(window_bins, len(rho_profiles), mu_init, T_init,
                   hidden_nodes=hidden_nodes, c1_with_T=True, trainable=("c1", "mu"))


#outputs = model((rho_windows, sim_onehots))
#c1, mu, T = outputs
#print(c1.shape, mu.shape, T.shape)



def make_generator(rho_windows, sim_indices, rho_values, Vext_values):
    def generator():
        for i in range(len(rho_windows)):
            yield (
                rho_windows[i],
                sim_indices[i],
                rho_values[i],
                Vext_values[i]
            )
    return generator


dataset = tf.data.Dataset.from_tensor_slices((rho_windows, sim_indices, rho_values, Vext_values))

# Split into training and validation
num_samples = rho_windows.shape[0]
num_val = int(0.2 * num_samples)

# Shuffle full dataset once
shuffled_dataset = dataset.shuffle(buffer_size=num_samples, reshuffle_each_iteration=False)

# Split into validation and training datasets
val_dataset = shuffled_dataset.take(num_val).batch(batch_size)
train_dataset = shuffled_dataset.skip(num_val).batch(batch_size, drop_remainder=True)


del shuffled_dataset
del rho_windows, sim_indices, rho_values, Vext_values
gc.collect()

optimizer = tf.keras.optimizers.Adam()
set_trainable_flags(model, trainable=("c1", "mu"))  # Adjust if needed

train_loss_history = []
val_loss_history = []

# Early stopping and best model saving
best_val_loss = float('inf')
best_epoch = 0
patience = 50  # stop if no improvement for 10 epochs
wait = 0
best_weights = None  # to store model weights

# Save the loss history to a logfile.
log_path = f"../cdft-models/loss_{system}_{ff}_datasize{num_sims}.txt"
with open(log_path, "w") as logfile:
    logfile.write("# epoch train_loss val_loss\n")

# --- SAVE MODEL AND HISTORY ---
os.makedirs("models", exist_ok=True)

for epoch in range(1, epochs + 1):
    # Adjust learning rate
    lr = get_learning_rate(epoch)
    optimizer.learning_rate.assign(lr)
    print(f"Epoch {epoch:3d} ", end="")

    train_losses = []
    # === Training ===
    for batch_rho_win, batch_sim_ind, batch_rho_val, batch_Vext_val in train_dataset:
        loss = train_step(batch_rho_win, batch_sim_ind, batch_rho_val, batch_Vext_val)
        train_losses.append(loss.numpy())

    mean_train_loss = tf.reduce_mean(train_losses)
    print(f" train loss_EL: {mean_train_loss.numpy():.5f}...", end="")

    # === Validation ===
    val_losses = []
    for batch_rho_win, batch_sim_ind, batch_rho_val, batch_Vext_val in val_dataset:
        c1, mu, T = model((batch_rho_win, batch_sim_ind), training=False)
        val_loss = loss_EL(c1, mu, T, batch_rho_val, batch_Vext_val)
        val_losses.append(val_loss.numpy())

    mean_val_loss = tf.reduce_mean(val_losses)
    print(f" val loss_EL: {mean_val_loss.numpy():.5f}")

    train_loss_history.append(mean_train_loss.numpy())
    val_loss_history.append(mean_val_loss.numpy())

    with open(log_path, "a") as logfile:
        logfile.write(f"{epoch} {mean_train_loss.numpy():.6f} {mean_val_loss.numpy():.6f}\n")
        logfile.flush()

    # Check for improvement
    if epoch % 10 == 0:
        best_weights = model.get_weights()  
        model.save_weights(f"../cdft-models/c1_mu_{system}_{ff}_datasize{num_sims}_epoch{epoch}.weights.h5")
        
    
    if mean_val_loss < best_val_loss:
        best_val_loss = mean_val_loss
        best_epoch = epoch
        wait = 0
        
        #best_weights = model.get_weights()  
        #model.save_weights(f"models/c1_mu_{system}_{ff}_minT{minT}_epoch{epoch}.weights.h5")
        #print(" ** New best model saved.")
    else:
        wait += 1
        if wait >= patience:
            print(f"!! Early stopping triggered at epoch {epoch}. Best val_loss_EL: {best_val_loss.numpy():.5f} at epoch {best_epoch}")
            break

