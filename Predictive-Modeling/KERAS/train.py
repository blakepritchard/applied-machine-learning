#############################################
# Common imports

import os
import sys
import math
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras


import keras.models
import keras.layers
import keras_tuner

from keras.models import Sequential
from keras.layers import Dense

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.model_selection import RandomizedSearchCV, GridSearchCV


import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib import cm

from scipy.stats import reciprocal

from scikeras.wrappers import KerasRegressor

np.set_printoptions(threshold=sys.maxsize)
##############################################
# Plotting Functions

%matplotlib inline
# %matplotlib notebook
# %matplotlib qt

mpl.rc('axes', labelsize=14)
mpl.rc('xtick', labelsize=12)
mpl.rc('ytick', labelsize=12)

# Where to save the figures
PROJECT_ROOT_DIR = "."
FOLDER = "figures"
IMAGES_PATH = os.path.join(PROJECT_ROOT_DIR, FOLDER)
os.makedirs(IMAGES_PATH, exist_ok=True)

# Label Style
axis_label_font = {'family':'serif','color':'darkred','size':12}


def save_fig(fig_id, tight_layout=True, fig_extension="png", resolution=300):
    path = os.path.join(IMAGES_PATH, fig_id + "." + fig_extension)
    print("Saving figure", fig_id)
    if tight_layout:
        plt.tight_layout()
    plt.savefig(path, format=fig_extension, dpi=resolution)
    

def plot3Ddata(data_df):
  
    # Build Sub-Plots
    figB = plt.figure(figsize=[15,15])
    subplotB1 = figB.add_subplot(221, projection='3d')
    subplotB2 = figB.add_subplot(222, sharex=subplotB1, sharey=subplotB1, projection='3d')
    subplotB3 = figB.add_subplot(223, sharex=subplotB1, sharey=subplotB1, projection='3d')
    subplotB4 = figB.add_subplot(224, sharex=subplotB1, sharey=subplotB1, projection='3d')

    # Set View Angles
    subplotB1.view_init(0, 90)
    subplotB2.view_init(34,0)
    subplotB3.view_init(45,90)
    subplotB4.view_init(90,90) 
    
    # Set Up Plots with Data and Labels
    subplotsB = [subplotB1, subplotB2, subplotB3, subplotB4]
    for plot in subplotsB:
    
        # Plot Points
        plot.scatter3D(data_df['x'], data_df['y'], data_df['z'], c='royalblue', alpha=0.6)  
        
        #Set Labels
        plot.set_xlabel('x', fontdict = axis_label_font)
        plot.set_ylabel('y', fontdict = axis_label_font)
        plot.set_zlabel('z', fontdict = axis_label_font)

    
def plotscatter3Ddata(fit_x, fit_y, fit_z, scat_x, scat_y, scat_z):

    #Sort Data
    sort_df = pd.DataFrame(columns=['x', 'y', 'z', 'sort_order'])
    sort_df['x'] = fit_x
    sort_df['y'] = fit_y
    sort_df['z'] = fit_z
    sort_df.sort_values('z', ascending=True, inplace=True)
    
    #sort_df['sort_order']= sort_plot_points(sort_df)
    #sort_df.sort_index(inplace=True)
    
    # Build Sub-Plots
    figB = plt.figure(figsize=[15,15])
    subplotB1 = figB.add_subplot(221, projection='3d')
    subplotB2 = figB.add_subplot(222, sharex=subplotB1, sharey=subplotB1, projection='3d')
    subplotB3 = figB.add_subplot(223, sharex=subplotB1, sharey=subplotB1, projection='3d')
    subplotB4 = figB.add_subplot(224, sharex=subplotB1, sharey=subplotB1, projection='3d')
   
    # Set View Angles
    subplotB1.view_init(0, 90)
    subplotB2.view_init(34,0)
    subplotB3.view_init(45,90)
    subplotB4.view_init(90,90)
    
    # Set Up Plots with Data and Labels
    subplotsB = [subplotB1, subplotB2, subplotB3, subplotB4]
    for plot in subplotsB:
        
        #Plot Predicted Curve
        plot.plot3D(sort_df['x'], sort_df['y'], sort_df['z'], 'black')
        #plot.scatter3D(sort_df['x'], sort_df['y'], sort_df['z'], c='purple', alpha=0.6) 

        # Plot Points
        plot.scatter3D(scat_x, scat_y, scat_z, c='royalblue', alpha=0.6) 

        #Set Labels
        plot.set_xlabel('x', fontdict = axis_label_font)
        plot.set_ylabel('y', fontdict = axis_label_font)
        plot.set_zlabel('z', fontdict = axis_label_font)

# Read CSV File
data = pd.read_csv('3DSinusoidalANN.csv')
X = data[['x','z']]
y = data[['y']]

# Split the Test and Training Set
X_train_full, X_test, y_train_full, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Split the Training and Validation sets so we can perform early stopping
X_train, X_valid, y_train, y_valid = train_test_split(X_train_full, y_train_full, random_state=42)
# Scale X
scaler_X = StandardScaler()
scaler_X.fit(X)

X_train_scaled = scaler_X.transform(X_train)
X_test_scaled = scaler_X.transform(X_test)
X_valid_scaled = scaler_X.transform(X_valid)
# Scale y
scaler_y = StandardScaler()
scaler_y.fit(y)

y_train_scaled=scaler_y.transform(y_train)
y_test_scaled=scaler_y.transform(y_test)
y_valid_scaled = scaler_y.transform(y_valid)
# Convert to DataFrames
X_train = pd.DataFrame(X_train_scaled, columns=X_train.columns, index=X_train.index)
X_test = pd.DataFrame(X_test_scaled, columns=X_test.columns, index=X_test.index)
X_valid = pd.DataFrame(X_valid_scaled, columns=X_valid.columns, index=X_valid.index)

y_train = pd.DataFrame(y_train_scaled, columns=y_train.columns, index=y_train.index)
y_test = pd.DataFrame(y_test_scaled, columns=y_test.columns, index=y_test.index)
y_valid = pd.DataFrame(y_valid_scaled, columns=y_valid.columns, index=y_valid.index)
# Shared Values for Standardized Plots
fit_x = X_train['x']
fit_z = X_train['z']

scat_x = X_train['x']
scat_y = y_train
scat_z = X_train['z']
# Add Training Label Values
train_df = pd.DataFrame(X_train, columns=['x','z'])
train_df['y'] = y_train
# Plot Training Data
plot3Ddata(train_df)
def build_model(n_hidden=1, n_neurons=30, learning_rate=3e-3, n_batch_size=8, input_shape=[2], activation_function='relu', loss_function='mse'):
    
    model = keras.models.Sequential()
    model.add(keras.layers.InputLayer(input_shape=input_shape))
    
    for layer in range(n_hidden):
        model.add(keras.layers.Dense(n_neurons, activation=activation_function))
        
    model.add(keras.layers.Dense(1))
    optimizer = keras.optimizers.Adam(learning_rate=learning_rate)
    model.compile(loss=loss_function, optimizer=optimizer)
        
    return model
def plot_learning_curve(model_training_history):
    pd.DataFrame(model_training_history).plot(figsize=(8, 5))
    plt.grid(True)
    plt.gca().set_ylim(0, 1)
    save_fig("keras_learning_curves_plot_b")
    plt.show()
keras_reg = keras.wrappers.scikit_learn.KerasRegressor(build_model, input_shape=X_train.shape[1:])
param_distribs = {
                    "n_hidden": np.arange(1, 96, 1),
                    "n_neurons": np.arange(3, 96, 1),
                    "learning_rate": reciprocal(3e-4, 10),
                    "activation_function": ['relu'],
                    "loss_function": ['mean_squared_error'],
                    "batch_size": np.arange(1, 32, 1)
                  }
rnd_search_cv = RandomizedSearchCV(keras_reg, param_distribs, n_jobs=4, n_iter=400, cv=3)
%%time
rnd_search_cv.fit(X_train, 
                  y_train, 
                  epochs=300, 
                  validation_data=(X_valid, y_valid),
                  callbacks=[keras.callbacks.EarlyStopping(patience=10)],
                  # verbose=0
                 )
rnd_search_cv.best_params_
rnd_search_cv.best_score_
model = rnd_search_cv.best_estimator_.model
model.summary()
keras.utils.plot_model(model, "assignment_7_best_model.png", show_shapes=True)
plot_learning_curve(model.history.history)
# Run Model on Training Set to Generate Plot Predictions
array_fit_y = model.predict(X_train).astype(np.float64)
fit_y = pd.Series(array_fit_y.ravel(), name='z', index = X_train.index)
# Run Model on Test Set to Evaluate Performance
mse_test = model.evaluate(X_test, y_test)
str_mse_test = str(np.round(mse_test, 4))
print("the Mean Squared Error of the Predictions on the Test Set is:" + str_mse_test)
new_model_params = {
                        'activation_function': ['relu'],
                        'learning_rate': np.linspace(3e-4,3e-2),
                        'loss_function': ['mean_squared_error'],
                        'n_hidden': [8],
                        'n_neurons': [77]
                    }
grd_search_cv = GridSearchCV(keras_reg, new_model_params, n_jobs=4, cv=3)
%%time
grd_search_cv.fit(X_train, 
                  y_train, 
                  epochs=30, 
                  validation_data=(X_valid, y_valid),
                  callbacks=[keras.callbacks.EarlyStopping(patience=10)],
                  # verbose=0
                 )
grd_search_cv.best_params_
grd_search_cv.best_score_
new_model = grd_search_cv.best_estimator_.model
plot_learning_curve(new_model.history.history)
# Run Model on Training Set to Generate Plot Predictions
new_array_fit_y = new_model.predict(X_train).astype(np.float64)
new_fit_y = pd.Series(new_array_fit_y.ravel(), name='y', index = X_train.index)
plotscatter3Ddata(fit_x, new_fit_y, fit_z, scat_x, scat_y, scat_z)
# Run Model on Test Set to Evaluate Performance
new_mse_test = new_model.evaluate(X_test, y_test)
print("the Mean Squared Error of the Predictions on the Test Set is:" + str(np.round(new_mse_test, 4)))
