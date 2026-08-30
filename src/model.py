"""
Feedforward neural network for dropout classification.

Architecture and hyperparameters follow the configuration selected in
Kadhim, Avila-Jimenez & Ventura (SADASC 2026): two hidden layers of 200
and 100 units, ReLU activations, sigmoid output, Adam at 1e-3, binary
cross-entropy loss, batch size 64, early stopping on validation loss.
"""

from tensorflow import keras
from tensorflow.keras import layers


HIDDEN_UNITS = (200, 100)
LEARNING_RATE = 1e-3
BATCH_SIZE = 64
MAX_EPOCHS = 100
PATIENCE = 10


def build_model(n_features, hidden_units=HIDDEN_UNITS):
    """
    Build the classifier.

    n_features: number of input columns after preprocessing. This changes
    when PCA is applied, which is why it is a parameter rather than fixed.
    """
    model = keras.Sequential(name="dropout_classifier")
    model.add(layers.Input(shape=(n_features,)))

    for units in hidden_units:
        model.add(layers.Dense(units, activation="relu"))

    model.add(layers.Dense(1, activation="sigmoid"))

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss="binary_crossentropy",
        metrics=["accuracy",
                 keras.metrics.Precision(name="precision"),
                 keras.metrics.Recall(name="recall"),
                 keras.metrics.AUC(name="auc")],
    )
    return model


def train(model, X_train, y_train, X_val, y_val, verbose=0):
    """
    Fit the model with early stopping.

    Training stops when validation loss has not improved for PATIENCE
    epochs, and the best weights are restored rather than the last ones.
    """
    stopper = keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=PATIENCE,
        restore_best_weights=True,
    )

    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=MAX_EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=[stopper],
        verbose=verbose,
    )
    return history
