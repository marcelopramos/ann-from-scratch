import numpy as np

class Layer:
  def __init__(self, w, b, activation, activation_derivative):
    self.w = w
    self.b = b
    self.activation = activation
    self.activation_derivative = activation_derivative

    # used for backpropagation
    self.a = None
    self.z = None
    self.x = None

  def forward_pass(self, x):
    self.x = x
    self.z = x @ self.w + self.b
    self.a = self.activation(self.z)

    return self.a
  
  def error_signal(self, error_signal_next, w_next):
    return (error_signal_next @ w_next.T) * self.activation_derivative(self.a)
  
  def gradient(self, error_signal):
    dw = self.x.T @ error_signal
    db = np.sum(error_signal, axis=0)

    return dw, db
  
  def backward_pass(self, error_signal_next, w_next):
    error_signal = self.error_signal(error_signal_next, w_next)
    dw, db = self.gradient(error_signal)

    return dw, db, error_signal, self.w
  
  def update_weights(self, dw, db, learning_rate):
    self.w -= learning_rate * dw
    self.b -= learning_rate * db

class Network:
  def __init__(self, layers, learning_rate):
    self.layers = layers
    self.learning_rate = learning_rate

  def forward_pass(self, x):
    output = x

    for layer in self.layers:
      output = layer.forward_pass(output)

    return output

  def error_signal(self, y_pred, y):
    y_true = np.eye(2)[y]
    return y_pred - y_true
  
  def gradient(self, error_signal_out):
    a_prev = self.layers[-2].a

    dw = a_prev.T @ error_signal_out
    db = np.sum(error_signal_out, axis=0)

    return dw, db
  
  def backward_pass(self, y_pred, y, batch_size):
    error_signal_out = self.error_signal(y_pred, y)
    dw_out, db_out = self.gradient(error_signal_out)
    dw_out /= batch_size
    db_out /= batch_size

    self.layers[-1].w -= self.learning_rate * dw_out
    self.layers[-1].b -= self.learning_rate * db_out

    error_signal_next = error_signal_out
    w_next = self.layers[-1].w

    gradients = []
    for layer in reversed(self.layers[:-1]):
      dw, db, error_signal_next, w_next = layer.backward_pass(error_signal_next, w_next)
      gradients.append((dw, db))

    for i in range(len(self.layers) - 1):
      dw, db = gradients[i]
      dw /= batch_size
      db /= batch_size
      self.layers[i].update_weights(dw, db, self.learning_rate)