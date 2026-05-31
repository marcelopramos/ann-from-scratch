from network import Network, Layer
from activation import relu, relu_derivative, softmax
from dataset import read_dataset, normalize, one_hot_encode, split, mini_batches
import numpy as np

EPOCHS = 300
LEARNING_RATE = 0.01
MINI_BATCH_SIZE = 32

N_NEURONS_HIDDEN = 16
N_NEURONS_OUT = 2
N_FEATURES = 108

def initialize_w(n_neurons_in, n_neurons_out):
  rng = np.random.default_rng()
  return rng.uniform(low=-1, high=1, size=(n_neurons_in, n_neurons_out))

w_in_hidden = initialize_w(N_FEATURES, N_NEURONS_HIDDEN)
b_in_hidden = np.zeros(N_NEURONS_HIDDEN)

hidden_layer = Layer(
  w=w_in_hidden,
  b=b_in_hidden,
  activation=relu,
  activation_derivative=relu_derivative
)

w_hidden_out = initialize_w(N_NEURONS_HIDDEN, N_NEURONS_OUT)
b_hidden_out = np.zeros(N_NEURONS_OUT)

out_layer = Layer(
  w=w_hidden_out,
  b=b_hidden_out,
  activation=softmax,
  activation_derivative=None
)

network = Network([hidden_layer, out_layer], LEARNING_RATE)

x, y = read_dataset('resources/adult/adult.data')

x = normalize(x, [0, 2, 4, 10, 11, 12])
x = one_hot_encode(x, [1, 3, 5, 6, 7, 8, 9, 13])
x = x.astype(float)

y = np.array([1 if label == ">50K" else 0 for label in y])

x_train, x_test, y_train, y_test = split(x, y, 0.3)

for epoch in range(EPOCHS):
  indices = np.random.permutation(len(x_train))
  x_train = x_train[indices]
  y_train = y_train[indices]

  for start, stop in mini_batches(len(x_train), MINI_BATCH_SIZE):
    x_batch = x_train[start:stop]
    y_batch = y_train[start:stop]

    y_prob = network.forward_pass(x_batch)
    network.backward_pass(y_prob, y_batch, MINI_BATCH_SIZE)

y_test_pred = network.forward_pass(x_test)
y_test_classes = np.argmax(y_test_pred, axis=1)

accuracy = np.mean(y_test_classes == y_test)
print(f"Test Accuracy: {accuracy * 100:.2f}%")
