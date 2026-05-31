from network import Network, Layer
import numpy as np

def identity(z):
  return z

def heaviside(z):
  return np.heaviside(z, 0)

hidden_layer = Layer(
  w=np.array([
    [1, 1],
    [1, 1]
  ]),
  b=np.array([-1.5, -0.5]),
  activation=heaviside
)

out_layer = Layer(
  w=np.array([-1, 1]),
  b=np.array([-0.5]),
  activation=heaviside
)

xor = Network([hidden_layer, out_layer])

print(xor.result(np.array([0,0])))
print(xor.result(np.array([0,1])))
print(xor.result(np.array([1,0])))
print(xor.result(np.array([1,1])))
