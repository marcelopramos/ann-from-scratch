import math

def cross_entropy(y_batch, p_batch):
  losses = []
  for i in range(len(y_batch)):
    losses.append(-math.log(p_batch[i][y_batch[i]]))
  
  return sum(losses) / len(losses)