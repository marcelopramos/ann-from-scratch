import numpy as np

def read_dataset(path):
  x = []
  y = []

  with open(path, "r") as f:
    for line in f:
      line = line.strip()
      if not line:
        continue

      cols = [c.strip() for c in line.split(",")]

      x.append(cols[:-1])
      y.append(cols[-1])

  return np.array(x, dtype=object), np.array(y, dtype=object)

def normalize(x, numeric_columns):
  x = x.copy()

  for col in numeric_columns:
    values = x[:, col].astype(float)

    min_val = values.min()
    max_val = values.max()

    if max_val == min_val:
      x[:, col] = 0
    else:
      x[:, col] = (values - min_val) / (max_val - min_val)

  return x

def one_hot_encode(x, categorical_columns):
  new_columns = []

  for col in range(x.shape[1]):
    if col not in categorical_columns:
      new_columns.append(x[:, col].reshape(-1, 1))
      continue

    values = x[:, col]
    categories = np.unique(values)

    encoded = np.zeros((x.shape[0], len(categories)), dtype=int)

    for i, category in enumerate(categories):
      encoded[:, i] = (values == category).astype(int)

    new_columns.append(encoded)

  return np.hstack(new_columns)

def split(x, y, test_size):
  n_samples = len(x)

  indices = np.arange(n_samples)
  split_idx = int(n_samples * (1 - test_size))

  train_idx = indices[:split_idx]
  test_idx = indices[split_idx:]

  x_train = x[train_idx]
  x_test = x[test_idx]

  y_train = y[train_idx]
  y_test = y[test_idx]

  return x_train, x_test, y_train, y_test

def mini_batches(test_size, batch_size):
  return [
    (start, min(start + batch_size, test_size))
    for start in range(0, test_size, batch_size)
  ]
