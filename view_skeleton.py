import numpy as np
import matplotlib.pyplot as plt

data = np.load("processed/brother/07929.npy")

print(data.shape)

plt.imshow(data[0], cmap='gray')
plt.title("Skeleton Frame")
plt.show()