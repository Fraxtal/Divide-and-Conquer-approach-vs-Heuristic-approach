import numpy as np

large_2d_array = np.random.rand(10000, 10000)

np.save("sample2darray.npy", large_2d_array)

#load the saved array
data = np.load("sample2darray.npy")
print("Shape:", data.shape)
print("Data type:", data.dtype)