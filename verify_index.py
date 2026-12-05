import numpy as np

data = np.load("database/features.npz")

print("Contenu de features.npz :")

for key in data.files:
    print(key, ":", data[key].shape)

print("\nPremier vecteur de forme :")
print(data["shape"][0])

print("\nPremier vecteur de squelette :")
print(data["skeleton"][0])