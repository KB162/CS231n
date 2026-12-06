#feature extraction ---

import numpy as np
import matplotlib.pyplot as plt
from skimage.feature import hog
from skimage import color, data

# Load sample image
img = data.chelsea()

# Display image
plt.imshow(img)
plt.show()

print(img.shape)

# Convert image to grayscale
gray = color.rgb2gray(img)

# Extract HOG features
hog_features = hog(
    gray,
    orientations=9,
    pixels_per_cell=(8,8),
    cells_per_block=(2,2)
)

print("HOG features:")
print(hog_features)

print("HOG shape:", hog_features.shape)


# Convert RGB to HSV
hsv = color.rgb2hsv(img)

# Extract Hue channel
hue = hsv[:,:,0]

# Calculate color histogram
hist, bins = np.histogram(
    hue,
    bins=10,
    range=(0,1)
)

# Normalize histogram
hist = hist / np.sum(hist)

print("Color histogram:")
print(hist)

# Combine HOG and color features
features = np.concatenate((hog_features, hist))

print("Combined features:")
print(features)

print("Total features:", len(features))


plt.figure(figsize=(12,4))

plt.plot(features)

plt.title("Combined Image Features")
plt.xlabel("Feature Index")
plt.ylabel("Feature Value")

plt.show()
