# -*- coding: utf-8 -*-
"""
Created on Thu Dec  5 10:40:14 2024  
@author: Miha 
"""


import os
import skimage.io as skio
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import correlate
from skimage.exposure import histogram as hist


#from sklearn.neighbors import KNeighborsClassifier
#from sklearn.model_selection import train_test_split


#function to compute LBP
def compute_lbp(ImIn):
    #Compute the Local Binary Pattern (LBP) for a single image.
    
    # Neighboring weights for LBP
    top = [[0, 0, 0], [1, 0, 0], [0, 0, 0]]  # Top
    top_left = [[1, 0, 0], [0, 0, 0], [0, 0, 0]]  # Top-left
    left = [[0, 1, 0], [0, 0, 0], [0, 0, 0]]  # Left
    bottom_left = [[0, 0, 1], [0, 0, 0], [0, 0, 0]]  # Bottom-left
    bottom = [[0, 0, 0], [0, 0, 1], [0, 0, 0]]  # Bottom
    bottom_right = [[0, 0, 0], [0, 0, 0], [0, 0, 1]]  # Bottom-right
    right = [[0, 0, 0], [0, 0, 0], [0, 1, 0]]  # Right
    top_right = [[0, 0, 0], [0, 0, 0], [1, 0, 0]]  # Top-right

    # Correlation to extract the neighboring pixel values
    P0 = correlate(ImIn, top)
    P1 = correlate(ImIn, top_left)
    P2 = correlate(ImIn, left)
    P3 = correlate(ImIn, bottom_left)
    P4 = correlate(ImIn, bottom)
    P5 = correlate(ImIn, bottom_right)
    P6 = correlate(ImIn, right)
    P7 = correlate(ImIn, top_right)
    
    # Calculate LBP code for the image
    H, W = ImIn.shape
    LBPCode = (
        np.uint8(P0[1:H-1, 1:W-1] >= ImIn[1:H-1, 1:W-1]) +
        np.uint8(P1[1:H-1, 1:W-1] >= ImIn[1:H-1, 1:W-1]) * 2 +
        np.uint8(P2[1:H-1, 1:W-1] >= ImIn[1:H-1, 1:W-1]) * 4 +
        np.uint8(P3[1:H-1, 1:W-1] >= ImIn[1:H-1, 1:W-1]) * 8 +
        np.uint8(P4[1:H-1, 1:W-1] >= ImIn[1:H-1, 1:W-1]) * 16 +
        np.uint8(P5[1:H-1, 1:W-1] >= ImIn[1:H-1, 1:W-1]) * 32 +
        np.uint8(P6[1:H-1, 1:W-1] >= ImIn[1:H-1, 1:W-1]) * 64 +
        np.uint8(P7[1:H-1, 1:W-1] >= ImIn[1:H-1, 1:W-1]) * 128
    )
    
    return LBPCode


# function to compute SLBP
def compute_slbp(ImIn, k):
    #Compute the Shift Local Binary Pattern (SLBP) for a single image.
    # Neighboring weights for LBP
    top = [[0, 0, 0], [1, 0, 0], [0, 0, 0]]  # Top
    top_left = [[1, 0, 0], [0, 0, 0], [0, 0, 0]]  # Top-left
    left = [[0, 1, 0], [0, 0, 0], [0, 0, 0]]  # Left
    bottom_left = [[0, 0, 1], [0, 0, 0], [0, 0, 0]]  # Bottom-left
    bottom = [[0, 0, 0], [0, 0, 1], [0, 0, 0]]  # Bottom
    bottom_right = [[0, 0, 0], [0, 0, 0], [0, 0, 1]]  # Bottom-right
    right = [[0, 0, 0], [0, 0, 0], [0, 1, 0]]  # Right
    top_right = [[0, 0, 0], [0, 0, 0], [1, 0, 0]]  # Top-right

    # Correlation to extract the neighboring pixel values
    P0 = correlate(ImIn, top)
    P1 = correlate(ImIn, top_left)
    P2 = correlate(ImIn, left)
    P3 = correlate(ImIn, bottom_left)
    P4 = correlate(ImIn, bottom)
    P5 = correlate(ImIn, bottom_right)
    P6 = correlate(ImIn, right)
    P7 = correlate(ImIn, top_right)
    
    # Calculate LBP code for the image
    H, W = ImIn.shape
    SLBPCode = (
        np.uint8(P0[1:H-1, 1:W-1] >= ImIn[1:H-1, 1:W-1] + k) +
        np.uint8(P1[1:H-1, 1:W-1] >= ImIn[1:H-1, 1:W-1] + k) * 2 +
        np.uint8(P2[1:H-1, 1:W-1] >= ImIn[1:H-1, 1:W-1] + k) * 4 +
        np.uint8(P3[1:H-1, 1:W-1] >= ImIn[1:H-1, 1:W-1] + k) * 8 +
        np.uint8(P4[1:H-1, 1:W-1] >= ImIn[1:H-1, 1:W-1] + k) * 16 +
        np.uint8(P5[1:H-1, 1:W-1] >= ImIn[1:H-1, 1:W-1] + k) * 32 +
        np.uint8(P6[1:H-1, 1:W-1] >= ImIn[1:H-1, 1:W-1] + k) * 64 +
        np.uint8(P7[1:H-1, 1:W-1] >= ImIn[1:H-1, 1:W-1] + k) * 128
    )
    
    return SLBPCode

def compute_mslbp(ImIn, k, radius):
    #Compute the Multi-Scale Local Binary Pattern (MSLBP) for an image with a given radius.
    
    top = [[0] * (2 * radius + 1) for i in range(2 * radius + 1)]
    top[radius][0] = 1  # Top

    top_left = [[0] * (2 * radius + 1) for i in range(2 * radius + 1)]
    top_left[0][0] = 1  # Top-left

    left = [[0] * (2 * radius + 1) for i in range(2 * radius + 1)]
    left[0][radius] = 1  # Left

    bottom_left = [[0] * (2 * radius + 1) for i in range(2 * radius + 1)]
    bottom_left[0][2 * radius] = 1  # Bottom-left

    bottom = [[0] * (2 * radius + 1) for i in range(2 * radius + 1)]
    bottom[radius][2 * radius] = 1  # Bottom

    bottom_right = [[0] * (2 * radius + 1) for i in range(2 * radius + 1)]
    bottom_right[2 * radius][2 * radius] = 1  # Bottom-right

    right = [[0] * (2 * radius + 1) for i in range(2 * radius + 1)]
    right[2 * radius][radius] = 1  # Right

    top_right = [[0] * (2 * radius + 1) for i in range(2 * radius + 1)]
    top_right[2 * radius][0] = 1  # Top-right
    
    P0 = correlate(ImIn, top)
    P1 = correlate(ImIn, top_left)
    P2 = correlate(ImIn, left)
    P3 = correlate(ImIn, bottom_left)
    P4 = correlate(ImIn, bottom)
    P5 = correlate(ImIn, bottom_right)
    P6 = correlate(ImIn, right)
    P7 = correlate(ImIn, top_right)
    
    H, W = ImIn.shape
    MSLBPCode = (
        np.uint8(P0[radius:H-radius, radius:W-radius] >= ImIn[radius:H-radius, radius:W-radius] + k) +
        np.uint8(P1[radius:H-radius, radius:W-radius] >= ImIn[radius:H-radius, radius:W-radius] + k) * 2 +
        np.uint8(P2[radius:H-radius, radius:W-radius] >= ImIn[radius:H-radius, radius:W-radius] + k) * 4 +
        np.uint8(P3[radius:H-radius, radius:W-radius] >= ImIn[radius:H-radius, radius:W-radius] + k) * 8 +
        np.uint8(P4[radius:H-radius, radius:W-radius] >= ImIn[radius:H-radius, radius:W-radius] + k) * 16 +
        np.uint8(P5[radius:H-radius, radius:W-radius] >= ImIn[radius:H-radius, radius:W-radius] + k) * 32 +
        np.uint8(P6[radius:H-radius, radius:W-radius] >= ImIn[radius:H-radius, radius:W-radius] + k) * 64 +
        np.uint8(P7[radius:H-radius, radius:W-radius] >= ImIn[radius:H-radius, radius:W-radius] + k) * 128
    )
    
    return MSLBPCode

def compute_MSLBP_histo(ImIn, l, radius):
    #Compute the MSLBP histogram for a given image with multiple shifts.
    MSLBP_hist = np.zeros(256)
    for k in range(-l, l + 1):
        MSLBP_mat = compute_mslbp(ImIn, k, radius)
        MSLBP_hist_crt, hc = hist(MSLBP_mat, 256)
        MSLBP_hist += MSLBP_hist_crt
    MSLBP_hist /= (2 * l + 1)
    return MSLBP_hist

# function that displays images
def display_result(Image, title, i):
    plt.axis('off')
    plt.imshow(Image, cmap='gray')
    plt.title(f'{title} {i + 1}')
    plt.show()


def save_histogram(hist_vec, image_filename, image_type):
    file_name = f"{image_type}_histogram.txt"
    with open(file_name, "a") as f:
        hist_str = " ".join(map(str, hist_vec))
        f.write(f"{hist_str} {image_filename}\n")


# Sample image setup
dataset_folder = "PolyU-Pure"
sample_image_name = 'B_0001_01.jpg'
sample_image_path = os.path.join(dataset_folder, sample_image_name)
k_value = 7
R_max = 8  # radii 1 to 8

# Load and process image if it exists
if os.path.exists(sample_image_path):
    sample_image = skio.imread(sample_image_path)
    all_histograms = []

    for radius in range(1, R_max + 1):
        # Compute MSLBP image
        mslbp_image = compute_mslbp(sample_image, k_value, radius)

        # Compute histogram
        mslbp_hist, _ = hist(mslbp_image, 256)
        all_histograms.append(mslbp_hist)

        # Plot MSLBP image and its histogram side by side
        plt.figure(figsize=(10, 4))

        # Show MSLBP image
        plt.subplot(1, 2, 1)
        plt.imshow(mslbp_image, cmap='gray')
        plt.title(f"MSLBP Result (Radius {radius})")
        plt.axis('off')

        # Show histogram
        plt.subplot(1, 2, 2)
        plt.bar(np.arange(256), mslbp_hist, width=1.0)
        plt.title(f"Histogram (Radius {radius})")
        plt.xlabel("Pixel Value")
        plt.ylabel("Frequency")
        plt.grid(True)

        plt.tight_layout()
        plt.show()

    # Concatenate histograms
    concatenated_hist = np.concatenate(all_histograms)

    # Plot concatenated histogram
    plt.figure(figsize=(12, 4))
    plt.bar(np.arange(len(concatenated_hist)), concatenated_hist, width=1.0)
    plt.title("Concatenated MSLBP Histogram (Radii 1–8, k=7)")
    plt.xlabel("Feature Index")
    plt.ylabel("Frequency")
    plt.grid(True)
    plt.tight_layout()
    plt.show()

else:
    print(f"Sample image '{sample_image_name}' not found in '{dataset_folder}'.")




