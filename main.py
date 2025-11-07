# -*- coding: utf-8 -*-
"""
@author: Ghiara Sebastian
"""

import os
import skimage.io as skio
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import correlate
from skimage.exposure import histogram as hist


def compute_lbp(ImIn):
    
    top = [[0, 0, 0], [1, 0, 0], [0, 0, 0]]
    top_left = [[1, 0, 0], [0, 0, 0], [0, 0, 0]]  
    left = [[0, 1, 0], [0, 0, 0], [0, 0, 0]] 
    bottom_left = [[0, 0, 1], [0, 0, 0], [0, 0, 0]]  
    bottom = [[0, 0, 0], [0, 0, 1], [0, 0, 0]]  
    bottom_right = [[0, 0, 0], [0, 0, 0], [0, 0, 1]]  
    right = [[0, 0, 0], [0, 0, 0], [0, 1, 0]]  
    top_right = [[0, 0, 0], [0, 0, 0], [1, 0, 0]] 

    P0 = correlate(ImIn, top)
    P1 = correlate(ImIn, top_left)
    P2 = correlate(ImIn, left)
    P3 = correlate(ImIn, bottom_left)
    P4 = correlate(ImIn, bottom)
    P5 = correlate(ImIn, bottom_right)
    P6 = correlate(ImIn, right)
    P7 = correlate(ImIn, top_right)
    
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

def compute_slbp(ImIn, k):

    top = [[0, 0, 0], [1, 0, 0], [0, 0, 0]]  
    top_left = [[1, 0, 0], [0, 0, 0], [0, 0, 0]] 
    left = [[0, 1, 0], [0, 0, 0], [0, 0, 0]] 
    bottom_left = [[0, 0, 1], [0, 0, 0], [0, 0, 0]] 
    bottom = [[0, 0, 0], [0, 0, 1], [0, 0, 0]] 
    bottom_right = [[0, 0, 0], [0, 0, 0], [0, 0, 1]]  
    right = [[0, 0, 0], [0, 0, 0], [0, 1, 0]]
    top_right = [[0, 0, 0], [0, 0, 0], [1, 0, 0]] 

    P0 = correlate(ImIn, top)
    P1 = correlate(ImIn, top_left)
    P2 = correlate(ImIn, left)
    P3 = correlate(ImIn, bottom_left)
    P4 = correlate(ImIn, bottom)
    P5 = correlate(ImIn, bottom_right)
    P6 = correlate(ImIn, right)
    P7 = correlate(ImIn, top_right)
    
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
    
    top = [[0] * (2 * radius + 1) for i in range(2 * radius + 1)]
    top[radius][0] = 1

    top_left = [[0] * (2 * radius + 1) for i in range(2 * radius + 1)]
    top_left[0][0] = 1  

    left = [[0] * (2 * radius + 1) for i in range(2 * radius + 1)]
    left[0][radius] = 1  

    bottom_left = [[0] * (2 * radius + 1) for i in range(2 * radius + 1)]
    bottom_left[0][2 * radius] = 1  

    bottom = [[0] * (2 * radius + 1) for i in range(2 * radius + 1)]
    bottom[radius][2 * radius] = 1 

    bottom_right = [[0] * (2 * radius + 1) for i in range(2 * radius + 1)]
    bottom_right[2 * radius][2 * radius] = 1  

    right = [[0] * (2 * radius + 1) for i in range(2 * radius + 1)]
    right[2 * radius][radius] = 1

    top_right = [[0] * (2 * radius + 1) for i in range(2 * radius + 1)]
    top_right[2 * radius][0] = 1
    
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
    MSLBP_hist = np.zeros(256)
    for k in range(-l, l + 1):
        MSLBP_mat = compute_mslbp(ImIn, k, radius)
        MSLBP_hist_crt, hc = hist(MSLBP_mat, 256)
        MSLBP_hist += MSLBP_hist_crt
    MSLBP_hist /= (2 * l + 1)
    return MSLBP_hist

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


dataset_folder = "PolyU-Pure"

image_paths = sorted([os.path.join(dataset_folder, f) for f in os.listdir(dataset_folder) if f.endswith('.jpg')])

saved_counts = {"B": 0, "G": 0, "I": 0, "R": 0}
max_files_per_category = 6000


for i, image_path in enumerate(image_paths):
    ImIn = skio.imread(image_path)

    image_type = image_path.split('/')[-1][0]

    if saved_counts[image_type] >= max_files_per_category:
        continue

    R_max = 8
    hist_global = []
    for radius in range(R_max):
        var = np.arange(256)
        histogram_mslbp = compute_MSLBP_histo(ImIn, 3, radius + 1)
        hist_global.append(histogram_mslbp)
    hist_vec = np.ravel(np.array(hist_global))
    var2 = np.arange(256 * R_max)

    save_histogram(hist_vec, image_path, image_type)

    saved_counts[image_type] += 1
