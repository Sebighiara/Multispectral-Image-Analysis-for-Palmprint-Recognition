import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.neighbors import KNeighborsClassifier
import matplotlib.pyplot as plt
import pandas as pd

# Function to load histograms from a txt file
def load_PCA_from_txt(file_path):
    data = []
    labels = []

    with open(file_path, 'r') as file:
        for line in file:
            parts = line.strip().split()
            PCA_data = list(map(float, parts[:-1]))  # All except last part are the histogram values
            pers_id = int(parts[-1])  # The last part is the person id
            data.append(PCA_data)
            labels.append(pers_id)

    return np.array(data), np.array(labels)

# Function to plot confusion table as a matplotlib table
def plot_confusion_table(true_labels, predicted_labels, classes, title):
    cm = confusion_matrix(true_labels, predicted_labels, labels=classes)
    df_cm = pd.DataFrame(cm, index=classes, columns=classes)

    fig, ax = plt.subplots(figsize=(12, 10))  # Adjust size as needed
    ax.axis('off')  # Hide axes

    tbl = ax.table(
        cellText=df_cm.values,
        rowLabels=df_cm.index,
        colLabels=df_cm.columns,
        cellLoc='center',
        rowLoc='center',
        colLoc='center',
        loc='center'
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(10)
    tbl.scale(1.2, 1.2)  # Scale table for better readability

    plt.title(f"Confusion Table - {title}", fontsize=14)
    plt.show()

# File paths
file_path_B = 'B_PCA.txt'
file_path_G = 'G_PCA.txt'
file_path_I = 'I_PCA.txt'
file_path_R = 'R_PCA.txt'

# Load histograms and labels
data_B, label_B = load_PCA_from_txt(file_path_B)
data_G, label_G = load_PCA_from_txt(file_path_G)
data_I, label_I = load_PCA_from_txt(file_path_I)
data_R, label_R = load_PCA_from_txt(file_path_R)

# Split data into training and testing sets per person (12 samples per person, split 6/6)
list_data_B_train, list_label_B_train = [], []
list_data_B_test, list_label_B_test = [], []

list_data_G_train, list_label_G_train = [], []
list_data_G_test, list_label_G_test = [], []

list_data_I_train, list_label_I_train = [], []
list_data_I_test, list_label_I_test = [], []

list_data_R_train, list_label_R_train = [], []
list_data_R_test, list_label_R_test = [], []

num_persons = 100
samples_per_person = 12
train_size = 0.5

for i in range(num_persons):
    # Blue scale
    data_B_train, data_B_test, label_B_train, label_B_test = train_test_split(
        data_B[i*samples_per_person:(i+1)*samples_per_person, :],
        label_B[i*samples_per_person:(i+1)*samples_per_person],
        train_size=train_size, random_state=42
    )
    list_data_B_train.append(data_B_train)
    list_label_B_train.append(label_B_train)
    list_data_B_test.append(data_B_test)
    list_label_B_test.append(label_B_test)

    # Green scale
    data_G_train, data_G_test, label_G_train, label_G_test = train_test_split(
        data_G[i*samples_per_person:(i+1)*samples_per_person, :],
        label_G[i*samples_per_person:(i+1)*samples_per_person],
        train_size=train_size, random_state=42
    )
    list_data_G_train.append(data_G_train)
    list_label_G_train.append(label_G_train)
    list_data_G_test.append(data_G_test)
    list_label_G_test.append(label_G_test)

    # Infrared scale
    data_I_train, data_I_test, label_I_train, label_I_test = train_test_split(
        data_I[i*samples_per_person:(i+1)*samples_per_person, :],
        label_I[i*samples_per_person:(i+1)*samples_per_person],
        train_size=train_size, random_state=42
    )
    list_data_I_train.append(data_I_train)
    list_label_I_train.append(label_I_train)
    list_data_I_test.append(data_I_test)
    list_label_I_test.append(label_I_test)

    # Red scale
    data_R_train, data_R_test, label_R_train, label_R_test = train_test_split(
        data_R[i*samples_per_person:(i+1)*samples_per_person, :],
        label_R[i*samples_per_person:(i+1)*samples_per_person],
        train_size=train_size, random_state=42
    )
    list_data_R_train.append(data_R_train)
    list_label_R_train.append(label_R_train)
    list_data_R_test.append(data_R_test)
    list_label_R_test.append(label_R_test)

# Reshape to combine all persons for training/testing
def reshape_data(data_list, label_list):
    data_arr = np.array(data_list)
    label_arr = np.array(label_list)
    return np.reshape(data_arr, (data_arr.shape[0]*data_arr.shape[1], data_arr.shape[2])), \
           np.reshape(label_arr, (label_arr.shape[0]*label_arr.shape[1],))

data_B_train, label_B_train = reshape_data(list_data_B_train, list_label_B_train)
data_B_test, label_B_test = reshape_data(list_data_B_test, list_label_B_test)

data_G_train, label_G_train = reshape_data(list_data_G_train, list_label_G_train)
data_G_test, label_G_test = reshape_data(list_data_G_test, list_label_G_test)

data_I_train, label_I_train = reshape_data(list_data_I_train, list_label_I_train)
data_I_test, label_I_test = reshape_data(list_data_I_test, list_label_I_test)

data_R_train, label_R_train = reshape_data(list_data_R_train, list_label_R_train)
data_R_test, label_R_test = reshape_data(list_data_R_test, list_label_R_test)

# Combine all spectral components horizontally and split (again, for combined data)
data_all = np.hstack((data_B, data_G, data_I, data_R))
label_all = label_B  # assuming label_B, label_G etc are same person IDs

data_all_train, data_all_test, label_all_train, label_all_test = train_test_split(
    data_all, label_all, test_size=0.5, random_state=42
)

# Initialize KNN classifiers
neigh_B = KNeighborsClassifier(n_neighbors=3)
neigh_G = KNeighborsClassifier(n_neighbors=3)
neigh_I = KNeighborsClassifier(n_neighbors=3)
neigh_R = KNeighborsClassifier(n_neighbors=3)
neigh_all = KNeighborsClassifier(n_neighbors=3)

# Train classifiers
neigh_B.fit(data_B_train, label_B_train)
neigh_G.fit(data_G_train, label_G_train)
neigh_I.fit(data_I_train, label_I_train)
neigh_R.fit(data_R_train, label_R_train)
neigh_all.fit(data_all_train, label_all_train)

# Predict test sets
label_predicted_B = neigh_B.predict(data_B_test)
label_predicted_G = neigh_G.predict(data_G_test)
label_predicted_I = neigh_I.predict(data_I_test)
label_predicted_R = neigh_R.predict(data_R_test)
label_predicted_all = neigh_all.predict(data_all_test)

# Print classification reports
print("Classification report Blue Scale:")
print(classification_report(label_B_test, label_predicted_B))
print("Classification report Green Scale:")
print(classification_report(label_G_test, label_predicted_G))
print("Classification report Infrared Scale:")
print(classification_report(label_I_test, label_predicted_I))
print("Classification report Red Scale:")
print(classification_report(label_R_test, label_predicted_R))
print("Classification report All Scales Combined:")
print(classification_report(label_all_test, label_predicted_all))

# Plot confusion tables for each spectral component
plot_confusion_table(label_B_test, label_predicted_B, neigh_B.classes_, "Blue Scale")
plot_confusion_table(label_G_test, label_predicted_G, neigh_G.classes_, "Green Scale")
plot_confusion_table(label_I_test, label_predicted_I, neigh_I.classes_, "Infrared Scale")
plot_confusion_table(label_R_test, label_predicted_R, neigh_R.classes_, "Red Scale")
plot_confusion_table(label_all_test, label_predicted_all, neigh_all.classes_, "All Scales Combined")
