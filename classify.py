import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)


# Function to load histograms from a txt file
def load_PCA_from_txt(file_path):
    data = []
    labels = []

    with open(file_path, 'r') as file:
        for line in file:
            parts = line.strip().split()
            PCA_data = list(map(float, parts[:-1]))  # All except last part are the histogram values
            pers_id = int(parts[-1])  # The last part is the pers id
            # Extract the person ID from the filename, assuming it follows a pattern like 'B_0001_01.jpg'
            data.append(PCA_data)
            labels.append(pers_id)

    return np.array(data), np.array(labels)
    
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

# Split data into training and testing sets
list_data_B_train = []
list_label_B_train = []
list_data_B_test = []
list_label_B_test = []

list_data_G_train = []
list_label_G_train = []
list_data_G_test = []
list_label_G_test = []

list_data_I_train = []
list_label_I_train = []
list_data_I_test = []
list_label_I_test = []

list_data_R_train = []
list_label_R_train = []
list_data_R_test = []
list_label_R_test = []

for i in range(100):
    data_B_train, data_B_test, label_B_train, label_B_test = train_test_split(
        data_B[i*12:(i+1)*12, :], label_B[i*12: (i+1)*12], train_size=0.5, random_state=42
    )
    data_G_train, data_G_test, label_G_train, label_G_test = train_test_split(
        data_G[i*12:(i+1)*12, :], label_G[i*12: (i+1)*12], train_size=0.5, random_state=42
    )
    data_I_train, data_I_test, label_I_train, label_I_test = train_test_split(
        data_I[i*12:(i+1)*12, :], label_I[i*12: (i+1)*12], train_size=0.5, random_state=42
    )
    data_R_train, data_R_test, label_R_train, label_R_test = train_test_split(
        data_R[i*12:(i+1)*12, :], label_R[i*12: (i+1)*12], train_size=0.5, random_state=42
    )
    list_data_B_train.append(data_B_train)
    list_label_B_train.append(label_B_train)
    list_data_B_test.append(data_B_test)
    list_label_B_test.append(label_B_test)
    
    list_data_G_train.append(data_G_train)
    list_label_G_train.append(label_G_train)
    list_data_G_test.append(data_G_test)
    list_label_G_test.append(label_G_test)
    
    list_data_I_train.append(data_I_train)
    list_label_I_train.append(label_I_train)
    list_data_I_test.append(data_I_test)
    list_label_I_test.append(label_I_test)
    
    list_data_R_train.append(data_R_train)
    list_label_R_train.append(label_R_train)
    list_data_R_test.append(data_R_test)
    list_label_R_test.append(label_R_test)

data_B_train = np.reshape(np.array(list_data_B_train), (np.array(list_data_B_train).shape[0]*np.array(list_data_B_train).shape[1], np.array(list_data_B_train).shape[2]) )
label_B_train = np.reshape(np.array(list_label_B_train), (np.array(list_label_B_train).shape[0]*np.array(list_label_B_train).shape[1], ))
data_B_test = np.reshape(np.array(list_data_B_test), (np.array(list_data_B_test).shape[0]*np.array(list_data_B_test).shape[1], np.array(list_data_B_test).shape[2]) )
label_B_test = np.reshape(np.array(list_label_B_test), (np.array(list_label_B_test).shape[0]*np.array(list_label_B_test).shape[1], ))

data_G_train = np.reshape(np.array(list_data_G_train), (np.array(list_data_G_train).shape[0]*np.array(list_data_G_train).shape[1], np.array(list_data_G_train).shape[2]) )
label_G_train = np.reshape(np.array(list_label_G_train), (np.array(list_label_G_train).shape[0]*np.array(list_label_G_train).shape[1], ))
data_G_test = np.reshape(np.array(list_data_G_test), (np.array(list_data_G_test).shape[0]*np.array(list_data_G_test).shape[1], np.array(list_data_G_test).shape[2]) )
label_G_test = np.reshape(np.array(list_label_G_test), (np.array(list_label_G_test).shape[0]*np.array(list_label_G_test).shape[1], ))

data_I_train = np.reshape(np.array(list_data_I_train), (np.array(list_data_I_train).shape[0]*np.array(list_data_I_train).shape[1], np.array(list_data_I_train).shape[2]) )
label_I_train = np.reshape(np.array(list_label_I_train), (np.array(list_label_I_train).shape[0]*np.array(list_label_I_train).shape[1], ))
data_I_test = np.reshape(np.array(list_data_I_test), (np.array(list_data_I_test).shape[0]*np.array(list_data_I_test).shape[1], np.array(list_data_I_test).shape[2]) )
label_I_test = np.reshape(np.array(list_label_I_test), (np.array(list_label_I_test).shape[0]*np.array(list_label_I_test).shape[1], ))

data_R_train = np.reshape(np.array(list_data_R_train), (np.array(list_data_R_train).shape[0]*np.array(list_data_R_train).shape[1], np.array(list_data_R_train).shape[2]) )
label_R_train = np.reshape(np.array(list_label_R_train), (np.array(list_label_R_train).shape[0]*np.array(list_label_R_train).shape[1], ))
data_R_test = np.reshape(np.array(list_data_R_test), (np.array(list_data_R_test).shape[0]*np.array(list_data_R_test).shape[1], np.array(list_data_R_test).shape[2]) )
label_R_test = np.reshape(np.array(list_label_R_test), (np.array(list_label_R_test).shape[0]*np.array(list_label_R_test).shape[1], ))

#matrix for all spectral components
data_all_train = np.hstack((data_B_train, data_G_train, data_I_train, data_R_train))
data_all_test = np.hstack((data_B_test, data_G_test, data_I_test, data_R_test))
label_all_train = label_B_train
label_all_test = label_B_test

# Initialize the KNN classifier
neigh_B = KNeighborsClassifier(n_neighbors=3)
neigh_G = KNeighborsClassifier(n_neighbors=3)
neigh_I = KNeighborsClassifier(n_neighbors=3)
neigh_R = KNeighborsClassifier(n_neighbors=3)
neigh_all = KNeighborsClassifier(n_neighbors=3)

# Train the classifier
neigh_B.fit(data_B_train, label_B_train)
neigh_G.fit(data_G_train, label_G_train)
neigh_I.fit(data_I_train, label_I_train)
neigh_R.fit(data_R_train, label_R_train)
neigh_all.fit(data_all_train, label_all_train)

# Predict on the test set
label_predicted_B = neigh_B.predict(data_B_test)
label_predicted_G = neigh_G.predict(data_G_test)
label_predicted_I = neigh_I.predict(data_I_test)
label_predicted_R = neigh_R.predict(data_R_test)
label_predicted_all = neigh_all.predict(data_all_test)

# Get the prediction probabilities
prob_predicted_B = neigh_B.predict_proba(data_B_test)
prob_predicted_G = neigh_G.predict_proba(data_G_test)
prob_predicted_I = neigh_I.predict_proba(data_I_test)
prob_predicted_R = neigh_R.predict_proba(data_R_test)
prob_predicted_all = neigh_all.predict_proba(data_all_test)

cmc_B = []
cmc_G = []
cmc_I = []
cmc_R = []
cmc_all = []

for rank in range(1, 46, 5):
    top_rank_B = np.zeros(len(label_B_test))
    top_rank_G = np.zeros(len(label_G_test))
    top_rank_I = np.zeros(len(label_I_test))
    top_rank_R = np.zeros(len(label_R_test))
    top_rank_all = np.zeros(len(label_all_test))
    dist_B = neigh_B.kneighbors(data_B_test, n_neighbors=rank, return_distance=False)
    dist_G = neigh_G.kneighbors(data_G_test, n_neighbors=rank, return_distance=False)
    dist_I = neigh_I.kneighbors(data_I_test, n_neighbors=rank, return_distance=False)
    dist_R = neigh_R.kneighbors(data_R_test, n_neighbors=rank, return_distance=False)
    dist_all = neigh_all.kneighbors(data_all_test, n_neighbors=rank, return_distance=False)

    for i in range(len(label_B_test)):
        if label_B_test[i] in label_B_train[dist_B[i]]:
            top_rank_B[i] = 1
    for i in range(len(label_G_test)):
        if label_G_test[i] in label_G_train[dist_G[i]]:
            top_rank_G[i] = 1
    for i in range(len(label_I_test)):
        if label_I_test[i] in label_I_train[dist_I[i]]:
            top_rank_I[i] = 1
    for i in range(len(label_R_test)):
        if label_R_test[i] in label_R_train[dist_R[i]]:
            top_rank_R[i] = 1
    for i in range(len(label_all_test)):
        if label_all_test[i] in label_all_train[dist_all[i]]:
            top_rank_all[i] = 1

    current_acc_B = np.sum(top_rank_B)/len(label_B_test)
    cmc_B.append(current_acc_B)

    current_acc_G = np.sum(top_rank_G)/len(label_G_test)
    cmc_G.append(current_acc_G)

    current_acc_I = np.sum(top_rank_I)/len(label_I_test)
    cmc_I.append(current_acc_I)

    current_acc_R = np.sum(top_rank_R)/len(label_R_test)
    cmc_R.append(current_acc_R)

    current_acc_all = np.sum(top_rank_all)/len(label_all_test)
    cmc_all.append(current_acc_all)

rank = np.arange(1, 46, 5)
cmc_B = np.array(cmc_B)
cmc_G = np.array(cmc_G)
cmc_I = np.array(cmc_I)
cmc_R = np.array(cmc_R)
cmc_all = np.array(cmc_all)


plt.figure()

plt.plot(rank, cmc_B, marker='o', label='Blue component')
plt.plot(rank, cmc_G, marker='s', label='Green component')
plt.plot(rank, cmc_I, marker='^', label='Near infrared component')
plt.plot(rank, cmc_R, marker='d', label='Red component')
plt.plot(rank, cmc_all, marker='*', label='All bands component')

plt.xlabel('Rank')
plt.ylabel('Recognition Rate')
plt.title('CMC Curves for Each Spectral Band')
plt.grid(True)
plt.legend()
plt.xticks(rank)
plt.show()

print(classification_report(label_B_test, label_predicted_B))
print(classification_report(label_G_test, label_predicted_G))
print(classification_report(label_I_test, label_predicted_I))
print(classification_report(label_R_test, label_predicted_R))
print(classification_report(label_all_test, label_predicted_all))


