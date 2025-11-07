import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.decomposition import PCA
import joblib

# Function to load histograms from a txt file
def load_histograms_from_txt(file_path):
    data = []
    labels = []

    with open(file_path, 'r') as file:
        for line in file:
            parts = line.strip().split()
            histogram = list(map(float, parts[:-1]))  # All except last part are the histogram values
            filename = parts[-1]  # The last part is the filename
            # Extract the person ID from the filename, assuming it follows a pattern like 'B_0001_01.jpg'
            person_id = int(filename.split('_')[1])  # This extracts '0001' from 'B_0001_01.jpg'
            data.append(histogram)
            labels.append(person_id)

    return np.array(data), np.array(labels)
    

# File paths
file_path_B = 'B_histogram.txt'
file_path_G = 'G_histogram.txt'
file_path_I = 'I_histogram.txt'
file_path_R = 'R_histogram.txt'

# Load histograms and labels
data_B, label_B = load_histograms_from_txt(file_path_B)
data_G, label_G = load_histograms_from_txt(file_path_G)
data_I, label_I = load_histograms_from_txt(file_path_I)
data_R, label_R = load_histograms_from_txt(file_path_R)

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

data_B_train = np.reshape(np.array(list_data_B_train), 
                          (np.array(list_data_B_train).shape[0]*np.array(list_data_B_train).shape[1],
                            np.array(list_data_B_train).shape[2]) )
label_B_train = np.reshape(np.array(list_label_B_train), 
                           (np.array(list_label_B_train).shape[0]*np.array(list_label_B_train).shape[1], ))
data_B_test = np.reshape(np.array(list_data_B_test), 
                         (np.array(list_data_B_test).shape[0]*np.array(list_data_B_test).shape[1], 
                          np.array(list_data_B_test).shape[2]) )
label_B_test = np.reshape(np.array(list_label_B_test), 
                          (np.array(list_label_B_test).shape[0]*np.array(list_label_B_test).shape[1], ))
data_G_train = np.reshape(np.array(list_data_G_train), 
                          (np.array(list_data_G_train).shape[0]*np.array(list_data_G_train).shape[1], 
                           np.array(list_data_G_train).shape[2]) )
label_G_train = np.reshape(np.array(list_label_G_train), 
                           (np.array(list_label_G_train).shape[0]*np.array(list_label_G_train).shape[1], ))
data_G_test = np.reshape(np.array(list_data_G_test), 
                         (np.array(list_data_G_test).shape[0]*np.array(list_data_G_test).shape[1], 
                          np.array(list_data_G_test).shape[2]) )
label_G_test = np.reshape(np.array(list_label_G_test), 
                          (np.array(list_label_G_test).shape[0]*np.array(list_label_G_test).shape[1], ))
data_I_train = np.reshape(np.array(list_data_I_train), 
                          (np.array(list_data_I_train).shape[0]*np.array(list_data_I_train).shape[1], 
                           np.array(list_data_I_train).shape[2]) )
label_I_train = np.reshape(np.array(list_label_I_train), 
                           (np.array(list_label_I_train).shape[0]*np.array(list_label_I_train).shape[1], ))
data_I_test = np.reshape(np.array(list_data_I_test), 
                         (np.array(list_data_I_test).shape[0]*np.array(list_data_I_test).shape[1], 
                          np.array(list_data_I_test).shape[2]) )
label_I_test = np.reshape(np.array(list_label_I_test), 
                          (np.array(list_label_I_test).shape[0]*np.array(list_label_I_test).shape[1], ))
data_R_train = np.reshape(np.array(list_data_R_train), 
                          (np.array(list_data_R_train).shape[0]*np.array(list_data_R_train).shape[1], 
                           np.array(list_data_R_train).shape[2]) )
label_R_train = np.reshape(np.array(list_label_R_train), 
                           (np.array(list_label_R_train).shape[0]*np.array(list_label_R_train).shape[1], ))
data_R_test = np.reshape(np.array(list_data_R_test), 
                         (np.array(list_data_R_test).shape[0]*np.array(list_data_R_test).shape[1], 
                          np.array(list_data_R_test).shape[2]) )
label_R_test = np.reshape(np.array(list_label_R_test), 
                          (np.array(list_label_R_test).shape[0]*np.array(list_label_R_test).shape[1], ))

#matrix for all spectral components
data_all_train = np.hstack((data_B_train, data_G_train, data_I_train, data_R_train))
data_all_test = np.hstack((data_B_test, data_G_test, data_I_test, data_R_test))
label_all_train = label_B_train
label_all_test = label_B_test

#apply PCA
pca_train_B = PCA(n_components = 200)
data_train_pca_B = pca_train_B.fit_transform(data_B)

pca_train_G = PCA(n_components = 200)
data_train_pca_G = pca_train_G.fit_transform(data_G)

pca_train_I = PCA(n_components = 200)
data_train_pca_I = pca_train_I.fit_transform(data_I)

pca_train_R = PCA(n_components = 200)
data_train_pca_R = pca_train_R.fit_transform(data_R)

joblib.dump(pca_train_B, "PCA_B.mdl")
joblib.dump(pca_train_G, "PCA_G.mdl")
joblib.dump(pca_train_I, "PCA_I.mdl")
joblib.dump(pca_train_R, "PCA_R.mdl")

PCA_trans_B = joblib.load("PCA_B.mdl")
PCA_trans_G = joblib.load("PCA_G.mdl")
PCA_trans_I = joblib.load("PCA_I.mdl")
PCA_trans_R = joblib.load("PCA_R.mdl")

data_B_pca = PCA_trans_B.transform(data_B)
data_G_pca = PCA_trans_G.transform(data_G)
data_I_pca = PCA_trans_I.transform(data_I)
data_R_pca = PCA_trans_R.transform(data_R)

def save_PCA(pca_component, data_PCA, label_PCA):
    file_name = f"{pca_component}_PCA.txt"
    no_subjects = 100
    no_img_per_subject = 12
    with open(file_name, "w") as f:
        for pers_id in range(no_subjects*no_img_per_subject):
            PCA_str = " ".join(map(str, data_PCA[pers_id][:]))
            f.write(f"{PCA_str} {str(label_PCA[pers_id])}\n")

save_PCA("B", data_B_pca, label_B)
save_PCA("G", data_G_pca, label_G)
save_PCA("I", data_I_pca, label_I)
save_PCA("R", data_R_pca, label_R)

