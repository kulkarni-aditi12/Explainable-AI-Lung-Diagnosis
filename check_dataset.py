import os
DATA_PATH = "data\COVID-19_Radiography_Dataset\COVID-19_Radiography_Dataset"

for cls in os.listdir(DATA_PATH):
    print(cls)
    print(os.listdir(os.path.join(DATA_PATH, cls))[:5])
print(os.path.exists(DATA_PATH))
print(os.listdir(DATA_PATH))