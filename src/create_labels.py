import pandas as pd

df = pd.read_csv("data/UNSW_2018_IoT_Botnet_Final_10_best_Training.csv")

labels = df["category"]

labels.to_csv("data/preprocessed/botiot_processed_labels.csv", index=False)

print("labels saved")