import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix

# 👉 paste your confusion matrix here manually
cm = np.array([
[1267,0,3,0,15,0,20,0],
[2,4209,53,313,74,172,103,74],
[13,10,2780,4,22,0,154,25],
[15,245,3,1487,81,8,28,0],
[11,23,5,18,2234,3,0,11],
[1,120,20,0,18,1415,10,2],
[3,5,56,3,2,0,1262,0],
[1,5,11,1,18,0,2,1582]
])

class_names = [
"Adenosis","Ductal","Fibroadenoma","Lobular",
"Mucinous","Papillary","Phyllodes","Tubular"
]

acc = cm.diagonal() / cm.sum(axis=1)

plt.figure()
plt.bar(class_names, acc)
plt.xticks(rotation=45)
plt.title("Class-wise Accuracy")
plt.ylabel("Accuracy")
plt.savefig("outputs/plots/class_accuracy.png")
plt.close()

print("✅ Class accuracy plot saved")