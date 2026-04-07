from torchvision import datasets
import matplotlib.pyplot as plt

data = datasets.ImageFolder("dataset_patches/train")

counts = [0]*len(data.classes)

for label in data.targets:
    counts[label] += 1

plt.figure()
plt.bar(data.classes, counts)
plt.xticks(rotation=45)
plt.title("Dataset Distribution")
plt.savefig("outputs/plots/data_distribution.png")
plt.close()

print("✅ Data distribution saved")