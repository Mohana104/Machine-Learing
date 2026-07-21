import csv
import math
from collections import Counter

# -----------------------------
# Load Dataset
# -----------------------------
def load_dataset(filename):
    with open(filename, "r") as file:
        reader = csv.reader(file)
        data = list(reader)

    header = data[0]
    dataset = data[1:]
    return header, dataset


# -----------------------------
# Entropy
# -----------------------------
def entropy(data):
    labels = [row[-1] for row in data]
    counts = Counter(labels)
    total = len(data)

    ent = 0
    for count in counts.values():
        p = count / total
        ent -= p * math.log2(p)

    return ent


# -----------------------------
# Information Gain
# -----------------------------
# -----------------------------
# Information Gain
# -----------------------------
def information_gain(data, feature):

    total_entropy = entropy(data)

    values = []
    for row in data:
        if row[feature] not in values:
            values.append(row[feature])

    weighted_entropy = 0

    for value in values:
        subset = [row for row in data if row[feature] == value]
        weighted_entropy += (len(subset) / len(data)) * entropy(subset)

    return total_entropy - weighted_entropy


# -----------------------------
# Majority Class
# -----------------------------
def majority_class(data):
    labels = [row[-1] for row in data]
    return Counter(labels).most_common(1)[0][0]


# -----------------------------
# Build ID3 Tree
# -----------------------------
# -----------------------------
# Build ID3 Tree
# -----------------------------
def build_tree(data, features):

    labels = [row[-1] for row in data]

    # If all belong to one class
    if len(set(labels)) == 1:
        return labels[0]

    # If no features left
    if len(features) == 0:
        return majority_class(data)

    # Find best feature
    gains = []

    for feature in features:
        gains.append((information_gain(data, feature), feature))

    best_feature = max(gains, key=lambda x: x[0])[1]

    tree = {best_feature: {}}

    # Preserve original order
    values = []
    for row in data:
        if row[best_feature] not in values:
            values.append(row[best_feature])

    remaining = [f for f in features if f != best_feature]

    for value in values:
        subset = [row for row in data if row[best_feature] == value]
        tree[best_feature][value] = build_tree(subset, remaining)

    return tree

# -----------------------------
# Print Tree
# -----------------------------
def print_tree(tree, header, indent=""):

    if not isinstance(tree, dict):
        print(indent + "-> " + tree)
        return

    feature = list(tree.keys())[0]

    for value, subtree in tree[feature].items():
        print(indent + header[feature] + " = " + value)
        print_tree(subtree, header, indent + "   ")


# -----------------------------
# Main Program
# -----------------------------
header, dataset = load_dataset("play_tennis.csv")

features = list(range(len(header) - 1))

tree = build_tree(dataset, features)

print("Decision Tree (ID3):\n")
print_tree(tree, header)



